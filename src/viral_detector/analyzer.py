"""MomentAnalyzer: runs the detectors on a video and turns their events into ranked moments."""
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

from .config import DetectionConfig, DetectionMethod
from .detectors import (
    HookDetector,
    LLMJudgeDetector,
    NarrativeAnalysisDetector,
    TranscriptDetector,
    build_detectors,
    compute_semantic_scores,
)
from .media.frames import FrameProvider, frame_consumer_spec
from .media.probe import probe_video
from .media.transcription import Transcriber
from .models import DetectionResult, ViralMoment, _round_ts
from .scoring import assign_tiers, detect_moments
from .scoring.ml import FeatureExtractor, MLModelManager
from .scoring.patterns import ViralPatternMemory

logger = logging.getLogger(__name__)

Events = dict[float, list[DetectionResult]]

# Replaced by the AI judge when it is available
KEYWORD_SPEECH = {DetectionMethod.ARGUMENT_DETECTION, DetectionMethod.EMOTIONAL_PHRASE,
                  DetectionMethod.SHOCKING_STATEMENT}

EXPLANATIONS = {
    "audio_energy": "Sudden audio spike",
    "motion_intensity": "Rapid motion or action",
    "scene_changes": "Fast scene cuts",
    "silence_detection": "Dramatic pause or silence",
    "face_emotion": "Strong emotional reaction",
    "object_detection": "Viral object or person detected",
    "joke_detection": "Humorous moment",
    "argument_detection": "Argument or disagreement",
    "emotional_phrase": "Intense emotional language",
    "shocking_statement": "Shocking or surprising statement",
    "video_understanding": "Visually viral scene",
    "hook_detection": "Strong hook in opening seconds",
    "narrative_analysis": "Compelling story moment",
    "llm_judge": "Strong standalone clip (AI judge)",
}


class MomentAnalyzer:
    def __init__(self, config: DetectionConfig):
        self.config = config
        self.all_detectors = build_detectors(config)
        self.detectors = list(self.all_detectors)
        self.ai_judge_status: str | None = None
        self.detector_errors: dict[str, str] = {}
        self.detector_times: dict[str, float] = {}
        self.features = FeatureExtractor()
        self.ml_model = MLModelManager(config.ml_model_path or "viral_model.pkl")
        self.use_ml = self.ml_model.load() if config.ml_model_path else False
        self.pattern_memory = (ViralPatternMemory(config.output_folder / "viral_patterns.json",
                                                  boost_factor=config.pattern_boost_max)
                               if config.pattern_memory_enabled else None)
        self.narrative = (NarrativeAnalysisDetector(config)
                          if DetectionMethod.NARRATIVE_ANALYSIS in config.enabled_methods else None)

    # ------------------------------------------------------------------ public
    def analyze_video(self, video_path: Path) -> tuple[list[ViralMoment], list[dict] | None]:
        """Returns (moments ranked best-first, transcript or None)."""
        video = Path(video_path).resolve()
        self.detector_errors, self.detector_times = {}, {}
        self.detectors = self._select_detectors()

        info = probe_video(video, self.config.ffprobe_path)
        if info.duration <= 0:
            raise ValueError(f"Cannot read video duration: {video}")
        if info.duration < self.config.min_moment_duration:
            logger.warning(f"Video too short ({info.duration:.1f}s), skipping")
            return [], None
        if psutil.virtual_memory().available < self.config.min_available_ram_gb * 1024 ** 3:
            logger.warning(f"Less than {self.config.min_available_ram_gb} GB RAM free; analysis may be slow")
        logger.info(f"Analyzing {video.name} ({info.duration:.1f}s @ {info.fps:.1f} fps) with "
                    f"{[d.method.value for d in self.detectors]}")

        events: Events = defaultdict(list)
        self._run_detectors(video, info.fps, info.frame_count, events)
        transcript = self._transcript(video)
        if self.config.use_semantic_detectors and transcript:
            self._add_semantic(transcript, events)
        self._run_hook(video, events, transcript, info.duration)
        self._free_gpu()

        if not events:
            logger.warning("No detector produced any events")
            return [], transcript

        moments, _ = detect_moments(events, info.duration, transcript, self.config)
        self._rank(video, moments, events)
        self._apply_narrative(moments, transcript)
        moments.sort(key=lambda m: m.combined_score, reverse=True)
        moments = moments[: self.config.max_moments]
        assign_tiers(moments, self.config)
        judge = self._judge()
        for m in moments:
            m.explanations = self.explain(m)
            verdict = judge.reason_for(m.start_time, m.end_time) if judge else None
            if verdict:
                m.ai_reason = verdict[0]
                m.explanations = [f"AI: {verdict[0]}"] + [e for e in m.explanations
                                                          if e != EXPLANATIONS["llm_judge"]]
        logger.info(f"Found {len(moments)} moments")
        return moments, transcript

    # ------------------------------------------------------------ AI judge
    def _judge(self) -> LLMJudgeDetector | None:
        return next((d for d in self.detectors if isinstance(d, LLMJudgeDetector)), None)

    def _select_detectors(self) -> list:
        """Use the AI judge instead of the keyword speech detectors when Ollama is ready;
        otherwise fall back to the keyword detectors and say why."""
        judge = next((d for d in self.all_detectors if isinstance(d, LLMJudgeDetector)), None)
        if judge is None:
            self.ai_judge_status = None
            return list(self.all_detectors)
        ok, msg = judge.check_ready()
        self.ai_judge_status = msg
        if ok:
            logger.info(f"{msg}: the AI judge replaces the keyword speech detectors")
            return [d for d in self.all_detectors if d.method not in KEYWORD_SPEECH]
        logger.warning(f"AI judge unavailable ({msg}); using keyword speech detectors instead")
        self.detector_errors["llm_judge"] = f"Not used, keyword detectors ran instead. {msg}"
        return [d for d in self.all_detectors if d is not judge]

    @staticmethod
    def explain(moment: ViralMoment) -> list[str]:
        top = sorted(((d, s) for d, s in moment.method_scores.items() if s > 20.0), key=lambda x: -x[1])[:4]
        return [EXPLANATIONS[d] for d, _ in top if d in EXPLANATIONS]

    # ------------------------------------------------------------ detectors
    def _record_error(self, name: str, e: Exception) -> None:
        logger.error(f"{name} failed: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
        self.detector_errors[name] = f"{type(e).__name__}: {e}"

    def _run_detectors(self, video: Path, fps: float, total_frames: int, events: Events) -> None:
        pool = [d for d in self.detectors if not isinstance(d, HookDetector)]
        if not pool:
            return
        provider = FrameProvider(video, fps, total_frames)
        queues = {}
        for d in pool:
            spec = frame_consumer_spec(d.method, fps)
            if spec:
                queues[d.method] = provider.register_consumer(d.method.value, *spec,
                                                              queue_size=self.config.frame_queue_size)
        frame_dets = [d for d in pool if d.method in queues]
        other_dets = [d for d in pool if d.method not in queues]
        # Every frame consumer gets its own thread; otherwise one waiting for a worker
        # would stall the provider and, with it, every other frame consumer.
        workers = len(frame_dets) + max(1, min(self.config.max_detector_workers, len(other_dets)))
        lock = threading.Lock()

        def run(detector):
            name, q = detector.method.value, queues.get(detector.method)
            start = time.perf_counter()
            try:
                results = detector.analyze(video, frame_queue=q) if q is not None else detector.analyze(video)
                with lock:
                    for r in results:
                        events[_round_ts(r.timestamp)].append(r)
                logger.info(f"{name}: {len(results)} events")
            except Exception as e:
                self._record_error(name, e)
            finally:
                if q is not None:
                    provider.close_consumer(name)
                self.detector_times[name] = time.perf_counter() - start

        provider.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(run, frame_dets + other_dets))
        finally:
            provider.stop()

        if self.config.enable_profiling:
            for name, secs in sorted(self.detector_times.items(), key=lambda x: -x[1]):
                logger.info(f"  {name}: {secs:.2f}s")

    def _transcript(self, video: Path) -> list[dict] | None:
        needs = any(isinstance(d, TranscriptDetector) for d in self.detectors) or self.config.add_captions
        if not needs:
            return None
        try:
            return Transcriber(self.config).transcribe(video)   # cache hit if a speech detector ran
        except Exception as e:
            self._record_error("transcription", e)
            return None

    def _add_semantic(self, transcript: list[dict], events: Events) -> None:
        try:
            scores = compute_semantic_scores(transcript)
        except Exception as e:
            self._record_error("semantic", e)
            return
        for i, seg in enumerate(transcript):
            ts = _round_ts((seg["start"] + seg["end"]) / 2)
            for name, values in scores.items():
                if values[i] > 20.0:
                    events[ts].append(DetectionResult(DetectionMethod(name), ts, values[i]))

    def _run_hook(self, video: Path, events: Events, transcript, duration: float) -> None:
        hook = next((d for d in self.detectors if isinstance(d, HookDetector)), None)
        if hook is None:
            return
        try:
            for r in hook.analyze(video, dict(events), transcript, duration=duration):
                events[_round_ts(r.timestamp)].append(r)
        except Exception as e:
            self._record_error(hook.method.value, e)

    @staticmethod
    def _free_gpu() -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # -------------------------------------------------------------- ranking
    def _rank(self, video: Path, moments: list[ViralMoment], events: Events) -> None:
        """Adjust timeline scores with ML blend, multi-detector agreement, pattern memory and hook."""
        cfg = self.config
        feats = self.features.extract(events)
        ts = feats["timestamp"].to_numpy(dtype=float) if len(feats) else np.array([])
        ml_scores = None
        if self.use_ml and len(feats):
            try:
                ml_scores = self.ml_model.predict_proba(feats)
            except Exception as e:
                self._record_error("ml_model", e)
        hook_score = next((r.score for dets in events.values() for r in dets
                           if r.method == DetectionMethod.HOOK_DETECTION), None)

        for m in moments:
            mask = (ts >= m.start_time) & (ts <= m.end_time)
            score = m.combined_score
            if ml_scores is not None and mask.any():
                score = (1 - cfg.ml_blending_ratio) * score + cfg.ml_blending_ratio * float(ml_scores[mask].mean())
            if cfg.fusion_enabled and m.methods_count >= 2:
                score *= cfg.fusion_boost_factor
            if self.pattern_memory and mask.any():
                vec = feats.loc[mask, self.features.feature_names].mean().tolist()
                if score >= cfg.pattern_min_score:
                    self.pattern_memory.add_pattern(vec, score, video.stem, m.start_time)
                score *= self.pattern_memory.find_similar_boost(vec, exclude_video=video.stem)
            if m.start_time < 3.0 and hook_score is not None and hook_score < cfg.hook_penalty_threshold:
                score *= 0.7
            m.combined_score = min(score, 100.0)

    def _apply_narrative(self, moments: list[ViralMoment], transcript: list[dict] | None) -> None:
        if not (self.narrative and transcript and moments):
            return
        moments.sort(key=lambda m: m.combined_score, reverse=True)
        n = min(max(1, int(len(moments) * self.config.narrative_top_fraction)), self.config.narrative_top_k)
        for m in moments[:n]:
            if m.combined_score < self.config.narrative_min_score:
                continue
            text = " ".join(s["text"] for s in transcript if s["end"] >= m.start_time and s["start"] <= m.end_time)
            score = self.narrative.analyze_moment(text[:1000]) if text else 0.0
            if score > 0:
                m.combined_score = m.combined_score * 0.8 + score * 0.2
                m.method_scores = {**m.method_scores, "narrative_analysis": score}
