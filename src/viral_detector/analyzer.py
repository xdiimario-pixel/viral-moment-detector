"""MomentAnalyzer: runs the detectors on a video and turns their events into ranked moments."""
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

from .config import DetectionConfig, DetectionMethod
from .detectors import (
    HookDetector,
    LLMJudgeDetector,
    TranscriptDetector,
    build_detectors,
)
from .media.frames import FrameProvider, frame_consumer_spec
from .media.probe import probe_video
from .media.transcription import Transcriber
from .models import DetectionResult, ViralMoment, _round_ts
from .scoring import assign_tiers, detect_moments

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
    "argument_detection": "Argument or disagreement",
    "emotional_phrase": "Intense emotional language",
    "shocking_statement": "Shocking or surprising statement",
    "hook_detection": "Strong hook in opening seconds",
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
        self.last_timeline: dict | None = None   # compact score curve of the last video (for charts)

    # ------------------------------------------------------------------ public
    def analyze_video(self, video_path: Path, progress=None) -> tuple[list[ViralMoment], list[dict] | None]:
        """Returns (moments ranked best-first, transcript or None).
        `progress(fraction, message)` is called at each stage (optional)."""
        def stage(frac: float, msg: str) -> None:
            if progress:
                progress(frac, msg)

        video = Path(video_path).resolve()
        self.detector_errors, self.detector_times, self.last_timeline = {}, {}, None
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
        stage(0.1, "Transcribing and detecting (audio, video, AI judge)")
        self._run_detectors(video, info.fps, info.frame_count, events)
        transcript = self._transcript(video)
        self._run_hook(video, events, transcript, info.duration)
        self._free_gpu()

        if not events:
            logger.warning("No detector produced any events")
            return [], transcript

        stage(0.6, "Ranking moments")
        moments, timeline = detect_moments(events, info.duration, transcript, self.config)
        self.last_timeline = timeline.compact()
        self._rank(video, moments, events)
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
        if judge and transcript and moments:
            stage(0.68, "Writing titles and hashtags")
            self._write_copy(judge, moments, transcript)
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

    def _write_copy(self, judge: LLMJudgeDetector, moments: list[ViralMoment], transcript: list[dict]) -> None:
        clips = [(i, " ".join(seg["text"] for seg in transcript
                              if seg["end"] > m.start_time and seg["start"] < m.end_time))
                 for i, m in enumerate(moments)]
        try:
            copies = judge.write_copy(clips)
        except Exception as e:
            self._record_error("ai_titles", e)
            return
        for i, m in enumerate(moments):
            if i in copies:
                m.ai_title, m.ai_hashtags = copies[i].title, copies[i].hashtags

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
        """Final adjustments: boost strong multi-detector agreement, penalise a weak opening hook."""
        cfg = self.config
        hook_score = next((r.score for dets in events.values() for r in dets
                           if r.method == DetectionMethod.HOOK_DETECTION), None)
        for m in moments:
            score = m.combined_score
            if cfg.fusion_enabled and m.methods_count >= 2:
                score *= cfg.fusion_boost_factor
            if m.start_time < 3.0 and hook_score is not None and hook_score < cfg.hook_penalty_threshold:
                score *= 0.7
            m.combined_score = min(score, 100.0)
