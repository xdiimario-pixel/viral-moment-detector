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
from .llm.judge import combine_rankings
from .media.frames import FrameProvider, analysis_proxy, frame_consumer_spec
from .media.probe import probe_video
from .media.transcription import Transcriber
from .models import DetectionResult, ViralMoment, _round_ts
from .scoring import assign_tiers, detect_moments

logger = logging.getLogger(__name__)

Events = dict[float, list[DetectionResult]]

# Replaced by the AI judge when it is available
KEYWORD_SPEECH = {DetectionMethod.ARGUMENT_DETECTION, DetectionMethod.EMOTIONAL_PHRASE,
                  DetectionMethod.SHOCKING_STATEMENT}

DROP_KINDS = {"intro", "transition"}   # clip-check labels that mean "filler, not a clip"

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
        self._run_detectors(video, info, events)
        transcript = self._transcript(video)
        self._run_hook(video, events, transcript, info.duration)
        self._free_gpu()

        if not events:
            logger.warning("No detector produced any events")
            return [], transcript

        return self.rank_events(events, info.duration, transcript, stage), transcript

    def rank_events(self, events: Events, duration: float, transcript: list[dict] | None,
                    stage=lambda frac, msg: None) -> list[ViralMoment]:
        """Detector events -> final moments: fuse, rank, AI clip check, tiers, explanations, titles.
        Separate from detection so saved events can be re-ranked without re-running the detectors."""
        stage(0.6, "Ranking moments")
        moments, timeline = detect_moments(events, duration, transcript, self.config)
        self.last_timeline = timeline.compact()
        self._rank(moments, events)
        moments.sort(key=lambda m: m.combined_score, reverse=True)
        judge = self._judge()
        if judge and transcript and self.config.clip_check:
            stage(0.64, "Checking clips")
            moments = self._check_clips(judge, moments, transcript)
            if self.config.clip_compare:
                moments = self._compare_clips(judge, moments, transcript)
        keep = self.config.clip_count(duration)
        if keep < min(len(moments), self.config.max_moments):
            logger.info(f"Keeping the best {keep} clips for a {duration / 60:.0f}-minute video")
        moments = moments[:keep]
        assign_tiers(moments, self.config)
        for m in moments:
            m.explanations = self.explain(m)
            verdict = judge.reason_for(m.start_time, m.end_time) if judge else None
            if verdict:
                m.ai_reason = verdict[0]
                m.explanations = [f"AI: {verdict[0]}"] + [e for e in m.explanations
                                                          if e != EXPLANATIONS["llm_judge"]]
        if judge and transcript and moments and self.config.clip_trim:
            self._trim_clips(judge, moments, transcript)
        if judge and transcript and moments:
            stage(0.68, "Writing titles and hashtags")
            self._write_copy(judge, moments, transcript)
        logger.info(f"Found {len(moments)} moments")
        return moments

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
    def _clip_text(m: ViralMoment, transcript: list[dict]) -> str:
        return " ".join(seg["text"] for seg in transcript if seg["end"] > m.start_time and seg["start"] < m.end_time)

    def _check_clips(self, judge: LLMJudgeDetector, moments: list[ViralMoment],
                     transcript: list[dict]) -> list[ViralMoment]:
        """The AI reads each candidate clip's own words and says what the speaker is doing. Intros and
        moderator handoffs are dropped; scores are untouched. Candidates beyond
        `clip_check_max` or that couldn't be checked are kept (the check only ever removes)."""
        pool = moments[: self.config.clip_check_max]
        try:
            verdicts = judge.check_clips([(i, self._clip_text(m, transcript)) for i, m in enumerate(pool)])
        except Exception as e:
            self._record_error("clip_check", e)
            return moments
        kept = []
        for i, m in enumerate(pool):
            v = verdicts.get(i)
            if v is not None:
                m.ai_kind = v.kind
            # Only filler is dropped. "question" is kept: the small model also gives that label to
            # sharp question-and-answer exchanges (e.g. "How do you make money?" "Senator, we run ads.").
            if m.ai_kind not in DROP_KINDS:
                kept.append(m)
        logger.info(f"Clip check: {len(moments)} candidates, judged {len(verdicts)}/{len(pool)}, dropped "
                    f"{len(pool) - len(kept)} (intro/transition)")
        return kept + moments[len(pool):]

    def _compare_clips(self, judge: LLMJudgeDetector, moments: list[ViralMoment],
                       transcript: list[dict]) -> list[ViralMoment]:
        """Re-order the top candidates: the AI compares them in small groups, and that order is merged
        with the score order, so a clip either one ranks near the top stays near the top."""
        pool = moments[: self.config.clip_compare_pool]
        try:
            order = judge.compare_clips([self._clip_text(m, transcript) for m in pool])
        except Exception as e:
            self._record_error("clip_compare", e)
            return moments
        merged = [pool[i] for i in combine_rankings(len(pool), list(range(len(pool))), order)]
        # Hand the same scores out in the new order, so later sorting (tiers) keeps it
        for m, score in zip(merged, sorted((m.combined_score for m in pool), reverse=True)):
            m.combined_score = score
        logger.info(f"AI comparison re-ordered the top {len(pool)} candidates")
        return merged + moments[len(pool):]

    def _trim_clips(self, judge: LLMJudgeDetector, moments: list[ViralMoment], transcript: list[dict],
                    context: int = 3) -> None:
        """The AI picks the first and last sentence of each final clip (with a few sentences of context on
        either side), so it starts on the hook and ends right after the payoff. Its choice is used only
        if the clip stays 8 s to max length and keeps at least half of the original."""
        items, spans = [], {}
        for i, m in enumerate(moments):
            inside = [k for k, s in enumerate(transcript)
                      if s["start"] >= m.start_time - 0.5 and s["end"] <= m.end_time + 0.5]
            if not inside:
                continue
            lo, hi = max(0, inside[0] - context), min(len(transcript) - 1, inside[-1] + context)
            sentences = [(transcript[k]["text"], transcript[k]["end"] - transcript[k]["start"])
                         for k in range(lo, hi + 1)]
            items.append((i, sentences, inside[0] - lo + 1, inside[-1] - lo + 1))
            spans[i] = lo
        try:
            picks = judge.trim_clips(items)
        except Exception as e:
            self._record_error("clip_trim", e)
            return
        pad, changed = self.config.boundary_pad_sec, 0
        for i, (first, last) in picks.items():
            m, lo = moments[i], spans[i]
            start = max(0.0, transcript[lo + first - 1]["start"] - pad)
            end = transcript[lo + last - 1]["end"] + pad
            kept = min(end, m.end_time) - max(start, m.start_time)
            # a trim that runs into another clip would give the user the same sentences twice
            overlaps = any(start < o.end_time and end > o.start_time for j, o in enumerate(moments) if j != i)
            if (8.0 <= end - start <= self.config.max_clip_duration and kept >= 0.5 * (m.end_time - m.start_time)
                    and not overlaps):
                if abs(start - m.start_time) > 0.5 or abs(end - m.end_time) > 0.5:
                    changed += 1
                m.start_time, m.end_time, m.duration = start, end, end - start
        logger.info(f"AI trim adjusted {changed} of {len(moments)} clips")

    def _write_copy(self, judge: LLMJudgeDetector, moments: list[ViralMoment], transcript: list[dict]) -> None:
        clips = [(i, self._clip_text(m, transcript)) for i, m in enumerate(moments)]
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
        """Only the signals that stand out in this moment (not those 'on' all through the video)."""
        if moment.signals is not None:
            return [EXPLANATIONS[d] for d in moment.signals[:4] if d in EXPLANATIONS]
        top = sorted(((d, s) for d, s in moment.method_scores.items() if s > 20.0), key=lambda x: -x[1])[:4]
        return [EXPLANATIONS[d] for d, _ in top if d in EXPLANATIONS]

    # ------------------------------------------------------------ detectors
    def _record_error(self, name: str, e: Exception) -> None:
        logger.error(f"{name} failed: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
        self.detector_errors[name] = f"{type(e).__name__}: {e}"

    def _frame_source(self, video: Path, info, pool: list) -> tuple[Path, float, int, Path | None]:
        """(path, fps, frame count, proxy to delete) for the visual detectors: a small analysis copy of
        a heavy video (over 720p or 30 fps), else the video itself."""
        if not self.config.analysis_proxy or not any(frame_consumer_spec(d.method, info.fps) for d in pool):
            return video, info.fps, info.frame_count, None
        t = time.perf_counter()
        proxy = analysis_proxy(video, self.config.ffmpeg_path, self.config.output_folder / ".cache",
                               info.height, info.fps)
        if proxy is None:
            return video, info.fps, info.frame_count, None
        pinfo = probe_video(proxy, self.config.ffprobe_path)
        logger.info(f"Analysis copy for the visual detectors ({info.height}p {info.fps:.0f} fps -> "
                    f"{pinfo.height}p {pinfo.fps:.0f} fps) made in {time.perf_counter() - t:.0f}s")
        return proxy, pinfo.fps, pinfo.frame_count, proxy

    def _run_detectors(self, video: Path, info, events: Events) -> None:
        """Speech and audio detectors start at once; meanwhile the frames are prepared (an analysis
        copy for heavy videos) and the visual detectors run, so the copy costs no extra wall time
        while transcription and the AI judge are busy."""
        pool = [d for d in self.detectors if not isinstance(d, HookDetector)]
        if not pool:
            return
        frame_dets = [d for d in pool if frame_consumer_spec(d.method, info.fps)]
        other_dets = [d for d in pool if d not in frame_dets]
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=max(1, min(self.config.max_detector_workers, len(other_dets)))) as ex:
            pending = [ex.submit(self._run_one, d, video, None, None, events, lock) for d in other_dets]
            if frame_dets:
                source, fps, total_frames, proxy = self._frame_source(video, info, frame_dets)
                try:
                    self._run_frame_detectors(frame_dets, source, fps, total_frames, video, events, lock)
                finally:
                    if proxy is not None:
                        proxy.unlink(missing_ok=True)
            for f in pending:
                f.result()
        if self.config.enable_profiling:
            for name, secs in sorted(self.detector_times.items(), key=lambda x: -x[1]):
                logger.info(f"  {name}: {secs:.2f}s")

    def _run_one(self, detector, video: Path, q, provider, events: Events, lock: threading.Lock) -> None:
        name = detector.method.value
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
            if provider is not None:
                provider.close_consumer(name)
            self.detector_times[name] = time.perf_counter() - start

    def _run_frame_detectors(self, dets: list, source: Path, fps: float, total_frames: int, video: Path,
                             events: Events, lock: threading.Lock) -> None:
        provider = FrameProvider(source, fps, total_frames)
        queues = {d.method: provider.register_consumer(d.method.value, *frame_consumer_spec(d.method, fps),
                                                       queue_size=self.config.frame_queue_size) for d in dets}
        provider.start()
        try:
            # Every frame consumer gets its own thread; otherwise one waiting for a worker
            # would stall the provider and, with it, every other frame consumer.
            with ThreadPoolExecutor(max_workers=len(dets)) as ex:
                list(ex.map(lambda d: self._run_one(d, video, queues[d.method], provider, events, lock), dets))
        finally:
            provider.stop()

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
    def _rank(self, moments: list[ViralMoment], events: Events) -> None:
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
