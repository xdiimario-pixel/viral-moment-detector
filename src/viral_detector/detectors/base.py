"""Detector base classes.

Every detector turns a video into a list of ``DetectionResult(method, timestamp, score)``
with scores in 0-100. Heavy libraries are imported lazily inside ``analyze`` so a
missing optional dependency only disables that one detector (the analyzer records
the error and carries on).
"""
import logging
from collections.abc import Iterator
from pathlib import Path

from ..config import DetectionConfig, DetectionMethod
from ..media.audio import load_audio
from ..media.frames import iter_queue, iter_video_frames
from ..media.transcription import Transcriber
from ..models import DetectionResult


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class Detector:
    method: DetectionMethod

    def __init__(self, config: DetectionConfig, method: DetectionMethod):
        self.config = config
        self.method = method
        self.logger = logging.getLogger(f"{__name__.rsplit('.', 1)[0]}.{type(self).__name__}")

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        raise NotImplementedError

    def result(self, timestamp: float, score: float, confidence: float = 1.0) -> DetectionResult:
        return DetectionResult(self.method, timestamp, score, confidence)

    @staticmethod
    def cooldown(results: list[DetectionResult], min_gap: float = 1.0) -> list[DetectionResult]:
        """Keep the strongest event within each `min_gap` window."""
        if not results:
            return results
        results = sorted(results, key=lambda r: r.timestamp)
        kept = [results[0]]
        for r in results[1:]:
            if r.timestamp - kept[-1].timestamp >= min_gap:
                kept.append(r)
            elif r.score > kept[-1].score:
                kept[-1] = r
        return kept

    def audio(self, video_path: Path):
        return load_audio(video_path, self.config.ffmpeg_path, self.config.audio_cache_max)


class VisualDetector(Detector):
    """Consumes sampled frames, from the shared FrameProvider queue when available."""

    def frames(self, video_path: Path, frame_queue=None) -> Iterator:
        if frame_queue is not None:
            return iter_queue(frame_queue)
        return iter_video_frames(Path(video_path).resolve(), self.method)

    def analyze(self, video_path: Path, frame_queue=None) -> list[DetectionResult]:
        raise NotImplementedError


class TranscriptDetector(Detector):
    """Scores transcript segments. Transcription itself is shared and cached by Transcriber."""

    def transcript(self, video_path: Path) -> list[dict]:
        return Transcriber(self.config).transcribe(video_path) or []

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        results = []
        for seg in self.transcript(video_path):
            score = self.score_text(seg["text"])
            if score is not None:
                results.append(self.result((seg["start"] + seg["end"]) / 2, score))
        return self.cooldown(results)

    def score_text(self, text: str) -> float | None:
        """Score for one segment, or None to skip it."""
        raise NotImplementedError
