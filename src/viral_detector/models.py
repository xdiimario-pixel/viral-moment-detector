"""Core data types."""
from dataclasses import dataclass, field

from .config import DetectionMethod, ViralityTier


def _round_ts(ts: float) -> float:
    return round(ts, 2)


@dataclass
class DetectionResult:
    method: DetectionMethod
    timestamp: float
    score: float
    confidence: float = 1.0

    def __post_init__(self):
        self.score = max(0.0, min(100.0, float(self.score)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.timestamp = _round_ts(float(self.timestamp))


@dataclass
class ViralMoment:
    start_time: float
    end_time: float
    duration: float
    combined_score: float
    tier: ViralityTier
    method_scores: dict[str, float] = field(default_factory=dict)
    confidence: float = 1.0
    methods_count: int = 0
    peak_time: float = 0.0
    peak_score: float = 0.0
    explanations: list[str] = field(default_factory=list)
    signals: list[str] | None = None   # detectors that stand out in this moment (None: older reports)
    ai_kind: str | None = None     # AI clip check: point / intro / transition / question
    manual: bool = False           # made by hand in the Studio rather than found by the AI
    ai_reason: str | None = None   # the AI judge's one-line verdict, if it ran
    ai_title: str | None = None    # AI-written post title
    ai_hashtags: list[str] = field(default_factory=list)
    # Filled in by VideoCutter
    clip_start: float | None = None   # actual cut (may be padded vs start_time/end_time)
    clip_end: float | None = None
    clip_path: str | None = None
    vertical_path: str | None = None
    srt_path: str | None = None
