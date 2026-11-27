"""Viral Moment Detector: find, rank and cut the most engaging moments of long videos."""
from .config import ContentProfile, DetectionConfig, DetectionMethod, ViralityTier
from .models import DetectionResult, ViralMoment

__version__ = "0.2.0"

# Heavy modules (OpenCV, torch, watchdog...) load lazily, so light modules such as
# `viral_detector.scoring` can be imported and tested without the ML stack.
_LAZY = {
    "ViralPipeline": ".pipeline",
    "PipelineResult": ".pipeline",
    "MomentAnalyzer": ".analyzer",
    "VideoCutter": ".clipping.cutter",
    "configure_logging": ".logging_setup",
}

__all__ = ["ContentProfile", "DetectionConfig", "DetectionMethod", "DetectionResult", "MomentAnalyzer",
           "PipelineResult", "VideoCutter", "ViralMoment", "ViralPipeline", "ViralityTier", "__version__",
           "configure_logging"]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
