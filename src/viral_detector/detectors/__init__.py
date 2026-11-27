"""Detectors and the registry mapping each DetectionMethod to its class."""

from ..config import DetectionConfig, DetectionMethod
from .audio import AudioEnergyDetector, SilenceDetector
from .base import Detector, TranscriptDetector, VisualDetector
from .hook import HookDetector
from .llm_judge import LLMJudgeDetector
from .narrative import NarrativeAnalysisDetector
from .speech import (
    ArgumentDetector,
    EmotionalPhraseDetector,
    JokeDetector,
    ShockingStatementDetector,
    compute_semantic_scores,
)
from .visual import FaceEmotionDetector, MotionDetector, ObjectDetector, SceneChangeDetector, VideoUnderstandingDetector

REGISTRY: dict[DetectionMethod, type[Detector]] = {
    DetectionMethod.AUDIO_ENERGY: AudioEnergyDetector,
    DetectionMethod.SILENCE_DETECTION: SilenceDetector,
    DetectionMethod.MOTION: MotionDetector,
    DetectionMethod.SCENE_CHANGES: SceneChangeDetector,
    DetectionMethod.FACE_EMOTION: FaceEmotionDetector,
    DetectionMethod.OBJECT_DETECTION: ObjectDetector,
    DetectionMethod.VIDEO_UNDERSTANDING: VideoUnderstandingDetector,
    DetectionMethod.JOKE_DETECTION: JokeDetector,
    DetectionMethod.ARGUMENT_DETECTION: ArgumentDetector,
    DetectionMethod.EMOTIONAL_PHRASE: EmotionalPhraseDetector,
    DetectionMethod.SHOCKING_STATEMENT: ShockingStatementDetector,
    DetectionMethod.HOOK_DETECTION: HookDetector,
    DetectionMethod.LLM_JUDGE: LLMJudgeDetector,
    # NARRATIVE_ANALYSIS is not a per-timestamp detector; the analyzer uses it to re-score top moments.
}


def build_detectors(config: DetectionConfig) -> list[Detector]:
    """Instantiate the enabled detectors in a stable order."""
    return [REGISTRY[m](config) for m in DetectionMethod if m in config.enabled_methods and m in REGISTRY]


__all__ = [
    "REGISTRY",
    "ArgumentDetector",
    "AudioEnergyDetector",
    "Detector",
    "EmotionalPhraseDetector",
    "FaceEmotionDetector",
    "HookDetector",
    "JokeDetector",
    "LLMJudgeDetector",
    "MotionDetector",
    "NarrativeAnalysisDetector",
    "ObjectDetector",
    "SceneChangeDetector",
    "ShockingStatementDetector",
    "SilenceDetector",
    "TranscriptDetector",
    "VideoUnderstandingDetector",
    "VisualDetector",
    "build_detectors",
    "compute_semantic_scores",
]
