"""Keyword/sentiment speech detectors: the fallback when the AI judge (Ollama) is unavailable."""
import re
from pathlib import Path

from ..config import DetectionConfig, DetectionMethod
from ..models import DetectionResult
from .base import TranscriptDetector


class ArgumentDetector(TranscriptDetector):
    PATTERNS = [
        re.compile(r"\b(but|however|although|though)\b", re.IGNORECASE),
        re.compile(r"\b(disagree|wrong|incorrect|mistake|lies|lying|no no|that's not)\b", re.IGNORECASE),
        re.compile(r"\?{2,}"), re.compile(r"!{2,}"),
    ]

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.ARGUMENT_DETECTION)

    def score_text(self, text: str) -> float | None:
        matches = sum(1 for p in self.PATTERNS if p.search(text))
        words = text.split()
        caps_ratio = sum(1 for w in words if w.isupper() and len(w) > 2) / max(len(words), 1) * 100
        score = min(matches * 20 + caps_ratio * 0.5, 100.0)
        return score if score > 30.0 else None


class EmotionalPhraseDetector(TranscriptDetector):
    LEXICON = {"love", "hate", "amazing", "terrible", "death", "crying", "screaming", "heartbroken",
               "ecstatic", "devastated", "incredible", "horrifying", "furious", "terrified", "obsessed"}
    WORD = re.compile(r"\b\w+\b")
    _vader = None

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.EMOTIONAL_PHRASE)

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        if EmotionalPhraseDetector._vader is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            EmotionalPhraseDetector._vader = SentimentIntensityAnalyzer()
        return super().analyze(video_path)

    def score_text(self, text: str) -> float | None:
        if len(text) < 5:
            return None
        compound = abs(EmotionalPhraseDetector._vader.polarity_scores(text)["compound"])
        intense = len(set(self.WORD.findall(text.lower())) & self.LEXICON)
        score = min(compound * 50 + intense * 15, 100.0)
        return score if score > 30.0 else None


class ShockingStatementDetector(TranscriptDetector):
    PATTERNS = [
        re.compile(r"\b(holy shit|oh my god|wtf|what the fuck|omg|jesus christ)\b", re.IGNORECASE),
        re.compile(r"\b(can'?t believe|no way|unbelievable|insane|mind[- ]blown|crazy)\b", re.IGNORECASE),
        re.compile(r"\b(secret|revealed|exposed|confession|truth[ -]bomb|nobody (knows|tells))\b", re.IGNORECASE),
    ]

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.SHOCKING_STATEMENT)

    def score_text(self, text: str) -> float | None:
        score = min(sum(1 for p in self.PATTERNS if p.search(text)) * 30
                    + text.count("!") * 6 + text.count("?") * 4
                    + sum(1 for w in text.split() if w.isupper() and len(w) > 1) * 2, 100.0)
        return score if score > 25.0 else None
