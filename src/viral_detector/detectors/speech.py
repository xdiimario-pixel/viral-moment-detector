"""Transcript-based detectors: jokes, arguments, emotional and shocking language."""
import re
import threading
from pathlib import Path

import numpy as np

from ..config import DetectionConfig, DetectionMethod
from ..models import DetectionResult
from .base import TranscriptDetector, cuda_available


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


class JokeDetector(TranscriptDetector):
    """Transformer humor classifier (full mode)."""
    _classifier = None
    _lock = threading.Lock()

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.JOKE_DETECTION)

    def _load(self):
        with JokeDetector._lock:
            if JokeDetector._classifier is None:
                from transformers import pipeline
                device = 0 if self.config.use_gpu and cuda_available() else -1
                JokeDetector._classifier = pipeline("text-classification", model="mohameddhiab/humor-no-humor",
                                                    top_k=None, device=device)
        return JokeDetector._classifier

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        segments = [s for s in self.transcript(video_path) if len(s["text"]) >= 5]
        if not segments:
            return []
        preds = self._load()([s["text"] for s in segments], batch_size=self.config.joke_batch_size, truncation=True)
        results = []
        for seg, pred in zip(segments, preds):
            humor = next((float(p["score"]) * 100 for p in pred
                          if str(p.get("label", "")).lower() in ("humor", "funny", "joke", "label_1")), 0.0)
            if humor > 40.0:
                results.append(self.result((seg["start"] + seg["end"]) / 2, humor))
        return self.cooldown(results)


# ---------------------------------------------------------- semantic (optional)
_semantic_model = None
_semantic_lock = threading.Lock()
SEMANTIC_HYPOTHESES = {
    "argument_detection": "The speakers are arguing or disagreeing.",
    "emotional_phrase": "The speaker is very emotional.",
    "shocking_statement": "The speaker says something shocking or surprising.",
}


def compute_semantic_scores(segments: list[dict]) -> dict[str, list[float]]:
    """Zero-shot NLI entailment scores (0-100) per segment. Needs `sentence-transformers`."""
    global _semantic_model
    if not segments:
        return {}
    from sentence_transformers import CrossEncoder
    with _semantic_lock:
        if _semantic_model is None:
            _semantic_model = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")
    texts = [seg["text"] for seg in segments]
    out: dict[str, list[float]] = {}
    for det, hyp in SEMANTIC_HYPOTHESES.items():
        logits = np.asarray(_semantic_model.predict([(t, hyp) for t in texts], batch_size=32))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        out[det] = (probs[:, 1] * 100).tolist()   # labels: contradiction, entailment, neutral
    return out
