"""Hook strength: how attention-grabbing the first seconds of the video are."""
import json
from pathlib import Path

from ..config import DetectionConfig, DetectionMethod
from ..models import DetectionResult
from .base import Detector

DEFAULT_HOOKS = ["pay attention", "listen up", "let me tell you", "you won't believe",
                 "shocking", "amazing", "insane", "crazy", "mind blowing", "unbelievable"]
HOOKS_FILE = Path("viral_hooks.json")


def load_hook_keywords(path: Path = HOOKS_FILE) -> list[str]:
    """Custom keywords from viral_hooks.json if present, else the defaults."""
    try:
        if path.exists():
            return [str(k) for k in json.loads(path.read_text(encoding="utf-8"))]
    except Exception:
        pass
    return list(DEFAULT_HOOKS)


def add_hook_keyword(keyword: str, path: Path = HOOKS_FILE) -> bool:
    hooks = load_hook_keywords(path)
    keyword = keyword.strip().lower()
    if keyword in (h.lower() for h in hooks):
        return False
    hooks.append(keyword)
    path.write_text(json.dumps(hooks, indent=2), encoding="utf-8")
    return True


class HookDetector(Detector):
    """Runs after the other detectors: combines their scores in the opening window plus hook phrases."""

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.HOOK_DETECTION)

    def analyze(self, video_path: Path, all_results: dict[float, list[DetectionResult]] | None = None,
                transcript: list[dict] | None = None, duration: float = 3.0) -> list[DetectionResult]:
        window = min(3.0, duration)
        w = self.config.hook_weights
        relevant = {
            DetectionMethod.AUDIO_ENERGY: w.get("audio_energy", 0.2),
            DetectionMethod.MOTION: w.get("motion", 0.1),
            DetectionMethod.SCENE_CHANGES: w.get("scene_changes", 0.1),
            DetectionMethod.FACE_EMOTION: w.get("face_emotion", 0.2),
            DetectionMethod.SHOCKING_STATEMENT: w.get("shocking_statement", 0.2),
            DetectionMethod.EMOTIONAL_PHRASE: w.get("emotional_phrase", 0.2),
            DetectionMethod.LLM_JUDGE: w.get("llm_judge", 0.4),
        }
        weighted = total = 0.0
        for ts, dets in (all_results or {}).items():
            if ts <= window:
                for r in dets:
                    if r.method in relevant:
                        weighted += r.score * relevant[r.method]
                        total += relevant[r.method]
        score = weighted / total if total else 0.0
        if transcript:
            opening = " ".join(s["text"] for s in transcript if s["start"] < window).lower()
            found = [k for k in load_hook_keywords() if k.lower() in opening]
            if found:
                score = max(score, 40.0) * 1.5
                self.logger.debug(f"Hook keywords found: {found}")
        score = min(score, 100.0)
        self.logger.info(f"Hook score (first {window:.0f}s): {score:.1f}")
        return [self.result(0.0, score)]
