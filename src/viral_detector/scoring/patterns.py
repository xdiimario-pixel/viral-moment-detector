"""Viral pattern memory: remembers feature vectors of strong moments and gently
boosts similar moments in *other* videos (never the video that produced them)."""
import json
import logging
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def cosine_similarity(a, b) -> float:
    if not len(a) or not len(b) or len(a) != len(b):
        return 0.0
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


class ViralPatternMemory:
    def __init__(self, storage_path: Path, similarity_threshold: float = 0.9, boost_factor: float = 1.15,
                 max_patterns: int = 500):
        self.storage_path = Path(storage_path)
        self.similarity_threshold = similarity_threshold
        self.boost_factor = boost_factor
        self.max_patterns = max_patterns
        self.patterns: list[dict] = []
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if self.storage_path.exists():
            try:
                self.patterns = json.loads(self.storage_path.read_text(encoding="utf-8")).get("patterns", [])
                logger.info(f"Loaded {len(self.patterns)} viral patterns")
            except Exception as e:
                logger.error(f"Failed to load patterns: {e}")

    def save(self) -> None:
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self.storage_path.write_text(json.dumps({"patterns": self.patterns}, indent=2), encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to save patterns: {e}")

    def add_pattern(self, features: list[float], score: float, video_name: str, timestamp: float) -> bool:
        with self._lock:
            for p in self.patterns:
                if p.get("video") == video_name and abs(p.get("timestamp", -1) - timestamp) < 1.0:
                    return False   # same moment re-analysed
            for p in self.patterns[-20:]:
                if cosine_similarity(features, p["features"]) > 0.98:
                    return False   # near-duplicate
            self.patterns.append({"features": list(features), "score": score, "video": video_name,
                                  "timestamp": timestamp, "added": datetime.now().isoformat()})
            self.patterns = self.patterns[-self.max_patterns:]
            self.save()
            return True

    def find_similar_boost(self, features: list[float], exclude_video: str | None = None) -> float:
        with self._lock:
            best = max((cosine_similarity(features, p["features"]) for p in self.patterns
                        if not (exclude_video and p.get("video") == exclude_video)), default=0.0)
        if best < self.similarity_threshold:
            return 1.0
        frac = (best - self.similarity_threshold) / (1.0 - self.similarity_threshold)
        return min(1.0 + frac * (self.boost_factor - 1.0), self.boost_factor)
