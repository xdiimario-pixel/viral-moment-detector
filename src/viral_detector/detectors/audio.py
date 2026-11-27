"""Audio-signal detectors: loudness spikes and dramatic silences (pure numpy)."""
from pathlib import Path

import numpy as np

from ..config import DetectionConfig, DetectionMethod
from ..dsp import per_second_peaks, rms_envelope
from ..models import DetectionResult
from .base import Detector


class AudioEnergyDetector(Detector):
    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.AUDIO_ENERGY)

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        y, sr = self.audio(video_path)
        if y.size == 0:
            return []
        rms, times = rms_envelope(y, sr)
        ref = float(np.percentile(rms, 99))
        if ref < 1e-4:   # effectively silent
            return []
        # Relative loudness: 100 = as loud as the loudest 1% of this video
        scores = np.clip(rms / ref * 100.0, 0.0, 100.0)
        results = [self.result(float(times[i]), float(scores[i])) for i in per_second_peaks(times, scores)
                   if scores[i] > self.config.audio_energy_threshold]
        return self.cooldown(results)


class SilenceDetector(Detector):
    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.SILENCE_DETECTION)

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        y, sr = self.audio(video_path)
        if y.size == 0:
            return []
        rms, times = rms_envelope(y, sr)
        peak = float(rms.max())
        if peak <= 0:
            return []
        rms_db = 20 * np.log10(np.maximum(rms, 1e-10) / peak)
        scores = np.clip((-40.0 - rms_db) / 30.0 * 100.0, 0.0, 100.0)
        results = [self.result(float(t), float(s)) for t, s in zip(times, scores)
                   if s > self.config.silence_threshold]
        return self.cooldown(results)
