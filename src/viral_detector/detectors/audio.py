"""Audio-signal detectors: loudness spikes and dramatic silences (pure numpy)."""
from pathlib import Path

import numpy as np

from ..config import DetectionConfig, DetectionMethod
from ..dsp import loudness_scores, per_second_peaks, rms_envelope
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
        # Excitement is sustained louder talking, not single stressed syllables: smooth ~1 s
        frames_per_sec = max(1, round(sr / 512))
        rms = np.convolve(rms, np.ones(frames_per_sec) / frames_per_sec, mode="same")
        scores = loudness_scores(rms, self.config.audio_spike_reference)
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
