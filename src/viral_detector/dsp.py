"""Small pure-numpy signal helpers shared by detectors."""
import numpy as np

FRAME = 2048
HOP = 512


def rms_envelope(y: np.ndarray, sr: int, frame: int = FRAME, hop: int = HOP) -> tuple[np.ndarray, np.ndarray]:
    """(RMS loudness per frame, frame-centre times in seconds)."""
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    windows = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop]
    rms = np.sqrt(np.mean(np.square(windows, dtype=np.float64), axis=1))
    times = (np.arange(len(rms)) * hop + frame / 2) / sr
    return rms, times


def loudness_scores(rms: np.ndarray, spike_reference: float = 3.0) -> np.ndarray:
    """0-100 loudness score per frame.

    Relative to the loudest 1% of the video, but the reference is at least
    `spike_reference` x the typical speaking level (median of the non-quiet frames), so
    a uniformly loud or uniformly calm video doesn't produce fake 100-point spikes.
    """
    rms = np.asarray(rms, dtype=float)
    if len(rms) == 0:
        return rms
    voiced = rms[rms >= np.percentile(rms, 30)]
    baseline = float(np.median(voiced)) if len(voiced) else float(np.median(rms))
    ref = max(float(np.percentile(rms, 99)), spike_reference * baseline)
    if ref < 1e-4:   # effectively silent
        return np.zeros_like(rms)
    return np.clip(rms / ref * 100.0, 0.0, 100.0)


def per_second_peaks(times: np.ndarray, scores: np.ndarray) -> list[int]:
    """Index of the highest score within each whole second."""
    if len(times) == 0:
        return []
    sec = times.astype(int)
    cuts = np.flatnonzero(np.diff(sec)) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [len(sec)]))
    return [int(s + np.argmax(scores[s:e])) for s, e in zip(starts, ends)]


def percentile_scale(values: np.ndarray, percentile: float = 95.0, abs_ref: float = 0.0) -> np.ndarray:
    """Scale to 0-100 relative to this video's own `percentile`.

    The reference is at least half the maximum, so rare but large spikes (fewer
    samples than the percentile covers) still score high instead of vanishing; and at
    least `abs_ref`, an absolute level that counts as "full", so a calm video can't turn
    its own noise into 100-point spikes.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    ref = max(float(np.percentile(values, percentile)), 0.5 * float(np.max(values)), abs_ref)
    if ref <= 0:
        return np.zeros_like(values)
    return np.clip(values / ref * 100.0, 0.0, 100.0)
