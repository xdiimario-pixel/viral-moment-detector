import numpy as np
import pytest

from viral_detector.dsp import loudness_scores, per_second_peaks, percentile_scale, rms_envelope


def test_rms_of_constant_and_sine():
    sr = 16_000
    rms, times = rms_envelope(np.full(sr, 0.5, dtype=np.float32), sr)
    assert np.allclose(rms, 0.5)
    assert times[0] == pytest.approx(1024 / sr)
    t = np.arange(sr * 2) / sr
    rms, _ = rms_envelope(np.sin(2 * np.pi * 440 * t), sr)
    assert np.allclose(rms, 1 / np.sqrt(2), atol=0.01)


def test_rms_short_input_is_padded():
    rms, times = rms_envelope(np.ones(100), 16_000)
    assert len(rms) == 1 and len(times) == 1


def test_per_second_peaks():
    times = np.array([0.1, 0.5, 0.9, 1.2, 1.8, 2.5])
    scores = np.array([1, 9, 2, 5, 3, 7])
    assert per_second_peaks(times, scores) == [1, 3, 5]
    assert per_second_peaks(np.array([]), np.array([])) == []


def test_percentile_scale_keeps_rare_spikes():
    """Regression: with motion in <5% of samples the 95th percentile is 0 and spikes vanished."""
    values = np.zeros(100)
    values[50] = 5.0
    scaled = percentile_scale(values)
    assert scaled[50] == 100.0 and scaled.sum() == 100.0


def test_percentile_scale_common_motion_and_silence():
    values = np.linspace(0, 10, 101)
    assert percentile_scale(values)[-1] == 100.0
    assert percentile_scale(values)[50] == pytest.approx(5 / 9.5 * 100)
    assert not percentile_scale(np.zeros(5)).any()


def test_percentile_scale_absolute_floor():
    """A calm video's biggest wiggle must not become a 100-point spike."""
    calm = np.array([0.1, 0.2, 0.15, 0.3, 0.1])
    assert percentile_scale(calm, abs_ref=2.0).max() == pytest.approx(15.0)
    busy = np.array([0.5, 4.0, 1.0])
    assert percentile_scale(busy, abs_ref=2.0).max() == 100.0


def test_loudness_scores_need_a_real_spike():
    steady = np.full(1000, 0.1)                  # constant talking
    assert loudness_scores(steady).max() == pytest.approx(100 / 3)
    spiky = steady.copy()
    spiky[500:510] = 0.3                         # 3x louder burst
    scores = loudness_scores(spiky)
    assert scores[505] == pytest.approx(100.0) and scores[0] == pytest.approx(100 / 3)
    assert not loudness_scores(np.zeros(100)).any()
