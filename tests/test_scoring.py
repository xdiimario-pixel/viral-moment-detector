"""Tests for the pure scoring pipeline (needs only numpy + pytest)."""
from collections import defaultdict
from pathlib import Path

import pytest

from viral_detector import scoring
from viral_detector.config import DetectionConfig, ViralityTier
from viral_detector.config import DetectionMethod as M
from viral_detector.models import DetectionResult


def make_config(**kw) -> DetectionConfig:
    p = Path(".")
    return DetectionConfig(watch_folder=p, output_folder=p, ffmpeg_path=p, ffprobe_path=p, **kw)


def events(*items):
    """items: (method, timestamp, score)"""
    out = defaultdict(list)
    for method, ts, score in items:
        r = DetectionResult(method, ts, score)
        out[r.timestamp].append(r)
    return out


def burst(method, start, end, score, step=0.5):
    t, out = start, []
    while t <= end:
        out.append((method, t, score))
        t += step
    return out


def test_separate_bursts_become_separate_moments():
    """Regression: the old merger glued every above-threshold event into one moment."""
    cfg = make_config()
    res = events(*burst(M.AUDIO_ENERGY, 20, 24, 90), *burst(M.MOTION, 20, 24, 80),
                 *burst(M.AUDIO_ENERGY, 200, 203, 85),
                 (M.SCENE_CHANGES, 100, 40))  # weak isolated event
    moments, _ = scoring.detect_moments(res, 300.0, None, cfg)
    assert len(moments) == 2
    starts = sorted(m.start_time for m in moments)
    assert 15 < starts[0] < 22 and 195 < starts[1] < 202
    for m in moments:
        assert m.duration < 20


def test_long_plateau_is_still_found():
    """Regression: a burst covering >20% of the video made the 80th percentile equal the
    plateau value, and a strict `>` comparison found no moments at all."""
    cfg = make_config()
    res = events(*burst(M.AUDIO_ENERGY, 20, 50, 90))   # 30s of an 80s video
    moments, _ = scoring.detect_moments(res, 80.0, None, cfg)
    assert len(moments) == 1
    assert moments[0].start_time < 21 and moments[0].end_time > 49


def test_no_events_no_moments():
    cfg = make_config()
    moments, _ = scoring.detect_moments({}, 120.0, None, cfg)
    assert moments == []


def test_agreement_scores_higher_than_single_detector():
    cfg = make_config(moment_percentile=0)
    res = events(*burst(M.AUDIO_ENERGY, 10, 13, 80), *burst(M.MOTION, 10, 13, 80),
                 *burst(M.AUDIO_ENERGY, 60, 63, 80))
    moments, _ = scoring.detect_moments(res, 100.0, None, cfg)
    scoring.assign_tiers(moments, cfg)
    assert len(moments) == 2
    assert moments[0].start_time < 20   # the burst where both detectors agree ranks first
    assert moments[0].combined_score > moments[1].combined_score


def test_hook_events_do_not_create_moments():
    cfg = make_config()
    res = events((M.HOOK_DETECTION, 0.0, 100))
    moments, _ = scoring.detect_moments(res, 60.0, None, cfg)
    assert moments == []


def test_refine_snaps_to_sentence_boundaries():
    cfg = make_config()
    transcript = [
        {"start": 0.0, "end": 4.0, "text": "This is the intro."},
        {"start": 4.2, "end": 7.0, "text": "So the thing nobody tells you"},
        {"start": 7.1, "end": 10.0, "text": "is that it never works"},
        {"start": 10.1, "end": 12.0, "text": "the first time."},
        {"start": 12.5, "end": 15.0, "text": "Anyway, moving on."},
    ]
    start, end = scoring.refine_span((7.5, 9.0), transcript, 20.0, cfg)
    assert start == pytest.approx(4.2 - cfg.boundary_pad_sec)
    assert end == pytest.approx(12.0 + cfg.boundary_pad_sec)


def test_refine_without_transcript_is_noop():
    cfg = make_config()
    assert scoring.refine_span((5.0, 9.0), None, 20.0, cfg) == (5.0, 9.0)


def test_split_respects_max_duration_and_prefers_pauses():
    cfg = make_config(max_clip_duration=30.0)
    # sentences every 5s, with a long pause at ~24s
    transcript = []
    t = 0.0
    while t < 100:
        transcript.append({"start": t, "end": t + 4.5, "text": "A sentence."})
        t += 5.0 if abs(t - 20) > 0.1 else 7.0
    pieces = scoring.split_span((0.0, 100.0), transcript, cfg)
    assert all(e - s <= 30.0 + 1e-6 for s, e in pieces)
    assert pieces[0][0] == 0.0 and pieces[-1][1] == 100.0
    assert pieces[0][1] == pytest.approx(25.75)   # cut in the middle of the long pause


def test_split_without_transcript_uses_fixed_chunks():
    cfg = make_config(max_clip_duration=30.0)
    pieces = scoring.split_span((0.0, 70.0), None, cfg)
    assert pieces == [(0.0, 30.0), (30.0, 60.0), (60.0, 70.0)]


def test_merge_overlaps():
    cfg = make_config(max_clip_duration=60.0)
    assert scoring.merge_overlaps([(0, 10), (8, 20), (30, 40)], cfg) == [(0, 20), (30, 40)]
    # too long to merge -> trimmed instead
    cfg = make_config(max_clip_duration=15.0)
    assert scoring.merge_overlaps([(0, 10), (8, 20)], cfg) == [(0, 10), (10, 20)]


def test_relative_tiers():
    cfg = make_config(tier_mode="relative")
    moments, _ = scoring.detect_moments(
        events(*[e for k in range(10) for e in burst(M.AUDIO_ENERGY, 20 + k * 30, 23 + k * 30, 60 + k * 4)]),
        400.0, None, make_config(moment_percentile=0))
    scoring.assign_tiers(moments, cfg)
    tiers = [m.tier for m in moments]
    assert tiers.count(ViralityTier.TIER_A) == 2
    assert tiers.count(ViralityTier.TIER_B) == 4
    assert tiers.count(ViralityTier.TIER_C) == 4
    assert [m.combined_score for m in moments] == sorted((m.combined_score for m in moments), reverse=True)


def test_method_scores_and_peak():
    cfg = make_config()
    res = events(*burst(M.AUDIO_ENERGY, 50, 54, 70), (M.SHOCKING_STATEMENT, 52, 95))
    moments, _ = scoring.detect_moments(res, 120.0, None, cfg)
    assert len(moments) == 1
    m = moments[0]
    assert m.method_scores["shocking_statement"] == pytest.approx(95)
    assert 50 <= m.peak_time <= 55
    assert m.start_time <= m.peak_time <= m.end_time


def _moments_with_scores(scores):
    from viral_detector.models import ViralMoment
    return [ViralMoment(start_time=i * 20, end_time=i * 20 + 10, duration=10, combined_score=s,
                        tier=ViralityTier.TIER_C) for i, s in enumerate(scores)]


def test_hybrid_tiers_cap_dull_videos():
    cfg = make_config()                                   # hybrid by default: A needs >=50, B needs >=30
    dull = _moments_with_scores([28, 25, 22, 20, 18])
    scoring.assign_tiers(dull, cfg)
    assert {m.tier for m in dull} == {ViralityTier.TIER_C}

    mixed = _moments_with_scores([70, 45, 40, 35, 10])
    scoring.assign_tiers(mixed, cfg)
    assert [m.tier.value for m in mixed] == ["A", "B", "B", "C", "C"]

    great = _moments_with_scores([90, 85, 80, 75, 70])     # rank still limits how many A's
    scoring.assign_tiers(great, cfg)
    assert [m.tier.value for m in great] == ["A", "B", "B", "C", "C"]


def test_relative_mode_still_available():
    cfg = make_config(tier_mode="relative")
    dull = _moments_with_scores([28, 25, 22, 20, 18])
    scoring.assign_tiers(dull, cfg)
    assert dull[0].tier == ViralityTier.TIER_A


def test_single_signal_is_weaker_than_agreement():
    """Regression: a lone audio cue in a dull video scored 81 and became an "A"."""
    assert scoring.corroboration(1) == 0.5 and scoring.corroboration(2) == 0.75
    cfg = make_config()
    lone = events(*burst(M.AUDIO_ENERGY, 10, 14, 100))
    both = events(*burst(M.AUDIO_ENERGY, 10, 14, 100), *burst(M.SHOCKING_STATEMENT, 10, 14, 100))
    (m_lone,), _ = scoring.detect_moments(lone, 60.0, None, cfg)
    (m_both,), _ = scoring.detect_moments(both, 60.0, None, cfg)
    assert m_lone.combined_score <= 50 < m_both.combined_score
    scoring.assign_tiers([m_lone], cfg)
    assert m_lone.tier != ViralityTier.TIER_A


def test_ai_judge_can_carry_a_calm_moment():
    """A quiet but great moment (only the AI judge fires) must still be able to rank."""
    cfg = make_config()
    great = events(*burst(M.LLM_JUDGE, 20, 60, 85))          # judge: 8.5/10, nothing else
    okay = events(*burst(M.LLM_JUDGE, 20, 60, 60))           # judge: 6/10
    (m_great,), _ = scoring.detect_moments(great, 120.0, None, cfg)
    (m_okay,), _ = scoring.detect_moments(okay, 120.0, None, cfg)
    assert m_great.combined_score == pytest.approx(0.7 * 85) and m_okay.combined_score == pytest.approx(0.7 * 60)
    scoring.assign_tiers([m_great], cfg)
    scoring.assign_tiers([m_okay], cfg)
    assert m_great.tier == ViralityTier.TIER_A and m_okay.tier == ViralityTier.TIER_B
