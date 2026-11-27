import pytest

from viral_detector.scoring.patterns import ViralPatternMemory, cosine_similarity


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([], [1]) == 0.0
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_no_self_boost_and_persistence(tmp_path):
    store = tmp_path / "patterns.json"
    mem = ViralPatternMemory(store, similarity_threshold=0.9, boost_factor=1.2)
    assert mem.add_pattern([1.0, 2.0, 3.0], 85, "video_a", 10.0)
    assert not mem.add_pattern([1.0, 2.0, 3.0], 85, "video_a", 10.2)   # same moment again

    # A video never boosts itself (that was a feedback loop)...
    assert mem.find_similar_boost([1.0, 2.0, 3.0], exclude_video="video_a") == 1.0
    # ...but similar moments in other videos get up to boost_factor
    assert mem.find_similar_boost([1.0, 2.0, 3.0], exclude_video="video_b") == pytest.approx(1.2)
    assert mem.find_similar_boost([3.0, 0.0, 0.1], exclude_video="video_b") == 1.0

    reloaded = ViralPatternMemory(store)
    assert len(reloaded.patterns) == 1
