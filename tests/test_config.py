import pytest

from viral_detector.config import ContentProfile
from viral_detector.config import DetectionMethod as M


def test_modes_enable_expected_detectors(make_config):
    fast = make_config(processing_mode="fast")
    fast.apply_mode()
    assert fast.enabled_methods == {M.AUDIO_ENERGY, M.MOTION, M.SCENE_CHANGES}

    balanced = make_config()
    balanced.apply_mode()
    assert M.SHOCKING_STATEMENT in balanced.enabled_methods
    assert M.NARRATIVE_ANALYSIS not in balanced.enabled_methods

    full = make_config(processing_mode="full")
    full.apply_mode()
    assert full.enabled_methods == set(M)


def test_explicit_methods_are_kept(make_config):
    cfg = make_config(enabled_methods={M.AUDIO_ENERGY})
    cfg.apply_mode()
    assert cfg.enabled_methods == {M.AUDIO_ENERGY}


def test_whisper_model_follows_mode_unless_set(make_config):
    assert make_config(processing_mode="fast").whisper_model_name == "tiny"
    assert make_config(processing_mode="full").whisper_model_name == "small"
    assert make_config(whisper_model_name="medium").whisper_model_name == "medium"


def test_profile_multipliers(make_config):
    cfg = make_config(content_profile=ContentProfile.PODCAST)
    assert cfg._profile_multipliers[M.MOTION] == 0.5
    assert cfg._profile_multipliers[M.SILENCE_DETECTION] == 1.0


def test_weights_use_method_values(make_config):
    """Regression: the motion weight was keyed 'motion' and never applied."""
    cfg = make_config()
    assert set(cfg.detector_weights) <= {m.value for m in M}


@pytest.mark.parametrize("bad", [
    {"audio_energy_threshold": 120},
    {"tier_b_threshold": 90},
    {"tier_mode": "fancy"},
    {"timeline_step": 0},
    {"max_clip_duration": 1.0},
])
def test_validation_rejects_bad_values(make_config, bad):
    with pytest.raises(ValueError):
        make_config(**bad)
