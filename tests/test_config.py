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
    assert M.SILENCE_DETECTION not in balanced.enabled_methods

    full = make_config(processing_mode="full")
    full.apply_mode()
    assert full.processing_mode == "full" and full.llm_stride_sec == 10.0
    assert balanced.enabled_methods | {M.SILENCE_DETECTION, M.OBJECT_DETECTION} == full.enabled_methods


def test_explicit_methods_are_kept(make_config):
    cfg = make_config(enabled_methods={M.AUDIO_ENERGY})
    cfg.apply_mode()
    assert cfg.enabled_methods == {M.AUDIO_ENERGY}


def test_whisper_model_follows_mode_unless_set(make_config):
    assert make_config(processing_mode="fast").whisper_model_name == "base"
    assert make_config(processing_mode="balanced").whisper_model_name == "small"
    assert make_config(processing_mode="full").whisper_model_name == "medium"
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


def test_balanced_drops_object_detection_except_gaming(make_config):
    cfg = make_config()
    cfg.apply_mode()
    assert M.OBJECT_DETECTION not in cfg.enabled_methods
    gaming = make_config(content_profile=ContentProfile.GAMING)
    gaming.apply_mode()
    assert M.OBJECT_DETECTION in gaming.enabled_methods


def test_face_emotion_can_be_turned_off(make_config):
    cfg = make_config(use_face_emotion=False)
    cfg.apply_mode()
    assert M.FACE_EMOTION not in cfg.enabled_methods and M.MOTION in cfg.enabled_methods


def test_ai_judge_in_balanced_only_when_enabled(make_config):
    cfg = make_config()
    cfg.apply_mode()
    assert M.LLM_JUDGE in cfg.enabled_methods
    fast = make_config(processing_mode="fast")
    fast.apply_mode()
    assert M.LLM_JUDGE not in fast.enabled_methods
    off = make_config(use_llm_judge=False)
    off.apply_mode()
    assert M.LLM_JUDGE not in off.enabled_methods and M.SHOCKING_STATEMENT in off.enabled_methods
