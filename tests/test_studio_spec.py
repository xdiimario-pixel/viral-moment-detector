import pytest

from viral_detector.studio.spec import ClipSpec, SpecStore
from viral_detector.studio.transcript_tools import (
    all_words,
    apply_fixes,
    fix_key,
    removed_from_words,
    retime_for_cuts,
    search,
    sentence_range,
    words_between,
    words_in_removed,
)

TRANSCRIPT = [
    {"start": 10.0, "end": 12.0, "text": "Here is the thing.",
     "words": [[10.0, 10.4, "Here"], [10.5, 10.8, "is"], [10.9, 11.2, "the"], [11.3, 12.0, "thing."]]},
    {"start": 12.5, "end": 14.0, "text": "Um like it works.",
     "words": [[12.5, 12.8, "Um"], [12.9, 13.1, "like"], [13.2, 13.5, "it"], [13.6, 14.0, "works."]]},
    {"start": 15.0, "end": 30.0, "text": "Plan less not more."},
]


def test_kept_ranges_and_time_mapping():
    spec = ClipSpec(start=10.0, end=20.0, removed=[[12.5, 13.1], [5.0, 10.2], [12.9, 13.15]])
    assert spec.normalized_removed() == [(10.0, 10.2), (12.5, 13.15)]
    assert spec.kept_ranges() == [(10.2, 12.5), (13.15, 20.0)]
    assert spec.duration == pytest.approx(9.15)
    assert spec.to_output_time(10.2) == 0.0
    assert spec.to_output_time(13.15) == pytest.approx(2.3)
    assert spec.to_output_time(12.7) is None


def test_validate_rejects_bad_specs():
    with pytest.raises(ValueError):
        ClipSpec(start=5, end=5.5).validate()
    with pytest.raises(ValueError):
        ClipSpec(start=0, end=10, removed=[[0, 9.5]]).validate()
    ClipSpec(start=0, end=10).validate()


def test_spec_json_roundtrip_and_store_undo(tmp_path):
    spec = ClipSpec(start=1, end=11, title="T", hashtags=["#a"])
    spec.captions.size = 1.3
    spec.framing.mode = "manual"
    assert ClipSpec.from_dict(spec.to_dict()) == spec
    assert ClipSpec.from_dict({**spec.to_dict(), "unknown": 1}) == spec      # forward compatible

    store = SpecStore(tmp_path / "clip.mp4")
    store.save(spec)
    edited = spec.copy()
    edited.end = 9
    store.save(edited)
    store.save(edited)                                   # identical -> not duplicated
    assert len(SpecStore(tmp_path / "clip.mp4").history) == 2
    assert store.undo().end == 11
    assert store.undo().end == 11                        # the AI original is never dropped
    assert store.original == spec


def test_words_search_and_sentence_range():
    words = all_words(TRANSCRIPT)
    assert [w.text for w in words_between(words, 12.4, 13.2)] == ["Um", "like"]
    assert len(words_between(words, 12.4, 13.2, context=1.0)) == 5     # + "thing." and "works."
    assert words[-1].text == "more." and words[-1].end == pytest.approx(30.0)   # spread evenly
    assert search(TRANSCRIPT, "it WORKS") == [(12.5, 14.0, "Um like it works.")]
    assert search(TRANSCRIPT, "   ") == []
    assert sentence_range(TRANSCRIPT, 11.0, min_len=3.0) == (10.0, 14.0)
    assert sentence_range(TRANSCRIPT, 11.0, min_len=3.0, max_len=3.5) == (10.0, 12.0)


def test_removing_words_and_back():
    words = all_words(TRANSCRIPT)
    removed = removed_from_words(words, {4, 5})            # "Um like"
    assert removed == [[12.5, 13.1]]
    assert words_in_removed(words, removed) == {4, 5}


def test_fixes_and_retiming_after_cuts():
    fixed = apply_fixes(TRANSCRIPT, {fix_key(10.0): "Here's the thing."})
    assert fixed[0]["text"] == "Here's the thing." and len(fixed[0]["words"]) == 3
    spec = ClipSpec(start=10.0, end=14.0, removed=[[12.5, 13.1]], caption_fixes={fix_key(10.0): "Here's the thing."})
    out = retime_for_cuts(TRANSCRIPT, spec)
    assert out[0]["text"] == "Here's the thing." and out[0]["start"] == 0.0
    assert out[1]["text"] == "it works."                    # "Um like" was cut
    assert out[1]["words"][0][0] == pytest.approx(13.2 - 10.0 - 0.6)


def test_headline_and_credit_round_trip_and_old_specs_still_load():
    from viral_detector.studio.spec import ClipSpec
    s = ClipSpec(start=1.0, end=20.0, headline="Hook", credit="Source: X")
    assert ClipSpec.from_dict(s.to_dict()).headline == "Hook"
    old = {"start": 1.0, "end": 20.0, "title": "t"}           # saved before these fields existed
    assert ClipSpec.from_dict(old).headline == "" and ClipSpec.from_dict(old).credit == ""
