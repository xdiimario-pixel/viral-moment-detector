import pytest

from viral_detector.media.transcription import regroup_words


def words(text: str, start: float = 0.0, step: float = 0.3):
    return [(start + i * step, start + i * step + 0.25, w) for i, w in enumerate(text.split())]


def test_splits_at_sentence_ends():
    segs = regroup_words(words("Nothing special, honestly. But here is the thing nobody tells you. Oh my god!"))
    assert [s["text"] for s in segs] == ["Nothing special, honestly.", "But here is the thing nobody tells you.",
                                         "Oh my god!"]
    assert segs[1]["start"] == pytest.approx(3 * 0.3) and segs[1]["end"] == pytest.approx(10 * 0.3 + 0.25)


def test_splits_long_run_ons_and_pauses():
    run_on = " ".join(f"w{i}" for i in range(40))
    assert all(len(s["text"].split()) <= 18 for s in regroup_words(words(run_on)))
    paused = words("first part") + words("after pause", start=5.0)
    assert [s["text"] for s in regroup_words(paused)] == ["first part", "after pause"]


def test_soft_split_at_comma_only_when_long():
    short = regroup_words(words("Well, yes."))
    assert [s["text"] for s in short] == ["Well, yes."]
    long = regroup_words(words("one two three four five six seven eight nine ten, eleven twelve."))
    assert len(long) == 2


def test_hyphenated_words_are_joined():
    from viral_detector.media.transcription import regroup_words
    segs = regroup_words([(0.0, 0.4, " step"), (0.4, 0.6, " in"), (0.6, 0.9, " and"), (0.9, 1.2, " over"),
                          (1.2, 1.7, "-regulate."), (2.0, 2.3, " On"), (2.3, 2.5, " 9"), (2.5, 2.8, "-11.")])
    assert segs[0]["text"] == "step in and over-regulate." and segs[1]["text"] == "On 9-11."
    assert segs[0]["words"][-1] == [0.9, 1.7, "over-regulate."]   # one word, spanning both tokens
