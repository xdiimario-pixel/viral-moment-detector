from viral_detector.clipping.captions import (
    ass_time,
    chunk_words,
    clip_segments,
    clip_words,
    generate_srt,
    generate_styled_ass,
    parse_srt,
    srt_time,
)

SEGMENTS = [
    {"start": 8.0, "end": 11.0, "text": "Before the clip"},
    {"start": 11.0, "end": 13.5, "text": " Hello there. "},
    {"start": 14.0, "end": 16.25, "text": "General Kenobi!"},
    {"start": 30.0, "end": 31.0, "text": "After the clip"},
]


def test_time_formats():
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(3725.5) == "01:02:05,500"
    assert srt_time(59.9996) == "00:01:00,000"   # rounds, never prints 60 seconds
    assert ass_time(65.25) == "0:01:05.25"


def test_clip_segments_are_retimed_and_trimmed():
    segs = list(clip_segments(SEGMENTS, start=10.0, end=20.0))
    assert segs == [(0.0, 1.0, "Before the clip"), (1.0, 3.5, "Hello there."), (4.0, 6.25, "General Kenobi!")]


def test_mostly_outside_segments_are_dropped():
    segs = [{"start": 5.0, "end": 10.25, "text": "Previous sentence."},
            {"start": 10.3, "end": 12.0, "text": "This one."}]
    assert [t for _, _, t in clip_segments(segs, 10.0, 20.0)] == ["This one."]


def test_srt_roundtrip():
    srt = generate_srt(SEGMENTS, 10.0, 20.0)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\nBefore the clip\n")
    assert parse_srt(srt) == [("00:00:00,000", "Before the clip"), ("00:00:01,000", "Hello there."),
                              ("00:00:04,000", "General Kenobi!")]


WORD_SEGMENTS = [{"start": 10.0, "end": 13.0, "text": "Plan less, not more.",
                  "words": [[10.0, 10.4, "Plan"], [10.5, 11.0, "less,"], [11.2, 11.6, "not"], [11.7, 12.9, "more."]]}]


def test_clip_words_uses_word_timings_or_spreads_evenly():
    assert clip_words(WORD_SEGMENTS, 10.0, 20.0)[1] == (0.5, 1.0, "less,")
    even = clip_words([{"start": 0.0, "end": 2.0, "text": "one two"}], 0.0, 5.0)
    assert even == [(0.0, 1.0, "one"), (1.0, 2.0, "two")]
    assert clip_words(WORD_SEGMENTS, 11.3, 20.0)[0][2] == "not"      # words mostly before the clip are dropped


def test_chunks_break_at_punctuation_pauses_and_length():
    words = clip_words(WORD_SEGMENTS, 10.0, 20.0)
    assert [[w[2] for w in c] for c in chunk_words(words)] == [["Plan", "less,"], ["not", "more."]]
    long = [(i * 0.3, i * 0.3 + 0.2, f"w{i}") for i in range(9)]
    assert [len(c) for c in chunk_words(long, max_words=4)] == [4, 4, 1]
    paused = [(0.0, 0.2, "a"), (0.3, 0.5, "b"), (2.0, 2.2, "c")]
    assert [len(c) for c in chunk_words(paused)] == [2, 1]


def test_styled_ass_highlights_each_word_and_scales_to_frame():
    wide = generate_styled_ass(WORD_SEGMENTS, 10.0, 20.0, 1920, 1080)
    tall = generate_styled_ass(WORD_SEGMENTS, 10.0, 20.0, 606, 1080)
    assert "PlayResX: 1920" in wide and "PlayResX: 606" in tall
    dialogues = [line for line in wide.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 4                                        # one per word
    assert "{\\c&H00FFFF&}PLAN{\\r} LESS," in dialogues[0]          # first word highlighted, uppercase
    assert "PLAN {\\c&H00FFFF&}LESS,{\\r}" in dialogues[1]
    assert dialogues[0].split(",")[1:3] == ["0:00:00.00", "0:00:00.50"]   # holds until the next word
    assert generate_styled_ass([{"start": 0, "end": 1, "text": "{bad}\\x"}], 0, 5, 100, 100).count("{bad}") == 0


def test_caption_style_options():
    from viral_detector.clipping.captions import hex_to_ass
    assert hex_to_ass("#FFD400") == "&H0000D4FF&" and hex_to_ass("bad") == "&H00FFFF&"
    top = generate_styled_ass(WORD_SEGMENTS, 10.0, 20.0, 606, 1080, position="top", size=1.5,
                              highlight="#FF0000", uppercase=False)
    style = next(line for line in top.splitlines() if line.startswith("Style:")).split(",")
    assert style[18] == "8"                                   # top alignment
    assert int(style[2]) > round(1080 * 0.052)                # bigger font
    assert r"{\c&H000000FF&}Plan{\r}" in top                # red highlight, original case
    clean = generate_styled_ass(WORD_SEGMENTS, 10.0, 20.0, 1920, 1080, mode="clean")
    dialogues = [line for line in clean.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 2 and r"\c" not in clean        # one line per phrase, no highlight


def test_headline_and_credit_overlays():
    from viral_detector.clipping.captions import generate_styled_ass
    segs = [{"start": 10.0, "end": 12.0, "text": "We run ads.",
             "words": [[10.0, 10.5, "We"], [10.5, 11.0, "run"], [11.0, 12.0, "ads."]]}]
    ass = generate_styled_ass(segs, 10.0, 22.0, 1080, 1920, headline="'We run ads' {bold}", credit="Source: X, CC BY")
    assert "Style: Headline,Arial,81," in ass and ",3," in ass.split("Style: Headline")[1].split("\n")[0]
    assert "Dialogue: 1,0:00:00.00,0:00:12.00,Headline,,0,0,0,,'We run ads' bold" in ass   # whole clip, braces removed
    assert "Dialogue: 1,0:00:00.00,0:00:12.00,Credit,,0,0,0,,Source: X, CC BY" in ass
    assert r"{\c" in ass                                    # captions still there
    # captions off: only the overlays are drawn
    off = generate_styled_ass(segs, 10.0, 22.0, 1080, 1920, mode="off", headline="Title")
    assert "Headline,,0,0,0,,Title" in off and "Pop,," not in off.split("[Events]")[1]
    # no overlay text: no overlay lines
    assert "Headline,," not in generate_styled_ass(segs, 10.0, 22.0, 1080, 1920)
