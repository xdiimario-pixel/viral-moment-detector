from viral_detector.clipping.captions import ass_time, clip_segments, generate_ass, generate_srt, parse_srt, srt_time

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


def test_ass_has_header_and_dialogue():
    ass = generate_ass(SEGMENTS, 10.0, 20.0, {"fontsize": "40"})
    assert "[Events]" in ass and ",40," in ass
    assert ass.count("Dialogue:") == 3
