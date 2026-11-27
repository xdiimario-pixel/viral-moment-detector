"""Subtitle generation (SRT / ASS) for a clip cut out of a longer transcript."""
from collections.abc import Iterator

DEFAULT_STYLE = {"font": "Arial", "fontsize": "24", "borderw": "1", "alignment": "2"}


def clip_segments(segments: list[dict], start: float, end: float) -> Iterator[tuple[float, float, str]]:
    """Segments overlapping [start, end], re-timed relative to the clip start.

    Segments that are mostly outside the clip (e.g. the last half-second of the previous
    sentence caught by boundary padding) are dropped rather than flashed on screen.
    """
    length = end - start
    for seg in segments:
        s, e = max(0.0, seg["start"] - start), min(length, seg["end"] - start)
        text = str(seg["text"]).strip()
        full = max(seg["end"] - seg["start"], 1e-6)
        if text and e > s and ((e - s) / full >= 0.5 or e - s >= 1.0):
            yield s, e, text


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_time(seconds: float) -> str:
    cs = int(round(seconds * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_srt(segments: list[dict], start: float, end: float) -> str:
    blocks = [f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n"
              for i, (s, e, t) in enumerate(clip_segments(segments, start, end), 1)]
    return "\n".join(blocks)


def generate_ass(segments: list[dict], start: float, end: float, style: dict[str, str] | None = None) -> str:
    st = {**DEFAULT_STYLE, **(style or {})}
    header = (
        "[Script Info]\nTitle: ViralDetector Captions\nScriptType: v4.00+\nWrapStyle: 0\n"
        "PlayResX: 1920\nPlayResY: 1080\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{st['font']},{st['fontsize']},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,{st['borderw']},0,{st['alignment']},10,10,10,0\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Default,,0,0,0,,{t}"
             for s, e, t in clip_segments(segments, start, end)]
    return header + "\n".join(lines) + "\n"


def parse_srt(text: str) -> list[tuple[str, str]]:
    """[(start_timestamp, caption_text)] — used by the dashboard to display captions."""
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        if len(lines) >= 3 and "-->" in lines[1]:
            out.append((lines[1].split(" --> ")[0], " ".join(lines[2:])))
    return out
