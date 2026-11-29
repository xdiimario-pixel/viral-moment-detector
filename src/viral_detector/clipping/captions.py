"""Subtitle generation (SRT / ASS) for a clip cut out of a longer transcript."""
from collections.abc import Iterator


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


# ------------------------------------------------------------ styled (burned-in)
HIGHLIGHT = "&H00FFFF&"   # ASS colours are &HBBGGRR&: yellow


def clip_words(segments: list[dict], start: float, end: float) -> list[tuple[float, float, str]]:
    """Words inside [start, end], re-timed to the clip. Uses Whisper word timings when present,
    otherwise spreads each segment's words evenly over its duration."""
    out = []
    for seg in segments:
        words = seg.get("words")
        if not words:
            toks = str(seg["text"]).split()
            step = (seg["end"] - seg["start"]) / max(1, len(toks))
            words = [[seg["start"] + i * step, seg["start"] + (i + 1) * step, t] for i, t in enumerate(toks)]
        for ws, we, w in words:
            mid = (ws + we) / 2
            if start <= mid <= end:
                out.append((max(0.0, ws - start), min(end - start, we - start), str(w)))
    return out


def chunk_words(words: list[tuple[float, float, str]], max_words: int = 4, max_pause: float = 0.6
                ) -> list[list[tuple[float, float, str]]]:
    """Short caption lines: at most `max_words`, broken at sentence/comma ends and pauses."""
    chunks: list[list[tuple[float, float, str]]] = []
    cur: list[tuple[float, float, str]] = []
    for w in words:
        if cur and (len(cur) >= max_words or w[0] - cur[-1][1] > max_pause):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if w[2].endswith((".", "!", "?", ",", ";", ":")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _ass_text(word: str) -> str:
    return word.replace("\\", "").replace("{", "").replace("}", "")


def hex_to_ass(colour: str) -> str:
    """'#RRGGBB' -> ASS '&H00BBGGRR&'."""
    c = colour.lstrip("#")
    if len(c) != 6:
        return HIGHLIGHT
    return f"&H00{c[4:6]}{c[2:4]}{c[0:2]}&".upper()


ALIGN = {"bottom": 2, "middle": 5, "top": 8}


def overlay_styles(width: int, height: int) -> str:
    """ASS styles for the on-video title (a box at the top) and a small credit line at the bottom."""
    vertical = height > width
    head = round(height * (0.042 if vertical else 0.06))
    credit = max(12, round(height * (0.016 if vertical else 0.026)))
    side = round(width * 0.055)
    return (f"Style: Headline,Arial,{head},&H00FFFFFF,&H00FFFFFF,&H00000000,&HB4000000,-1,0,0,0,100,100,0,0,3,"
            f"{max(4, round(head * 0.25))},0,8,{side},{side},{round(height * (0.073 if vertical else 0.05))},1\n"
            f"Style: Credit,Arial,{credit},&H00D8D8D8,&H00D8D8D8,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,"
            f"{max(1, credit // 15)},0,2,{side},{side},{round(height * 0.036)},1\n")


def overlay_events(duration: float, headline: str | None, credit: str | None) -> list[str]:
    """Dialogue lines that keep the title and credit on screen for the whole clip."""
    out = []
    end = ass_time(max(0.0, duration))
    if headline and headline.strip():
        out.append(f"Dialogue: 1,{ass_time(0.0)},{end},Headline,,0,0,0,,{_ass_text(headline.strip())}")
    if credit and credit.strip():
        out.append(f"Dialogue: 1,{ass_time(0.0)},{end},Credit,,0,0,0,,{_ass_text(credit.strip())}")
    return out


def generate_styled_ass(segments: list[dict], start: float, end: float, width: int, height: int,
                        uppercase: bool = True, size: float = 1.0, position: str = "bottom",
                        words_per_line: int = 4, highlight: str | None = None, mode: str = "styled",
                        headline: str | None = None, credit: str | None = None) -> str:
    """Short-form captions sized from the real video dimensions (works for wide and 9:16 clips).

    mode "styled": bold, a few words at a time, the spoken word highlighted.
    mode "clean":  calmer white captions, a short phrase at a time, no highlight.
    mode "off":    no captions (useful with only a headline and/or credit line).
    headline: a title shown in a box at the top for the whole clip; credit: a small line at the bottom.
    """
    vertical = height > width
    font = round(height * (0.052 if vertical else 0.07) * max(0.4, min(2.0, size)))
    outline = max(2, round(font * 0.09))
    margin_v = round(height * (0.2 if vertical else 0.08)) if position != "middle" else 0
    margin_h = round(width * 0.06)
    colour = hex_to_ass(highlight) if highlight else HIGHLIGHT
    bold = -1 if mode == "styled" else 0
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Pop,Arial,{font},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,{bold},0,0,0,100,100,0,0,1,"
        f"{outline},{max(1, outline // 2)},{ALIGN.get(position, 2)},{margin_h},{margin_h},{margin_v},1\n"
        + overlay_styles(width, height) + "\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    per_line = max(1, words_per_line if mode == "styled" else max(words_per_line, 7))
    lines = overlay_events(end - start, headline, credit)
    words = clip_words(segments, start, end) if mode != "off" else []
    for chunk in chunk_words(words, max_words=per_line):
        texts = [_ass_text(w[2].upper() if uppercase else w[2]) for w in chunk]
        if mode != "styled":
            lines.append(f"Dialogue: 0,{ass_time(chunk[0][0])},{ass_time(chunk[-1][1])},Pop,,0,0,0,,{' '.join(texts)}")
            continue
        for i, (ws, _we, _w) in enumerate(chunk):
            # Each word's highlight lasts until the next word starts (or the line ends), so the
            # line never flickers off between words.
            until = chunk[i + 1][0] if i + 1 < len(chunk) else chunk[-1][1]
            if until <= ws:
                continue
            body = " ".join(f"{{\\c{colour}}}{t}{{\\r}}" if j == i else t for j, t in enumerate(texts))
            lines.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(until)},Pop,,0,0,0,,{body}")
    return header + "\n".join(lines) + "\n"


def parse_srt(text: str) -> list[tuple[str, str]]:
    """[(start_timestamp, caption_text)] — used by the dashboard to display captions."""
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        if len(lines) >= 3 and "-->" in lines[1]:
            out.append((lines[1].split(" --> ")[0], " ".join(lines[2:])))
    return out
