"""Transcript helpers for the studio: words around a clip, search, caption fixes, re-timing after cuts."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .spec import ClipSpec


@dataclass(frozen=True)
class Word:
    index: int        # position in the whole transcript
    start: float
    end: float
    text: str
    seg_start: float  # start of the sentence it belongs to (key for caption fixes)


def all_words(transcript: list[dict]) -> list[Word]:
    """Every word with timing. Segments without word timings are spread evenly."""
    words: list[Word] = []
    for seg in transcript or []:
        ws = seg.get("words")
        if not ws:
            toks = str(seg["text"]).split()
            step = (seg["end"] - seg["start"]) / max(1, len(toks))
            ws = [[seg["start"] + i * step, seg["start"] + (i + 1) * step, t] for i, t in enumerate(toks)]
        for s, e, w in ws:
            words.append(Word(len(words), float(s), float(e), str(w), float(seg["start"])))
    return words


def words_between(words: list[Word], start: float, end: float, context: float = 0.0) -> list[Word]:
    """Words whose midpoint is inside [start - context, end + context]."""
    lo, hi = start - context, end + context
    return [w for w in words if lo <= (w.start + w.end) / 2 <= hi]


def search(transcript: list[dict], query: str, limit: int = 20) -> list[tuple[float, float, str]]:
    """(start, end, sentence) for sentences containing `query` (case-insensitive, all words)."""
    terms = [t for t in re.findall(r"\w+", query.lower()) if t]
    if not terms:
        return []
    hits = []
    for seg in transcript or []:
        text = str(seg["text"])
        low = text.lower()
        if all(t in low for t in terms):
            hits.append((float(seg["start"]), float(seg["end"]), text))
            if len(hits) >= limit:
                break
    return hits


def sentence_range(transcript: list[dict], t: float, min_len: float = 15.0, max_len: float = 45.0
                   ) -> tuple[float, float]:
    """A natural clip around time `t`: starts at the sentence containing t and extends over whole
    sentences until at least `min_len` seconds (never past `max_len`)."""
    segs = sorted(transcript or [], key=lambda s: s["start"])
    if not segs:
        return max(0.0, t), t + min_len
    i = next((k for k, s in enumerate(segs) if s["end"] >= t), len(segs) - 1)
    start, end = segs[i]["start"], segs[i]["end"]
    for s in segs[i + 1:]:
        if end - start >= min_len or s["end"] - start > max_len:
            break
        end = s["end"]
    return float(start), float(end)


def apply_fixes(transcript: list[dict], fixes: dict[str, str]) -> list[dict]:
    """Replace the text of corrected sentences. Their word timings are re-spread evenly over the
    sentence, since the corrected words no longer match Whisper's ones."""
    if not fixes:
        return transcript
    out = []
    for seg in transcript:
        key = f"{float(seg['start']):.3f}"
        if key in fixes and fixes[key].strip():
            toks = fixes[key].split()
            step = (seg["end"] - seg["start"]) / max(1, len(toks))
            seg = {**seg, "text": fixes[key].strip(),
                   "words": [[seg["start"] + i * step, seg["start"] + (i + 1) * step, t] for i, t in enumerate(toks)]}
        out.append(seg)
    return out


def fix_key(seg_start: float) -> str:
    return f"{float(seg_start):.3f}"


def retime_for_cuts(transcript: list[dict], spec: ClipSpec) -> list[dict]:
    """Transcript re-timed onto the rendered clip's timeline (0 = clip start). Words that were cut
    out disappear; sentences are kept as caption segments with their surviving words."""
    out = []
    for seg in apply_fixes(transcript, spec.caption_fixes):
        words = []
        for w in all_words([seg]):
            s, e = spec.to_output_time(w.start), spec.to_output_time(w.end)
            mid = spec.to_output_time((w.start + w.end) / 2)
            if mid is None:
                continue
            s = mid - (w.end - w.start) / 2 if s is None else s
            e = mid + (w.end - w.start) / 2 if e is None else e
            words.append([max(0.0, s), max(0.0, e), w.text])
        if words:
            out.append({"start": words[0][0], "end": words[-1][1], "text": " ".join(w[2] for w in words),
                        "words": words})
    return out


def removed_from_words(words: list[Word], selected: set[int], gap: float = 0.15) -> list[list[float]]:
    """Turn a set of selected word indices into removed [start, end] ranges (adjacent words merge)."""
    ranges: list[list[float]] = []
    for w in sorted((w for w in words if w.index in selected), key=lambda w: w.start):
        if ranges and w.start - ranges[-1][1] <= gap:
            ranges[-1][1] = w.end
        else:
            ranges.append([w.start, w.end])
    return [[round(a, 3), round(b, 3)] for a, b in ranges]


def words_in_removed(words: list[Word], removed: list[list[float]]) -> set[int]:
    """Indices of words whose midpoint falls inside a removed range."""
    out = set()
    for w in words:
        mid = (w.start + w.end) / 2
        if any(a <= mid <= b for a, b in removed):
            out.add(w.index)
    return out
