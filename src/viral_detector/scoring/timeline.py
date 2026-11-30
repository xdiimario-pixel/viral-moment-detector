# viral_detector/scoring.py
"""Pure scoring logic: turns sparse detector events into ranked moment spans.

Pipeline:
    detector events -> per-detector curves on a fixed time grid -> weighted fused curve
    -> hot regions above an adaptive threshold -> snapped to sentence boundaries
    -> split to <= max_clip_duration -> ViralMoment objects with scores and tiers.

This module only depends on numpy so it can be unit-tested without the ML stack.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..config import DetectionConfig, DetectionMethod, ViralityTier
from ..models import DetectionResult, ViralMoment

# Methods that describe the whole video rather than a point in time
GLOBAL_METHODS = {DetectionMethod.HOOK_DETECTION}

Span = tuple[float, float]
Transcript = Sequence[dict]


@dataclass
class Timeline:
    step: float
    duration: float
    fused: np.ndarray
    per_method: dict[str, np.ndarray]
    threshold: float
    _rolling: dict = field(default_factory=dict, repr=False)

    def rarity(self, method: str, value: float, bins: int) -> float:
        """Share of all `bins`-long stretches of the video in which `method` reaches `value`.

        A detector that reaches 100 in 90% of stretches (motion in a talk where people gesture all the
        time) says nothing about a particular moment; one that reaches it in 10% does."""
        arr = self.per_method.get(method)
        if arr is None or len(arr) == 0:
            return 1.0
        bins = int(min(max(1, round(bins / 10) * 10 or 1), len(arr)))   # quantised, so results can be cached
        key = (method, bins)
        if key not in self._rolling:
            roll = np.lib.stride_tricks.sliding_window_view(arr, bins).max(axis=1)
            self._rolling[key] = np.sort(roll)
        roll = self._rolling[key]
        return float(len(roll) - np.searchsorted(roll, value - 1e-9)) / len(roll)

    def idx(self, t: float) -> int:
        return int(np.clip(round(t / self.step), 0, len(self.fused) - 1))

    def time(self, i: int) -> float:
        return i * self.step

    def window(self, start: float, end: float) -> slice:
        i0 = self.idx(start)
        i1 = max(i0 + 1, self.idx(end))
        return slice(i0, i1)

    def compact(self, max_points: int = 600) -> dict:
        """Small JSON-able version of the fused curve for charts: at most `max_points` values,
        each the max of the bins it covers (so short spikes survive downsampling)."""
        n = len(self.fused)
        group = max(1, -(-n // max_points))   # ceil division
        values = [round(float(self.fused[i:i + group].max()), 1) for i in range(0, n, group)]
        return {"step": round(self.step * group, 3), "duration": round(self.duration, 2),
                "threshold": round(self.threshold, 1), "values": values}


def _box_smooth(arr: np.ndarray, bins: int) -> np.ndarray:
    if bins <= 1 or len(arr) == 0:
        return arr
    pad_left = bins // 2
    pad_right = bins - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, np.ones(bins) / bins, mode="valid")


def _dilate(arr: np.ndarray, bins: int) -> np.ndarray:
    """Max-filter: spread each event over +/- `bins` neighbouring bins."""
    if bins <= 0 or len(arr) == 0:
        return arr
    out = arr.copy()
    for s in range(1, min(bins, len(arr) - 1) + 1):
        np.maximum(out[:-s], arr[s:], out=out[:-s])
        np.maximum(out[s:], arr[:-s], out=out[s:])
    return out


def _method_weight(method: DetectionMethod, config: DetectionConfig) -> float:
    base = config.detector_weights.get(method.value, 1.0)
    return base * config._profile_multipliers.get(method, 1.0)


def build_timeline(results: dict[float, list[DetectionResult]], duration: float,
                   config: DetectionConfig) -> Timeline:
    step = config.timeline_step
    last_ts = max(results.keys(), default=0.0)
    duration = max(float(duration), float(last_ts))
    n = int(math.ceil(duration / step)) + 1

    curves: dict[DetectionMethod, np.ndarray] = {}
    for ts, dets in results.items():
        i = int(np.clip(round(ts / step), 0, n - 1))
        for d in dets:
            if d.method in GLOBAL_METHODS:
                continue
            arr = curves.setdefault(d.method, np.zeros(n))
            if d.score > arr[i]:
                arr[i] = d.score

    spread = int(round(config.event_spread_sec / step))
    weighted = np.zeros(n)
    total_w = 0.0
    per_method: dict[str, np.ndarray] = {}
    for method, arr in curves.items():
        arr = _dilate(arr, spread)
        per_method[method.value] = arr
        w = _method_weight(method, config)
        if w > 0:
            weighted += arr * w
            total_w += w
    fused = weighted / total_w if total_w > 0 else weighted
    fused = _box_smooth(fused, max(1, int(round(config.smoothing_sec / step))))

    threshold = config.moment_threshold
    if n > 0 and fused.any():
        threshold = max(threshold, float(np.percentile(fused, config.moment_percentile)))
    return Timeline(step=step, duration=duration, fused=fused, per_method=per_method, threshold=threshold)


def find_spans(tl: Timeline, config: DetectionConfig) -> list[Span]:
    """Contiguous regions where the fused curve reaches the threshold (and the absolute floor)."""
    # `>=` matters: if one burst covers more than (100 - percentile)% of the video, the
    # percentile equals the plateau value and a strict `>` would find nothing.
    above = (tl.fused >= tl.threshold) & (tl.fused > config.moment_threshold)
    spans: list[list[float]] = []
    i, n = 0, len(above)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            spans.append([tl.time(i), min(tl.time(j) + tl.step, tl.duration)])
            i = j + 1
        else:
            i += 1

    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= config.merge_gap_sec:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    out: list[Span] = []
    for s, e in merged:
        if e - s < config.min_moment_duration:
            c, half = (s + e) / 2, config.min_moment_duration / 2
            s, e = max(0.0, c - half), min(tl.duration, c + half)
        out.append((s, e))
    return out


def _ends_sentence(text: str) -> bool:
    return text.strip().endswith((".", "!", "?", "…", '"'))


def refine_span(span: Span, transcript: Transcript | None, duration: float,
                config: DetectionConfig) -> Span:
    """Grow a span so it starts and ends on sentence boundaries (bounded)."""
    start, end = span
    if not transcript:
        return span
    idx = [k for k, s in enumerate(transcript) if s["end"] > start and s["start"] < end]
    if not idx:
        return span
    si, ei = idx[0], idx[-1]
    ext, gap_max = config.max_boundary_extend_sec, config.max_gap_for_same_sentence

    while si > 0:
        prev = transcript[si - 1]
        if _ends_sentence(prev["text"]):
            break
        if transcript[si]["start"] - prev["end"] > gap_max:
            break
        if start - prev["start"] > ext:
            break
        si -= 1

    # A clip that opens with an answer needs its question: pull in a question asked just before
    # (allowing a long pause, since a hard question is often followed by silence), plus the rest of it.
    look = config.question_lookback_sec
    while si > 0:
        prev = transcript[si - 1]
        if (not prev["text"].strip().endswith("?") or transcript[si]["start"] - prev["end"] > 10.0
                or start - prev["start"] > look):
            break
        si -= 1
        while (si > 0 and not _ends_sentence(transcript[si - 1]["text"])
               and transcript[si]["start"] - transcript[si - 1]["end"] <= gap_max
               and start - transcript[si - 1]["start"] <= look):
            si -= 1

    while ei < len(transcript) - 1:
        if _ends_sentence(transcript[ei]["text"]):
            break
        nxt = transcript[ei + 1]
        if nxt["start"] - transcript[ei]["end"] > gap_max:
            break
        if nxt["end"] - end > ext:
            break
        ei += 1

    pad = config.boundary_pad_sec
    new_start = max(0.0, min(start, transcript[si]["start"]) - pad)
    new_end = min(duration, max(end, transcript[ei]["end"]) + pad)
    return new_start, new_end


def ensure_min_length(span: Span, transcript: Transcript | None, duration: float,
                      config: DetectionConfig) -> Span:
    """Grow a short span by whole transcript segments (next one first, then the previous one) until it
    is at least `min_clip_sec` long or can't grow without passing max_clip_duration."""
    start, end = span
    if end - start >= config.min_clip_sec or not transcript:
        return span
    idx = [k for k, seg in enumerate(transcript) if seg["end"] > start and seg["start"] < end]
    if not idx:
        return span
    si, ei = idx[0], idx[-1]
    pad = config.boundary_pad_sec
    while end - start < config.min_clip_sec:
        grown = False
        if ei + 1 < len(transcript) and transcript[ei + 1]["end"] + pad - start <= config.max_clip_duration:
            ei += 1
            end = max(end, min(duration, transcript[ei]["end"] + pad))
            grown = True
        if (end - start < config.min_clip_sec and si > 0
                and end - (transcript[si - 1]["start"] - pad) <= config.max_clip_duration):
            si -= 1
            start = min(start, max(0.0, transcript[si]["start"] - pad))
            grown = True
        if not grown:
            break
    return start, end


def merge_overlaps(spans: list[Span], config: DetectionConfig) -> list[Span]:
    """Join spans that overlap or nearly touch (one thought split in two), within max_clip_duration."""
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + config.touch_merge_sec:
            if max(e, out[-1][1]) - out[-1][0] <= config.max_clip_duration:
                out[-1][1] = max(e, out[-1][1])
                continue
        if out and s < out[-1][1]:   # overlaps but too long to merge: trim instead
            original = e - s
            s = out[-1][1]
            # Mostly covered by the clip before it: what's left is a fragment that starts mid-thought
            if e - s <= 0 or e - s < 0.5 * original:
                continue
        out.append([s, e])
    return [(s, e) for s, e in out]


def split_span(span: Span, transcript: Transcript | None, config: DetectionConfig) -> list[Span]:
    """Split a span into pieces <= max_clip_duration, preferring pauses between sentences."""
    start, end = span
    max_dur, min_dur = config.max_clip_duration, config.min_moment_duration
    if end - start <= max_dur:
        return [span]

    cuts: list[tuple[float, float]] = []   # (quality, time)
    if transcript:
        segs = [s for s in transcript if s["end"] > start and s["start"] < end]
        for a, b in zip(segs, segs[1:]):
            t = (a["end"] + b["start"]) / 2
            if start < t < end:
                quality = max(0.0, b["start"] - a["end"]) + (0.5 if _ends_sentence(a["text"]) else 0.0)
                cuts.append((quality, t))

    pieces: list[Span] = []
    s = start
    while end - s > max_dur:
        window = [c for c in cuts if s + 0.5 * max_dur <= c[1] <= s + max_dur]
        if not window:
            window = [c for c in cuts if s + min_dur <= c[1] <= s + max_dur]
        t = max(window)[1] if window else s + max_dur
        pieces.append((s, t))
        s = t
    pieces.append((s, end))
    return [p for p in pieces if p[1] - p[0] >= min_dur]


def corroboration(n_signals: int) -> float:
    """Confidence that a moment is real, given how many independent detectors agree.

    One signal alone (a loud laugh, a camera move) is weak evidence; agreement between
    signals is what makes a moment stand out: 1 -> 0.5, 2 -> 0.75, 3 -> 0.875, 4 -> 0.94.
    With the hybrid tier floors this means an "A" needs at least two signals.
    """
    return 1.0 - 0.5 ** max(1, n_signals)


def make_moment(span: Span, tl: Timeline, config: DetectionConfig) -> ViralMoment:
    start, end = span
    win = tl.window(start, end)
    seg = tl.fused[win]
    if len(seg) == 0:
        seg = np.zeros(1)
    peak_i = int(np.argmax(seg))
    peak_score = float(seg[peak_i])
    method_scores = {}
    for name, arr in tl.per_method.items():
        m = float(arr[win].max()) if len(arr[win]) else 0.0
        if m > 0:
            method_scores[name] = m
    # A detector agrees only if it reaches this level in a minority of same-length stretches of the
    # video; a signal that is "on" almost everywhere can't tell this moment apart from the rest.
    bins = win.stop - win.start
    # The AI judge isn't independent evidence about this exact clip (its windows cover most of a talk),
    # so it can carry a moment through `standalone_signals` but doesn't count as agreement.
    signals = [name for name, v in sorted(method_scores.items(), key=lambda x: -x[1])
               if name not in config.standalone_signals and v >= config.corroboration_min_score
               and tl.rarity(name, v, bins) <= config.agreement_max_share]
    strong = sum(1 for name in signals if method_scores[name] >= config.fusion_high_threshold)
    score = (0.6 * peak_score + 0.4 * float(seg.mean())) * corroboration(len(signals))
    # Some signals (the AI judge) are trusted to carry a moment on their own
    standalone = max((w * method_scores.get(name, 0.0) for name, w in config.standalone_signals.items()),
                     default=0.0)
    # The small AI judge gives the same rating to many windows, so its floor alone would tie most
    # clips; the other evidence still breaks those ties instead of being thrown away.
    score = max(score, standalone) + config.signal_tiebreak * score
    return ViralMoment(
        start_time=start, end_time=end, duration=end - start,
        combined_score=score, tier=ViralityTier.TIER_C,
        method_scores=method_scores, methods_count=strong,
        peak_time=tl.time(win.start + peak_i), peak_score=peak_score, signals=signals,
    )


def detect_moments(results: dict[float, list[DetectionResult]], duration: float,
                   transcript: Transcript | None, config: DetectionConfig) -> tuple[list[ViralMoment], Timeline]:
    """Full span pipeline. Returns unranked moments plus the timeline used to score them."""
    tl = build_timeline(results, duration, config)
    spans = find_spans(tl, config)
    if config.smart_boundaries and transcript:
        spans = [refine_span(s, transcript, tl.duration, config) for s in spans]
        spans = [ensure_min_length(s, transcript, tl.duration, config) for s in spans]
    spans = merge_overlaps(spans, config)
    final: list[Span] = []
    for s in spans:
        final.extend(split_span(s, transcript, config))
    if config.smart_boundaries and transcript:
        final = merge_overlaps([snap_to_sentences(s, transcript, tl.duration, config) for s in final], config)
    moments = [make_moment(s, tl, config) for s in final]
    return moments, tl


def snap_to_sentences(span: Span, transcript: Transcript, duration: float, config: DetectionConfig,
                      min_keep: float = 8.0) -> Span:
    """Last pass so a clip neither starts nor ends mid-sentence: extend to the sentence boundary
    (up to `sentence_snap_sec`, within max_clip_duration), and if that's too far, trim back to the
    last complete sentence instead, as long as at least `min_keep` seconds remain."""
    start, end = span
    idx = [k for k, s in enumerate(transcript) if s["end"] > start + 0.3 and s["start"] < end - 0.3]
    if not idx:
        return span
    si, ei = idx[0], idx[-1]
    reach, gap_max, max_len = config.sentence_snap_sec, config.max_gap_for_same_sentence, config.max_clip_duration

    def seg_start(k):
        return transcript[k]["start"]

    def seg_end(k):
        return transcript[k]["end"]

    # End: grow to the end of the sentence, else fall back to the last sentence that ends inside
    e = ei
    while (not _ends_sentence(transcript[e]["text"]) and e + 1 < len(transcript)
           and seg_start(e + 1) - seg_end(e) <= gap_max and seg_end(e + 1) - end <= reach
           and seg_end(e + 1) - seg_start(si) <= max_len):
        e += 1
    if not _ends_sentence(transcript[e]["text"]):
        back = [k for k in range(ei, si - 1, -1)
                if _ends_sentence(transcript[k]["text"]) and seg_end(k) - seg_start(si) >= min_keep]
        e = back[0] if back else ei
    # Don't end on a question whose answer is outside the clip (e.g. a moderator reading out the next
    # question): end on the last statement instead, if enough of the clip is left.
    if transcript[e]["text"].strip().endswith("?"):
        statements = [k for k in range(e - 1, si - 1, -1)
                      if _ends_sentence(transcript[k]["text"]) and not transcript[k]["text"].strip().endswith("?")
                      and seg_end(k) - seg_start(si) >= min_keep]
        if statements:
            e = statements[0]
    # Trimming must not undo ensure_min_length: if the clip is now too short, reach forward by whole
    # sentences to the next statement (e.g. the answer to the question just trimmed), within max length,
    # but not across a long pause (applause, a scene change, a new segment).
    def padded_len(k):   # clip length as cut, padding included (the same measure ensure_min_length uses)
        return seg_end(k) - seg_start(si) + 2 * config.boundary_pad_sec

    if padded_len(e) < config.min_clip_sec:
        k = e
        while (k + 1 < len(transcript) and seg_end(k + 1) - seg_start(si) <= max_len
               and seg_start(k + 1) - seg_end(k) <= 3 * gap_max
               and (padded_len(k) < config.min_clip_sec
                    or not _ends_sentence(transcript[k]["text"]) or transcript[k]["text"].strip().endswith("?"))):
            k += 1
        if (padded_len(k) >= config.min_clip_sec and _ends_sentence(transcript[k]["text"])
                and not transcript[k]["text"].strip().endswith("?")):
            e = k
    # Start: grow back to the start of the sentence, else move forward to the next sentence start
    s = si
    while (s > 0 and not _ends_sentence(transcript[s - 1]["text"])
           and seg_start(s) - seg_end(s - 1) <= gap_max and start - seg_start(s - 1) <= reach
           and seg_end(e) - seg_start(s - 1) <= max_len):
        s -= 1
    if s > 0 and not _ends_sentence(transcript[s - 1]["text"]):
        fwd = [k for k in range(si, e + 1)
               if _ends_sentence(transcript[k - 1]["text"]) and seg_end(e) - seg_start(k) >= min_keep]
        s = fwd[0] if fwd else si
    pad = config.boundary_pad_sec
    return max(0.0, seg_start(s) - pad), min(duration, seg_end(e) + pad)


def assign_tiers(moments: list[ViralMoment], config: DetectionConfig) -> None:
    """Sorts moments by score (desc) and assigns tiers in place."""
    moments.sort(key=lambda m: m.combined_score, reverse=True)
    # When the AI judge read the video, an A also needs the AI to have rated the moment's words highly:
    # loud, animated delivery of an ordinary line is not an A. A calm video can end up with no A at all.
    ai_ran = any("llm_judge" in m.method_scores for m in moments)

    def a_allowed(m: ViralMoment) -> bool:
        return not ai_ran or m.method_scores.get("llm_judge", 0.0) >= config.tier_a_ai_score

    if config.tier_mode == "absolute":
        for m in moments:
            if m.combined_score >= config.tier_a_threshold and a_allowed(m):
                m.tier = ViralityTier.TIER_A
            elif m.combined_score >= config.tier_b_threshold:
                m.tier = ViralityTier.TIER_B
            else:
                m.tier = ViralityTier.TIER_C
        _tier_order(moments)
        return
    n = len(moments)
    n_a = max(1, math.ceil(round(n * config.tier_a_fraction, 6))) if n else 0
    n_b = math.ceil(round(n * (config.tier_a_fraction + config.tier_b_fraction), 6))
    order = [ViralityTier.TIER_A, ViralityTier.TIER_B, ViralityTier.TIER_C]
    a_given = 0
    for i, m in enumerate(moments):
        if a_given < n_a and a_allowed(m):   # an A slot a moment can't have passes to the next one that can
            rank_tier = ViralityTier.TIER_A
            a_given += 1
        else:
            rank_tier = ViralityTier.TIER_B if i < n_b else ViralityTier.TIER_C
        if config.tier_mode == "hybrid":
            # The best of a dull video is still not an "A": cap the tier by the absolute score.
            score_tier = (ViralityTier.TIER_A if m.combined_score >= config.tier_a_min_score
                          else ViralityTier.TIER_B if m.combined_score >= config.tier_b_min_score
                          else ViralityTier.TIER_C)
            rank_tier = max(rank_tier, score_tier, key=order.index)
        m.tier = rank_tier
    _tier_order(moments)


def _tier_order(moments: list[ViralMoment]) -> None:
    """List A clips first, then B, then C (best score first within each), so an A never shows up below a B."""
    order = [ViralityTier.TIER_A, ViralityTier.TIER_B, ViralityTier.TIER_C]
    moments.sort(key=lambda m: (order.index(m.tier), -m.combined_score))
