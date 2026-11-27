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
from dataclasses import dataclass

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


def merge_overlaps(spans: list[Span], config: DetectionConfig) -> list[Span]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s < out[-1][1]:
            if max(e, out[-1][1]) - out[-1][0] <= config.max_clip_duration:
                out[-1][1] = max(e, out[-1][1])
                continue
            s = out[-1][1]
            if e - s <= 0:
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
    strong = sum(1 for v in method_scores.values() if v >= config.fusion_high_threshold)
    active = sum(1 for v in method_scores.values() if v >= config.corroboration_min_score)
    score = (0.6 * peak_score + 0.4 * float(seg.mean())) * corroboration(active)
    # Some signals (the AI judge) are trusted to carry a moment on their own
    standalone = max((w * method_scores.get(name, 0.0) for name, w in config.standalone_signals.items()),
                     default=0.0)
    score = max(score, standalone)
    return ViralMoment(
        start_time=start, end_time=end, duration=end - start,
        combined_score=score, tier=ViralityTier.TIER_C,
        method_scores=method_scores, methods_count=strong,
        peak_time=tl.time(win.start + peak_i), peak_score=peak_score,
    )


def detect_moments(results: dict[float, list[DetectionResult]], duration: float,
                   transcript: Transcript | None, config: DetectionConfig) -> tuple[list[ViralMoment], Timeline]:
    """Full span pipeline. Returns unranked moments plus the timeline used to score them."""
    tl = build_timeline(results, duration, config)
    spans = find_spans(tl, config)
    if config.smart_boundaries and transcript:
        spans = [refine_span(s, transcript, tl.duration, config) for s in spans]
    spans = merge_overlaps(spans, config)
    final: list[Span] = []
    for s in spans:
        final.extend(split_span(s, transcript, config))
    moments = [make_moment(s, tl, config) for s in final]
    return moments, tl


def assign_tiers(moments: list[ViralMoment], config: DetectionConfig) -> None:
    """Sorts moments by score (desc) and assigns tiers in place."""
    moments.sort(key=lambda m: m.combined_score, reverse=True)
    if config.tier_mode == "absolute":
        for m in moments:
            if m.combined_score >= config.tier_a_threshold:
                m.tier = ViralityTier.TIER_A
            elif m.combined_score >= config.tier_b_threshold:
                m.tier = ViralityTier.TIER_B
            else:
                m.tier = ViralityTier.TIER_C
        return
    n = len(moments)
    n_a = max(1, math.ceil(round(n * config.tier_a_fraction, 6))) if n else 0
    n_b = math.ceil(round(n * (config.tier_a_fraction + config.tier_b_fraction), 6))
    order = [ViralityTier.TIER_A, ViralityTier.TIER_B, ViralityTier.TIER_C]
    for i, m in enumerate(moments):
        rank_tier = ViralityTier.TIER_A if i < n_a else ViralityTier.TIER_B if i < n_b else ViralityTier.TIER_C
        if config.tier_mode == "hybrid":
            # The best of a dull video is still not an "A": cap the tier by the absolute score.
            score_tier = (ViralityTier.TIER_A if m.combined_score >= config.tier_a_min_score
                          else ViralityTier.TIER_B if m.combined_score >= config.tier_b_min_score
                          else ViralityTier.TIER_C)
            rank_tier = max(rank_tier, score_tier, key=order.index)
        m.tier = rank_tier
