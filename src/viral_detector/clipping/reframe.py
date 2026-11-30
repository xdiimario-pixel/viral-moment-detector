"""Vertical reframing: turn face positions into a smooth crop path for FFmpeg.

Pure logic (numpy only); face sampling lives in the cutter. The camera behaves like a
calm human operator:
- it ignores small head movements (dead zone),
- it pans smoothly when the speaker drifts,
- it jumps instantly on a hard cut (e.g. the video switches to the other speaker),
- with no face in view it holds the last position (or the centre).
"""
from __future__ import annotations

import numpy as np

ASPECTS = {"9:16": 9 / 16, "4:5": 4 / 5, "1:1": 1.0}

Keypoint = tuple[float, float, bool]   # (time, crop left edge, hard cut at this time)


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def crop_size(src_w: int, src_h: int, aspect: str) -> tuple[int, int]:
    """Largest crop of the given aspect (width/height) that fits the source, even-sized."""
    ratio = ASPECTS[aspect]
    if src_w / src_h > ratio:            # source is wider: full height, narrower width
        return _even(src_h * ratio), _even(src_h)
    return _even(src_w), _even(src_w / ratio)


def output_size(crop_w: int, crop_h: int, aspect: str, width: int) -> tuple[int, int]:
    """Final size of a vertical clip: `width` wide at the exact aspect (1080 -> 1080x1920 for 9:16),
    or the crop's own size when `width` is 0. Platforms re-compress small uploads harder, so a crop of
    a 720p source (404x720) looks better uploaded at 1080x1920."""
    if width <= 0:
        return crop_w, crop_h
    return _even(width), _even(width / ASPECTS[aspect])


def scaled(graph_or_filter: str, size: tuple[int, int], complex_graph: bool) -> str:
    """Append a high-quality resize to a vertical filter. A filter_complex graph must end in [v]
    and gets relabelled so the output is still [v]."""
    w, h = size
    scale = f"scale={w}:{h}:flags=lanczos,setsar=1"
    if not complex_graph:
        return f"{graph_or_filter},{scale}"
    assert graph_or_filter.endswith("[v]"), "vertical filter graphs end in [v]"
    return f"{graph_or_filter[:-3]}[vpre];[vpre]{scale}[v]"


Box = tuple[float, float, float, float]   # x1, y1, x2, y2


def is_two_shot(persons: list[Box], crop_w: float, frame_h: float | None = None,
                min_height: float = 0.33) -> bool:
    """A shot better shown whole than cropped:
    - two (or more) people of similar size, too far apart for one vertical crop to hold both: without
      knowing who is speaking, any crop shows the wrong person about half the time (or half of each);
    - or (with `frame_h`) people are in view but all small, under `min_height` of the frame height
      (video-call thumbnails, a distant stage): a vertical slice around them is a poor shot anyway."""
    if persons and frame_h and max(y2 - y1 for _, y1, _, y2 in persons) < min_height * frame_h:
        return True
    if len(persons) < 2:
        return False
    sized = sorted(((x2 - x1) * (y2 - y1), (x1 + x2) / 2) for x1, y1, x2, y2 in persons)
    largest = sized[-1][0]
    centres = [x for area, x in sized if area >= 0.5 * largest]
    return len(centres) >= 2 and max(centres) - min(centres) > 0.8 * crop_w


def _fit_chain(src: str, out_w: int, out_h: int, out: str) -> str:
    return (f"[{src}]split=2[{out}bg0][{out}fg0];"
            f"[{out}bg0]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},"
            f"boxblur=20:2,eq=brightness=-0.08[{out}bg];"
            f"[{out}fg0]scale={out_w}:-2[{out}fg];"
            f"[{out}bg][{out}fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]")


def fit_filter(out_w: int, out_h: int) -> str:
    """FFmpeg filtergraph: the whole frame scaled to the output width, centred over a blurred,
    zoomed copy of itself (the usual layout for wide shots in a vertical video). Output [v]."""
    return _fit_chain("0:v", out_w, out_h, "v")


def fit_segments(samples: list[tuple[float, bool]], min_len: float = 1.5) -> list[tuple[float, float]]:
    """(start, end) stretches that are two-shots, from (time, is_two_shot) samples. Isolated one- or
    two-sample flips are smoothed away and stretches shorter than `min_len` seconds are dropped."""
    if not samples:
        return []
    flags = _median_filter(np.array([1.0 if f else 0.0 for _, f in samples])) > 0.5
    times = [t for t, _ in samples]
    step = times[1] - times[0] if len(times) > 1 else 0.5
    out, start = [], None
    for i, on in enumerate(flags):
        if on and start is None:
            start = times[i]
        if start is not None and (not on or i == len(flags) - 1):
            end = times[i] + (step if on else 0.0)
            if end - start >= min_len:
                out.append((start, end))
            start = None
    return out


def mixed_filter(out_w: int, out_h: int, x_expr: str, y: int, segments: list[tuple[float, float]]) -> str:
    """Speaker-tracking crop, switching to the whole-frame layout during the given two-shot stretches."""
    enable = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in segments)
    return (f"[0:v]split=2[cropsrc][fitsrc];"
            f"[cropsrc]crop=w={out_w}:h={out_h}:x='{x_expr}':y={y},setsar=1[crop];"
            + _fit_chain("fitsrc", out_w, out_h, "fit") + ";"
            f"[crop][fit]overlay=0:0:enable='{enable}'[v]")


def choose_subject(persons: list[Box], faces: list[Box], prev_x: float | None, frame_w: float) -> float | None:
    """x position to keep centred in the vertical crop, for one frame.

    People come from an object detector (robust to angle and profile); a face only counts
    when it sits in the head region (upper 45%) of a detected person, which refines the aim
    and rejects false face hits on clothes or backgrounds. With no people detected, fall
    back to faces alone. Prefers the largest subject, but sticks with the previous one while
    a similar-sized subject is still near it, so the camera doesn't flip between two people.
    """
    cands: list[tuple[float, float]] = []   # (x, area)
    for x1, y1, x2, y2 in persons:
        x, head_bottom = (x1 + x2) / 2, y1 + 0.45 * (y2 - y1)
        for fx1, fy1, fx2, fy2 in faces:
            fcx, fcy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
            if x1 <= fcx <= x2 and y1 <= fcy <= head_bottom:
                x = fcx
                break
        cands.append((x, (x2 - x1) * (y2 - y1)))
    if not cands:
        cands = [((fx1 + fx2) / 2, (fx2 - fx1) * (fy2 - fy1)) for fx1, fy1, fx2, fy2 in faces]
    if not cands:
        return None
    best = max(cands, key=lambda c: c[1])
    if prev_x is not None:
        near = [c for c in cands if abs(c[0] - prev_x) < 0.15 * frame_w and c[1] >= 0.6 * best[1]]
        if near:
            best = min(near, key=lambda c: abs(c[0] - prev_x))
    return best[0]


def _median_filter(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < 3:
        return x
    k = min(k, len(x) if len(x) % 2 else len(x) - 1)
    pad = k // 2
    padded = np.pad(x, pad, mode="edge")
    return np.array([np.median(padded[i:i + k]) for i in range(len(x))])


def plan_crop_path(samples: list[tuple[float, float | None]], src_w: int, crop_w: int,
                   dead_zone: float = 0.12, cut_jump: float = 0.25) -> list[Keypoint]:
    """samples: (time, face centre x in source pixels, or None if no face).

    Returns keypoints (time, crop left x, hard_cut). Between keypoints the crop pans linearly,
    except into a keypoint marked hard_cut, where it jumps.
    """
    max_x = max(0, src_w - crop_w)
    if not samples:
        return [(0.0, max_x / 2, False)]
    times = np.array([t for t, _ in samples], dtype=float)
    centres = [c for _, c in samples]
    if all(c is None for c in centres):
        return [(float(times[0]), max_x / 2, False)]

    # Fill gaps: hold the last seen face; before the first face, use the first one.
    first = next(c for c in centres if c is not None)
    filled, last = [], first
    for c in centres:
        last = c if c is not None else last
        filled.append(last)
    left = np.clip(np.array(filled, dtype=float) - crop_w / 2, 0, max_x)
    # Remove one- or two-sample detector glitches first; a median keeps real cuts sharp.
    left = _median_filter(left)

    # Split into shots wherever the face position jumps (camera cut or speaker switch)
    jump = cut_jump * src_w
    bounds = [0] + [i for i in range(1, len(left)) if abs(left[i] - left[i - 1]) > jump] + [len(left)]

    keypoints: list[Keypoint] = []
    for s, e in zip(bounds, bounds[1:]):
        seg = left[s:e]
        cam = float(seg[0])
        keypoints.append((float(times[s]), cam, s > 0))
        for i in range(1, len(seg)):
            if abs(seg[i] - cam) > dead_zone * crop_w:
                cam = float(seg[i])
                keypoints.append((float(times[s + i]), cam, False))
    return keypoints


def crop_x_expression(keypoints: list[Keypoint], max_points: int = 80) -> str:
    """FFmpeg expression for the crop's x as a function of t (piecewise linear, with jumps)."""
    if len(keypoints) > max_points:
        # Keep the expression small. Prefer hard cuts (they matter most visually), then
        # fill the remaining budget with evenly spaced pan points.
        cuts = [i for i, k in enumerate(keypoints) if k[2]]
        budget = max_points - 2
        if len(cuts) > budget:
            cuts = [cuts[int(j * len(cuts) / budget)] for j in range(budget)]
        keep = {0, len(keypoints) - 1, *cuts}
        others = [i for i in range(len(keypoints)) if i not in keep]
        room = max_points - len(keep)
        if room > 0 and others:
            keep |= {others[int(j * len(others) / room)] for j in range(min(room, len(others)))}
        keypoints = [keypoints[i] for i in sorted(keep)]
    if len(keypoints) == 1:
        return f"{keypoints[0][1]:.1f}"

    expr = f"{keypoints[-1][1]:.1f}"
    for (t0, x0, _), (t1, x1, cut1) in reversed(list(zip(keypoints, keypoints[1:]))):
        if cut1 or t1 <= t0:
            seg = f"{x0:.1f}"                                    # hold, then jump at t1
        else:
            seg = f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f}"   # smooth pan
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    t_first, x_first, _ = keypoints[0]
    return f"if(lt(t,{t_first:.3f}),{x_first:.1f},{expr})"


def evaluate_expression_at(keypoints: list[Keypoint], t: float) -> float:
    """Reference implementation of crop_x_expression (used by tests and for debugging)."""
    if t < keypoints[0][0] or len(keypoints) == 1:
        return keypoints[0][1]
    for (t0, x0, _), (t1, x1, cut1) in zip(keypoints, keypoints[1:]):
        if t < t1:
            return x0 if cut1 or t1 <= t0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0)
    return keypoints[-1][1]
