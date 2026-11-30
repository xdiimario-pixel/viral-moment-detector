"""The Studio view: edit one clip by hand (trim on words, cut words, captions, framing, title), then render."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from viral_detector.clipping.reframe import crop_size
from viral_detector.config import DetectionConfig
from viral_detector.studio.render import StudioRenderer
from viral_detector.studio.spec import ClipSpec, SpecStore
from viral_detector.studio.transcript_tools import (
    all_words,
    fix_key,
    removed_from_words,
    search,
    sentence_range,
    words_between,
    words_in_removed,
)
from viral_detector.studio.workflow import apply_render, clip_text, new_manual_moment, regenerate_copy, spec_for

CAPTION_LABELS = {"styled": "Bold pop", "clean": "Clean", "off": "Off"}
FRAMING_LABELS = {"track": "Follow speaker", "center": "Center", "manual": "Manual", "fit": "Whole frame"}
EDIT_MODES = ["Set start", "Set end", "Remove words"]
CONTEXT_SEC = 20.0


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


@st.cache_data(show_spinner=False, max_entries=50)
def crop_preview(video: str, t: float, aspect: str, mode: str, x: float):
    """A frame from the source with the vertical crop box drawn on it."""
    cap = cv2.VideoCapture(video)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if mode == "fit":   # whole frame, shown over a blurred fill in the vertical video
        cv2.putText(frame, "whole frame over a blurred fill", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, h / 900,
                    (255, 255, 255), 2)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cw, ch = crop_size(w, h, aspect)
    left = (w - cw) * (x if mode == "manual" else 0.5)
    shade = frame.copy()
    shade[:] = (shade * 0.35).astype(shade.dtype)
    x0, y0 = int(left), (h - ch) // 2
    shade[y0:y0 + ch, x0:x0 + cw] = frame[y0:y0 + ch, x0:x0 + cw]
    cv2.rectangle(shade, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (221, 119, 127), max(2, w // 300))
    if mode == "track":
        cv2.putText(shade, "follows the speaker", (x0 + 10, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, h / 900,
                    (255, 255, 255), 2)
    return cv2.cvtColor(shade, cv2.COLOR_BGR2RGB)


def _load_into_widgets(p: str, spec: ClipSpec) -> None:
    """Push a spec into the widget state (used on open, undo, reset and regenerate)."""
    ss = st.session_state
    ss[f"{p}spec"] = spec.copy()
    ss[f"{p}start"], ss[f"{p}end"] = float(spec.start), float(spec.end)
    c, f = spec.captions, spec.framing
    ss[f"{p}cap_mode"], ss[f"{p}cap_size"], ss[f"{p}cap_pos"] = c.mode, float(c.size), c.position
    ss[f"{p}cap_upper"], ss[f"{p}cap_wpl"], ss[f"{p}cap_color"] = c.uppercase, int(c.words_per_line), c.highlight
    ss[f"{p}aspect"], ss[f"{p}fmode"], ss[f"{p}fx"] = f.aspect, f.mode, float(f.x)
    ss[f"{p}title"], ss[f"{p}tags"] = spec.title, " ".join(spec.hashtags)
    ss[f"{p}headline"], ss[f"{p}credit"] = spec.headline, spec.credit
    for k in [k for k in ss if k.startswith(f"{p}pick_") or k == f"{p}fixes"]:
        del ss[k]


def _spec_from_widgets(p: str, fixes: dict[str, str]) -> ClipSpec:
    ss = st.session_state
    spec = ss[f"{p}spec"].copy()
    spec.start, spec.end = float(ss[f"{p}start"]), float(ss[f"{p}end"])
    spec.captions.mode, spec.captions.size = ss[f"{p}cap_mode"], float(ss[f"{p}cap_size"])
    spec.captions.position, spec.captions.uppercase = ss[f"{p}cap_pos"], bool(ss[f"{p}cap_upper"])
    spec.captions.words_per_line, spec.captions.highlight = int(ss[f"{p}cap_wpl"]), ss[f"{p}cap_color"]
    spec.framing.aspect, spec.framing.mode, spec.framing.x = ss[f"{p}aspect"], ss[f"{p}fmode"], float(ss[f"{p}fx"])
    spec.title = ss[f"{p}title"].strip()
    spec.hashtags = [t if t.startswith("#") else f"#{t}" for t in ss[f"{p}tags"].split() if t.strip("#")]
    spec.headline, spec.credit = ss.get(f"{p}headline", "").strip(), ss.get(f"{p}credit", "").strip()
    spec.caption_fixes = fixes
    return spec


def _transcript_html(words, spec: ClipSpec) -> str:
    removed = words_in_removed(words, spec.removed)
    parts = []
    for w in words:
        mid = (w.start + w.end) / 2
        inside = spec.start <= mid <= spec.end
        if w.index in removed and inside:
            style = "text-decoration:line-through;color:#6b6f80"
        elif inside:
            style = "background:#2f2a63;color:#e6e4ff;border-radius:4px;padding:0 2px"
        else:
            style = "color:#6b6f80"
        parts.append(f"<span style='{style}'>{w.text}</span>")
    return "<div style='line-height:2;font-size:15px'>" + " ".join(parts) + "</div>"


def render_studio(result, report_path: Path, build_config: Callable[[], DetectionConfig]) -> None:
    moments = result.moments
    if not result.transcript:
        st.warning("This analysis has no transcript (fast mode), so word-based editing isn't available. "
                   "Analyze the video in balanced mode to use the Studio.")
        return
    words = all_words(result.transcript)

    # ---------------------------------------------------------------- pick a clip or make one
    labels = [f"#{i + 1} · {'✋ manual' if m.manual else 'Tier ' + m.tier.value} · "
              f"{m.ai_title or _fmt(m.start_time)}" for i, m in enumerate(moments)]
    top_left, top_right = st.columns([3, 2], vertical_alignment="bottom")
    wanted = st.session_state.get("studio_clip", 0)
    idx = top_left.selectbox("Clip", range(len(moments)), format_func=lambda i: labels[i],
                             index=min(wanted, len(moments) - 1)) if moments else None
    with top_right.popover("➕ New clip from the transcript", width="stretch"):
        q = st.text_input("Find words in the video", placeholder="the secret is")
        for k, (s, _e, text) in enumerate(search(result.transcript, q) if q else []):
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(f"`{_fmt(s)}` {text}")
            if c2.button("Clip", key=f"newclip_{k}_{s}"):
                start, end = sentence_range(result.transcript, s)
                m = new_manual_moment(report_path.parent.parent, result.video_path, start, end, moments)
                cfg = build_config()
                spec = ClipSpec(start=start, end=end)
                spec.framing.aspect = cfg.vertical_aspect
                with st.spinner("Creating the clip..."):
                    out = StudioRenderer(cfg).render(result.video_path, spec, result.transcript, Path(m.clip_path))
                SpecStore(Path(m.clip_path)).save(spec)
                apply_render(m, spec, out)
                moments.append(m)
                result.write_report(report_path)
                st.session_state.studio_clip = len(moments) - 1
                st.rerun()
        if q and not search(result.transcript, q):
            st.caption("No sentence contains those words.")
    if idx is None:
        st.info("This analysis has no clips yet. Use **New clip from the transcript** to make one.")
        return
    st.session_state.studio_clip = idx
    m = moments[idx]
    if not m.clip_path:
        st.error("This clip was never rendered; re-run the analysis.")
        return

    cfg = build_config()
    store = SpecStore(Path(m.clip_path))
    original = spec_for(m, aspect=cfg.vertical_aspect, tracking=cfg.vertical_tracking)
    p = "st_" + hashlib.md5(m.clip_path.encode()).hexdigest()[:10] + "_"
    if f"{p}spec" not in st.session_state:
        _load_into_widgets(p, original)
    first = store.original or original
    window = words_between(words, first.start, first.end, context=CONTEXT_SEC)
    vis_lo, vis_hi = (window[0].start, window[-1].end) if window else (first.start, first.end)

    left, right = st.columns([1, 2], gap="large")

    # ---------------------------------------------------------------- editing panels
    with right:
        st.markdown("**✂️ Transcript** · click words to trim, or switch to *Remove words* to cut some out")
        mode = st.segmented_control("Edit", EDIT_MODES, default=EDIT_MODES[0], key=f"{p}mode",
                                    label_visibility="collapsed") or EDIT_MODES[0]
        spec_now = st.session_state[f"{p}spec"]
        idxs = [w.index for w in window]
        by_index = {w.index: w for w in window}
        # Streamlit's pills tell options apart by their label, so a repeated word ("It" ... "It") could
        # come back as the wrong occurrence (the clip start jumped to a later "It"). Invisible zero-width
        # spaces make every label unique while they look the same.
        labels, seen = {}, {}
        for w in window:
            labels[w.index] = w.text + "​" * seen.get(w.text, 0)
            seen[w.text] = seen.get(w.text, 0) + 1

        def nearest(t: float) -> int | None:
            return min(idxs, key=lambda i: abs(by_index[i].start - t)) if idxs else None

        if mode == "Remove words":
            key = f"{p}pick_remove"
            if key not in st.session_state:
                st.session_state[key] = sorted(words_in_removed(window, spec_now.removed))

            def on_remove():
                sel = set(st.session_state[key] or [])
                spec = st.session_state[f"{p}spec"]
                outside = [r for r in spec.removed if r[1] < vis_lo or r[0] > vis_hi]
                spec.removed = outside + removed_from_words(window, sel)
            st.pills("Words to remove", idxs, selection_mode="multi", key=key, on_change=on_remove,
                     format_func=labels.get, label_visibility="collapsed")
        else:
            # One picker for start and end; a selection is applied when it differs from the last one applied.
            which = "start" if mode == "Set start" else "end"
            key, mode_key, applied_key = f"{p}pick_bound", f"{p}pick_bound_mode", f"{p}pick_bound_applied"
            if st.session_state.get(mode_key) != which or key not in st.session_state:
                st.session_state[key] = nearest(st.session_state[f"{p}{which}"])
                st.session_state[mode_key] = which
                st.session_state[applied_key] = st.session_state[key]
            st.pills(f"Clip {which}", idxs, selection_mode="single", key=key,
                     format_func=labels.get, label_visibility="collapsed")
            picked = st.session_state.get(key)
            if picked is not None and picked != st.session_state.get(applied_key):
                w = by_index[picked]
                # start/end inputs are drawn further down, so they may still be set in this run
                st.session_state[f"{p}{which}"] = round(w.start - 0.05 if which == "start" else w.end + 0.05, 2)
                st.session_state[applied_key] = picked

        preview_spec = st.session_state[f"{p}spec"].copy()
        preview_spec.start, preview_spec.end = st.session_state[f"{p}start"], st.session_state[f"{p}end"]
        with st.expander("Clip as it will play", expanded=False):
            st.markdown(_transcript_html(window, preview_spec), unsafe_allow_html=True)
        a, b, c = st.columns([2, 2, 3], vertical_alignment="bottom")
        def typed_bound():   # a typed start/end clears the word pick, so picking that word again snaps back
            st.session_state[f"{p}pick_bound"] = None
            st.session_state[f"{p}pick_bound_applied"] = None
        a.number_input("Start (s)", min_value=0.0, step=0.1, key=f"{p}start", format="%.2f", on_change=typed_bound)
        b.number_input("End (s)", min_value=0.5, step=0.1, key=f"{p}end", format="%.2f", on_change=typed_bound)
        removed_total = sum(e - s for s, e in preview_spec.normalized_removed())
        c.caption(f"{_fmt(preview_spec.start)} → {_fmt(preview_spec.end)} · **{preview_spec.duration:.1f}s**"
                  + (f" · {len(preview_spec.normalized_removed())} cut(s), −{removed_total:.1f}s"
                     if removed_total else ""))

        cap_col, frame_col = st.columns(2, gap="medium")
        with cap_col:
            st.markdown("**🔤 Captions**")
            st.segmented_control("Style", list(CAPTION_LABELS), format_func=CAPTION_LABELS.get, key=f"{p}cap_mode")
            on = st.session_state[f"{p}cap_mode"] not in (None, "off")
            st.slider("Size", 0.6, 1.6, step=0.1, key=f"{p}cap_size", disabled=not on)
            st.segmented_control("Position", ["top", "middle", "bottom"], key=f"{p}cap_pos", disabled=not on,
                                 format_func=str.capitalize)
            r1, r2 = st.columns(2)
            r1.toggle("UPPERCASE", key=f"{p}cap_upper", disabled=not on)
            r2.color_picker("Highlight", key=f"{p}cap_color",
                            disabled=not on or st.session_state[f"{p}cap_mode"] != "styled")
            st.slider("Words per line", 2, 8, key=f"{p}cap_wpl", disabled=not on)
        with frame_col:
            st.markdown("**📐 Vertical framing**")
            st.segmented_control("Format", ["9:16", "4:5", "1:1"], key=f"{p}aspect")
            st.segmented_control("Camera", list(FRAMING_LABELS), format_func=FRAMING_LABELS.get, key=f"{p}fmode")
            st.slider("Position (manual)", 0.0, 1.0, step=0.01, key=f"{p}fx",
                      disabled=st.session_state[f"{p}fmode"] != "manual")
            img = crop_preview(str(result.video_path), (preview_spec.start + preview_spec.end) / 2,
                               st.session_state[f"{p}aspect"] or "9:16", st.session_state[f"{p}fmode"] or "track",
                               float(st.session_state[f"{p}fx"]))
            if img is not None:
                st.image(img, width="stretch")

        st.markdown("**📝 Fix caption text**")
        segs = [s for s in result.transcript if s["end"] > preview_spec.start and s["start"] < preview_spec.end]
        current_fixes = st.session_state[f"{p}spec"].caption_fixes
        table = pd.DataFrame([{"at": _fmt(s["start"]), "text": current_fixes.get(fix_key(s["start"]), s["text"]),
                               "_key": fix_key(s["start"]), "_orig": s["text"]} for s in segs])
        edited = st.data_editor(table, key=f"{p}fixes", hide_index=True, width="stretch",
                                column_config={"at": st.column_config.TextColumn("At", disabled=True, width="small"),
                                               "text": st.column_config.TextColumn("Caption text"),
                                               "_key": None, "_orig": None}) if len(table) else table
        fixes = {k: v for k, v in dict(current_fixes).items()
                 if not any(k == fix_key(s["start"]) for s in segs)}   # fixes outside the clip are kept
        for _, row in edited.iterrows() if len(edited) else []:
            if str(row["text"]).strip() and str(row["text"]).strip() != str(row["_orig"]).strip():
                fixes[row["_key"]] = str(row["text"]).strip()

        st.markdown("**🏷️ Title and hashtags**")
        t1, t2 = st.columns([5, 1], vertical_alignment="bottom")
        t1.text_input("Title", key=f"{p}title", max_chars=80)
        # Widget values may only be changed from callbacks (they run before widgets are drawn)
        copy_text = clip_text(result.transcript, preview_spec.start, preview_spec.end)

        def on_regenerate():
            got = regenerate_copy(cfg, copy_text)
            if got:
                st.session_state[f"{p}title"], st.session_state[f"{p}tags"] = got[0], " ".join(got[1])
            else:
                st.session_state[f"{p}ai_failed"] = True
        t2.button("✨ New", help="Ask the AI for a different title and hashtags", width="stretch",
                  on_click=on_regenerate)
        if st.session_state.pop(f"{p}ai_failed", False):
            st.warning("The AI didn't answer. Is Ollama running?")
        st.text_input("Hashtags", key=f"{p}tags", placeholder="#productivity #mindset")

        st.markdown("**📝 On the video**")
        h1, h2 = st.columns([5, 1], vertical_alignment="bottom")
        h1.text_input("Title on the video", key=f"{p}headline", max_chars=90,
                      placeholder="e.g. Linus Torvalds: most tech \"innovation\" is just hype",
                      help="Burned into a box at the top of the clip, the hook viewers read first. Leave empty "
                           "for none.")

        def use_post_title():
            st.session_state[f"{p}headline"] = st.session_state[f"{p}title"]
        h2.button("Use title", width="stretch", on_click=use_post_title, help="Copy the post title above")
        st.text_input("Credit line", key=f"{p}credit", max_chars=160,
                      placeholder="e.g. Source: \"Talk name\", Channel, CC BY 4.0",
                      help="Small text at the bottom. Creative Commons (CC BY) videos require a credit.")

    spec = _spec_from_widgets(p, fixes)

    # ---------------------------------------------------------------- preview and render
    with left:
        preview_file = Path(m.clip_path).with_name(Path(m.clip_path).stem + ".preview.mp4")
        current = Path(m.vertical_path) if m.vertical_path else Path(m.clip_path)
        shown = preview_file if preview_file.exists() else current
        if shown.exists():
            st.video(str(shown))
            st.caption("Preview (480p)" if shown == preview_file else "Current clip")
        try:
            spec.validate()
            problem = None
        except ValueError as e:
            problem = str(e)
        if problem:
            st.error(problem)
        b1, b2 = st.columns(2)
        if b1.button("👁 Preview", width="stretch", disabled=bool(problem)):
            with st.spinner("Rendering a quick preview..."):
                try:
                    StudioRenderer(cfg).render(result.video_path, spec, result.transcript, Path(m.clip_path),
                                               preview=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"Preview failed: {e}")
        if b2.button("✅ Render", type="primary", width="stretch", disabled=bool(problem)):
            with st.spinner("Rendering wide, vertical and captions..."):
                try:
                    out = StudioRenderer(cfg).render(result.video_path, spec, result.transcript, Path(m.clip_path))
                    store.save(spec)
                    apply_render(m, spec, out)
                    result.write_report(report_path)
                    st.session_state[f"{p}spec"] = spec.copy()
                    st.toast("Clip rendered and saved")
                    st.rerun()
                except Exception as e:
                    st.error(f"Render failed: {e}")
        clip_file = Path(m.clip_path)
        u1, u2 = st.columns(2)
        u1.button("↩ Undo", width="stretch", disabled=len(store.history) < 2,
                  help="Load the previous saved version into the editor (click Render to apply it)",
                  on_click=lambda: _load_into_widgets(p, SpecStore(clip_file).undo()))
        u2.button("⟲ Reset to AI", width="stretch", help="Load the AI's original version into the editor",
                  on_click=lambda: _load_into_widgets(p, SpecStore(clip_file).original or original))
        st.caption(f"{len(store.history)} saved version(s) · edits apply when you click Render")
