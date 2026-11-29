"""Streamlit dashboard.  Run with:  streamlit run app/streamlit_app.py"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from studio_view import render_studio  # app/ is on sys.path when Streamlit runs this file
from viral_detector import ContentProfile, DetectionConfig, configure_logging
from viral_detector.cli import find_tool
from viral_detector.clipping.captions import parse_srt
from viral_detector.jobs import DONE, FAILED, STAGES, JobManager, stage_index
from viral_detector.llm.ollama import OllamaClient
from viral_detector.media.discovery import VIDEO_EXTENSIONS, find_videos
from viral_detector.pipeline import list_reports, load_report
from viral_detector.review import KEEP, REJECT, UNDECIDED, ReviewStore, build_zip

configure_logging()

DEFAULT_IN = Path.home() / "Videos" / "viral_in"
DEFAULT_OUT = Path.home() / "Videos" / "viral_out"
CAPTION_MODES = {"Off": (False, True), ".srt file": (True, True), "Burned-in (styled)": (True, False)}
LANGUAGES = {"auto": "Auto-detect", "en": "English", "es": "Spanish", "ar": "Arabic", "fr": "French",
             "de": "German", "pt": "Portuguese", "it": "Italian", "tr": "Turkish", "hi": "Hindi", "ur": "Urdu",
             "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean"}
TIER_STYLE = {"A": ("#E1F5EE", "#085041", "#1D9E75"), "B": ("#EEEDFE", "#3C3489", "#7F77DD"),
              "C": ("#F1EFE8", "#444441", "#888780")}   # badge bg, badge text, chart colour
SIGNAL_NAMES = {
    "llm_judge": "AI judge", "audio_energy": "Loudness", "motion_intensity": "Motion",
    "scene_changes": "Scene cuts", "face_emotion": "Face emotion", "object_detection": "Objects",
    "silence_detection": "Silence", "shocking_statement": "Shocking words", "emotional_phrase": "Emotional words",
    "argument_detection": "Argument words",
}

st.set_page_config(page_title="Viral Moment Detector", layout="wide", page_icon="🔥")
st.markdown("""<style>
.vm-badge{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:6px}
.vm-chip{display:inline-block;font-size:12px;padding:2px 8px;margin:0 4px 4px 0;border-radius:6px;
         background:#262a36;color:#b9bccb}
.vm-step{display:inline-block;font-size:12px;padding:3px 10px;margin-right:6px;border-radius:6px;
         border:1px solid #2c3040;color:#7d8193}
.vm-step.done{color:#5DCAA5;border-color:#0F6E56}
.vm-step.now{color:#fff;background:#534AB7;border-color:#7F77DD}
.vm-muted{color:#9a9eaf;font-size:13px}
div[data-testid="stButtonGroup"] > div{flex-wrap:wrap;overflow-x:visible;row-gap:6px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def job_manager() -> JobManager:
    """One background worker for the whole app; survives page reloads."""
    return JobManager()


@st.cache_data(show_spinner=False, max_entries=20)
def cached_report(path: str, mtime: float):
    return load_report(Path(path))   # mtime in the key: re-read after a re-cut


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status(model: str) -> tuple[bool, str]:
    return OllamaClient().check_ready(model)


def fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def save_uploads(files, folder: Path) -> list[str]:
    """Copy uploaded videos into the input folder (skips files already there with the same size)."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        target = folder / Path(f.name).name
        if not (target.exists() and target.stat().st_size == f.size):
            with open(target, "wb") as out:
                shutil.copyfileobj(f, out, length=16 * 1024 * 1024)
        saved.append(target.name)
    return saved


def set_review(clip_dir: Path, clip_name: str, status: str) -> None:
    """Button callback: clicking the active decision again clears it."""
    store = ReviewStore(clip_dir)
    store.set(clip_name, UNDECIDED if store.get(clip_name) == status else status)
    st.session_state.zip_path = None


def open_studio(clip_index: int) -> None:
    """Card button callback: jump to the Studio with this clip selected."""
    st.session_state.studio_clip = clip_index
    st.session_state.view = "🎛️ Studio"


def badge(tier: str, score: float, manual: bool = False) -> str:
    if manual:
        return '<span class="vm-badge" style="background:#FAEEDA;color:#633806">✋ Manual</span>'
    bg, fg, _ = TIER_STYLE.get(tier, TIER_STYLE["C"])
    return f'<span class="vm-badge" style="background:{bg};color:{fg}">Tier {tier} · {score:.0f}</span>'


def chips(tags: list[str]) -> str:
    return "".join(f'<span class="vm-chip">{t}</span>' for t in tags)


def step_tracker(progress: float, failed: bool = False) -> str:
    cur = stage_index(progress)
    parts = []
    for i, (label, _) in enumerate(STAGES):
        cls = "done" if i < cur or (label == "Done" and progress >= 1.0) else "now" if i == cur and not failed else ""
        parts.append(f'<span class="vm-step {cls}">{"✓ " if cls == "done" else ""}{label}</span>')
    return "".join(parts)


def timeline_chart(result) -> alt.Chart | None:
    tl = result.timeline
    if not tl or not tl.get("values"):
        return None
    curve = pd.DataFrame({"t": [i * tl["step"] for i in range(len(tl["values"]))], "score": tl["values"]})
    clips = pd.DataFrame([{
        "clip": i, "start": m.clip_start if m.clip_start is not None else m.start_time,
        "end": m.clip_end if m.clip_end is not None else m.end_time, "tier": m.tier.value,
        "label": f"#{i + 1} · Tier {m.tier.value} · {m.ai_title or ''}".strip(" ·"),
    } for i, m in enumerate(result.moments)])
    time_axis = alt.Axis(title=None, labelExpr="floor(datum.value/60) + ':' + "
                         "(datum.value%60<10?'0':'') + floor(datum.value%60)", grid=False)
    pick = alt.selection_point(fields=["clip"], name="clip_pick", on="click", clear="dblclick")
    tier_colour = alt.Color("tier:N", scale=alt.Scale(domain=list(TIER_STYLE),
                                                      range=[v[2] for v in TIER_STYLE.values()]), legend=None)
    area = alt.Chart(curve).mark_area(color="#4b4f63", opacity=0.9, interpolate="monotone").encode(
        x=alt.X("t:Q", axis=time_axis, scale=alt.Scale(domain=[0, tl["duration"]])),
        y=alt.Y("score:Q", axis=None, scale=alt.Scale(domain=[0, max(100.0, max(tl["values"]))])))
    bands = (alt.Chart(clips).mark_rect(opacity=0.45, cornerRadius=3) if len(clips) else None)
    layers = [area]
    if bands is not None:
        layers.insert(0, bands.encode(
            x="start:Q", x2="end:Q", color=tier_colour,
            opacity=alt.condition(pick, alt.value(0.6), alt.value(0.25)),
            tooltip=[alt.Tooltip("label:N", title="Clip")]).add_params(pick))
    return alt.layer(*layers).properties(height=130).configure_view(stroke=None).configure(background="transparent")


def why_chart(m) -> alt.Chart | None:
    rows = [{"signal": SIGNAL_NAMES.get(k, k), "score": round(v)} for k, v in m.method_scores.items() if v > 0]
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, color="#7F77DD").encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 100]), axis=None),
        y=alt.Y("signal:N", sort="-x", title=None, axis=alt.Axis(labelLimit=120)),
        tooltip=["signal", "score"],
    ).properties(height=max(48, 30 * len(df))).configure_view(stroke=None).configure(background="transparent")


st.session_state.setdefault("report_path", None)
st.session_state.setdefault("zip_path", None)
st.session_state.setdefault("focus_clip", None)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    with st.expander("📁 Folders", expanded=False):
        watch_folder = Path(st.text_input("Input folder", value=str(DEFAULT_IN)))
        output_folder = Path(st.text_input("Output folder", value=str(DEFAULT_OUT)))
    st.markdown("**Analysis**")
    mode = st.selectbox("Mode", ["fast", "balanced", "full"], index=1,
                        help="fast: audio, motion, scene cuts. balanced: + AI judge and face emotion. "
                             "full: + silence, objects, a larger Whisper model and a denser AI read.")
    profile = st.selectbox("Content type", ["auto", *[p.value for p in ContentProfile]],
                           help="gaming also enables object detection")
    language = st.selectbox("Spoken language", list(LANGUAGES), format_func=LANGUAGES.get,
                            help="Auto-detect works for most videos. Pick the language if a video starts with "
                                 "music or another language, so captions and titles come out right.")
    use_gpu = st.toggle("Use NVIDIA GPU", value=True)
    use_face = st.toggle("Face emotion", value=True, disabled=mode == "fast",
                         help="Slowest detector. Turn off for faster runs when faces don't matter.")
    use_ai = st.toggle("🤖 AI judge (local LLM)", value=True, disabled=mode == "fast",
                       help="A local model (Ollama) reads the transcript, rates each part as a standalone clip "
                            "and writes titles + hashtags. Falls back to keyword detectors without Ollama.")
    ai_model = st.text_input("AI model", value="qwen2.5:3b", disabled=not use_ai or mode == "fast")
    if use_ai and mode != "fast":
        ready, msg = ollama_status(ai_model)
        (st.success if ready else st.warning)(f"Ollama ready ({ai_model})" if ready else msg, icon="🤖")
    st.markdown("**Clips**")
    max_clip = st.slider("Maximum clip length (s)", 10, 300, 60, 5)
    max_moments = st.slider("Maximum clips per video", 1, 50, 20)
    auto_count = st.toggle("Fewer clips for shorter videos", value=True,
                           help="About one clip per 3.5 minutes of video (at least 3), up to the maximum above. "
                                "Turn off to always get the maximum.")
    captions = st.radio("Captions", list(CAPTION_MODES), index=2,
                        help="Burned-in: bold captions with the spoken word highlighted (.srt written too).")
    vertical = st.toggle("Vertical clips (TikTok / Reels / Shorts)", value=True)
    aspect = st.segmented_control("Format", ["9:16", "4:5", "1:1"], default="9:16", disabled=not vertical) or "9:16"
    tracking = st.toggle("Follow the speaker", value=True, disabled=not vertical)
    burn_title = st.toggle("AI title on the video", value=False,
                           help="Puts the AI title in a box at the top of each clip. AI titles can be wrong, "
                                "so check them; you can set your own per clip in the Studio.")
    credit_line = st.text_input("Credit line (optional)", placeholder="Source: Channel, CC BY 4.0",
                                help="Small text at the bottom of every clip, e.g. the credit "
                                     "Creative Commons videos require.")

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    if not (ffmpeg.exists() or shutil.which(str(ffmpeg))):
        st.error("FFmpeg not found. Install it or set FFMPEG_PATH / FFPROBE_PATH.")


def build_config() -> DetectionConfig:
    add_captions, srt_only = CAPTION_MODES[captions]
    return DetectionConfig(
        watch_folder=watch_folder, output_folder=output_folder, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe,
        processing_mode=mode, use_gpu=use_gpu, use_face_emotion=use_face,
        use_llm_judge=use_ai, llm_model=ai_model,
        whisper_language=None if language == "auto" else language,
        content_profile=None if profile == "auto" else ContentProfile(profile),
        max_clip_duration=float(max_clip), max_moments=max_moments, auto_clip_count=auto_count,
        add_captions=add_captions, caption_export_srt=srt_only,
        vertical_export=vertical, vertical_aspect=aspect, vertical_tracking=tracking,
        burn_title=burn_title, credit_line=credit_line.strip(),
    )


# ==================== HEADER ====================
st.markdown("## 🔥 Viral Moment Detector")
st.markdown('<div class="vm-muted">Finds the best moments in long videos and turns them into '
            'ready-to-post clips</div>', unsafe_allow_html=True)
reports = list_reports(output_folder)
VIEWS = ["📹 Analyze", "🎬 Results", "🎛️ Studio", "📊 Summary"]
st.session_state.setdefault("view", VIEWS[0])
view = st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or VIEWS[0]

# ==================== ANALYZE ====================
if view == VIEWS[0]:
    videos = find_videos(watch_folder, output_folder) if watch_folder.exists() else []
    if not videos and not reports and not job_manager().snapshot():
        st.markdown("""
<div style="text-align:center;padding:2.2rem 1rem 1rem">
  <div style="font-size:42px">🎬</div>
  <h3 style="margin:.3rem 0">Drop a video to start</h3>
  <div class="vm-muted">Upload a podcast, interview or stream below. The AI finds the best moments,<br>
  cuts vertical clips with captions and writes titles. Everything runs on your PC.</div>
  <div style="margin-top:1rem" class="vm-muted">
    ① Upload &nbsp;→&nbsp; ② Analyze &nbsp;→&nbsp; ③ Review and download</div>
</div>""", unsafe_allow_html=True)

    uploads = st.file_uploader("Upload videos", type=[e.lstrip(".") for e in VIDEO_EXTENSIONS],
                               accept_multiple_files=True, label_visibility="collapsed")
    if uploads:
        saved = save_uploads(uploads, watch_folder)
        st.session_state.selected_video = saved[-1]
        videos = find_videos(watch_folder, output_folder)

    video = None
    if videos:
        names = [v.name for v in videos]
        wanted = st.session_state.get("selected_video")
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        video = left.selectbox(f"Video (from {watch_folder.name or watch_folder})", videos,
                               format_func=lambda p: p.name, help=str(watch_folder),
                               index=names.index(wanted) if wanted in names else 0)
        if right.button("🚀 Analyze", type="primary", width="stretch"):
            job = job_manager().submit(video, build_config())
            st.toast(f"Queued {video.name}. You can keep using the app while it runs.")

    @st.fragment(run_every=2)
    def jobs_panel():
        jobs = job_manager().snapshot()
        if not jobs:
            return
        st.markdown("#### Jobs")
        for job in reversed(jobs):
            with st.container(border=True):
                left, right = st.columns([5, 1], vertical_alignment="center")
                left.markdown(f"**{job.video.name}** <span class='vm-muted'>· {job.config.processing_mode} · "
                              f"{job.elapsed:.0f}s</span>", unsafe_allow_html=True)
                left.markdown(step_tracker(job.progress, job.status == FAILED), unsafe_allow_html=True)
                if job.active:
                    left.progress(job.progress, text=job.message)
                elif job.status == DONE:
                    left.success(f"{job.message} in {job.elapsed:.0f}s", icon="✅")
                    if right.button("Open", key=f"open_{job.id}", type="primary", width="stretch"):
                        st.session_state.report_path = str(job.report_path)
                        st.session_state.zip_path = st.session_state.focus_clip = None
                        st.rerun(scope="app")
                elif job.status == FAILED:
                    left.error(job.error)
                    with left.expander("Log"):
                        st.code("\n".join(job.log[-30:]))
        if any(not j.active for j in jobs) and st.button("Clear finished jobs"):
            job_manager().clear_finished()
            st.rerun(scope="fragment")

    jobs_panel()

# ==================== RESULTS / STUDIO ====================
selected_report = None
if view != VIEWS[0]:
    if not reports:
        st.markdown("""<div style="text-align:center;padding:2.5rem 1rem">
  <div style="font-size:40px">🎞️</div><h3 style="margin:.3rem 0">Your clips will appear here</h3>
  <div class="vm-muted">Analyze a video first. Every past analysis in your output folder shows up
  here, so you can come back to review or edit it any time.</div></div>""", unsafe_allow_html=True)
    else:
        paths = [str(p) for p in reports]
        wanted = st.session_state.report_path
        selected_report = Path(st.selectbox(
            "Analysis", paths, index=paths.index(wanted) if wanted in paths else 0,
            format_func=lambda p: f"{Path(p).parent.name}  ·  "
                                  f"{datetime.fromtimestamp(Path(p).stat().st_mtime):%Y-%m-%d %H:%M}"))
        if str(selected_report) != st.session_state.report_path:
            st.session_state.report_path = str(selected_report)
            st.session_state.zip_path = st.session_state.focus_clip = None
        result = cached_report(str(selected_report), selected_report.stat().st_mtime)
        clip_dir = selected_report.parent
        if view == VIEWS[1]:
            store = ReviewStore(clip_dir)
            moments = result.moments

            if not moments:
                st.info("No standout moments: nothing in this video rose clearly above its baseline. "
                        "That usually means it is uniformly calm.", icon="🌙")
            else:
                counts = store.counts([Path(m.clip_path).name for m in moments if m.clip_path])
                k = st.columns(4)
                k[0].metric("Clips", len(moments))
                k[1].metric("Tier A", sum(1 for m in moments if m.tier.value == "A"))
                k[2].metric("Kept", f"{counts[KEEP]} / {len(moments)}")
                k[3].metric("Processed in", f"{result.elapsed_sec / 60:.1f} min" if result.elapsed_sec >= 60
                            else f"{result.elapsed_sec:.0f}s")

                chart = timeline_chart(result)
                if chart is not None:
                    st.markdown(f'<div class="vm-muted">Virality timeline · {result.video_path.name} · '
                                f'click a clip to focus it, double-click to reset</div>', unsafe_allow_html=True)
                    event = st.altair_chart(chart, width="stretch", on_select="rerun", key="timeline")
                    picked = (event.selection.get("clip_pick") or []) if event else []
                    if picked and "clip" in picked[0]:
                        st.session_state.focus_clip = int(picked[0]["clip"])

                bar = st.columns([4, 2, 2, 3], vertical_alignment="center")
                show = bar[0].segmented_control("Show", ["All", "To review", "Kept", "Not rejected"],
                                                default="All", label_visibility="collapsed") or "All"
                zip_kept = bar[1].button("📦 ZIP kept", disabled=counts[KEEP] == 0, width="stretch")
                zip_all = bar[2].button("📦 ZIP all but rejected", width="stretch")
                if zip_kept or zip_all:
                    zip_path = clip_dir / f"{result.video_path.stem}_{'kept' if zip_kept else 'clips'}.zip"
                    with st.spinner("Packing clips..."):
                        n = build_zip(moments, store, zip_path, only_kept=zip_kept)
                    st.session_state.zip_path = (str(zip_path), n)
                if st.session_state.zip_path and Path(st.session_state.zip_path[0]).exists():
                    zp, n = st.session_state.zip_path
                    with open(zp, "rb") as fh:
                        bar[3].download_button(f"⬇️ {Path(zp).name} ({n} clips, {Path(zp).stat().st_size / 1e6:.0f} MB)",
                                               fh, file_name=Path(zp).name, mime="application/zip",
                                               width="stretch")

                focus = st.session_state.focus_clip
                if focus is not None and focus < len(moments):
                    c1, c2 = st.columns([5, 1], vertical_alignment="center")
                    c1.markdown(f"Showing clip **#{focus + 1}** from the timeline")
                    if c2.button("Show all clips", width="stretch"):
                        st.session_state.focus_clip = None
                        st.rerun()

                visible = []
                for i, m in enumerate(moments):
                    name = Path(m.clip_path).name if m.clip_path else f"moment_{i}"
                    status = store.get(name)
                    if focus is not None and i != focus:
                        continue
                    if ((show == "To review" and status != UNDECIDED) or (show == "Kept" and status != KEEP)
                            or (show == "Not rejected" and status == REJECT)):
                        continue
                    visible.append((i, m, name, status))
                if not visible:
                    st.caption("No clips match this filter.")

                for row_start in range(0, len(visible), 3):
                    cols = st.columns(3)
                    for col, (i, m, name, status) in zip(cols, visible[row_start:row_start + 3]):
                        with col.container(border=True):
                            c_start = m.clip_start if m.clip_start is not None else m.start_time
                            c_end = m.clip_end if m.clip_end is not None else m.end_time
                            has_vertical = m.vertical_path and Path(m.vertical_path).exists()
                            preview = m.vertical_path if has_vertical else m.clip_path
                            if preview and Path(preview).exists():
                                st.video(preview)
                            else:
                                st.caption("Clip file missing; see viral_detector.log.")
                            state = {KEEP: "✅ Kept", REJECT: "❌ Rejected"}.get(status, "")
                            st.markdown(f"{badge(m.tier.value, m.combined_score, m.manual)} "
                                        f"<span class='vm-muted'>&nbsp;#{i + 1} · {fmt_time(c_start)} · "
                                        f"{c_end - c_start:.0f}s &nbsp;{state}</span>", unsafe_allow_html=True)
                            st.markdown(f"**{m.ai_title or f'Moment at {fmt_time(c_start)}'}**")
                            if m.ai_hashtags:
                                st.markdown(chips(m.ai_hashtags), unsafe_allow_html=True)
                            if m.clip_path:
                                b1, b2 = st.columns(2)
                                b1.button("✅ Keep" if status != KEEP else "✅ Kept", key=f"keep_{clip_dir}_{name}",
                                          type="primary" if status == KEEP else "secondary", width="stretch",
                                          on_click=set_review, args=(clip_dir, name, KEEP))
                                b2.button("❌ Reject" if status != REJECT else "❌ Rejected",
                                          key=f"rej_{clip_dir}_{name}", width="stretch",
                                          on_click=set_review, args=(clip_dir, name, REJECT))
                                st.button("🎛️ Edit in Studio", key=f"studio_{clip_dir}_{name}", width="stretch",
                                          on_click=open_studio, args=(i,))
                            with st.expander("Details and captions"):
                                if m.ai_reason:
                                    st.markdown(f"🤖 {m.ai_reason}")
                                chart = why_chart(m)
                                if chart is not None:
                                    st.markdown('<div class="vm-muted">Why this clip</div>', unsafe_allow_html=True)
                                    st.altair_chart(chart, width="stretch")
                                if m.ai_title:
                                    st.code(f"{m.ai_title}\n\n{' '.join(m.ai_hashtags)}".strip(), language=None,
                                            wrap_lines=True)
                                if m.vertical_path and m.clip_path and Path(m.clip_path).exists():
                                    st.markdown('<div class="vm-muted">Wide version</div>', unsafe_allow_html=True)
                                    st.video(m.clip_path)
                                if m.srt_path and Path(m.srt_path).exists():
                                    st.markdown('<div class="vm-muted">Captions</div>', unsafe_allow_html=True)
                                    for ts, text in parse_srt(Path(m.srt_path).read_text(encoding="utf-8")):
                                        st.markdown(f"`{ts[3:8]}` {text}")

        if view == VIEWS[2]:
            render_studio(result, selected_report, build_config)

# ==================== SUMMARY ====================
if view == VIEWS[3]:
    if selected_report is None:
        st.info("Summaries appear here after your first analysis.", icon="📊")
    else:
        result = cached_report(str(selected_report), selected_report.stat().st_mtime)
        s = result.summary()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clips", s["clips_created"])
        c2.metric("Failed", s["failed_clips"])
        c3.metric("Tiers A / B / C", f"{s['tiers']['A']} / {s['tiers']['B']} / {s['tiers']['C']}")
        c4.metric("Time", f"{s['processing_time_sec']:.0f}s")
        if s["detector_times_sec"]:
            st.markdown("**Time per detector (s)**")
            st.bar_chart(s["detector_times_sec"], horizontal=True, color="#7F77DD")
        if s["detector_errors"]:
            for name, err in s["detector_errors"].items():
                st.error(f"**{name}**: {err}")
        else:
            st.success("All detectors ran successfully.")
        st.download_button("Download summary JSON", json.dumps(s, indent=2), "summary.json", "application/json")
