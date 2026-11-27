"""Streamlit dashboard.  Run with:  streamlit run app/streamlit_app.py"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

from viral_detector import ContentProfile, DetectionConfig, configure_logging
from viral_detector.cli import find_tool
from viral_detector.clipping.captions import parse_srt
from viral_detector.clipping.cutter import VideoCutter
from viral_detector.jobs import DONE, FAILED, JobManager
from viral_detector.llm.ollama import OllamaClient
from viral_detector.media.discovery import VIDEO_EXTENSIONS, find_videos
from viral_detector.pipeline import list_reports, load_report
from viral_detector.review import KEEP, REJECT, UNDECIDED, ReviewStore, build_zip

configure_logging()

DEFAULT_IN = Path.home() / "Videos" / "viral_in"
DEFAULT_OUT = Path.home() / "Videos" / "viral_out"
REVIEW_LABELS = {UNDECIDED: "⏳ Undecided", KEEP: "✅ Keep", REJECT: "❌ Reject"}
CAPTION_MODES = {"Off": (False, True), ".srt file": (True, True), "Burned-in (styled)": (True, False)}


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


@st.cache_data(show_spinner=False, max_entries=200)
def thumbnail(video_path: str, t: float):
    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, frame = cap.read()
    finally:
        cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def save_review(clip_dir: Path, clip_name: str, widget_key: str) -> None:
    """on_change callback: only runs when the user actually clicks a review option."""
    ReviewStore(clip_dir).set(clip_name, st.session_state[widget_key])
    st.session_state.zip_path = None   # the previous ZIP no longer matches the selection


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


def fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Viral Moment Detector", layout="wide", page_icon="🔥")
st.markdown("""
<style>
.hero { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 1.5rem; border-radius: 1rem;
        text-align: center; margin-bottom: 1.25rem; border: 1px solid #334155; }
.hero h1 { color: #f1f5f9 !important; margin: 0; font-size: 2rem; }
.hero p { color: #cbd5e1 !important; margin: 0.4rem 0 0; }
</style>
<div class="hero">
  <h1>🔥 Viral Moment Detector</h1>
  <p>Finds the most engaging moments in long videos and cuts them into ready-to-post clips</p>
</div>
""", unsafe_allow_html=True)

st.session_state.setdefault("report_path", None)
st.session_state.setdefault("zip_path", None)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Settings")
    watch_folder = Path(st.text_input("Input folder", value=str(DEFAULT_IN)))
    output_folder = Path(st.text_input("Output folder", value=str(DEFAULT_OUT)))
    mode = st.selectbox("Mode", ["fast", "balanced", "full"], index=1,
                        help="fast: audio, motion, scene cuts. balanced: + AI judge and face emotion. "
                             "full: + silence, objects, a larger Whisper model and a denser AI read.")
    profile = st.selectbox("Content type", ["auto", *[p.value for p in ContentProfile]],
                           help="gaming also enables object detection")
    use_gpu = st.checkbox("Use NVIDIA GPU", value=True)
    use_face = st.checkbox("Face emotion", value=True, disabled=mode == "fast",
                           help="Slowest detector. Turn off for faster runs on content where faces don't matter.")
    use_ai = st.checkbox("🤖 AI judge (local LLM)", value=True, disabled=mode == "fast",
                         help="A local model (Ollama) reads the transcript, rates each part as a standalone clip "
                              "and writes titles + hashtags. Falls back to keyword detectors without Ollama.")
    ai_model = st.text_input("AI model", value="qwen2.5:3b", disabled=not use_ai or mode == "fast")
    if use_ai and mode != "fast":
        ready, msg = ollama_status(ai_model)
        (st.success if ready else st.warning)(f"Ollama ready ({ai_model})" if ready else msg, icon="🤖")
    with st.expander("Clips", expanded=True):
        max_clip = st.slider("Maximum clip length (s)", 10, 300, 60, 5)
        max_moments = st.slider("Maximum clips per video", 1, 50, 10)
        captions = st.radio("Captions", list(CAPTION_MODES), index=2,
                            help="Burned-in: bold TikTok-style captions with the spoken word highlighted "
                                 "(an .srt file is written too).")
        vertical = st.checkbox("Also export vertical clips (TikTok / Reels / Shorts)", value=True)
        aspect = st.radio("Format", ["9:16", "4:5", "1:1"], horizontal=True, disabled=not vertical)
        tracking = st.checkbox("Follow the speaker", value=True, disabled=not vertical)

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    if not (ffmpeg.exists() or shutil.which(str(ffmpeg))):
        st.error("FFmpeg not found. Install it or set FFMPEG_PATH / FFPROBE_PATH.")


def build_config() -> DetectionConfig:
    add_captions, srt_only = CAPTION_MODES[captions]
    return DetectionConfig(
        watch_folder=watch_folder, output_folder=output_folder, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe,
        processing_mode=mode, use_gpu=use_gpu, use_face_emotion=use_face,
        use_llm_judge=use_ai, llm_model=ai_model,
        content_profile=None if profile == "auto" else ContentProfile(profile),
        max_clip_duration=float(max_clip), max_moments=max_moments,
        add_captions=add_captions, caption_export_srt=srt_only,
        vertical_export=vertical, vertical_aspect=aspect, vertical_tracking=tracking,
    )


tab_run, tab_results, tab_summary = st.tabs(["📹 Analyze", "🎬 Results", "📊 Summary"])

# ==================== ANALYZE ====================
with tab_run:
    uploads = st.file_uploader("Upload videos", type=[e.lstrip(".") for e in VIDEO_EXTENSIONS],
                               accept_multiple_files=True,
                               help=f"Uploaded files are saved to the input folder ({watch_folder}).")
    if uploads:
        saved = save_uploads(uploads, watch_folder)
        st.session_state.selected_video = saved[-1]
        st.caption(f"Saved to {watch_folder}: " + ", ".join(saved))

    video = None
    if not watch_folder.exists():
        st.info(f"Upload a video above, or create the input folder: {watch_folder}")
        if st.button("Create folder"):
            watch_folder.mkdir(parents=True, exist_ok=True)
            st.rerun()
    else:
        videos = find_videos(watch_folder, output_folder)
        if videos:
            names = [v.name for v in videos]
            wanted = st.session_state.get("selected_video")
            video = st.selectbox("Video", videos, format_func=lambda p: p.name,
                                 index=names.index(wanted) if wanted in names else 0)
        else:
            st.info(f"Upload a video above, or put one (.mp4, .mov, .mkv, .avi, .webm) in {watch_folder}")

    if st.button("🚀 Analyze in background", type="primary", disabled=video is None):
        job = job_manager().submit(video, build_config())
        st.toast(f"Queued {video.name} (job {job.id}). You can keep using the app.")

    @st.fragment(run_every=2)
    def jobs_panel():
        jobs = job_manager().snapshot()
        if not jobs:
            st.caption("No jobs yet. Analysis runs in the background, so the page stays usable.")
            return
        st.markdown("**Jobs**")
        for job in reversed(jobs):
            with st.container(border=True):
                left, right = st.columns([5, 1])
                left.markdown(f"**{job.video.name}** · {job.config.processing_mode} · job {job.id}")
                if job.active:
                    left.progress(job.progress, text=f"{job.message} ({job.elapsed:.0f}s)")
                elif job.status == DONE:
                    left.success(f"{job.message} in {job.elapsed:.0f}s")
                    if right.button("Open", key=f"open_{job.id}", type="primary"):
                        st.session_state.report_path = str(job.report_path)
                        st.session_state.zip_path = None
                        st.rerun(scope="app")
                elif job.status == FAILED:
                    left.error(job.error)
                    with left.expander("Log"):
                        st.code("\n".join(job.log[-30:]))
        if any(not j.active for j in jobs) and st.button("Clear finished jobs"):
            job_manager().clear_finished()
            st.rerun(scope="fragment")

    jobs_panel()

# ==================== RESULTS ====================
reports = list_reports(output_folder)
selected_report = None
with tab_results:
    if not reports:
        st.info(f"No results in {output_folder} yet. Analyze a video first.")
    else:
        paths = [str(p) for p in reports]
        wanted = st.session_state.report_path
        idx = paths.index(wanted) if wanted in paths else 0
        selected_report = Path(st.selectbox(
            "Results", paths, index=idx,
            format_func=lambda p: f"{Path(p).parent.name}  ·  "
                                  f"{datetime.fromtimestamp(Path(p).stat().st_mtime):%Y-%m-%d %H:%M}"))
        if str(selected_report) != st.session_state.report_path:
            st.session_state.report_path, st.session_state.zip_path = str(selected_report), None
        result = cached_report(str(selected_report), selected_report.stat().st_mtime)
        clip_dir = selected_report.parent

        if not result.moments:
            st.warning("No standout moments: nothing in this video rose clearly above its baseline. "
                       "That usually means it is uniformly calm.")
        else:
            store = ReviewStore(clip_dir)
            counts = store.counts([Path(m.clip_path).name for m in result.moments if m.clip_path])
            top = st.columns([3, 2, 2, 2])
            top[0].caption(f"**{result.video_path.name}** · {len(result.moments)} moments · {clip_dir}")
            top[1].metric("✅ Kept", counts[KEEP])
            top[2].metric("❌ Rejected", counts[REJECT])
            top[3].metric("⏳ To review", counts[UNDECIDED])
            show = st.radio("Show", ["All", "Hide rejected", "Kept only"], horizontal=True,
                            label_visibility="collapsed")

            z1, z2, z3 = st.columns([2, 2, 3])
            zip_kept = z1.button("📦 ZIP kept clips", disabled=counts[KEEP] == 0)
            zip_all = z2.button("📦 ZIP all except rejected")
            if zip_kept or zip_all:
                zip_path = clip_dir / f"{result.video_path.stem}_{'kept' if zip_kept else 'clips'}.zip"
                with st.spinner("Packing clips..."):
                    n = build_zip(result.moments, store, zip_path, only_kept=zip_kept)
                st.session_state.zip_path = (str(zip_path), n)
            if st.session_state.zip_path:
                zip_path, n = st.session_state.zip_path
                if Path(zip_path).exists():
                    size_mb = Path(zip_path).stat().st_size / 1e6
                    with open(zip_path, "rb") as fh:
                        z3.download_button(f"⬇️ Download {Path(zip_path).name} ({n} clips, {size_mb:.0f} MB)",
                                           fh, file_name=Path(zip_path).name, mime="application/zip")
            st.divider()

            for i, m in enumerate(result.moments):
                name = Path(m.clip_path).name if m.clip_path else f"moment_{i}"
                status_now = store.get(name)
                if (show == "Hide rejected" and status_now == REJECT) or (show == "Kept only" and status_now != KEEP):
                    continue
                label = m.ai_title or f"{fmt_time(m.start_time)}–{fmt_time(m.end_time)}"
                title = (f"{REVIEW_LABELS[status_now].split()[0]} #{i + 1} · Tier {m.tier.value} · "
                         f"{m.combined_score:.0f} · {label}")
                with st.expander(title, expanded=i == 0 and status_now == UNDECIDED):
                    left, right = st.columns([1, 2])
                    with left:
                        img = thumbnail(str(result.video_path), m.peak_time)
                        if img is not None:
                            st.image(img, caption=f"peak at {fmt_time(m.peak_time)}", width=260)
                    with right:
                        if m.ai_title:
                            st.markdown(f"#### {m.ai_title}")
                            st.code(f"{m.ai_title}\n\n{' '.join(m.ai_hashtags)}".strip(), language=None)
                        if m.ai_reason:
                            st.markdown(f"🤖 **{m.ai_reason}**")
                        others = [e for e in m.explanations if not e.startswith("AI: ")]
                        if others:
                            st.markdown("💡 " + " · ".join(others))
                        st.progress(min(m.combined_score, 100) / 100, text=f"Score {m.combined_score:.1f}")
                        if m.clip_path:
                            key = f"review_{clip_dir}_{name}"
                            # The file on disk is the source of truth: re-sync the widget from it on every
                            # run and write only from the on_change callback (a real click).
                            st.session_state[key] = status_now
                            st.radio("Review", list(REVIEW_LABELS), format_func=REVIEW_LABELS.get,
                                     horizontal=True, key=key, on_change=save_review, args=(clip_dir, name, key))

                    if m.clip_path and Path(m.clip_path).exists():
                        if m.vertical_path and Path(m.vertical_path).exists():
                            wide, tall = st.columns([16, 6])
                            wide.video(m.clip_path)
                            tall.video(m.vertical_path)
                        else:
                            st.video(m.clip_path)

                        with st.expander("✂️ Adjust start / end"):
                            c_start = m.clip_start if m.clip_start is not None else m.start_time
                            c_end = m.clip_end if m.clip_end is not None else m.end_time
                            a, b, c = st.columns([2, 2, 2])
                            new_start = a.number_input("Start (s)", min_value=0.0, value=float(c_start), step=0.5,
                                                       key=f"start_{clip_dir}_{name}")
                            new_end = b.number_input("End (s)", min_value=0.5, value=float(c_end), step=0.5,
                                                     key=f"end_{clip_dir}_{name}")
                            c.caption(f"Now {fmt_time(c_start)}–{fmt_time(c_end)} ({c_end - c_start:.1f}s)")
                            if c.button("Re-cut clip", key=f"recut_{clip_dir}_{name}",
                                        disabled=(new_start, new_end) == (c_start, c_end)):
                                with st.spinner("Re-cutting (wide, vertical and captions)..."):
                                    try:
                                        ok = VideoCutter(build_config()).recut(result.video_path, m, new_start,
                                                                                new_end, result.transcript)
                                    except ValueError as e:
                                        ok = False
                                        st.error(str(e))
                                if ok:
                                    result.write_report(selected_report)
                                    st.session_state.zip_path = None
                                    st.rerun()
                                else:
                                    st.error("Re-cut failed; see viral_detector.log.")

                        if m.srt_path and Path(m.srt_path).exists():
                            with st.expander("📝 Captions"):
                                for ts, text in parse_srt(Path(m.srt_path).read_text(encoding="utf-8")):
                                    st.markdown(f"`{ts[:8]}` {text}")
                    else:
                        st.caption("Clip was not created; see viral_detector.log for the FFmpeg error.")

# ==================== SUMMARY ====================
with tab_summary:
    if selected_report is None:
        st.info("No analysis yet.")
    else:
        result = cached_report(str(selected_report), selected_report.stat().st_mtime)
        s = result.summary()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clips", s["clips_created"])
        c2.metric("Failed", s["failed_clips"])
        c3.metric("Tiers A / B / C", f"{s['tiers']['A']} / {s['tiers']['B']} / {s['tiers']['C']}")
        c4.metric("Time", f"{s['processing_time_sec']:.0f}s")
        if s["detector_times_sec"]:
            st.markdown("**Detector time (s)**")
            st.bar_chart(s["detector_times_sec"], horizontal=True)
        if s["detector_errors"]:
            for name, err in s["detector_errors"].items():
                st.error(f"**{name}**: {err}")
        else:
            st.success("All detectors ran successfully.")
        st.download_button("Download summary JSON", json.dumps(s, indent=2), "summary.json", "application/json")
