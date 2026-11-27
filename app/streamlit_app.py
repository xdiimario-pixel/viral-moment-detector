"""Streamlit dashboard.  Run with:  streamlit run app/streamlit_app.py"""
import json
import shutil
import traceback
from pathlib import Path

import cv2
import streamlit as st

from viral_detector import ContentProfile, DetectionConfig, ViralPipeline, configure_logging
from viral_detector.cli import find_tool
from viral_detector.clipping.captions import parse_srt
from viral_detector.llm.ollama import OllamaClient
from viral_detector.media.discovery import VIDEO_EXTENSIONS, find_videos
from viral_detector.review import KEEP, REJECT, UNDECIDED, ReviewStore, build_zip

configure_logging()

DEFAULT_IN = Path.home() / "Videos" / "viral_in"
DEFAULT_OUT = Path.home() / "Videos" / "viral_out"
REVIEW_LABELS = {UNDECIDED: "⏳ Undecided", KEEP: "✅ Keep", REJECT: "❌ Reject"}


@st.cache_resource(show_spinner="Loading models...", max_entries=2,
                   hash_funcs={DetectionConfig: lambda c: repr(c)})
def get_pipeline(config: DetectionConfig) -> ViralPipeline:
    """Models stay loaded between runs with the same settings."""
    return ViralPipeline(config)


@st.cache_data(show_spinner=False, max_entries=200)
def thumbnail(video_path: str, t: float):
    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, frame = cap.read()
    finally:
        cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status(model: str) -> tuple[bool, str]:
    return OllamaClient().check_ready(model)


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


st.set_page_config(page_title="Viral Moment Detector", layout="wide", page_icon="🔥")
st.markdown("""
<style>
.hero { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 1.75rem; border-radius: 1rem;
        text-align: center; margin-bottom: 1.5rem; border: 1px solid #334155; }
.hero h1 { color: #f1f5f9 !important; margin: 0; font-size: 2.1rem; }
.hero p { color: #cbd5e1 !important; margin: 0.4rem 0 0; }
</style>
<div class="hero">
  <h1>🔥 Viral Moment Detector</h1>
  <p>Finds the most engaging moments in long videos and cuts them into ready-to-post clips</p>
</div>
""", unsafe_allow_html=True)

st.session_state.setdefault("result", None)
st.session_state.setdefault("zip_path", None)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Settings")
    watch_folder = Path(st.text_input("Input folder", value=str(DEFAULT_IN)))
    output_folder = Path(st.text_input("Output folder", value=str(DEFAULT_OUT)))
    mode = st.selectbox("Mode", ["fast", "balanced"], index=1,
                        help="fast: audio, motion and scene cuts only. balanced: adds speech and face emotion.")
    profile = st.selectbox("Content type", ["auto", *[p.value for p in ContentProfile]],
                           help="gaming also enables object detection")
    use_gpu = st.checkbox("Use NVIDIA GPU", value=False)
    use_face = st.checkbox("Face emotion", value=True, disabled=mode == "fast",
                           help="Slowest detector. Turn off for faster runs on content where faces don't matter.")
    use_ai = st.checkbox("🤖 AI judge (local LLM)", value=True, disabled=mode == "fast",
                         help="A local model (Ollama) reads the transcript and rates each part as a standalone "
                              "clip. Replaces the keyword detectors; falls back to them if Ollama isn't running.")
    ai_model = st.text_input("AI model", value="qwen2.5:3b", disabled=not use_ai or mode == "fast")
    if use_ai and mode != "fast":
        ready, msg = ollama_status(ai_model)
        (st.success if ready else st.warning)(msg if not ready else f"Ollama ready ({ai_model})", icon="🤖")
    with st.expander("Clips"):
        max_clip = st.slider("Maximum clip length (s)", 10, 300, 60, 5)
        max_moments = st.slider("Maximum clips per video", 1, 50, 10)
        captions = st.checkbox("Write .srt captions", value=False)
        vertical = st.checkbox("Also export vertical clips (TikTok / Reels / Shorts)", value=True)
        aspect = st.radio("Format", ["9:16", "4:5", "1:1"], horizontal=True, disabled=not vertical)
        tracking = st.checkbox("Follow the speaker", value=True, disabled=not vertical)

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    if not (ffmpeg.exists() or shutil.which(str(ffmpeg))):
        st.error("FFmpeg not found. Install it or set FFMPEG_PATH / FFPROBE_PATH.")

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

    if st.button("🚀 Analyze", type="primary", disabled=video is None):
        config = DetectionConfig(
            watch_folder=watch_folder, output_folder=output_folder, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe,
            processing_mode=mode, use_gpu=use_gpu, use_face_emotion=use_face,
            use_llm_judge=use_ai, llm_model=ai_model,
            content_profile=None if profile == "auto" else ContentProfile(profile),
            max_clip_duration=float(max_clip), max_moments=max_moments,
            add_captions=captions, caption_export_srt=True, vertical_export=vertical,
            vertical_aspect=aspect, vertical_tracking=tracking,
        )
        progress = st.progress(0.0, text="Starting...")
        with st.status(f"Processing {video.name}...", expanded=True) as status:
            def on_progress(frac: float, msg: str):
                progress.progress(frac, text=msg)
                status.write(msg)
            try:
                result = get_pipeline(config).process(video, progress=on_progress)
                for name, err in result.detector_errors.items():
                    status.write(f"⚠️ {name}: {err}")
                st.session_state.result = result
                st.session_state.zip_path = None
                status.update(label=f"Done: {result.clips_created} clips", state="complete", expanded=False)
                st.success("Finished. Open the **Results** tab to review and download clips.")
            except Exception as e:
                status.update(label="Failed", state="error")
                st.error(f"{type(e).__name__}: {e}")
                st.code(traceback.format_exc())

# ==================== RESULTS ====================
with tab_results:
    result = st.session_state.result
    if result is None:
        st.info("No results yet.")
    elif not result.moments:
        st.warning("No standout moments: nothing in this video rose clearly above its baseline "
                   "(no loudness surges, fast motion, strong emotion or striking statements). "
                   "That usually means the video is uniformly calm; try balanced mode if you used fast.")
    else:
        clip_dir = output_folder / result.video_path.stem
        store = ReviewStore(clip_dir)
        clips = [m for m in result.moments if m.clip_path]
        counts = store.counts([Path(m.clip_path).name for m in clips])

        top = st.columns([3, 2, 2, 2])
        top[0].caption(f"**{result.video_path.name}** · {len(result.moments)} moments · {clip_dir}")
        top[1].metric("✅ Kept", counts[KEEP])
        top[2].metric("❌ Rejected", counts[REJECT])
        top[3].metric("⏳ To review", counts[UNDECIDED])

        show = st.radio("Show", ["All", "Hide rejected", "Kept only"], horizontal=True, label_visibility="collapsed")

        # ---- ZIP download ----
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
            title = (f"{REVIEW_LABELS[status_now].split()[0]} #{i + 1} · Tier {m.tier.value} · "
                     f"score {m.combined_score:.1f} · {m.start_time:.1f}s–{m.end_time:.1f}s")
            with st.expander(title, expanded=i == 0 and status_now == UNDECIDED):
                left, right = st.columns([1, 2])
                with left:
                    img = thumbnail(str(result.video_path), m.peak_time)
                    if img is not None:
                        st.image(img, caption=f"peak at {m.peak_time:.1f}s", width=260)
                with right:
                    st.progress(min(m.combined_score, 100) / 100, text=f"Score {m.combined_score:.1f}")
                    if m.ai_reason:
                        st.markdown(f"🤖 **{m.ai_reason}**")
                    others = [e for e in m.explanations if not e.startswith("AI: ")]
                    if others:
                        st.markdown("💡 " + " · ".join(others))
                    if m.method_scores:
                        st.caption("Signals: " + " · ".join(
                            f"{k} {v:.0f}" for k, v in sorted(m.method_scores.items(), key=lambda x: -x[1])))
                    if m.clip_path:
                        key = f"review_{clip_dir}_{name}"
                        # The file on disk is the source of truth. Re-sync the widget from it on every
                        # run, and write only from the on_change callback (a real click). Comparing the
                        # widget's remembered value to the file instead would overwrite saved decisions
                        # whenever they disagree (new tab, different output folder).
                        st.session_state[key] = status_now
                        st.radio("Review", list(REVIEW_LABELS), format_func=REVIEW_LABELS.get, horizontal=True,
                                 key=key, on_change=save_review, args=(clip_dir, name, key))
                if m.clip_path and Path(m.clip_path).exists():
                    if m.vertical_path and Path(m.vertical_path).exists():
                        wide, tall = st.columns([16, 6])
                        wide.video(m.clip_path)
                        tall.video(m.vertical_path)
                    else:
                        st.video(m.clip_path)
                    if m.srt_path and Path(m.srt_path).exists():
                        with st.expander("📝 Captions"):
                            for ts, text in parse_srt(Path(m.srt_path).read_text(encoding="utf-8")):
                                st.markdown(f"`{ts[:8]}` {text}")
                else:
                    st.caption("Clip was not created; see viral_detector.log for the FFmpeg error.")

# ==================== SUMMARY ====================
with tab_summary:
    result = st.session_state.result
    if result is None:
        st.info("No analysis yet.")
    else:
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
