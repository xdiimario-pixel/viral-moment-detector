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
from viral_detector.media.discovery import find_videos

configure_logging()

DEFAULT_IN = Path.home() / "Videos" / "viral_in"
DEFAULT_OUT = Path.home() / "Videos" / "viral_out"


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

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Settings")
    watch_folder = Path(st.text_input("Input folder", value=str(DEFAULT_IN)))
    output_folder = Path(st.text_input("Output folder", value=str(DEFAULT_OUT)))
    mode = st.selectbox("Mode", ["fast", "balanced"], index=1,
                        help="fast: audio, motion and scene cuts only. balanced: adds faces, objects and speech.")
    profile = st.selectbox("Content type", ["auto", *[p.value for p in ContentProfile]])
    use_gpu = st.checkbox("Use NVIDIA GPU", value=False)
    with st.expander("Clips"):
        max_clip = st.slider("Maximum clip length (s)", 10, 300, 60, 5)
        max_moments = st.slider("Maximum clips per video", 1, 50, 10)
        captions = st.checkbox("Write .srt captions", value=False)
        vertical = st.checkbox("Also export vertical clips (TikTok / Reels / Shorts)", value=True)
        aspect = st.radio("Format", ["9:16", "4:5", "1:1"], horizontal=True, disabled=not vertical)
        tracking = st.checkbox("Follow the speaker's face", value=True, disabled=not vertical)

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    if not (ffmpeg.exists() or shutil.which(str(ffmpeg))):
        st.error("FFmpeg not found. Install it or set FFMPEG_PATH / FFPROBE_PATH.")

tab_run, tab_results, tab_summary = st.tabs(["📹 Analyze", "🎬 Results", "📊 Summary"])

# ==================== ANALYZE ====================
with tab_run:
    video = None
    if not watch_folder.exists():
        st.warning(f"Input folder does not exist: {watch_folder}")
        if st.button("Create it"):
            watch_folder.mkdir(parents=True, exist_ok=True)
            st.rerun()
    else:
        videos = find_videos(watch_folder, output_folder)
        if videos:
            video = st.selectbox("Video", videos, format_func=lambda p: p.name)
        else:
            st.info(f"Put a video (.mp4, .mov, .mkv, .avi, .webm) in {watch_folder}")

    if st.button("🚀 Analyze", type="primary", disabled=video is None):
        config = DetectionConfig(
            watch_folder=watch_folder, output_folder=output_folder, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe,
            processing_mode=mode, use_gpu=use_gpu,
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
                status.update(label=f"Done: {result.clips_created} clips", state="complete", expanded=False)
                st.success("Finished. Open the **Results** tab.")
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
        st.warning("No moments detected in this video.")
    else:
        st.caption(f"{result.video_path.name} · {len(result.moments)} moments · output: "
                   f"{output_folder / result.video_path.stem}")
        for i, m in enumerate(result.moments):
            title = (f"#{i + 1} · Tier {m.tier.value} · score {m.combined_score:.1f} · "
                     f"{m.start_time:.1f}s–{m.end_time:.1f}s")
            with st.expander(title, expanded=i == 0):
                left, right = st.columns([1, 2])
                with left:
                    img = thumbnail(str(result.video_path), m.peak_time)
                    if img is not None:
                        st.image(img, caption=f"peak at {m.peak_time:.1f}s", width=260)
                with right:
                    st.progress(min(m.combined_score, 100) / 100, text=f"Score {m.combined_score:.1f}")
                    if m.explanations:
                        st.markdown("💡 " + " · ".join(m.explanations))
                    if m.method_scores:
                        st.caption("Signals: " + " · ".join(
                            f"{k} {v:.0f}" for k, v in sorted(m.method_scores.items(), key=lambda x: -x[1])))
                if m.clip_path and Path(m.clip_path).exists():
                    if m.vertical_path and Path(m.vertical_path).exists():
                        wide, tall = st.columns([16, 6])
                        wide.video(m.clip_path)
                        tall.video(m.vertical_path)
                        st.code(f"{m.clip_path}\n{m.vertical_path}", language=None)
                    else:
                        st.video(m.clip_path)
                        st.code(m.clip_path, language=None)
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
