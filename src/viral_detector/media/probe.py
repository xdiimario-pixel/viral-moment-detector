"""Video metadata: duration (ffprobe, falling back to OpenCV), fps and frame count."""
import logging
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)

_cache: dict[tuple[str, float], "VideoInfo"] = {}
_lock = threading.Lock()


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    fps: float
    frame_count: int
    width: int = 0
    height: int = 0


def _ffprobe_duration(video: Path, ffprobe_path: Path) -> float:
    cmd = [str(ffprobe_path), "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(video)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip().splitlines()[0])
        logger.warning(f"ffprobe failed for {video.name}: {r.stderr.strip()}")
    except Exception as e:
        logger.warning(f"ffprobe unavailable ({e}); using OpenCV duration")
    return 0.0


def probe_video(video_path: Path, ffprobe_path: Path = Path("ffprobe")) -> VideoInfo:
    """Cached per (path, modification time)."""
    video = Path(video_path).resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    key = (str(video), video.stat().st_mtime)
    with _lock:
        if key in _cache:
            return _cache[key]

    duration = _ffprobe_duration(video, ffprobe_path)
    fps, frames, w, h = 30.0, 0, 0, 0
    cap = cv2.VideoCapture(str(video))
    try:
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if not 0 < fps < 1000:
                fps = 30.0
            frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if duration <= 0 and frames > 0:
        duration = frames / fps

    info = VideoInfo(duration=duration, fps=fps, frame_count=frames, width=w, height=h)
    with _lock:
        _cache[key] = info
    return info
