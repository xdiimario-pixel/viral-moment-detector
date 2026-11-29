# viral_detector/frame_provider.py
"""Decode a video once and fan sampled frames out to several detectors.

Each consumer gets a bounded queue. If a consumer stops reading (it crashed or
exited early), call `close_consumer(name)` and the provider stops feeding it, so
the remaining consumers never deadlock and memory stays bounded.
"""
import logging
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from ..config import DetectionMethod

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- sampling specs
def _resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, max(1, int(h * width / w))))


def _resize_max_side(frame: np.ndarray, side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))


def frame_consumer_spec(method: DetectionMethod, fps: float) -> tuple[int, Callable] | None:
    """(sample_rate, preprocess_fn) for detectors that consume sampled frames.

    preprocess_fn(frame, idx, ts) -> (data, idx, ts)
    """
    if method == DetectionMethod.MOTION:
        return max(10, int(fps // 2)), lambda f, i, t: (
            cv2.cvtColor(_resize_to_width(f, 480), cv2.COLOR_BGR2GRAY), i, t)
    if method == DetectionMethod.SCENE_CHANGES:
        return max(5, int(fps // 3)), lambda f, i, t: (cv2.cvtColor(_resize_to_width(f, 320), cv2.COLOR_BGR2GRAY), i, t)
    if method == DetectionMethod.FACE_EMOTION:
        return max(30, int(fps * 2)), lambda f, i, t: (_resize_max_side(f, 640), i, t)
    if method == DetectionMethod.OBJECT_DETECTION:
        return max(30, int(fps)), lambda f, i, t: (_resize_max_side(f, 640), i, t)
    return None


def iter_queue(q: "queue.Queue") -> Iterator:
    """Yield items from a FrameProvider queue until the end-of-stream sentinel."""
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def iter_video_frames(video_path: Path, method: DetectionMethod) -> Iterator:
    """Standalone fallback: decode the video ourselves with the same sampling as the provider."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        spec = frame_consumer_spec(method, fps)
        if spec is None:
            return
        rate, fn = spec
        idx = 0
        while True:
            if idx % rate == 0:
                ret, frame = cap.read()
                if not ret:
                    return
                yield fn(frame, idx, idx / fps)
            elif not cap.grab():
                return
            idx += 1
    finally:
        cap.release()


def analysis_proxy(video: Path, ffmpeg: Path, out_dir: Path, height: int, fps: float,
                   max_height: int = 720, max_fps: float = 30.0) -> Path | None:
    """A small H.264 copy of a heavy video (taller than `max_height` or faster than `max_fps`) for the
    visual detectors, or None if the video is already light. Decoding a 1080p60 AV1 file in OpenCV
    ran at ~3x real time; FFmpeg makes this copy several times faster, and every later frame read is
    cheap. Clips are still cut from the original."""
    if height <= max_height and fps <= max_fps + 1:
        return None
    import subprocess
    out_dir.mkdir(parents=True, exist_ok=True)
    proxy = out_dir / f"{video.stem}.analysis.mp4"
    filters = []
    if fps > max_fps + 1:
        filters.append(f"fps={max_fps:g}")
    if height > max_height:
        filters.append(f"scale=-2:{max_height}")
    cmd = [str(ffmpeg), "-nostdin", "-y", "-loglevel", "error", "-i", str(video), "-an", "-vf", ",".join(filters),
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-g", "30", str(proxy)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=7200)
    except Exception as e:
        logger.warning(f"Could not make an analysis copy ({e}); reading the original")
        return None
    if r.returncode != 0 or not proxy.exists():
        logger.warning(f"Could not make an analysis copy: {r.stderr.strip()[-200:]}")
        proxy.unlink(missing_ok=True)
        return None
    return proxy


class FrameProvider:
    def __init__(self, video_path: Path, fps: float, total_frames: int):
        self.video_path = video_path
        self.fps = fps if fps > 0 else 30.0
        self.total_frames = total_frames
        self.consumers: list[dict] = []
        self._closed: set = set()
        self._closed_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def register_consumer(self, name: str, sample_rate: int, preprocess_fn: Callable,
                          queue_size: int = 64) -> "queue.Queue":
        """sample_rate: process every Nth frame. preprocess_fn(frame, idx, ts) -> item or None."""
        q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.consumers.append({"name": name, "sample_rate": max(1, int(sample_rate)),
                               "preprocess_fn": preprocess_fn, "queue": q})
        return q

    def close_consumer(self, name: str) -> None:
        """Stop feeding a consumer and free whatever is waiting in its queue."""
        with self._closed_lock:
            self._closed.add(name)
        for c in self.consumers:
            if c["name"] == name:
                self._drain(c["queue"])

    def _is_closed(self, name: str) -> bool:
        with self._closed_lock:
            return name in self._closed

    @staticmethod
    def _drain(q: "queue.Queue") -> None:
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    def _put(self, consumer: dict, item) -> None:
        """Blocking put that gives up if the consumer is closed or the provider is stopped."""
        while not self._stop.is_set() and not self._is_closed(consumer["name"]):
            try:
                consumer["queue"].put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def start(self) -> None:
        if not self.consumers:
            return
        self._thread = threading.Thread(target=self._run, name="FrameProvider", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        cap = cv2.VideoCapture(str(self.video_path))
        frame_idx = 0
        try:
            if not cap.isOpened():
                logger.error(f"FrameProvider could not open {self.video_path}")
                return
            while not self._stop.is_set():
                wanted = [c for c in self.consumers
                          if frame_idx % c["sample_rate"] == 0 and not self._is_closed(c["name"])]
                # grab() advances without converting the frame; only frames a consumer samples are retrieved
                if not cap.grab():
                    break
                if not wanted:
                    frame_idx += 1
                    continue
                ret, frame = cap.retrieve()
                if not ret:
                    break
                timestamp = frame_idx / self.fps
                for c in wanted:
                    try:
                        item = c["preprocess_fn"](frame, frame_idx, timestamp)
                    except Exception as e:
                        logger.warning(f"Preprocess for {c['name']} failed at frame {frame_idx}: {e}")
                        continue
                    if item is not None:
                        self._put(c, item)
                frame_idx += 1
            logger.debug(f"FrameProvider decoded {frame_idx} frames")
        except Exception as e:
            logger.error(f"FrameProvider crashed at frame {frame_idx}: {e}")
        finally:
            cap.release()
            # Always deliver the end-of-stream sentinel so consumers can finish
            for c in self.consumers:
                self._put(c, None)
