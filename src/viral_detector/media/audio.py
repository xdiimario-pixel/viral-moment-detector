"""Audio extraction: mono 16 kHz float32, extracted once per video and shared by all detectors."""
import logging
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
_cache: "OrderedDict[str, tuple[np.ndarray, int]]" = OrderedDict()
_cache_lock = threading.Lock()
_key_locks: dict[str, threading.Lock] = {}


def load_audio(video_path: Path, ffmpeg_path: Path = Path("ffmpeg"), cache_max: int = 3) -> tuple[np.ndarray, int]:
    """Return (samples, sample_rate). Raises RuntimeError if the video has no audio track."""
    video = Path(video_path).resolve()
    key = f"{video}|{video.stat().st_mtime}"
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        key_lock = _key_locks.setdefault(key, threading.Lock())

    with key_lock:   # only one thread extracts a given video
        with _cache_lock:
            if key in _cache:
                return _cache[key]
        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav = Path(tmp.name)
        try:
            cmd = [str(ffmpeg_path), "-nostdin", "-y", "-i", str(video), "-vn", "-acodec", "pcm_s16le",
                   "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
                               encoding="utf-8", errors="replace")
            if r.returncode != 0 or wav.stat().st_size == 0:
                tail = " | ".join((r.stderr or "").strip().splitlines()[-3:])
                raise RuntimeError(f"Audio extraction failed (no audio track?): {tail}")
            samples, sr = sf.read(str(wav), dtype="float32")
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            logger.debug(f"Extracted {len(samples) / sr:.1f}s of audio from {video.name}")
        finally:
            wav.unlink(missing_ok=True)

    with _cache_lock:
        _cache[key] = (samples, int(sr))
        while len(_cache) > cache_max:
            _cache.popitem(last=False)
    return samples, int(sr)


def clear_audio_cache() -> None:
    with _cache_lock:
        _cache.clear()
        _key_locks.clear()
