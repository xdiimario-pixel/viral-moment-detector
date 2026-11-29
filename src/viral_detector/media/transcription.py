"""Speech-to-text with faster-whisper. One transcription per video, shared and cached.

GPU is used when requested and available; if CUDA fails at load or run time
(e.g. missing cuDNN DLLs on Windows) it falls back to CPU automatically.
"""
import logging
import threading
from pathlib import Path

import numpy as np

from ..config import DetectionConfig
from .audio import load_audio

logger = logging.getLogger(__name__)

Segment = dict[str, object]   # {"start": float, "end": float, "text": str}

_models: dict[tuple, object] = {}
_model_lock = threading.Lock()
_cache: dict[str, list[Segment]] = {}
_in_progress: dict[str, threading.Event] = {}
_cache_lock = threading.Lock()
MAX_CACHE = 5


def _cuda_device_count() -> int:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


# CTranslate2 (faster-whisper's engine) bundles cuDNN 9.10 and calls functions that
# older cuDNN builds lack. Windows shares one cudnn64_9.dll per process, so if PyTorch's
# copy is older and loads first, the process aborts ("Could not load symbol
# cudnnGetLibConfig") -- an abort, not a Python exception, so it can't be caught.
MIN_TORCH_CUDNN_FOR_GPU_WHISPER = 91000   # 9.10.0


def _gpu_whisper_safe() -> bool:
    """True if Whisper may use CUDA without risking the cuDNN clash described above.

    Also initialises torch's cuDNN first: CTranslate2 finds cuBLAS/cuDNN through the
    libraries torch has already loaded, and this makes the whole process share torch's copy.
    """
    try:
        import torch
    except ImportError:
        return True   # no torch in the process, so no clash possible
    if not torch.cuda.is_available():
        return False
    version = torch.backends.cudnn.version() or 0
    if version < MIN_TORCH_CUDNN_FOR_GPU_WHISPER:
        logger.warning(f"PyTorch's cuDNN ({version}) is older than faster-whisper needs; transcribing on CPU. "
                       "Upgrade PyTorch (cu126 build) to transcribe on the GPU.")
        return False
    try:
        x = torch.zeros(1, 1, 16, device="cuda")
        torch.nn.functional.conv1d(x, torch.zeros(1, 1, 3, device="cuda"))   # loads torch's cuDNN
        torch.cuda.synchronize()
    except Exception as e:
        logger.warning(f"CUDA check failed ({e}); transcribing on CPU")
        return False
    return True


def _load_model(name: str, device: str):
    from faster_whisper import WhisperModel
    compute_types = ["float16", "int8_float16"] if device == "cuda" else ["int8"]
    with _model_lock:
        for ct in compute_types:
            key = (name, device, ct)
            if key in _models:
                return _models[key]
            try:
                logger.info(f"Loading faster-whisper '{name}' on {device} ({ct})")
                _models[key] = WhisperModel(name, device=device, compute_type=ct)
                return _models[key]
            except Exception as e:
                logger.warning(f"faster-whisper {device}/{ct} unavailable: {e}")
    raise RuntimeError(f"Could not load faster-whisper on {device}")


SENTENCE_END = (".", "!", "?", "…")


def regroup_words(words: list[tuple[float, float, str]], max_words: int = 18, soft_words: int = 10,
                  max_pause: float = 1.0) -> list[Segment]:
    """Rebuild segments from word timestamps so they end at real sentence boundaries.

    Whisper's own segments often straddle sentences ("...honestly. But here is..."), which
    makes clips start mid-sentence. A new segment starts after sentence-ending punctuation,
    after a long pause, after a comma once the line has `soft_words`, or at `max_words`
    (keeps caption lines readable).
    """
    segments: list[Segment] = []
    cur: list[tuple[float, float, str]] = []

    def flush():
        if cur:
            text = " ".join(w for _, _, w in cur).strip()
            if text:
                # Keep per-word timing: styled captions highlight each word as it's spoken
                segments.append({"start": cur[0][0], "end": cur[-1][1], "text": text,
                                 "words": [[round(s, 3), round(e, 3), w] for s, e, w in cur]})
            cur.clear()

    for start, end, word in words:
        word = word.strip()
        if not word:
            continue
        # Whisper splits hyphenated words ("over", "-regulate"): join them, or captions read "over -regulate"
        if word.startswith("-") and len(word) > 1 and cur and start - cur[-1][1] <= max_pause:
            s0, _, prev = cur.pop()
            start, word = s0, prev + word
        elif cur and start - cur[-1][1] > max_pause:
            flush()
        cur.append((float(start), float(end), word))
        if (word.endswith(SENTENCE_END) or len(cur) >= max_words
                or (len(cur) >= soft_words and word.endswith((",", ";", ":")))):
            flush()
    flush()
    return segments


class Transcriber:
    def __init__(self, config: DetectionConfig):
        self.config = config

    def _run(self, model, audio: np.ndarray, duration: float) -> list[Segment]:
        segments_gen, info = model.transcribe(
            audio, language=self.config.whisper_language, vad_filter=True, word_timestamps=True,
            vad_parameters=dict(min_speech_duration_ms=250), condition_on_previous_text=False)
        if self.config.whisper_language is None:
            logger.info(f"Spoken language detected: {info.language} ({info.language_probability:.0%} sure)")
        words: list[tuple[float, float, str]] = []
        next_log = 0.25
        for seg in segments_gen:   # transcription happens lazily while iterating
            if seg.words:
                words.extend((w.start, w.end, w.word) for w in seg.words)
            elif seg.text.strip():
                words.append((seg.start, seg.end, seg.text))
            if duration > 0 and seg.end / duration >= next_log:
                logger.info(f"Transcription {seg.end / duration:.0%}")
                next_log += 0.25
        return regroup_words(words)

    def _transcribe(self, video: Path) -> list[Segment]:
        audio, sr = load_audio(video, self.config.ffmpeg_path, self.config.audio_cache_max)
        if audio.size == 0:
            return []
        duration = len(audio) / sr
        name = self.config.whisper_model_name or "base"
        if self.config.use_gpu and _cuda_device_count() > 0 and _gpu_whisper_safe():
            try:
                return self._run(_load_model(name, "cuda"), audio, duration)
            except Exception as e:
                logger.warning(f"GPU transcription failed ({e}); retrying on CPU")
        return self._run(_load_model(name, "cpu"), audio, duration)

    def transcribe(self, video_path: Path) -> list[Segment] | None:
        """Transcript segments, or None if there is no speech. Thread-safe; concurrent
        callers for the same video wait for a single transcription."""
        video = Path(video_path).resolve()
        cfg = self.config
        key = f"{video}|{video.stat().st_mtime}|{cfg.whisper_model_name}|{cfg.whisper_language}"
        with _cache_lock:
            if key in _cache:
                return _cache[key]
            event = _in_progress.get(key)
            owner = event is None
            if owner:
                event = threading.Event()
                _in_progress[key] = event
        if not owner:
            event.wait()
            with _cache_lock:
                return _cache.get(key)
        try:
            logger.info(f"Transcribing {video.name} (whisper {cfg.whisper_model_name})")
            segments = self._transcribe(video)
            if not segments:
                logger.warning("No speech found")
                return None
            with _cache_lock:
                _cache[key] = segments
                while len(_cache) > MAX_CACHE:
                    _cache.pop(next(iter(_cache)))
            logger.info(f"Transcribed {len(segments)} segments")
            return segments
        finally:
            with _cache_lock:
                _in_progress.pop(key, None)
            event.set()
