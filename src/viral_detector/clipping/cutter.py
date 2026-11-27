"""Cutting moments into clip files with FFmpeg, plus captions, square crops and metadata."""
import bisect
import json
import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from ..config import DetectionConfig, ViralityTier
from ..media.probe import probe_video
from ..models import ViralMoment
from .captions import generate_ass, generate_srt

logger = logging.getLogger(__name__)


def _run(cmd: list[str], timeout: int, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                          stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")


class VideoCutter:
    _keyframe_cache: dict[str, list[float]] = {}
    _cache_lock = threading.Lock()

    def __init__(self, config: DetectionConfig):
        self.config = config

    @property
    def _ffmpeg(self) -> list[str]:
        return [str(self.config.ffmpeg_path), "-nostdin", "-y", "-loglevel", "error"]

    # ------------------------------------------------------------ keyframes
    def keyframes(self, video: Path) -> list[float]:
        key = str(video)
        with self._cache_lock:
            if key in self._keyframe_cache:
                return self._keyframe_cache[key]
        # -skip_frame nokey only decodes keyframes, so this is fast even for long videos
        cmd = [str(self.config.ffprobe_path), "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
               "-show_entries", "frame=pts_time,best_effort_timestamp_time", "-of", "csv=p=0", key]
        frames: list[float] = []
        try:
            for line in _run(cmd, timeout=300).stdout.splitlines():
                for part in line.split(","):
                    try:
                        frames.append(float(part))
                        break
                    except ValueError:
                        continue
        except Exception as e:
            logger.warning(f"Keyframe probe failed ({e}); all clips will be re-encoded")
        frames.sort()
        with self._cache_lock:
            self._keyframe_cache[key] = frames
        return frames

    @staticmethod
    def nearest_keyframe(keyframes: list[float], t: float) -> float | None:
        if not keyframes:
            return None
        i = bisect.bisect_left(keyframes, t)
        return min(keyframes[max(0, i - 1): i + 1], key=lambda k: abs(k - t))

    def build_cut_command(self, video: Path, start: float, end: float, output: Path,
                          keyframes: list[float], tolerance: float = 0.1) -> list[str]:
        duration = f"{end - start:.3f}"
        nearest = self.nearest_keyframe(keyframes, start)
        maps = ["-map", "0:v:0", "-map", "0:a:0?"]
        if nearest is not None and abs(start - nearest) <= tolerance:
            # Starts on a keyframe: lossless, instant stream copy
            return self._ffmpeg + ["-ss", f"{nearest:.3f}", "-i", str(video), "-t", duration, *maps,
                                   "-c", "copy", "-avoid_negative_ts", "make_zero", str(output)]
        # Otherwise re-encode for a frame-accurate cut
        return self._ffmpeg + ["-ss", f"{start:.3f}", "-i", str(video), "-t", duration, *maps,
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(output)]

    # -------------------------------------------------------------- cutting
    def clip_window(self, moment: ViralMoment, video_duration: float) -> tuple[float, float]:
        """Moment bounds, padded symmetrically up to `min_clip_duration`."""
        start, end = max(0.0, moment.start_time), min(video_duration, moment.end_time)
        min_len = min(self.config.min_clip_duration, video_duration)
        if end - start < min_len:
            pad = (min_len - (end - start)) / 2
            start, end = start - pad, end + pad
            if start < 0:
                start, end = 0.0, end - start
            if end > video_duration:
                start, end = max(0.0, start - (end - video_duration)), video_duration
        return start, end

    def cut_moments(self, video_path: Path, moments: list[ViralMoment],
                    transcript: list[dict] | None = None) -> list[Path]:
        """Cut one clip per moment into <output>/<video>/<tier>/. Sets moment.clip_path,
        square_path and srt_path. Returns all files created."""
        video = Path(video_path).resolve()
        if not moments:
            return []
        duration = probe_video(video, self.config.ffprobe_path).duration
        keyframes = self.keyframes(video)
        base = self.config.output_folder / video.stem
        for tier in ViralityTier:
            (base / tier.value).mkdir(parents=True, exist_ok=True)

        jobs = []
        for idx, m in enumerate(moments, 1):
            start, end = self.clip_window(m, duration)
            out = base / m.tier.value / f"{video.stem}_{m.tier.value}_{idx:03d}.mp4"
            jobs.append((m, start, end, out, self.build_cut_command(video, start, end, out, keyframes)))

        with ThreadPoolExecutor(max_workers=max(1, self.config.max_cutter_workers)) as ex:
            ok = list(ex.map(lambda j: self._run_ffmpeg(j[4], j[3]), jobs))

        created: list[Path] = []
        for (m, start, end, out, _), success in zip(jobs, ok):
            if not success:
                continue
            m.clip_path = str(out)
            created.append(out)
            if self.config.add_captions and transcript:
                self._captions(m, out, transcript, start, end)
            if self.config.vertical_export:
                square = self.crop_to_square(out)
                if square:
                    m.square_path = str(square)
                    created.append(square)
            self._write_metadata(m, video.stem, out, start, end)

        logger.info(f"Created {sum(ok)}/{len(jobs)} clips in {base}")
        return created

    def _run_ffmpeg(self, cmd: list[str], output: Path) -> bool:
        logger.debug("Running: " + " ".join(cmd))
        try:
            r = _run(cmd, timeout=600)
        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg timed out for {output.name}")
            return False
        except FileNotFoundError:
            logger.error(f"FFmpeg not found at {self.config.ffmpeg_path}")
            return False
        if r.returncode != 0 or not output.exists():
            logger.error(f"FFmpeg failed for {output.name}: {r.stderr.strip()[-500:]}")
            return False
        return True

    def _write_metadata(self, m: ViralMoment, video_name: str, out: Path, start: float, end: float) -> None:
        meta = {
            "video": video_name, "clip": out.name, "tier": m.tier.value, "score": round(m.combined_score, 2),
            "start_time": round(start, 3), "end_time": round(end, 3), "duration": round(end - start, 3),
            "peak_time": round(m.peak_time, 3),
            "method_scores": {k: round(v, 2) for k, v in m.method_scores.items()},
            "explanations": m.explanations, "created": datetime.now().isoformat(timespec="seconds"),
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------- captions
    def _captions(self, m: ViralMoment, clip: Path, transcript: list[dict], start: float, end: float) -> None:
        segments = [s for s in transcript if s["end"] > start and s["start"] < end]
        if not segments:
            return
        if self.config.caption_export_srt:
            srt = clip.with_suffix(".srt")
            srt.write_text(generate_srt(segments, start, end), encoding="utf-8")
            m.srt_path = str(srt)
        else:
            self.burn_captions(clip, generate_ass(segments, start, end, self.config.caption_style))

    def burn_captions(self, clip: Path, ass_content: str) -> bool:
        """ffmpeg runs inside the clip folder with plain file names, which avoids the
        subtitles filter's painful escaping of Windows paths."""
        ass = clip.parent / f"_captions_{clip.stem[-3:]}.ass"
        tmp = clip.with_name(clip.stem + "_temp.mp4")
        ass.write_text(ass_content, encoding="utf-8")
        cmd = self._ffmpeg + ["-i", clip.name, "-vf", f"subtitles={ass.name}", "-c:v", "libx264",
                              "-preset", "veryfast", "-crf", "23", "-c:a", "copy", tmp.name]
        try:
            r = _run(cmd, timeout=900, cwd=clip.parent)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip()[-300:])
            tmp.replace(clip)
            return True
        except Exception as e:
            logger.error(f"Caption burn failed for {clip.name}: {e}")
            tmp.unlink(missing_ok=True)
            return False
        finally:
            ass.unlink(missing_ok=True)

    def crop_to_square(self, clip: Path) -> Path | None:
        """Center-crop to 1:1."""
        info = probe_video(clip, self.config.ffprobe_path)
        size = min(info.width, info.height) // 2 * 2   # libx264 needs even dimensions
        if size <= 0:
            logger.error(f"Cannot read dimensions of {clip.name}")
            return None
        out = clip.with_name(clip.stem + "_square.mp4")
        cmd = self._ffmpeg + ["-i", str(clip), "-vf",
                              f"crop={size}:{size}:{(info.width - size) // 2}:{(info.height - size) // 2}",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy", str(out)]
        r = _run(cmd, timeout=600)
        if r.returncode != 0:
            logger.error(f"Square crop failed: {r.stderr.strip()[-300:]}")
            return None
        return out
