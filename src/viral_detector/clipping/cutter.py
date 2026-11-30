"""Cutting moments into clip files with FFmpeg, plus captions, vertical (face-tracked) crops and metadata."""
import bisect
import json
import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

from ..config import DetectionConfig, ViralityTier
from ..media.probe import probe_video
from ..models import ViralMoment
from .captions import generate_srt, generate_styled_ass
from .reframe import (
    choose_subject,
    crop_size,
    crop_x_expression,
    fit_filter,
    fit_segments,
    is_two_shot,
    mixed_filter,
    output_size,
    plan_crop_path,
    scaled,
)

logger = logging.getLogger(__name__)


def _run(cmd: list[str], timeout: int, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                          stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")


MP4_COPY_VIDEO = {"h264", "hevc"}
MP4_COPY_AUDIO = {"aac", "mp3"}


def mp4_copy_safe(codecs_csv: str) -> bool:
    """True when ffprobe's 'codec_name,codec_type' lines describe streams that play from an .mp4 everywhere."""
    video = audio = None
    for line in codecs_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name, kind = (parts[0], parts[1]) if parts[1] in ("video", "audio") else (parts[1], parts[0])
        if kind == "video" and video is None:
            video = name
        elif kind == "audio" and audio is None:
            audio = name
    return video in MP4_COPY_VIDEO and (audio is None or audio in MP4_COPY_AUDIO)


def parse_keyframe_packets(packets_csv: str) -> list[float]:
    """Times of keyframe packets from ffprobe 'pts_time,flags' lines (flags contain 'K')."""
    out = []
    for line in packets_csv.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2 and "K" in parts[1]:
            try:
                out.append(float(parts[0]))
            except ValueError:
                continue
    return sorted(out)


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
        """Keyframe times where a clip may be stream-copied. Empty (so every clip is re-encoded) when the
        source's codecs don't belong in an .mp4 (e.g. VP9/Opus from YouTube) or the probe fails."""
        key = str(video)
        with self._cache_lock:
            if key in self._keyframe_cache:
                return self._keyframe_cache[key]
        frames: list[float] = []
        try:
            codecs = _run([str(self.config.ffprobe_path), "-v", "error", "-show_entries",
                           "stream=codec_type,codec_name", "-of", "csv=p=0", key], timeout=60).stdout
            if mp4_copy_safe(codecs):
                # Packet flags are read from the container without decoding: fast, and correct for every codec
                # (-skip_frame nokey is ignored by some decoders, e.g. VP9, which then lists every frame).
                packets = _run([str(self.config.ffprobe_path), "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", key], timeout=300).stdout
                frames = parse_keyframe_packets(packets)
            else:
                logger.info(f"{Path(key).name}: codecs can't be copied into .mp4, clips will be re-encoded")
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
        vertical_path and srt_path. Returns all files created."""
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
            jobs.append((m, start, end, out))

        def cut(job) -> bool:
            _m, start, end, out = job
            return self._run_ffmpeg(self.build_cut_command(video, start, end, out, keyframes), out)

        with ThreadPoolExecutor(max_workers=max(1, self.config.max_cutter_workers)) as ex:
            ok = list(ex.map(cut, jobs))

        created: list[Path] = []
        for (m, start, end, out), success in zip(jobs, ok):
            if success:
                created += self._finish_clip(video, m, out, start, end, transcript)
        logger.info(f"Created {sum(ok)}/{len(jobs)} clips in {base}")
        return created

    def recut(self, video_path: Path, moment: ViralMoment, start: float, end: float,
              transcript: list[dict] | None = None) -> bool:
        """Cut one clip again with new bounds (e.g. adjusted in the dashboard), overwriting its files."""
        video = Path(video_path).resolve()
        duration = probe_video(video, self.config.ffprobe_path).duration
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end - start < 1.0:
            raise ValueError("a clip must be at least 1 second long")
        if moment.clip_path:
            out = Path(moment.clip_path)
        else:
            out = self.config.output_folder / video.stem / moment.tier.value / f"{video.stem}_{moment.tier.value}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self._run_ffmpeg(self.build_cut_command(video, start, end, out, self.keyframes(video)), out):
            return False
        for old in (moment.vertical_path, moment.srt_path):
            if old:
                Path(old).unlink(missing_ok=True)
        moment.vertical_path = moment.srt_path = None
        self._finish_clip(video, moment, out, start, end, transcript)
        return True

    def _finish_clip(self, video: Path, m: ViralMoment, out: Path, start: float, end: float,
                     transcript: list[dict] | None) -> list[Path]:
        """Vertical version (from the clean clip), captions, metadata. Returns files created."""
        m.clip_path, m.clip_start, m.clip_end = str(out), round(start, 3), round(end, 3)
        created = [out]
        if self.config.vertical_export:
            vertical = self.make_vertical(out)
            if vertical:
                m.vertical_path = str(vertical)
                created.append(vertical)
        if (self.config.add_captions and transcript) or self.config.burn_title or self.config.credit_line:
            self._captions(m, out, transcript or [], start, end)
        self._write_metadata(m, video.stem, out, start, end)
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
            "files": {"clip": out.name, "vertical": Path(m.vertical_path).name if m.vertical_path else None,
                      "srt": Path(m.srt_path).name if m.srt_path else None},
            "peak_time": round(m.peak_time, 3),
            "method_scores": {k: round(v, 2) for k, v in m.method_scores.items()},
            "explanations": m.explanations, "ai_reason": m.ai_reason,
            "title": m.ai_title, "hashtags": m.ai_hashtags,
            # what is burned into the video, so the Studio keeps it when the clip is re-rendered
            "overlay": {"headline": (m.ai_title or "") if self.config.burn_title else "",
                        "credit": self.config.credit_line},
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------- captions
    def _captions(self, m: ViralMoment, clip: Path, transcript: list[dict], start: float, end: float) -> None:
        """With captions on, write an .srt (platforms accept it as an upload) and, in burn mode, burn styled
        word-highlight captions into the wide and vertical clips, each sized for its own frame. The title and
        credit overlays are burned whenever they are set, even with captions off or no speech in the clip."""
        captions = self.config.add_captions
        segments = [s for s in transcript if s["end"] > start and s["start"] < end] if captions else []
        if segments:
            srt = clip.with_suffix(".srt")
            srt.write_text(generate_srt(segments, start, end), encoding="utf-8")
            m.srt_path = str(srt)
        headline = m.ai_title if self.config.burn_title else None
        credit = self.config.credit_line or None
        burn_words = bool(segments) and not self.config.caption_export_srt
        if not (burn_words or headline or credit):
            return
        mode = "styled" if burn_words else "off"   # no burned captions: just the overlays
        for target in filter(None, [clip, Path(m.vertical_path) if m.vertical_path else None]):
            info = probe_video(target, self.config.ffprobe_path)
            if info.width and info.height:
                self.burn_captions(target, generate_styled_ass(segments, start, end, info.width, info.height,
                                                               mode=mode, headline=headline, credit=credit))

    def burn_captions(self, clip: Path, ass_content: str) -> bool:
        """ffmpeg runs inside the clip folder with plain file names, which avoids the
        subtitles filter's painful escaping of Windows paths."""
        ass = clip.parent / f"_captions_{abs(hash(clip.name)) % 10**8}.ass"
        tmp = clip.with_name(clip.stem + "_temp.mp4")
        ass.write_text(ass_content, encoding="utf-8")
        cmd = self._ffmpeg + ["-i", clip.name, "-vf", f"subtitles={ass.name}", "-c:v", "libx264",
                              "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "copy",
                              "-movflags", "+faststart", tmp.name]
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

    # ------------------------------------------------------------ vertical
    _face_cascade = None

    @classmethod
    def _cascade(cls):
        if cls._face_cascade is None:
            cls._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")  # type: ignore[attr-defined]
        return cls._face_cascade

    _pose_model = None
    _pose_lock = threading.Lock()

    def _detect_people(self, frames: list):
        """Per frame: (person boxes, head boxes) from YOLOv8-pose, or None if unavailable.

        Head position comes from the nose/eye/ear keypoints, which works in profile too
        (where a frontal face detector fails) and when someone leans out of their box centre.
        """
        try:
            from ultralytics import YOLO

            from ..detectors.base import cuda_available
            with VideoCutter._pose_lock:
                if VideoCutter._pose_model is None:
                    VideoCutter._pose_model = YOLO("yolov8n-pose.pt")
                model = VideoCutter._pose_model
        except Exception as e:
            logger.info(f"Pose model unavailable ({e}); tracking with face detection only")
            return None
        device = 0 if self.config.use_gpu and cuda_available() else "cpu"
        out = []
        for i in range(0, len(frames), 16):
            with VideoCutter._pose_lock:
                preds = model(frames[i:i + 16], conf=0.4, verbose=False, device=device)
            for res in preds:
                persons, heads = [], []
                if res.boxes is not None and len(res.boxes):
                    boxes = res.boxes.xyxy.cpu().numpy()
                    kp = res.keypoints
                    kpts = kp.xy.cpu().numpy() if kp is not None else None
                    kconf = kp.conf.cpu().numpy() if kp is not None and kp.conf is not None else None
                    for j, b in enumerate(boxes):
                        persons.append(tuple(map(float, b)))
                        if kpts is not None and kconf is not None:
                            pts = kpts[j][:5][kconf[j][:5] > 0.5]   # nose, eyes, ears
                            if len(pts):
                                hx, hy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                                heads.append((hx - 4, hy - 4, hx + 4, hy + 4))
                out.append((persons, heads))
        return out

    def track_subject(self, clip: Path, interval: float = 0.5) -> list[tuple[float, float | None]]:
        """(time, x of the main speaker in source pixels, or None) every `interval` seconds."""
        return self.track_subjects(clip, interval)[0]

    def track_subjects(self, clip: Path, interval: float = 0.5, crop_w: float | None = None
                       ) -> tuple[list[tuple[float, float | None]], list[tuple[float, bool]]]:
        """Speaker samples as in `track_subject`, plus (time, is_two_shot) per sample: two similar-sized
        people too far apart for one crop of width `crop_w` source pixels."""
        cap = cv2.VideoCapture(str(clip))
        times, frames = [], []
        scale, width = 1.0, 0
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, round(fps * interval))
            idx = 0
            while True:
                if idx % step == 0:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, width = frame.shape[:2]
                    scale = min(1.0, 640 / width)
                    frames.append(cv2.resize(frame, (int(width * scale), int(h * scale))))
                    times.append(idx / fps)
                elif not cap.grab():
                    break
                idx += 1
        finally:
            cap.release()
        if not frames:
            return [], []

        people = self._detect_people(frames)
        cascade = self._cascade()
        samples: list[tuple[float, float | None]] = []
        prev = None
        two_shots: list[tuple[float, bool]] = []
        for i, (t, small) in enumerate(zip(times, frames)):
            persons, heads = people[i] if people else ([], [])
            two_shots.append((t, bool(crop_w) and is_two_shot(persons, crop_w * scale, small.shape[0])))
            if heads:
                faces = heads   # pose keypoints beat Haar: they work in profile too
            else:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                min_side = max(24, int(gray.shape[0] * 0.08))
                faces = [(x, y, x + w, y + h) for x, y, w, h in cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))]
            x = choose_subject(persons, faces, prev * scale if prev is not None else None, small.shape[1])
            if x is not None:
                prev = x / scale
            samples.append((t, prev if x is not None else None))
        return samples, two_shots

    def make_vertical(self, clip: Path, out: Path | None = None, aspect: str | None = None,
                      mode: str | None = None, x: float = 0.5, preset: str = "veryfast", crf: int = 21,
                      out_width: int | None = None) -> Path | None:
        """Crop a clip to a vertical aspect (9:16 by default).

        mode "track" follows the speaker, "center" is a fixed centre crop, "manual" a fixed crop at
        position `x` (0 = far left, 1 = far right). Defaults come from the config. The result is
        resized to `out_width` (default config.vertical_output_width; 0 keeps the crop size).
        """
        info = probe_video(clip, self.config.ffprobe_path)
        if info.width <= 0 or info.height <= 0:
            logger.error(f"Cannot read dimensions of {clip.name}")
            return None
        aspect = aspect or self.config.vertical_aspect
        mode = mode or ("track" if self.config.vertical_tracking else "center")
        cw, ch = crop_size(info.width, info.height, aspect)
        if (cw, ch) == (info.width, info.height):
            logger.info(f"{clip.name} is already {aspect}; skipping vertical export")
            return None

        max_x = info.width - cw
        x_expr = f"{max_x / 2:.1f}"
        wide: list[tuple[float, float]] = []   # two-shot stretches shown as the whole frame
        if mode == "manual":
            x_expr = f"{max(0.0, min(1.0, x)) * max_x:.1f}"
        elif mode == "track" and cw < info.width:
            samples, two_shots = self.track_subjects(clip, crop_w=cw)
            found = sum(1 for _, c in samples if c is not None)
            wide = fit_segments(two_shots) if self.config.vertical_fit_wide_shots else []
            if found:
                path = plan_crop_path(samples, info.width, cw)
                x_expr = crop_x_expression(path)
                logger.debug(f"{clip.name}: subject in {found}/{len(samples)} samples, {len(path)} camera keypoints")
            else:
                logger.info(f"{clip.name}: no people found, using centre crop")
            if wide:
                share = sum(e - s for s, e in wide) / max(info.duration, 0.1)
                logger.info(f"{clip.name}: {len(wide)} two-person wide shot(s), {share:.0%} of the clip, "
                            f"shown whole")
                if share >= 0.9:
                    mode, wide = "fit", []

        suffix = {"9:16": "vertical", "4:5": "portrait", "1:1": "square"}[aspect]
        out = out or clip.with_name(f"{clip.stem}_{suffix}.mp4")
        y = (info.height - ch) // 2
        size = output_size(cw, ch, aspect, self.config.vertical_output_width if out_width is None else out_width)
        resize = size != (cw, ch)
        if mode == "fit" or wide:
            graph = fit_filter(cw, ch) if mode == "fit" else mixed_filter(cw, ch, x_expr, y, wide)
            if resize:
                graph = scaled(graph, size, complex_graph=True)
            video = ["-filter_complex", graph, "-map", "[v]", "-map", "0:a?"]
        else:
            crop = f"crop=w={cw}:h={ch}:x='{x_expr}':y={y}"
            video = ["-vf", scaled(crop, size, complex_graph=False) if resize else crop]
        cmd = self._ffmpeg + ["-i", str(clip), *video, "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                              "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)]
        r = _run(cmd, timeout=600)
        if r.returncode != 0:
            logger.error(f"Vertical export failed for {clip.name}: {r.stderr.strip()[-300:]}")
            return None
        return out
