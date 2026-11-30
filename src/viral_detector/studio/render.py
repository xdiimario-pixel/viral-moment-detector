"""Turn a ClipSpec into video: cut out removed parts, crop vertical, burn styled captions."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from ..clipping.captions import generate_srt, generate_styled_ass
from ..clipping.cutter import VideoCutter, _run
from ..config import DetectionConfig
from ..media.probe import probe_video
from .spec import ClipSpec
from .transcript_tools import retime_for_cuts

logger = logging.getLogger(__name__)

SUFFIX = {"9:16": "vertical", "4:5": "portrait", "1:1": "square"}


def has_audio(video: Path, ffprobe: Path) -> bool:
    cmd = [str(ffprobe), "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
           str(video)]
    try:
        return bool(subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                                   stdin=subprocess.DEVNULL).stdout.strip())
    except Exception:
        return True


def cut_filter(spec: ClipSpec, audio: bool, height: int | None = None) -> tuple[str, list[str]]:
    """filter_complex that keeps `spec.kept_ranges()` (relative to a seek to spec.start) and joins them.
    Returns (filter, output labels)."""
    base, parts, inputs = spec.start, [], []
    ranges = spec.kept_ranges()
    for i, (a, b) in enumerate(ranges):
        parts.append(f"[0:v]trim=start={a - base:.3f}:end={b - base:.3f},setpts=PTS-STARTPTS[v{i}]")
        inputs.append(f"[v{i}]")
        if audio:
            parts.append(f"[0:a]atrim=start={a - base:.3f}:end={b - base:.3f},asetpts=PTS-STARTPTS[a{i}]")
            inputs.append(f"[a{i}]")
    parts.append(f"{''.join(inputs)}concat=n={len(ranges)}:v=1:a={int(audio)}[vc]{'[ac]' if audio else ''}")
    vout = "[vc]"
    if height:
        parts.append(f"[vc]scale=-2:{height}[vs]")
        vout = "[vs]"
    return ";".join(parts), [vout] + (["[ac]"] if audio else [])


class StudioRenderer:
    def __init__(self, config: DetectionConfig):
        self.config = config
        self.cutter = VideoCutter(config)

    def _cut(self, video: Path, spec: ClipSpec, out: Path, preview: bool) -> None:
        audio = has_audio(video, self.config.ffprobe_path)
        graph, outs = cut_filter(spec, audio, height=480 if preview else None)
        cmd = [str(self.config.ffmpeg_path), "-nostdin", "-y", "-loglevel", "error",
               "-ss", f"{spec.start:.3f}", "-t", f"{spec.end - spec.start + 0.05:.3f}", "-i", str(video),
               "-filter_complex", graph]
        for label in outs:
            cmd += ["-map", label]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast" if preview else "veryfast", "-crf", "30" if preview else "20",
                "-pix_fmt", "yuv420p"]
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
        cmd += ["-movflags", "+faststart", str(out)]
        r = _run(cmd, timeout=1800)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"Cutting failed: {r.stderr.strip()[-300:]}")

    @staticmethod
    def _needs_burn(spec: ClipSpec, segments: list[dict]) -> bool:
        return bool((segments and spec.captions.mode != "off") or spec.headline.strip() or spec.credit.strip())

    def _burn(self, target: Path, spec: ClipSpec, segments: list[dict]) -> None:
        info = probe_video(target, self.config.ffprobe_path)
        c = spec.captions
        ass = generate_styled_ass(segments, 0.0, spec.duration, info.width, info.height, uppercase=c.uppercase,
                                  size=c.size, position=c.position, words_per_line=c.words_per_line,
                                  highlight=c.highlight, mode=c.mode, headline=spec.headline, credit=spec.credit)
        if not self.cutter.burn_captions(target, ass):
            raise RuntimeError(f"Caption burn failed for {target.name}")

    def render(self, video: Path, spec: ClipSpec, transcript: list[dict] | None, wide_out: Path,
               preview: bool = False) -> dict[str, Path | None]:
        """Render the clip. Full quality writes the wide clip (`wide_out`), its vertical version next
        to it and an .srt; preview writes only `<clip>.preview.mp4` (vertical, 480p, fastest settings)."""
        spec.validate()
        video, wide_out = Path(video).resolve(), Path(wide_out)
        wide_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = wide_out.with_name(wide_out.stem + "_studio_tmp.mp4")
        segments = retime_for_cuts(transcript, spec) if transcript else []
        result: dict[str, Path | None] = {"wide": None, "vertical": None, "srt": None, "preview": None}
        try:
            self._cut(video, spec, tmp, preview)
            f = spec.framing
            if preview:
                out = wide_out.with_name(wide_out.stem + ".preview.mp4")
                vertical = self.cutter.make_vertical(tmp, out=out, aspect=f.aspect, mode=f.mode, x=f.x,
                                                     preset="ultrafast", crf=30, out_width=0)   # stay 480p
                if vertical is None:
                    shutil.copyfile(tmp, out)
                if self._needs_burn(spec, segments):
                    self._burn(out, spec, segments)
                result["preview"] = out
                return result

            shutil.copyfile(tmp, wide_out)
            result["wide"] = wide_out
            vertical_out = wide_out.with_name(f"{wide_out.stem}_{SUFFIX[f.aspect]}.mp4")
            for stale in SUFFIX.values():   # an aspect change leaves no outdated version behind
                old = wide_out.with_name(f"{wide_out.stem}_{stale}.mp4")
                if old != vertical_out:
                    old.unlink(missing_ok=True)
            result["vertical"] = self.cutter.make_vertical(tmp, out=vertical_out, aspect=f.aspect, mode=f.mode,
                                                           x=f.x)
            if segments:
                srt = wide_out.with_suffix(".srt")
                srt.write_text(generate_srt(segments, 0.0, spec.duration), encoding="utf-8")
                result["srt"] = srt
            if self._needs_burn(spec, segments):
                for target in filter(None, [result["wide"], result["vertical"]]):
                    self._burn(target, spec, segments)
            wide_out.with_name(wide_out.stem + ".preview.mp4").unlink(missing_ok=True)
            return result
        finally:
            tmp.unlink(missing_ok=True)
