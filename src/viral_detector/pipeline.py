"""End-to-end processing of one video: analyze -> rank -> cut. Used by the CLI, watcher and dashboard."""
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .analyzer import MomentAnalyzer
from .clipping.cutter import VideoCutter
from .config import DetectionConfig, ViralityTier
from .media.audio import clear_audio_cache
from .models import ViralMoment

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]   # (fraction 0-1, message)


@dataclass
class PipelineResult:
    video_path: Path
    moments: list[ViralMoment]
    transcript: list[dict] | None
    clips: list[Path]
    detector_errors: dict[str, str]
    detector_times: dict[str, float]
    elapsed_sec: float
    finished_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    timeline: dict | None = None   # compact score curve (Timeline.compact) for the dashboard chart

    @property
    def clips_created(self) -> int:
        return sum(1 for m in self.moments if m.clip_path)

    @property
    def tier_counts(self) -> dict[str, int]:
        return {t.value: sum(1 for m in self.moments if m.tier == t) for t in ViralityTier}

    def summary(self) -> dict:
        scores = [m.combined_score for m in self.moments]
        return {
            "video": self.video_path.name,
            "video_path": str(self.video_path),
            "moments": len(self.moments),
            "clips_created": self.clips_created,
            "failed_clips": len(self.moments) - self.clips_created,
            "tiers": self.tier_counts,
            "average_score": round(sum(scores) / len(scores), 2) if scores else 0.0,
            "processing_time_sec": round(self.elapsed_sec, 1),
            "detector_errors": self.detector_errors,
            "detector_times_sec": {k: round(v, 1) for k, v in self.detector_times.items()},
            "finished_at": self.finished_at,
        }

    def write_report(self, path: Path) -> None:
        """JSON report: summary, every moment, and the transcript (needed to re-cut clips later)."""
        moments = []
        for m in self.moments:
            d = asdict(m)
            d["tier"] = m.tier.value
            moments.append(d)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"summary": self.summary(), "moments": moments, "timeline": self.timeline,
                "transcript": self.transcript}
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


REPORT_NAME = "report.json"


def load_report(path: Path) -> PipelineResult:
    """Rebuild a PipelineResult from a saved report.json (for the dashboard's past results)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    s = data.get("summary", {})
    fields = set(ViralMoment.__dataclass_fields__)
    moments = []
    for raw in data.get("moments", []):
        raw = {k: v for k, v in raw.items() if k in fields}
        raw["tier"] = ViralityTier(raw.get("tier", "C"))
        moments.append(ViralMoment(**raw))
    video = Path(s.get("video_path") or Path(path).parent / s.get("video", "video.mp4"))
    clips = [Path(m.clip_path) for m in moments if m.clip_path]
    return PipelineResult(video, moments, data.get("transcript"), clips, s.get("detector_errors", {}),
                          s.get("detector_times_sec", {}), float(s.get("processing_time_sec", 0.0)),
                          finished_at=s.get("finished_at", ""), timeline=data.get("timeline"))


def list_reports(output_folder: Path) -> list[Path]:
    """Saved reports in an output folder, newest first."""
    folder = Path(output_folder)
    if not folder.exists():
        return []
    return sorted(folder.glob(f"*/{REPORT_NAME}"), key=lambda p: p.stat().st_mtime, reverse=True)


class ViralPipeline:
    """Holds the loaded models, so reuse one instance for many videos."""

    def __init__(self, config: DetectionConfig):
        config.apply_mode()
        self.config = config
        self.analyzer = MomentAnalyzer(config)
        self.cutter = VideoCutter(config)

    def process(self, video_path: Path, progress: ProgressCallback | None = None, cut: bool = True) -> PipelineResult:
        def report(frac: float, msg: str) -> None:
            logger.info(msg)
            if progress:
                progress(frac, msg)

        video = Path(video_path).resolve()
        start = time.perf_counter()
        try:
            report(0.05, f"Analyzing {video.name}")
            moments, transcript = self.analyzer.analyze_video(video, progress=report)
            report(0.75, f"Found {len(moments)} moments")
            clips: list[Path] = []
            if cut and moments:
                report(0.8, "Cutting clips, vertical versions and captions")
                clips = self.cutter.cut_moments(video, moments, transcript)
            result = PipelineResult(video, moments, transcript, clips, dict(self.analyzer.detector_errors),
                                    dict(self.analyzer.detector_times), time.perf_counter() - start,
                                    timeline=self.analyzer.last_timeline)
            result.write_report(self.config.output_folder / video.stem / REPORT_NAME)
            report(1.0, f"Done: {result.clips_created}/{len(moments)} clips in {result.elapsed_sec:.0f}s")
            return result
        finally:
            clear_audio_cache()
