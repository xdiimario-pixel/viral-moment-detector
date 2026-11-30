"""Glue between the Studio UI, specs, the renderer and the saved analysis report."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import DetectionConfig, ViralityTier
from ..models import ViralMoment
from .spec import ClipSpec, SpecStore


def burned_overlay(clip_path: Path) -> tuple[str, str]:
    """(headline, credit) burned into a clip when it was cut, from its .json metadata ("" if none)."""
    try:
        meta = json.loads(Path(clip_path).with_suffix(".json").read_text(encoding="utf-8"))
        overlay = meta.get("overlay") or {}
        return str(overlay.get("headline") or ""), str(overlay.get("credit") or "")
    except (OSError, ValueError, AttributeError):
        return "", ""


def spec_for(moment: ViralMoment, aspect: str = "9:16", tracking: bool = True) -> ClipSpec:
    """The clip's current spec; on first open, build one from what the AI produced and save it as
    the original (so "reset to AI" always works). A title or credit burned into the clip is kept."""
    store = SpecStore(Path(moment.clip_path))
    if store.current:
        return store.current
    headline, credit = burned_overlay(Path(moment.clip_path))
    spec = ClipSpec(
        start=moment.clip_start if moment.clip_start is not None else moment.start_time,
        end=moment.clip_end if moment.clip_end is not None else moment.end_time,
        title=moment.ai_title or "", hashtags=list(moment.ai_hashtags or []),
        headline=headline, credit=credit,
    )
    spec.framing.aspect = aspect
    spec.framing.mode = "track" if tracking else "center"
    store.save(spec)
    return spec


def apply_render(moment: ViralMoment, spec: ClipSpec, outputs: dict) -> None:
    """Point the moment at the freshly rendered files and copy the edited fields onto it."""
    moment.clip_start, moment.clip_end = spec.start, spec.end
    moment.start_time, moment.end_time, moment.duration = spec.start, spec.end, spec.duration
    moment.ai_title, moment.ai_hashtags = spec.title or None, list(spec.hashtags)
    moment.clip_path = str(outputs["wide"])
    moment.vertical_path = str(outputs["vertical"]) if outputs.get("vertical") else None
    moment.srt_path = str(outputs["srt"]) if outputs.get("srt") else None


def new_manual_moment(output_folder: Path, video: Path, start: float, end: float, existing: list[ViralMoment]
                      ) -> ViralMoment:
    """A hand-made clip, stored under <output>/<video>/manual/."""
    n = 1 + sum(1 for m in existing if m.manual)
    path = Path(output_folder) / video.stem / "manual" / f"{video.stem}_M_{n:03d}.mp4"
    return ViralMoment(start_time=start, end_time=end, duration=end - start, combined_score=0.0,
                       tier=ViralityTier.TIER_B, manual=True, clip_path=str(path), clip_start=start, clip_end=end,
                       explanations=["Made by hand in the Studio"])


def clip_text(transcript: list[dict] | None, start: float, end: float) -> str:
    return " ".join(s["text"] for s in transcript or [] if s["end"] > start and s["start"] < end)


def regenerate_copy(config: DetectionConfig, text: str) -> tuple[str, list[str]] | None:
    """A fresh AI title + hashtags (no cache, some randomness so it differs from the last one)."""
    from ..llm.judge import JudgeCache, TranscriptJudge
    from ..llm.ollama import OllamaClient
    judge = TranscriptJudge(OllamaClient(config.llm_url, timeout=config.llm_timeout_sec), config.llm_model,
                            JudgeCache(None), options={"temperature": 0.6})
    for _ in range(3):  # the small model occasionally drifts into another language; those are rejected
        got = judge.write_copy([(0, text)])
        if 0 in got:
            return got[0].title, got[0].hashtags
    return None
