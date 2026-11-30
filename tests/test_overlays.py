"""On-video title and credit line: burned even with captions off, and kept when the Studio re-renders."""
import json
from pathlib import Path
from types import SimpleNamespace

from viral_detector.clipping import cutter as cutter_mod
from viral_detector.clipping.cutter import VideoCutter
from viral_detector.config import DetectionConfig, ViralityTier
from viral_detector.models import ViralMoment
from viral_detector.studio.workflow import spec_for


def make(tmp: Path, **kw) -> tuple[VideoCutter, ViralMoment, Path, list[str]]:
    cfg = DetectionConfig(watch_folder=tmp, output_folder=tmp, ffmpeg_path=Path("ffmpeg"),
                          ffprobe_path=Path("ffprobe"), **kw)
    cut = VideoCutter(cfg)
    burned: list[str] = []
    cut.burn_captions = lambda clip, ass: burned.append(ass) or True
    clip = tmp / "talk_B_001.mp4"
    clip.write_bytes(b"")
    m = ViralMoment(start_time=10.0, end_time=30.0, duration=20.0, combined_score=50.0, tier=ViralityTier.TIER_B,
                    ai_title="'We run ads'")
    return cut, m, clip, burned


TRANSCRIPT = [{"start": 11.0, "end": 15.0, "text": "Senator, we run ads."}]


def test_credit_is_burned_with_captions_off(tmp_path, monkeypatch):
    monkeypatch.setattr(cutter_mod, "probe_video", lambda *a, **k: SimpleNamespace(width=1080, height=1920))
    cut, m, clip, burned = make(tmp_path, add_captions=False, credit_line="Source: X, CC BY 4.0", burn_title=True)
    cut._finish_clip(tmp_path / "talk.mp4", m, clip, 10.0, 30.0, TRANSCRIPT)
    assert len(burned) == 1                                   # the wide clip (no vertical in this config)
    assert "Source: X, CC BY 4.0" in burned[0] and "We run ads" in burned[0]
    assert ",Pop," not in burned[0]                           # captions are off: no caption lines
    assert m.srt_path is None


def test_credit_is_burned_on_a_clip_without_speech(tmp_path, monkeypatch):
    monkeypatch.setattr(cutter_mod, "probe_video", lambda *a, **k: SimpleNamespace(width=1080, height=1920))
    cut, m, clip, burned = make(tmp_path, add_captions=True, credit_line="Source: X")
    cut._finish_clip(tmp_path / "talk.mp4", m, clip, 40.0, 60.0, TRANSCRIPT)   # no words in 40-60 s
    assert len(burned) == 1 and "Source: X" in burned[0]


def test_nothing_is_burned_without_captions_or_overlays(tmp_path, monkeypatch):
    monkeypatch.setattr(cutter_mod, "probe_video", lambda *a, **k: SimpleNamespace(width=1080, height=1920))
    cut, m, clip, burned = make(tmp_path, add_captions=False)
    cut._finish_clip(tmp_path / "talk.mp4", m, clip, 10.0, 30.0, TRANSCRIPT)
    assert burned == []


def test_studio_keeps_the_burned_title_and_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(cutter_mod, "probe_video", lambda *a, **k: SimpleNamespace(width=1080, height=1920))
    cut, m, clip, _ = make(tmp_path, add_captions=True, credit_line="Source: X", burn_title=True)
    cut._finish_clip(tmp_path / "talk.mp4", m, clip, 10.0, 30.0, TRANSCRIPT)
    overlay = json.loads(clip.with_suffix(".json").read_text(encoding="utf-8"))["overlay"]
    assert overlay == {"headline": "'We run ads'", "credit": "Source: X"}
    spec = spec_for(m)                      # first open in the Studio
    assert spec.headline == "'We run ads'" and spec.credit == "Source: X"


def test_studio_spec_without_metadata_has_no_overlay(tmp_path):
    clip = tmp_path / "old_clip.mp4"
    m = ViralMoment(start_time=0.0, end_time=20.0, duration=20.0, combined_score=40.0, tier=ViralityTier.TIER_C,
                    clip_path=str(clip))
    spec = spec_for(m)
    assert spec.headline == "" and spec.credit == ""
