from pathlib import Path

import pytest

from viral_detector.config import DetectionConfig


@pytest.fixture
def make_config(tmp_path):
    def _make(**kw) -> DetectionConfig:
        kw.setdefault("watch_folder", tmp_path / "in")
        kw.setdefault("output_folder", tmp_path / "out")
        return DetectionConfig(ffmpeg_path=Path("ffmpeg"), ffprobe_path=Path("ffprobe"), **kw)
    return _make
