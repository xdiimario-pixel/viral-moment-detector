"""The FFmpeg graph builder (pure). render.py imports the cutter (OpenCV), so skip without it (CI)."""
import pytest

pytest.importorskip("cv2")

from viral_detector.studio.render import cut_filter
from viral_detector.studio.spec import ClipSpec


def test_cut_filter_joins_kept_parts_relative_to_seek():
    spec = ClipSpec(start=10.0, end=20.0, removed=[[12.0, 13.0]])
    graph, outs = cut_filter(spec, audio=True)
    assert "[0:v]trim=start=0.000:end=2.000" in graph and "[0:v]trim=start=3.000:end=10.000" in graph
    assert "[0:a]atrim=start=3.000:end=10.000" in graph
    assert "concat=n=2:v=1:a=1[vc][ac]" in graph and outs == ["[vc]", "[ac]"]


def test_cut_filter_without_audio_and_with_preview_scale():
    graph, outs = cut_filter(ClipSpec(start=0.0, end=5.0), audio=False, height=480)
    assert "atrim" not in graph and "concat=n=1:v=1:a=0[vc]" in graph
    assert graph.endswith("[vc]scale=-2:480[vs]") and outs == ["[vs]"]
