import numpy as np

from viral_detector.jobs import STAGES, stage_index
from viral_detector.scoring.timeline import Timeline


def test_compact_keeps_spikes_and_limits_size():
    fused = np.zeros(4000)
    fused[1234] = 87.3                                    # a single-bin spike
    tl = Timeline(step=0.5, duration=2000.0, fused=fused, per_method={}, threshold=12.34)
    c = tl.compact(max_points=600)
    assert len(c["values"]) <= 600 and max(c["values"]) == 87.3
    assert c["step"] * len(c["values"]) >= 1999 and c["threshold"] == 12.3


def test_compact_short_video_untouched():
    tl = Timeline(step=0.5, duration=5.0, fused=np.arange(11, dtype=float), per_method={}, threshold=0.0)
    assert tl.compact()["values"] == [float(i) for i in range(11)] and tl.compact()["step"] == 0.5


def test_stage_index_follows_pipeline_progress():
    labels = [label for label, _ in STAGES]
    assert labels[stage_index(0.0)] == "Load"
    assert labels[stage_index(0.3)] == "Detect"
    assert labels[stage_index(0.69)] == "Titles"
    assert labels[stage_index(0.8)] == "Cut"
    assert labels[stage_index(1.0)] == "Done"
