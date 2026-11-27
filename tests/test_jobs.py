import threading
from pathlib import Path

from viral_detector.config import DetectionConfig
from viral_detector.jobs import DONE, FAILED, QUEUED, JobManager


def cfg(tmp_path, **kw):
    return DetectionConfig(watch_folder=tmp_path, output_folder=tmp_path / "out", ffmpeg_path=Path("ffmpeg"),
                           ffprobe_path=Path("ffprobe"), **kw)


class FakePipeline:
    created = 0

    def __init__(self, config, gate=None, fail_on=None):
        FakePipeline.created += 1
        self.gate, self.fail_on = gate, fail_on

    def process(self, video, progress=None):
        if self.gate:
            self.gate.wait(5)
        progress(0.5, "Halfway")
        if self.fail_on and video.name == self.fail_on:
            raise RuntimeError("boom")

        class R:
            clips_created = 3
        return R()


def test_jobs_run_in_order_and_report_progress(tmp_path):
    gate = threading.Event()
    FakePipeline.created = 0
    mgr = JobManager(lambda c: FakePipeline(c, gate=gate, fail_on="bad.mp4"))
    a = mgr.submit(tmp_path / "a.mp4", cfg(tmp_path))
    b = mgr.submit(tmp_path / "bad.mp4", cfg(tmp_path))
    assert b.status == QUEUED and mgr.busy()            # second job waits while the first runs
    gate.set()
    mgr.wait(a)
    mgr.wait(b)
    assert a.status == DONE and a.clips == 3 and a.progress == 1.0 and "Halfway" in a.log
    assert a.report_path == tmp_path / "out" / "a" / "report.json"
    assert b.status == FAILED and "boom" in b.error and not mgr.busy()
    assert FakePipeline.created == 1                    # same settings -> models loaded once
    mgr.clear_finished()
    assert mgr.snapshot() == []


def test_new_settings_get_a_new_pipeline(tmp_path):
    FakePipeline.created = 0
    mgr = JobManager(lambda c: FakePipeline(c))
    mgr.wait(mgr.submit(tmp_path / "a.mp4", cfg(tmp_path)))
    mgr.wait(mgr.submit(tmp_path / "b.mp4", cfg(tmp_path, processing_mode="fast")))
    assert FakePipeline.created == 2
