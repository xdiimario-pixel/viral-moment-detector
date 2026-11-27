"""Background job queue: process videos one at a time on a worker thread.

The dashboard submits jobs and polls their progress, so the page never freezes while a
video is analysed. One worker only: the GPU, Whisper and the AI judge are shared resources.
"""
from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import DetectionConfig

logger = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"

# (label, progress fraction at which the stage starts) -- matches the pipeline's progress calls
STAGES = [("Load", 0.0), ("Detect", 0.1), ("Rank", 0.6), ("Titles", 0.68), ("Cut", 0.75), ("Done", 1.0)]


def stage_index(progress: float) -> int:
    """Index into STAGES of the stage a job at `progress` is in."""
    current = 0
    for i, (_label, start) in enumerate(STAGES):
        if progress >= start:
            current = i
    return current


@dataclass
class Job:
    id: int
    video: Path
    config: DetectionConfig
    status: str = QUEUED
    progress: float = 0.0
    message: str = "Waiting in queue"
    log: list[str] = field(default_factory=list)
    report_path: Path | None = None
    clips: int = 0
    error: str | None = None
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    @property
    def elapsed(self) -> float:
        if self.started is None:
            return 0.0
        return (self.finished or time.time()) - self.started

    @property
    def active(self) -> bool:
        return self.status in (QUEUED, RUNNING)


class JobManager:
    """`pipeline_factory(config)` returns an object with `.process(video, progress=cb)`.
    Pipelines (and their loaded models) are reused while the settings stay the same."""

    def __init__(self, pipeline_factory: Callable[[DetectionConfig], object] | None = None, max_pipelines: int = 2):
        self._factory = pipeline_factory or _default_factory
        self._pipelines: dict[str, object] = {}
        self._max_pipelines = max_pipelines
        self._queue: queue.Queue[Job] = queue.Queue()
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self.jobs: list[Job] = []
        self._worker = threading.Thread(target=self._work, name="ViralJobWorker", daemon=True)
        self._worker.start()

    def submit(self, video: Path, config: DetectionConfig) -> Job:
        job = Job(next(self._ids), Path(video), config)
        with self._lock:
            self.jobs.append(job)
        self._queue.put(job)
        return job

    def snapshot(self) -> list[Job]:
        with self._lock:
            return list(self.jobs)

    def busy(self) -> bool:
        return any(j.active for j in self.snapshot())

    def clear_finished(self) -> None:
        with self._lock:
            self.jobs = [j for j in self.jobs if j.active]

    def wait(self, job: Job, timeout: float = 600.0) -> Job:
        """Block until a job finishes (used by tests and scripts)."""
        deadline = time.time() + timeout
        while job.active and time.time() < deadline:
            time.sleep(0.05)
        return job

    def _pipeline(self, config: DetectionConfig):
        key = repr(config)
        if key not in self._pipelines:
            if len(self._pipelines) >= self._max_pipelines:
                self._pipelines.pop(next(iter(self._pipelines)))
            self._pipelines[key] = self._factory(config)
        return self._pipelines[key]

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            job.status, job.started, job.message = RUNNING, time.time(), "Loading models..."

            def on_progress(frac: float, msg: str, job=job) -> None:
                job.progress, job.message = frac, msg
                job.log.append(msg)

            try:
                result = self._pipeline(job.config).process(job.video, progress=on_progress)
                job.report_path = job.config.output_folder / job.video.stem / "report.json"
                job.clips = getattr(result, "clips_created", 0)
                job.status, job.progress = DONE, 1.0
                job.message = f"Done: {job.clips} clips"
            except Exception as e:
                logger.error(f"Job {job.id} ({job.video.name}) failed: {e}")
                job.status, job.error = FAILED, f"{type(e).__name__}: {e}"
                job.message = "Failed"
                job.log.append(traceback.format_exc())
            finally:
                job.finished = time.time()
                self._queue.task_done()


def _default_factory(config: DetectionConfig):
    from .pipeline import ViralPipeline
    return ViralPipeline(config)
