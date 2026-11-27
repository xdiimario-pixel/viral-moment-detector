"""Watch a folder and process every new video that lands in it."""
import json
import logging
import queue
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .config import DetectionConfig
from .media.discovery import find_videos, is_candidate_video
from .pipeline import PipelineResult, ViralPipeline

logger = logging.getLogger(__name__)


class ProcessedVideosStore:
    """Remembers which videos were already processed (JSON file in the watch folder)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"Could not read {self.path.name}: {e}")

    @staticmethod
    def _key(video: Path) -> str:
        return str(Path(video).resolve())

    def is_processed(self, video: Path) -> bool:
        with self._lock:
            return self._key(video) in self._data

    def mark_processed(self, result: PipelineResult) -> None:
        with self._lock:
            self._data[self._key(result.video_path)] = result.summary()
            try:
                self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            except Exception as e:
                logger.warning(f"Could not save {self.path.name}: {e}")


class VideoWatcher(FileSystemEventHandler):
    """watchdog handler + a single worker thread that processes videos one at a time."""

    def __init__(self, pipeline: ViralPipeline, store: ProcessedVideosStore):
        self.pipeline = pipeline
        self.config: DetectionConfig = pipeline.config
        self.store = store
        self.queue: queue.Queue[Path] = queue.Queue()
        self.pending: set[Path] = set()
        self.lock = threading.Lock()
        self.running = False
        self.worker = threading.Thread(target=self._work, name="VideoWorker", daemon=True)

    # ---------------------------------------------------------------- queue
    def enqueue(self, path: Path, reason: str = "New video") -> None:
        path = Path(path).resolve()
        if not is_candidate_video(path, self.config.output_folder, self.config.supported_formats):
            return
        with self.lock:
            if path in self.pending:
                return
            self.pending.add(path)
        logger.info(f"{reason}: {path.name}")
        self.queue.put(path)

    def on_created(self, event):
        if event.is_directory:
            for v in find_videos(Path(event.src_path), self.config.output_folder):
                self.enqueue(v, "New video in new folder")
        else:
            self.enqueue(Path(event.src_path))

    def on_moved(self, event):
        if not event.is_directory:
            self.enqueue(Path(event.dest_path), "Moved video")

    def on_modified(self, event):
        if not event.is_directory:
            self.enqueue(Path(event.src_path), "Modified video")

    # --------------------------------------------------------------- worker
    def start(self) -> None:
        self.running = True
        self.worker.start()
        for v in find_videos(self.config.watch_folder, self.config.output_folder, recursive=True):
            if not self.store.is_processed(v):
                self.enqueue(v, "Existing video")

    def stop(self) -> None:
        self.running = False
        self.worker.join(timeout=5)

    def _wait_until_stable(self, path: Path, checks: int = 3, interval: float = 2.0, max_wait: float = 600) -> bool:
        """Wait until the file size stops changing (e.g. a copy has finished)."""
        waited, stable, last = 0.0, 0, -1
        while waited < max_wait and self.running:
            if not path.exists():
                return False
            size = path.stat().st_size
            stable = stable + 1 if size == last and size > 0 else 0
            if stable >= checks:
                return True
            last = size
            time.sleep(interval)
            waited += interval
        return False

    def _work(self) -> None:
        while self.running:
            try:
                path = self.queue.get(timeout=1)
            except queue.Empty:
                continue
            try:
                if self.store.is_processed(path):
                    continue
                if not self._wait_until_stable(path):
                    logger.warning(f"Skipping {path.name}: missing or still being written")
                    continue
                result = self.pipeline.process(path)
                self.store.mark_processed(result)
            except Exception as e:
                logger.error(f"Processing {path.name} failed: {e}", exc_info=True)
            finally:
                with self.lock:
                    self.pending.discard(path)
                self.queue.task_done()


def watch_folder(config: DetectionConfig) -> None:
    """Block and process videos as they appear, until Ctrl+C."""
    config.watch_folder.mkdir(parents=True, exist_ok=True)
    config.output_folder.mkdir(parents=True, exist_ok=True)
    store = ProcessedVideosStore(config.watch_folder / config.state_file)
    handler = VideoWatcher(ViralPipeline(config), store)
    observer = Observer()
    observer.schedule(handler, str(config.watch_folder), recursive=True)
    handler.start()
    observer.start()
    logger.info(f"Watching {config.watch_folder} -> {config.output_folder}. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        observer.stop()
        observer.join()
        handler.stop()
