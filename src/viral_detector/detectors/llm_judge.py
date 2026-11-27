"""AI judge detector: a local LLM (Ollama) rates transcript windows as standalone clips."""
from pathlib import Path

from ..config import DetectionConfig, DetectionMethod
from ..llm.judge import (
    ClipCopy,
    JudgeCache,
    Judgement,
    TranscriptJudge,
    Window,
    best_reason,
    make_windows,
    window_events,
)
from ..llm.ollama import OllamaClient
from ..models import DetectionResult
from .base import TranscriptDetector

CACHE_FILE = ".ai_judge_cache.json"


class LLMJudgeDetector(TranscriptDetector):
    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.LLM_JUDGE)
        self.client = OllamaClient(config.llm_url, timeout=config.llm_timeout_sec)
        self.windows: list[Window] = []
        self.judgements: dict[int, Judgement] = {}

    def check_ready(self) -> tuple[bool, str]:
        return self.client.check_ready(self.config.llm_model)

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        cfg = self.config
        segments = self.transcript(video_path)
        self.windows = make_windows(segments, cfg.llm_window_sec, cfg.llm_stride_sec) if segments else []
        if not self.windows:
            self.judgements = {}
            return []
        cache = JudgeCache(cfg.output_folder / CACHE_FILE)
        judge = TranscriptJudge(self.client, cfg.llm_model, cache, cfg.llm_batch_size)

        def progress(done: int, total: int) -> None:
            self.logger.info(f"AI judge: {done}/{total} windows rated")

        self.judgements = judge.judge(self.windows, progress)
        if self.judgements:
            top = max(self.judgements.values(), key=lambda j: j.score)
            self.logger.info(f"AI judge rated {len(self.judgements)} windows; best {top.score:.0f}: {top.reason}")
        return [self.result(t, s) for t, s in window_events(self.windows, self.judgements, 1.0, cfg.llm_min_score)]

    def reason_for(self, start: float, end: float) -> tuple[str, float] | None:
        return best_reason(self.windows, self.judgements, start, end)

    def write_copy(self, clips: list[tuple[int, str]]) -> dict[int, ClipCopy]:
        """AI titles + hashtags for the final clips (id, transcript text)."""
        cfg = self.config
        judge = TranscriptJudge(self.client, cfg.llm_model, JudgeCache(cfg.output_folder / CACHE_FILE),
                                cfg.llm_batch_size)
        return judge.write_copy(clips)
