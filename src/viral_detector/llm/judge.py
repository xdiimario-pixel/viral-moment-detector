"""AI judge: rate transcript windows as standalone short-form clips with a local LLM.

Pure logic (standard library + a client object), so it is unit-tested with a fake client.

Flow: transcript segments -> overlapping ~40 s windows -> batches of windows per request
-> structured JSON ratings (hook / standalone / payoff / emotion + reason) -> 0-100 score
-> timeline events. Ratings are cached by (model, prompt version, text), so re-running a
video costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROMPT_VERSION = 1
CRITERIA_WEIGHTS = {"standalone": 0.3, "payoff": 0.3, "hook": 0.2, "emotion": 0.2}

SYSTEM_PROMPT = """You are a senior short-form video editor (TikTok, Reels, YouTube Shorts).
You rate transcript excerpts from long videos as candidate clips. Be strict: most excerpts
of a normal conversation are 2-5. Reserve 8-10 for excerpts you would confidently post.

Rate each excerpt from 0 to 10 on:
- hook: would the first sentence make a scrolling viewer stop? (a bold claim, question, surprise)
- standalone: does it make complete sense WITHOUT the rest of the video? (no "as I said", no
  unexplained references; a viewer with zero context understands it)
- payoff: is there a punchline, reveal, insight, strong opinion or satisfying ending?
- emotion: humor, surprise, conflict, vulnerability or excitement

Anchors: logistics, greetings, sponsor reads, "let's move on" -> 0-2 everywhere.
A clear, surprising, self-contained claim with a takeaway -> hook 7+, standalone 7+, payoff 7+.

For each excerpt also give a reason: one short sentence (max 15 words) on what makes it work
or fail as a clip. Judge only the words; ignore transcription typos."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "hook": {"type": "integer"},
                    "standalone": {"type": "integer"},
                    "payoff": {"type": "integer"},
                    "emotion": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "hook", "standalone", "payoff", "emotion", "reason"],
            },
        }
    },
    "required": ["clips"],
}


COPY_PROMPT_VERSION = 2

COPY_SYSTEM_PROMPT = """You write the post text for short-form video clips (TikTok, Reels, Shorts).
Always write in the SAME language the transcript is spoken in. Never translate.
For each clip transcript write:
- title: a scroll-stopping title, max 60 characters. Specific and
  curiosity-driven, no clickbait lies, no quotes around it, at most one emoji.
- hashtags: 3 to 5 relevant hashtags, lowercase, no spaces, mixing one broad and several niche ones."""

COPY_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "title": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "title", "hashtags"],
            },
        }
    },
    "required": ["clips"],
}


@dataclass
class ClipCopy:
    title: str
    hashtags: list[str]


def clean_hashtag(tag: str) -> str:
    """'#Productivity Tips!' -> '#productivitytips'. Keeps letters/digits from any language."""
    body = "".join(ch for ch in str(tag).lower() if ch.isalnum() or ch == "_")
    return f"#{body}" if body else ""


def _scripts(text: str) -> set[str]:
    """Writing systems used by the letters in text ('LATIN', 'CJK', 'ARABIC', ...)."""
    out = set()
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            out.add(name.split(" ")[0] if name else "?")
    return out


def matches_language(copy: str, source: str) -> bool:
    """False when the AI wrote in a script the clip doesn't use (e.g. a Chinese title for English speech)."""
    return _scripts(copy) <= _scripts(source) if _scripts(source) else True


def parse_copy(data: dict, expected_ids: set[int], max_tags: int = 5) -> dict[int, ClipCopy]:
    """Validated title + hashtags per clip id."""
    out: dict[int, ClipCopy] = {}
    for item in data.get("clips", []) if isinstance(data, dict) else []:
        try:
            cid = int(item["id"])
            if cid not in expected_ids:
                continue
            title = " ".join(str(item.get("title", "")).split()).strip(" \"'")[:80]
            tags: list[str] = []
            for raw in item.get("hashtags", []) or []:
                tag = clean_hashtag(raw)
                if tag and tag not in tags:
                    tags.append(tag)
            if title:
                out[cid] = ClipCopy(title=title, hashtags=tags[:max_tags])
        except (KeyError, TypeError, ValueError):
            continue
    return out


@dataclass(frozen=True)
class Window:
    id: int
    start: float
    end: float
    text: str


@dataclass
class Judgement:
    hook: int
    standalone: int
    payoff: int
    emotion: int
    reason: str

    @property
    def score(self) -> float:
        """0-100 weighted score."""
        return sum(getattr(self, k) * w for k, w in CRITERIA_WEIGHTS.items()) * 10


# ------------------------------------------------------------------ windows
def make_windows(segments: list[dict], window_sec: float = 40.0, stride_sec: float = 20.0,
                 min_words: int = 12) -> list[Window]:
    """Overlapping windows of whole transcript segments (sentences), about `window_sec` long.

    A new window starts every ~`stride_sec`, always on a segment boundary, so no window
    begins or ends mid-sentence.
    """
    windows: list[Window] = []
    next_start = float("-inf")
    for i, seg in enumerate(segments):
        if seg["start"] < next_start:
            continue
        parts, end = [], seg["end"]
        for s in segments[i:]:
            if parts and s["end"] - seg["start"] > window_sec:
                break
            parts.append(str(s["text"]).strip())
            end = s["end"]
        text = " ".join(p for p in parts if p)
        if len(text.split()) >= min_words:
            windows.append(Window(len(windows), float(seg["start"]), float(end), text))
        next_start = seg["start"] + stride_sec
        if end >= segments[-1]["end"]:
            break
    return windows


def build_user_prompt(windows: list[Window]) -> str:
    lines = [f"Rate these {len(windows)} excerpts. Return one entry per id.\n"]
    for w in windows:
        lines.append(f"[id {w.id}] ({_mmss(w.start)}-{_mmss(w.end)})\n{w.text}\n")
    return "\n".join(lines)


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def parse_response(data: dict, expected_ids: set[int]) -> dict[int, Judgement]:
    """Validated judgements by window id. Unknown ids are ignored; ratings are clamped to 0-10."""
    out: dict[int, Judgement] = {}
    for item in data.get("clips", []) if isinstance(data, dict) else []:
        try:
            wid = int(item["id"])
            if wid not in expected_ids:
                continue
            vals = {k: max(0, min(10, int(item[k]))) for k in CRITERIA_WEIGHTS}
            out[wid] = Judgement(reason=str(item.get("reason", "")).strip()[:200], **vals)
        except (KeyError, TypeError, ValueError):
            continue
    return out


# -------------------------------------------------------------------- cache
class JudgeCache:
    """JSON file of judgements keyed by hash(model, prompt version, window text)."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._data = {}

    @staticmethod
    def key(model: str, text: str, kind: str = "judge") -> str:
        version = PROMPT_VERSION if kind == "judge" else COPY_PROMPT_VERSION
        return hashlib.sha1(f"{kind}|{model}|{version}|{text}".encode()).hexdigest()

    def get(self, model: str, text: str) -> Judgement | None:
        raw = self._data.get(self.key(model, text))
        return Judgement(**raw) if raw else None

    def put(self, model: str, text: str, judgement: Judgement) -> None:
        with self._lock:
            self._data[self.key(model, text)] = asdict(judgement)

    def get_copy(self, model: str, text: str) -> ClipCopy | None:
        raw = self._data.get(self.key(model, text, "copy"))
        return ClipCopy(**raw) if raw else None

    def put_copy(self, model: str, text: str, copy: ClipCopy) -> None:
        with self._lock:
            self._data[self.key(model, text, "copy")] = asdict(copy)

    def save(self) -> None:
        if not self.path:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data), encoding="utf-8")


# -------------------------------------------------------------------- judge
class TranscriptJudge:
    def __init__(self, client, model: str, cache: JudgeCache | None = None, batch_size: int = 4,
                 options: dict | None = None):
        self.client = client
        self.model = model
        self.cache = cache or JudgeCache(None)
        self.batch_size = max(1, batch_size)
        self.options = {"num_ctx": 4096, **(options or {})}

    def _ask(self, batch: list[Window]) -> dict[int, Judgement]:
        data = self.client.chat_json(self.model, SYSTEM_PROMPT, build_user_prompt(batch), RESPONSE_SCHEMA,
                                     options=self.options)
        return parse_response(data, {w.id for w in batch})

    def judge(self, windows: list[Window],
              progress: Callable[[int, int], None] | None = None) -> dict[int, Judgement]:
        results: dict[int, Judgement] = {}
        todo = []
        for w in windows:
            cached = self.cache.get(self.model, w.text)
            if cached:
                results[w.id] = cached
            else:
                todo.append(w)
        if todo:
            logger.info(f"AI judge: {len(todo)} windows to rate ({len(windows) - len(todo)} cached)")
        failures = 0
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            try:
                got = self._ask(batch)
            except Exception as e:
                logger.warning(f"AI judge batch failed ({e}); retrying one by one")
                got = {}
            for w in batch:   # anything missing from the batch answer gets a single retry
                if w.id not in got:
                    try:
                        got.update(self._ask([w]))
                    except Exception as e:
                        logger.debug(f"AI judge failed on window {w.id}: {e}")
            for w in batch:
                if w.id in got:
                    results[w.id] = got[w.id]
                    self.cache.put(self.model, w.text, got[w.id])
                else:
                    failures += 1
            if progress:
                progress(min(i + self.batch_size, len(todo)), len(todo))
        self.cache.save()
        if failures:
            logger.warning(f"AI judge could not rate {failures}/{len(windows)} windows")
        return results


    # ------------------------------------------------------- titles & tags
    def write_copy(self, clips: list[tuple[int, str]]) -> dict[int, ClipCopy]:
        """Title + hashtags for each (id, clip transcript). Cached; failures are simply skipped."""
        out: dict[int, ClipCopy] = {}
        todo = []
        for cid, text in clips:
            cached = self.cache.get_copy(self.model, text)
            if cached:
                out[cid] = cached
            elif text.strip():
                todo.append((cid, text))
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            prompt = "\n".join([f"Write a title and hashtags for each of these {len(batch)} clips, "
                                "in the language each transcript is spoken in.\n"]
                                + [f"[id {cid}]\n{text[:1500]}\n" for cid, text in batch])
            try:
                data = self.client.chat_json(self.model, COPY_SYSTEM_PROMPT, prompt, COPY_SCHEMA,
                                             options=self.options)
                got = parse_copy(data, {cid for cid, _ in batch})
            except Exception as e:
                logger.warning(f"AI titles failed for a batch: {e}")
                got = {}
            for cid, text in batch:
                copy = got.get(cid)
                if copy and not matches_language(copy.title + " " + " ".join(copy.hashtags), text):
                    logger.debug(f"AI title in the wrong language, skipped: {copy.title!r}")
                    continue
                if copy:
                    out[cid] = got[cid]
                    self.cache.put_copy(self.model, text, got[cid])
        self.cache.save()
        return out


# ---------------------------------------------------------- timeline output
def window_events(windows: list[Window], judgements: dict[int, Judgement], step: float = 1.0,
                  min_score: float = 30.0) -> list[tuple[float, float]]:
    """(time, score) every `step` seconds across each well-rated window; overlaps keep the max."""
    best: dict[float, float] = {}
    for w in windows:
        j = judgements.get(w.id)
        if not j or j.score < min_score:
            continue
        t = w.start
        while t <= w.end:
            key = round(t, 2)
            best[key] = max(best.get(key, 0.0), j.score)
            t += step
    return sorted(best.items())


def best_reason(windows: list[Window], judgements: dict[int, Judgement], start: float, end: float
                ) -> tuple[str, float] | None:
    """Reason and score of the best-rated window overlapping [start, end] by at least half the clip."""
    best = None
    for w in windows:
        j = judgements.get(w.id)
        overlap = min(w.end, end) - max(w.start, start)
        if j and j.reason and overlap >= 0.5 * min(end - start, w.end - w.start):
            if best is None or j.score > best[1]:
                best = (j.reason, j.score)
    return best
