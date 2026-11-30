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
import re
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Tried and reverted: telling the model not to mark down short, awkward exchanges (v2). On the Senate
# hearing it didn't raise the famous exchanges ("Senator, we run ads" stayed ~20/100) and top-20 recall
# fell from 1/5 to 0/5, so v1 stays.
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


COPY_PROMPT_VERSION = 5

COPY_SYSTEM_PROMPT = """You write the post text for short-form video clips (TikTok, Reels, Shorts).
Always write in the SAME language the transcript is spoken in. Never translate.
The transcript has no speaker names, and several people may be talking. Do not say who said something
unless the transcript itself makes it clear. A sentence starting with a title or name followed by a comma
("Senator, we run ads.") is someone talking TO that person, not that person talking.
Never invent names, dates, years or numbers.
For each clip transcript write:
- title: a scroll-stopping title, max 60 characters, built around the clip's most striking line: quote
  or paraphrase the punchline, reveal or bold claim (a short quote in quotation marks works well).
  Don't just name the topic ("Facebook's business model" is weak; "'We run ads'" is strong).
  No clickbait lies, at most one emoji.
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


# The clip check only labels what the speaker is doing. Asking a 3B model to also rate a single clip
# 0-10 gave noise (the same clip scored 80, 0 and 72 on three tries), so it doesn't rate.
CLIP_PROMPT_VERSION = 3
CLIP_KINDS = ("point", "intro", "transition", "question")

CLIP_SYSTEM_PROMPT = """You check candidate short-form clips cut from a long video (talk, interview, podcast, hearing).
Read the clip transcript and say what the speaker is doing in it:
- point: makes a claim, tells a story, gives an opinion, insight, tip, joke or answer that works on its own.
  A question followed by its answer, even a very short answer, is a point.
- intro: introduces a guest, an organization or the event; welcomes, thanks, bios, sponsor reads, housekeeping
- transition: host or moderator logistics: handing over, announcing or reading out a question, moving on,
  wrapping up
- question: someone asks a question and the clip ends before it is answered
Pick the kind that describes most of the clip. Give a reason of at most 12 words."""

CLIP_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": list(CLIP_KINDS)}, "reason": {"type": "string"}},
    "required": ["kind", "reason"],
}


@dataclass
class ClipVerdict:
    kind: str
    reason: str


def parse_clip_verdict(data: dict) -> ClipVerdict | None:
    """Validated clip-check answer, or None if the kind isn't one of CLIP_KINDS."""
    if not isinstance(data, dict):
        return None
    kind = str(data.get("kind", "")).strip().lower()
    return ClipVerdict(kind=kind, reason=str(data.get("reason", "")).strip()[:160]) if kind in CLIP_KINDS else None


COMPARE_SYSTEM_PROMPT = """You are a senior short-form video editor (TikTok, Reels, YouTube Shorts).
You get a few candidate clips cut from the same long video. Rank them from the one most likely to go
viral as a standalone short to the least likely. Prefer a strong first line, a surprising, funny or
awkward exchange, a memorable punchline or reveal, a bold opinion, conflict or emotion, and clips that
make sense with zero context. Intros, thanks, procedure and vague explanations rank last."""

COMPARE_SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
                  "required": ["ranking"]}


def parse_ranking(data: dict, n: int) -> list[int]:
    """1-based clip numbers best-first: valid unique entries in the model's order, then any it left out."""
    raw = data.get("ranking", []) if isinstance(data, dict) else []
    seen: list[int] = []
    for x in raw if isinstance(raw, list) else []:
        try:
            k = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= k <= n and k not in seen:
            seen.append(k)
    return seen + [k for k in range(1, n + 1) if k not in seen]


def comparison_groups(n: int, rounds: int, size: int = 4) -> list[list[int]]:
    """Shuffled groups of `size` clip indices per round (seeded, so runs are repeatable); a leftover
    single clip joins the previous group. Every clip appears once per round."""
    import random
    groups = []
    for r in range(rounds):
        ids = list(range(n))
        random.Random(r).shuffle(ids)
        rnd = [ids[g:g + size] for g in range(0, n, size)]
        if len(rnd) > 1 and len(rnd[-1]) == 1:
            lone = rnd.pop()
            rnd[-1] = rnd[-1] + lone
        groups += [g for g in rnd if len(g) >= 2]
    return groups


def combine_rankings(n: int, *rankings: list[int], k: int = 10) -> list[int]:
    """Reciprocal-rank fusion of several best-first orders of indices 0..n-1: a clip either method
    puts near the top stays near the top."""
    pos = [{idx: p for p, idx in enumerate(r, 1)} for r in rankings]
    return sorted(range(n), key=lambda i: -sum(1 / (k + p.get(i, n + 1)) for p in pos))


TRIM_PROMPT_VERSION = 1

TRIM_SYSTEM_PROMPT = """You are a short-form video editor tightening one clip. You get numbered sentences
from a transcript with each one's length in seconds; the current clip is marked. Pick the first and last
sentence of the best version of this clip:
- Start on the hook: the question that the moment answers, or the first line of the bold claim. Never
  start after the sentence that holds the main punchline or bold statement; include it.
- End right after the payoff: the answer, punchline or conclusion. Do not run on into a new topic, a new
  question, thanks or logistics.
- Keep the clip's main point, and keep it between 10 and 60 seconds long."""

TRIM_SCHEMA = {"type": "object", "properties": {"first": {"type": "integer"}, "last": {"type": "integer"}},
               "required": ["first", "last"]}


def parse_trim(data: dict, n: int) -> tuple[int, int] | None:
    """(first, last) 1-based sentence numbers, or None if missing or out of range."""
    try:
        first, last = int(data["first"]), int(data["last"])
    except (KeyError, TypeError, ValueError):
        return None
    return (first, last) if 1 <= first <= last <= n else None


def trim_prompt(sentences: list[tuple[str, float]], clip_first: int, clip_last: int) -> str:
    """Numbered sentences (1-based) with durations; the current clip's range is marked."""
    lines = [f"The current clip is sentences {clip_first}-{clip_last}.\n"]
    for k, (text, secs) in enumerate(sentences, 1):
        mark = " (in clip)" if clip_first <= k <= clip_last else ""
        lines.append(f"[{k}] ({secs:.0f}s){mark} {text}")
    return "\n".join(lines)


ROLE_WORDS = ("senator", "chairman", "chairwoman", "congressman", "congresswoman", "representative",
              "president", "minister", "governor", "judge", "professor", "doctor", "host", "moderator")


def misattributed_roles(title: str, text: str) -> list[str]:
    """Role words in the title ("Senator Explains...") that the transcript only uses to address someone
    ("Senator, we run ads."). The title then credits the listener with the speaker's words."""
    out = []
    lower_text = text.lower()
    for role in ROLE_WORDS:
        word = rf"\b{role}s?\b"   # whole words only ("ghost" is not "host"), plurals included
        if not re.search(word, title.lower()):
            continue
        uses = [m.end() for m in re.finditer(word, lower_text)]
        addressed = [e for e in uses if lower_text[e:e + 1] in (",", ".", "?", "!")]
        if not uses or len(addressed) == len(uses):
            out.append(role.capitalize())
    return out


def looks_like_hashtags(title: str) -> bool:
    """A 'title' that is really a list of hashtags."""
    words = title.split()
    return bool(words) and sum(w.startswith("#") for w in words) * 2 >= len(words)


def _words(text: str) -> set[str]:
    out = set()
    for raw in text.lower().split():
        w = "".join(ch for ch in raw if ch.isalnum())
        if len(w) >= 3:
            out.add(w)
            if w.endswith("s") and len(w) > 3:
                out.add(w[:-1])
    return out


def hashtag_coverage(tag: str, words: set[str]) -> float:
    """Share of the tag's letters made of words that occur in the clip ('#pakistanmedia' -> 1.0)."""
    body = tag.lstrip("#")
    if not body:
        return 0.0
    covered = [False] * len(body)
    for w in words:
        i = body.find(w)
        while i != -1:
            for k in range(i, i + len(w)):
                covered[k] = True
            i = body.find(w, i + 1)
    return sum(covered) / len(body)


def relevant_hashtags(tags: list[str], text: str, min_coverage: float = 0.5) -> list[str]:
    """Drop hashtags about things the clip never mentions (the AI sometimes borrows them from elsewhere).
    If none match, keep the AI's first pick rather than nothing."""
    words = _words(text)
    kept = [t for t in tags if hashtag_coverage(t, words) >= min_coverage]
    return kept or tags[:1]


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


def shorten_title(title: str, limit: int = 70) -> str:
    """Cut an over-long title at a word boundary, and drop a quote left open by the cut."""
    if len(title) <= limit:
        return title
    cut = title[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    while (pos := _unclosed_quote(cut)) >= 0:
        cut = cut[:pos].rstrip(" ,;:-")
    return cut or title[:limit]


def _unclosed_quote(s: str) -> int:
    """Index of a quotation that opens but doesn't close in `s`, or -1. Apostrophes inside words
    (today's, don't) aren't quotes, and curly quotes pair as an opening and a closing character."""
    if s.count("“") > s.count("”"):
        return s.rfind("“")
    if s.count('"') % 2:
        return s.rfind('"')
    opens = [i for i, c in enumerate(s) if c in "'‘" and (i == 0 or s[i - 1].isspace())]
    closes = [i for i, c in enumerate(s) if c in "'’" and i > 0 and not s[i - 1].isspace()
              and (i == len(s) - 1 or not s[i + 1].isalnum())]
    return opens[-1] if len(opens) > len(closes) else -1


def parse_copy(data: dict, expected_ids: set[int], max_tags: int = 5) -> dict[int, ClipCopy]:
    """Validated title + hashtags per clip id."""
    out: dict[int, ClipCopy] = {}
    for item in data.get("clips", []) if isinstance(data, dict) else []:
        try:
            cid = int(item["id"])
            if cid not in expected_ids:
                continue
            title = shorten_title(" ".join(str(item.get("title", "")).split()).strip(" \"'"))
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
        version = {"judge": PROMPT_VERSION, "copy": COPY_PROMPT_VERSION, "clip": CLIP_PROMPT_VERSION,
                   "trim": TRIM_PROMPT_VERSION}[kind]
        return hashlib.sha1(f"{kind}|{model}|{version}|{text}".encode()).hexdigest()

    def get(self, model: str, text: str) -> Judgement | None:
        raw = self._data.get(self.key(model, text))
        return Judgement(**raw) if raw else None

    def put(self, model: str, text: str, judgement: Judgement) -> None:
        with self._lock:
            self._data[self.key(model, text)] = asdict(judgement)

    def get_trim(self, model: str, text: str) -> tuple[int, int] | None:
        raw = self._data.get(self.key(model, text, "trim"))
        return (int(raw[0]), int(raw[1])) if raw else None

    def put_trim(self, model: str, text: str, span: tuple[int, int]) -> None:
        with self._lock:
            self._data[self.key(model, text, "trim")] = list(span)

    def get_copy(self, model: str, text: str) -> ClipCopy | None:
        raw = self._data.get(self.key(model, text, "copy"))
        return ClipCopy(**raw) if raw else None

    def put_copy(self, model: str, text: str, copy: ClipCopy) -> None:
        with self._lock:
            self._data[self.key(model, text, "copy")] = asdict(copy)

    def get_verdict(self, model: str, text: str) -> ClipVerdict | None:
        raw = self._data.get(self.key(model, text, "clip"))
        return ClipVerdict(**raw) if raw else None

    def put_verdict(self, model: str, text: str, verdict: ClipVerdict) -> None:
        with self._lock:
            self._data[self.key(model, text, "clip")] = asdict(verdict)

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
        """Title + hashtags for each (id, clip transcript). Cached; failures are simply skipped.

        One clip per request: batched clips leaked topics and emoji into each other's hashtags."""
        out: dict[int, ClipCopy] = {}
        for cid, text in clips:
            cached = self.cache.get_copy(self.model, text)
            if cached:
                out[cid] = cached
                continue
            if not text.strip():
                continue
            prompt = ("Write a title and hashtags for this clip, in the language the transcript is spoken in.\n\n"
                      f"[id {cid}]\n{text[:1500]}\n")
            copy = None
            for attempt in range(2):
                try:
                    data = self.client.chat_json(self.model, COPY_SYSTEM_PROMPT, prompt, COPY_SCHEMA,
                                                 options=self.options)
                    got = parse_copy(data, {cid}).get(cid)
                except Exception as e:
                    logger.warning(f"AI title failed for clip {cid}: {e}")
                    break
                wrong = misattributed_roles(got.title, text) if got else []
                if got and (not wrong or attempt == 1):
                    copy = got if not wrong else None
                    break
                if wrong:   # one retry, naming the mistake
                    prompt += (f"\nThe title must not say {', '.join(wrong)} said or did anything: in this clip "
                               f"they are only being addressed.\n")
            if not copy:
                continue
            if looks_like_hashtags(copy.title):
                logger.debug(f"AI title is a list of hashtags, skipped: {copy.title!r}")
                continue
            if not matches_language(copy.title + " " + " ".join(copy.hashtags), text):
                logger.debug(f"AI title in the wrong language, skipped: {copy.title!r}")
                continue
            copy = ClipCopy(title=copy.title, hashtags=relevant_hashtags(copy.hashtags, text))
            out[cid] = copy
            self.cache.put_copy(self.model, text, copy)
        self.cache.save()
        return out

    # ------------------------------------------------------------ clip trim
    def trim_clips(self, items: list[tuple[int, list[tuple[str, float]], int, int]]) -> dict[int, tuple[int, int]]:
        """Best (first, last) sentence for each (id, sentences with seconds, clip_first, clip_last).
        One clip per request; cached by the prompt text."""
        out: dict[int, tuple[int, int]] = {}
        for cid, sentences, first, last in items:
            prompt = trim_prompt(sentences, first, last)
            cached = self.cache.get_trim(self.model, prompt)
            if cached:
                out[cid] = cached
                continue
            try:
                got = parse_trim(self.client.chat_json(self.model, TRIM_SYSTEM_PROMPT, prompt, TRIM_SCHEMA,
                                                       options=self.options), len(sentences))
            except Exception as e:
                logger.warning(f"AI trim failed for clip {cid}: {e}")
                continue
            if got:
                out[cid] = got
                self.cache.put_trim(self.model, prompt, got)
        self.cache.save()
        return out

    # ------------------------------------------------------ clip comparison
    def compare_clips(self, texts: list[str], rounds: int = 6, size: int = 4,
                      progress: Callable[[int, int], None] | None = None) -> list[int]:
        """Indices of `texts` best-first, from the model ranking small shuffled groups side by side.

        A small model can't give reliable absolute scores (the same clip got 80, 0 and 72), but
        comparing a few clips is easier. Each group is shown in both orders to cancel position bias;
        a clip's score is its average position across all its groups."""
        n = len(texts)
        if n < 2:
            return list(range(n))
        points: dict[int, list[float]] = {i: [] for i in range(n)}
        groups = comparison_groups(n, rounds, size)
        for gi, group in enumerate(groups, 1):
            for order in (group, group[::-1]):
                user = (f"Rank these {len(order)} clips, best first. Return all clip numbers.\n\n"
                        + "\n\n".join(f"[clip {k}]\n{texts[i][:900]}" for k, i in enumerate(order, 1)))
                try:
                    data = self.client.chat_json(self.model, COMPARE_SYSTEM_PROMPT, user, COMPARE_SCHEMA,
                                                 options=self.options)
                except Exception as e:
                    logger.debug(f"AI comparison failed for a group: {e}")
                    continue
                for pos, k in enumerate(parse_ranking(data, len(order))):
                    points[order[k - 1]].append(1 - pos / (len(order) - 1))
            if progress and (gi % 10 == 0 or gi == len(groups)):
                progress(gi, len(groups))
        avg = {i: sum(v) / len(v) if v else 0.5 for i, v in points.items()}
        return sorted(range(n), key=lambda i: -avg[i])

    # ------------------------------------------------------------ clip check
    def check_clips(self, clips: list[tuple[int, str]],
                    progress: Callable[[int, int], None] | None = None) -> dict[int, ClipVerdict]:
        """A verdict per candidate clip, judged on the clip's own words: what the speaker is doing
        (point / intro / transition / question) and how good it is as a clip. One clip per request
        (a 3B model judges a single text far more reliably than a batch). Cached."""
        out: dict[int, ClipVerdict] = {}
        for n, (cid, text) in enumerate(clips, 1):
            if not text.strip():
                continue
            cached = self.cache.get_verdict(self.model, text)
            if cached:
                out[cid] = cached
            else:
                try:
                    data = self.client.chat_json(self.model, CLIP_SYSTEM_PROMPT,
                                                 f"Clip transcript:\n{text[:2500]}", CLIP_SCHEMA,
                                                 options=self.options)
                    got = parse_clip_verdict(data)
                except Exception as e:
                    logger.warning(f"AI clip check failed for clip {cid}: {e}")
                    got = None
                if got:
                    out[cid] = got
                    self.cache.put_verdict(self.model, text, got)
            if progress and (n % 10 == 0 or n == len(clips)):
                progress(n, len(clips))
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
