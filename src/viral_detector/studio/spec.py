"""ClipSpec: everything a person can change about a clip, as plain JSON-able data."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CAPTION_MODES = ("styled", "clean", "off")
POSITIONS = ("top", "middle", "bottom")
FRAMING_MODES = ("track", "center", "manual", "fit")


@dataclass
class CaptionStyle:
    mode: str = "styled"          # styled = bold word-highlight, clean = plain sentences, off
    size: float = 1.0             # 0.6 - 1.6 x the default size
    position: str = "bottom"
    uppercase: bool = True
    words_per_line: int = 4
    highlight: str = "#FFD400"    # colour of the word being spoken (styled mode)


@dataclass
class Framing:
    aspect: str = "9:16"
    mode: str = "track"           # follow the speaker / fixed centre / manual position
    x: float = 0.5                # manual: 0 = far left, 1 = far right


@dataclass
class ClipSpec:
    start: float
    end: float
    removed: list[list[float]] = field(default_factory=list)     # [start, end] ranges cut out, source time
    caption_fixes: dict[str, str] = field(default_factory=dict)  # sentence start time (str) -> corrected text
    captions: CaptionStyle = field(default_factory=CaptionStyle)
    framing: Framing = field(default_factory=Framing)
    title: str = ""
    hashtags: list[str] = field(default_factory=list)
    headline: str = ""          # title burned into the top of the video (empty = none)
    credit: str = ""            # small credit line at the bottom, e.g. for CC-licensed sources

    # ------------------------------------------------------------- timing
    def normalized_removed(self) -> list[tuple[float, float]]:
        """Removed ranges clipped to [start, end], sorted and merged."""
        out: list[list[float]] = []
        for a, b in sorted((max(self.start, a), min(self.end, b)) for a, b in self.removed):
            if b - a <= 0.01:
                continue
            if out and a <= out[-1][1] + 0.01:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return [(a, b) for a, b in out]

    def kept_ranges(self) -> list[tuple[float, float]]:
        """The parts of the source that make up the clip, in order."""
        ranges, cur = [], self.start
        for a, b in self.normalized_removed():
            if a > cur:
                ranges.append((cur, a))
            cur = max(cur, b)
        if self.end > cur:
            ranges.append((cur, self.end))
        return [(round(a, 3), round(b, 3)) for a, b in ranges if b - a > 0.05]

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.kept_ranges())

    def to_output_time(self, t: float) -> float | None:
        """Source time -> time in the rendered clip, or None if `t` was cut out."""
        offset = 0.0
        for a, b in self.kept_ranges():
            if a <= t <= b:
                return offset + (t - a)
            offset += b - a
        return None

    def validate(self) -> None:
        if self.end - self.start < 1.0:
            raise ValueError("A clip must be at least 1 second long")
        if self.duration < 1.0:
            raise ValueError("Too much was removed: less than 1 second is left")
        if self.captions.mode not in CAPTION_MODES or self.captions.position not in POSITIONS:
            raise ValueError("Unknown caption style")
        if self.framing.mode not in FRAMING_MODES or self.framing.aspect not in ("9:16", "4:5", "1:1"):
            raise ValueError("Unknown framing")

    # -------------------------------------------------------------- json
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ClipSpec:
        d = dict(d)
        captions = CaptionStyle(**{k: v for k, v in (d.pop("captions", None) or {}).items()
                                   if k in CaptionStyle.__dataclass_fields__})
        framing = Framing(**{k: v for k, v in (d.pop("framing", None) or {}).items()
                             if k in Framing.__dataclass_fields__})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(captions=captions, framing=framing, **known)

    def copy(self) -> ClipSpec:
        return ClipSpec.from_dict(json.loads(json.dumps(self.to_dict())))


class SpecStore:
    """`<clip>.spec.json`: the current spec plus every previously saved one (undo history).
    The first entry is the AI's original version, so "reset to AI" is always possible."""

    MAX_HISTORY = 50

    def __init__(self, clip_path: Path):
        self.path = Path(clip_path).with_suffix(".spec.json")
        self.history: list[dict] = []
        if self.path.exists():
            try:
                self.history = json.loads(self.path.read_text(encoding="utf-8")).get("history", [])
            except (OSError, ValueError):
                self.history = []

    @property
    def current(self) -> ClipSpec | None:
        return ClipSpec.from_dict(self.history[-1]) if self.history else None

    @property
    def original(self) -> ClipSpec | None:
        return ClipSpec.from_dict(self.history[0]) if self.history else None

    def save(self, spec: ClipSpec) -> None:
        """Append a version (skipped if identical to the current one)."""
        d = spec.to_dict()
        if self.history and self.history[-1] == d:
            return
        self.history.append(d)
        if len(self.history) > self.MAX_HISTORY:
            self.history = [self.history[0]] + self.history[-(self.MAX_HISTORY - 1):]
        self._write()

    def undo(self) -> ClipSpec | None:
        """Drop the latest version and return the one before (never drops the AI original)."""
        if len(self.history) > 1:
            self.history.pop()
            self._write()
        return self.current

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"history": self.history}, indent=1), encoding="utf-8")
