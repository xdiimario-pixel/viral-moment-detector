"""Human review of generated clips: keep / reject decisions and ZIP export.

Decisions live in ``<output>/<video>/review.json`` keyed by clip file name, so they
survive page reloads and re-opening the dashboard later.
"""
import json
import zipfile
from pathlib import Path

from .models import ViralMoment

KEEP, REJECT, UNDECIDED = "keep", "reject", "undecided"
STATUSES = (UNDECIDED, KEEP, REJECT)


class ReviewStore:
    def __init__(self, folder: Path):
        self.path = Path(folder) / "review.json"
        self.decisions: dict[str, str] = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.decisions = {k: v for k, v in data.items() if v in STATUSES}
            except (OSError, ValueError):
                self.decisions = {}

    def get(self, clip_name: str) -> str:
        return self.decisions.get(clip_name, UNDECIDED)

    def set(self, clip_name: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown review status {status!r}")
        if status == UNDECIDED:
            self.decisions.pop(clip_name, None)
        else:
            self.decisions[clip_name] = status
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.decisions, indent=2), encoding="utf-8")

    def counts(self, clip_names: list[str]) -> dict[str, int]:
        out = dict.fromkeys(STATUSES, 0)
        for name in clip_names:
            out[self.get(name)] += 1
        return out


def clip_files(moment: ViralMoment) -> list[Path]:
    """Every file belonging to one clip: video, vertical version, captions, metadata."""
    if not moment.clip_path:
        return []
    clip = Path(moment.clip_path)
    candidates = [clip, clip.with_suffix(".json"), clip.with_suffix(".srt")]
    if moment.vertical_path:
        candidates.append(Path(moment.vertical_path))
    if moment.srt_path:
        candidates.append(Path(moment.srt_path))
    seen, files = set(), []
    for p in candidates:
        if p.exists() and p not in seen:
            seen.add(p)
            files.append(p)
    return files


def build_zip(moments: list[ViralMoment], store: ReviewStore, zip_path: Path, only_kept: bool = True) -> int:
    """Write the selected clips (kept ones, or all non-rejected) into `zip_path`.

    Files go in as `<tier>/<file>` and are stored uncompressed: MP4 is already compressed,
    so deflating it only costs time. Returns the number of clips included.
    """
    selected = []
    for m in moments:
        if not m.clip_path:
            continue
        status = store.get(Path(m.clip_path).name)
        if status == REJECT or (only_kept and status != KEEP):
            continue
        selected.append(m)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for m in selected:
            for f in clip_files(m):
                zf.write(f, arcname=f"{m.tier.value}/{f.name}")
    return len(selected)
