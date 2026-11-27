"""Finding input videos while skipping our own output."""
from collections.abc import Iterable
from pathlib import Path

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
TEMP_DIR_NAMES = {"temp", ".temp"}


def is_candidate_video(path: Path, output_folder: Path, extensions: Iterable[str] = VIDEO_EXTENSIONS) -> bool:
    """A supported video that is not inside the output folder (prevents re-analysing our own clips)."""
    if path.suffix.lower() not in tuple(extensions):
        return False
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(Path(output_folder).resolve()):
            return False
    except OSError:
        return False
    return not any(p.name in TEMP_DIR_NAMES for p in resolved.parents)


def find_videos(folder: Path, output_folder: Path, recursive: bool = False,
                extensions: Iterable[str] = VIDEO_EXTENSIONS) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    extensions = tuple(extensions)
    items = folder.rglob("*") if recursive else folder.glob("*")
    videos = (p for p in items if p.is_file() and is_candidate_video(p, output_folder, extensions))
    return sorted(videos, key=lambda p: str(p).lower())   # same order on every OS
