import zipfile

import pytest

from viral_detector.config import ViralityTier
from viral_detector.models import ViralMoment
from viral_detector.review import KEEP, REJECT, UNDECIDED, ReviewStore, build_zip, clip_files


def make_clip(folder, name, tier=ViralityTier.TIER_A, vertical=True, srt=True):
    clip = folder / tier.value / f"{name}.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"video")
    clip.with_suffix(".json").write_text("{}")
    m = ViralMoment(start_time=0, end_time=10, duration=10, combined_score=60, tier=tier, clip_path=str(clip))
    if vertical:
        v = clip.with_name(f"{name}_vertical.mp4")
        v.write_bytes(b"tall")
        m.vertical_path = str(v)
    if srt:
        s = clip.with_suffix(".srt")
        s.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
        m.srt_path = str(s)
    return m


def test_store_persists_and_counts(tmp_path):
    store = ReviewStore(tmp_path)
    store.set("a.mp4", KEEP)
    store.set("b.mp4", REJECT)
    store.set("c.mp4", KEEP)
    store.set("c.mp4", UNDECIDED)          # undo
    reloaded = ReviewStore(tmp_path)
    assert reloaded.get("a.mp4") == KEEP and reloaded.get("b.mp4") == REJECT and reloaded.get("c.mp4") == UNDECIDED
    assert reloaded.counts(["a.mp4", "b.mp4", "c.mp4", "d.mp4"]) == {UNDECIDED: 2, KEEP: 1, REJECT: 1}
    with pytest.raises(ValueError):
        store.set("a.mp4", "maybe")


def test_corrupt_review_file_is_ignored(tmp_path):
    (tmp_path / "review.json").write_text("{not json")
    assert ReviewStore(tmp_path).decisions == {}


def test_clip_files_lists_everything_once(tmp_path):
    m = make_clip(tmp_path, "v_A_001")
    assert sorted(p.name for p in clip_files(m)) == ["v_A_001.json", "v_A_001.mp4", "v_A_001.srt",
                                                    "v_A_001_vertical.mp4"]
    assert clip_files(ViralMoment(0, 1, 1, 1, ViralityTier.TIER_C)) == []


def test_zip_kept_or_all_non_rejected(tmp_path):
    a = make_clip(tmp_path, "v_A_001")
    b = make_clip(tmp_path, "v_B_002", tier=ViralityTier.TIER_B, vertical=False)
    c = make_clip(tmp_path, "v_C_003", tier=ViralityTier.TIER_C)
    store = ReviewStore(tmp_path)
    store.set("v_A_001.mp4", KEEP)
    store.set("v_C_003.mp4", REJECT)

    kept_zip = tmp_path / "kept.zip"
    assert build_zip([a, b, c], store, kept_zip, only_kept=True) == 1
    with zipfile.ZipFile(kept_zip) as zf:
        assert sorted(zf.namelist()) == ["A/v_A_001.json", "A/v_A_001.mp4", "A/v_A_001.srt",
                                         "A/v_A_001_vertical.mp4"]

    all_zip = tmp_path / "all.zip"
    assert build_zip([a, b, c], store, all_zip, only_kept=False) == 2      # rejected clip left out
    with zipfile.ZipFile(all_zip) as zf:
        names = zf.namelist()
    assert "B/v_B_002.mp4" in names and not any(n.startswith("C/") for n in names)
