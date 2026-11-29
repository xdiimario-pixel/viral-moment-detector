
import pytest

from viral_detector.cli import build_config, build_parser
from viral_detector.config import ContentProfile
from viral_detector.config import DetectionMethod as M
from viral_detector.media.discovery import find_videos, is_candidate_video


def test_find_videos_skips_output_and_non_videos(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "in" / "clips"
    (inp / "sub").mkdir(parents=True)
    out.mkdir()
    for name in ("a.mp4", "B.MOV", "notes.txt", "sub/c.mkv"):
        (inp / name).write_bytes(b"x")
    (out / "a_A_001.mp4").write_bytes(b"x")   # our own output must never be re-analysed

    assert [p.name for p in find_videos(inp, out)] == ["a.mp4", "B.MOV"]
    assert [p.name for p in find_videos(inp, out, recursive=True)] == ["a.mp4", "B.MOV", "c.mkv"]
    assert not is_candidate_video(out / "a_A_001.mp4", out)


def test_find_videos_missing_folder(tmp_path):
    assert find_videos(tmp_path / "nope", tmp_path) == []


def test_cli_analyze_builds_config(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    args = build_parser().parse_args(["analyze", str(video), "-o", str(tmp_path / "out"), "--mode", "fast",
                                      "--profile", "gaming", "--captions", "srt", "--max-clip", "45"])
    cfg = build_config(args, tmp_path)
    assert cfg.processing_mode == "fast" and cfg.content_profile == ContentProfile.GAMING
    assert cfg.add_captions and cfg.caption_export_srt and cfg.max_clip_duration == 45
    assert cfg.enabled_methods == {M.AUDIO_ENERGY, M.MOTION, M.SCENE_CHANGES}


def test_cli_methods_override(tmp_path):
    args = build_parser().parse_args(["batch", "-i", str(tmp_path), "--methods", "audio", "shocking"])
    assert build_config(args, tmp_path).enabled_methods == {M.AUDIO_ENERGY, M.SHOCKING_STATEMENT}


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_cli_vertical_options(tmp_path):
    parse = build_parser().parse_args
    cfg = build_config(parse(["batch", "-i", str(tmp_path), "--vertical"]), tmp_path)
    assert cfg.vertical_export and cfg.vertical_aspect == "9:16" and cfg.vertical_tracking
    cfg = build_config(parse(["batch", "-i", str(tmp_path), "--vertical", "4:5", "--no-tracking"]), tmp_path)
    assert cfg.vertical_aspect == "4:5" and not cfg.vertical_tracking
    assert not build_config(parse(["batch", "-i", str(tmp_path)]), tmp_path).vertical_export


def test_cli_no_face(tmp_path):
    from viral_detector.config import DetectionMethod
    cfg = build_config(build_parser().parse_args(["batch", "-i", str(tmp_path), "--no-face"]), tmp_path)
    assert DetectionMethod.FACE_EMOTION not in cfg.enabled_methods


def test_cli_ai_options(tmp_path):
    from viral_detector.config import DetectionMethod
    parse = build_parser().parse_args
    cfg = build_config(parse(["batch", "-i", str(tmp_path), "--ai-model", "llama3.2:3b"]), tmp_path)
    assert cfg.llm_model == "llama3.2:3b" and DetectionMethod.LLM_JUDGE in cfg.enabled_methods
    cfg = build_config(parse(["batch", "-i", str(tmp_path), "--no-ai"]), tmp_path)
    assert DetectionMethod.LLM_JUDGE not in cfg.enabled_methods


def test_language_flag_defaults_to_auto_detect(tmp_path):
    parse = build_parser().parse_args
    assert build_config(parse(["batch", "-i", str(tmp_path)]), tmp_path).whisper_language is None
    assert build_config(parse(["batch", "-i", str(tmp_path), "--language", "ES"]), tmp_path).whisper_language == "es"


def test_title_and_credit_flags(tmp_path):
    parse = build_parser().parse_args
    cfg = build_config(parse(["batch", "-i", str(tmp_path)]), tmp_path)
    assert not cfg.burn_title and cfg.credit_line == ""
    cfg = build_config(parse(["batch", "-i", str(tmp_path), "--title-on-video", "--credit", "Source: X"]), tmp_path)
    assert cfg.burn_title and cfg.credit_line == "Source: X"
