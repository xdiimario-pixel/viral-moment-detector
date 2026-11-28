"""Keyframe parsing and the stream-copy decision. cutter.py imports OpenCV, so skip without it (CI)."""
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from viral_detector.clipping.cutter import VideoCutter, mp4_copy_safe, parse_keyframe_packets
from viral_detector.config import DetectionConfig


def test_keyframes_come_from_packet_flags():
    packets = "0.007000,K__\n0.040000,___\n5.012000,K__\n5.045000,___\nN/A,K__\n"
    assert parse_keyframe_packets(packets) == [0.007, 5.012]


def test_only_mp4_friendly_codecs_are_copied():
    assert mp4_copy_safe("h264,video\naac,audio\n")
    assert mp4_copy_safe("hevc,video\n")                      # no audio is fine
    assert mp4_copy_safe("video,h264\naudio,mp3\n")            # either column order
    assert not mp4_copy_safe("vp9,video\nopus,audio\n")        # YouTube .webm: re-encode
    assert not mp4_copy_safe("h264,video\nopus,audio\n")       # Opus in .mp4 breaks phones/apps
    assert not mp4_copy_safe("")


def test_cut_without_keyframes_is_reencoded_to_h264_aac():
    cfg = DetectionConfig(watch_folder=Path("."), output_folder=Path("."), ffmpeg_path=Path("ffmpeg"),
                          ffprobe_path=Path("ffprobe"))
    cutter = VideoCutter(cfg)
    cmd = cutter.build_cut_command(Path("in.webm"), 3809.96, 3820.16, Path("out.mp4"), keyframes=[])
    assert "copy" not in cmd and cmd[cmd.index("-c:v") + 1] == "libx264" and cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-ss") + 1] == "3809.960" and cmd[cmd.index("-t") + 1] == "10.200"
    copied = cutter.build_cut_command(Path("in.mp4"), 10.02, 20.0, Path("out.mp4"), keyframes=[0.0, 10.0])
    assert copied[copied.index("-c") + 1] == "copy" and copied[copied.index("-ss") + 1] == "10.000"
