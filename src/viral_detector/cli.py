"""Command line interface.

    viral-detector analyze VIDEO [VIDEO...]   process specific files
    viral-detector batch  --input DIR         process every video in a folder once
    viral-detector watch  --input DIR         keep watching a folder for new videos
    viral-detector add-hook "phrase"          add a hook keyword
"""
import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

from .config import ContentProfile, DetectionConfig, DetectionMethod
from .logging_setup import configure_logging

logger = logging.getLogger("viral_detector")

METHOD_ALIASES = {
    "audio": DetectionMethod.AUDIO_ENERGY, "motion": DetectionMethod.MOTION,
    "scene": DetectionMethod.SCENE_CHANGES, "silence": DetectionMethod.SILENCE_DETECTION,
    "face": DetectionMethod.FACE_EMOTION, "object": DetectionMethod.OBJECT_DETECTION,
    "argument": DetectionMethod.ARGUMENT_DETECTION,
    "emotional": DetectionMethod.EMOTIONAL_PHRASE, "shocking": DetectionMethod.SHOCKING_STATEMENT,
    "ai": DetectionMethod.LLM_JUDGE,
    "hook": DetectionMethod.HOOK_DETECTION,
}


def find_tool(name: str) -> Path:
    """FFMPEG_PATH / FFPROBE_PATH env var, else PATH, else a winget install of FFmpeg, else the bare name."""
    env = os.environ.get(f"{name.upper()}_PATH")
    if env and Path(env).exists():
        return Path(env)
    found = shutil.which(name)
    if found:
        return Path(found)
    # `winget install Gyan.FFmpeg` doesn't always put ffmpeg on PATH; look where winget unpacks it
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.is_dir():
        hits = sorted(winget.glob(f"*FFmpeg*/*/bin/{name}.exe"), reverse=True)   # newest version first
        if hits:
            return hits[0]
    return Path(name)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-o", "--output", type=Path, default=Path.home() / "Videos" / "ViralClips", help="Output folder")
    p.add_argument("-m", "--mode", choices=["fast", "balanced", "full"], default="balanced")
    p.add_argument("--profile", choices=[p.value for p in ContentProfile], help="Content type, adjusts weights")
    p.add_argument("--methods", nargs="+", choices=sorted(METHOD_ALIASES), help="Override the mode's detectors")
    p.add_argument("--gpu", action="store_true", help="Use an NVIDIA GPU where possible")
    p.add_argument("--max-clip", type=float, default=60.0, help="Maximum clip length in seconds")
    p.add_argument("--max-moments", type=int, default=20,
                   help="Maximum clips per video (by default fewer for short videos: ~1 per 3.5 minutes)")
    p.add_argument("--fixed-count", action="store_true",
                   help="Always make --max-moments clips, whatever the video's length")
    p.add_argument("--captions", choices=["srt", "burn"], help="Write .srt files or burn captions into clips")
    p.add_argument("--vertical", nargs="?", const="9:16", choices=["9:16", "4:5", "1:1"],
                   help="Also export vertical clips (default 9:16) that follow the speaker's face")
    p.add_argument("--no-tracking", action="store_true", help="Vertical clips use a fixed centre crop")
    p.add_argument("--title-on-video", action="store_true",
                   help="Burn the AI title into a box at the top of each clip")
    p.add_argument("--credit", default="", help="Small credit line at the bottom of every clip")
    p.add_argument("--no-face", action="store_true", help="Skip face emotion (the slowest detector)")
    p.add_argument("--no-ai", action="store_true", help="Skip the AI judge; use keyword speech detectors")
    p.add_argument("--ai-model", default="qwen2.5:3b", help="Ollama model for the AI judge")
    p.add_argument("--language", default="auto",
                   help="Spoken language as a code (en, es, ar, ...) or 'auto' to detect it (default)")
    p.add_argument("--no-cut", action="store_true", help="Only analyze; don't write clips")
    p.add_argument("--config", type=Path, help="JSON file with extra DetectionConfig fields")
    p.add_argument("--profiling", action="store_true", help="Log per-detector timings")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging on the console")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="viral-detector", description="Find and cut viral moments in videos.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="Process specific video files")
    p.add_argument("videos", nargs="+", type=Path)
    _add_common(p)

    for name, help_text in (("batch", "Process every video in a folder once"),
                            ("watch", "Watch a folder and process new videos")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-i", "--input", type=Path, default=Path.home() / "Videos" / "WatchFolder", help="Input folder")
        _add_common(p)

    p = sub.add_parser("add-hook", help="Add a hook keyword to viral_hooks.json")
    p.add_argument("keyword")
    return parser


def build_config(args: argparse.Namespace, watch_folder: Path) -> DetectionConfig:
    extra = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    config = DetectionConfig(
        watch_folder=watch_folder, output_folder=args.output,
        ffmpeg_path=find_tool("ffmpeg"), ffprobe_path=find_tool("ffprobe"),
        processing_mode=args.mode, use_gpu=args.gpu,
        content_profile=ContentProfile(args.profile) if args.profile else None,
        max_clip_duration=args.max_clip, max_moments=args.max_moments, auto_clip_count=not args.fixed_count,
        add_captions=bool(args.captions), caption_export_srt=args.captions == "srt",
        vertical_export=bool(args.vertical), vertical_aspect=args.vertical or "9:16",
        vertical_tracking=not args.no_tracking, use_face_emotion=not args.no_face,
        burn_title=args.title_on_video, credit_line=args.credit,
        use_llm_judge=not args.no_ai, llm_model=args.ai_model,
        whisper_language=None if args.language.lower() == "auto" else args.language.lower(),
        enable_profiling=args.profiling,
        **extra,
    )
    if args.methods:
        config.enabled_methods = {METHOD_ALIASES[m] for m in args.methods}
    config.apply_mode()
    return config


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "add-hook":
        from .detectors.hook import add_hook_keyword
        print("Added." if add_hook_keyword(args.keyword) else "Already present.")
        return 0

    configure_logging(Path("viral_detector.log"), logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "watch":
        from .watcher import watch_folder
        watch_folder(build_config(args, args.input))
        return 0

    from .media.discovery import find_videos
    from .pipeline import ViralPipeline
    if args.command == "analyze":
        videos = [v for v in args.videos if v.exists()]
        for missing in set(args.videos) - set(videos):
            logger.error(f"Not found: {missing}")
        config = build_config(args, videos[0].parent if videos else Path("."))
    else:
        config = build_config(args, args.input)
        videos = find_videos(args.input, config.output_folder, recursive=True)
    if not videos:
        logger.error("No videos to process")
        return 1

    pipeline = ViralPipeline(config)
    failures = 0
    for video in videos:
        try:
            result = pipeline.process(video, cut=not args.no_cut)
            if not result.moments:
                print(f"  {video.name}: no standout moments (the video is uniformly calm)")
            for i, m in enumerate(result.moments, 1):
                print(f"  {i:2d}. [{m.tier.value}] {m.start_time:7.1f}s-{m.end_time:7.1f}s "
                      f"score {m.combined_score:5.1f}  {', '.join(m.explanations)}")
            for name, err in result.detector_errors.items():
                logger.warning(f"{name} failed: {err}")
        except Exception as e:
            failures += 1
            logger.error(f"{video.name}: {e}", exc_info=args.verbose)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
