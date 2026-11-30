"""All tunable settings live in DetectionConfig."""
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class DetectionMethod(str, Enum):
    AUDIO_ENERGY = "audio_energy"
    MOTION = "motion_intensity"
    SCENE_CHANGES = "scene_changes"
    SILENCE_DETECTION = "silence_detection"
    FACE_EMOTION = "face_emotion"
    OBJECT_DETECTION = "object_detection"
    ARGUMENT_DETECTION = "argument_detection"
    EMOTIONAL_PHRASE = "emotional_phrase"
    SHOCKING_STATEMENT = "shocking_statement"
    HOOK_DETECTION = "hook_detection"
    LLM_JUDGE = "llm_judge"


class ContentProfile(str, Enum):
    PODCAST = "podcast"
    GAMING = "gaming"
    REACTION = "reaction"


PROFILE_WEIGHTS = {
    ContentProfile.PODCAST: {
        DetectionMethod.ARGUMENT_DETECTION: 1.5,
        DetectionMethod.EMOTIONAL_PHRASE: 1.5,
        DetectionMethod.SHOCKING_STATEMENT: 1.5,
        DetectionMethod.HOOK_DETECTION: 1.5,
        DetectionMethod.FACE_EMOTION: 1.5,
        DetectionMethod.AUDIO_ENERGY: 1.0,
        DetectionMethod.MOTION: 0.5,
        DetectionMethod.SCENE_CHANGES: 0.5,
        DetectionMethod.OBJECT_DETECTION: 0.5,
    },
    ContentProfile.GAMING: {
        DetectionMethod.AUDIO_ENERGY: 1.5,
        DetectionMethod.MOTION: 1.5,
        DetectionMethod.FACE_EMOTION: 1.5,
        DetectionMethod.HOOK_DETECTION: 1.5,
        DetectionMethod.SHOCKING_STATEMENT: 1.5,
        DetectionMethod.SCENE_CHANGES: 1.0,
        DetectionMethod.OBJECT_DETECTION: 1.0,
        DetectionMethod.ARGUMENT_DETECTION: 0.5,
    },
    ContentProfile.REACTION: {
        DetectionMethod.FACE_EMOTION: 1.5,
        DetectionMethod.AUDIO_ENERGY: 1.5,
        DetectionMethod.EMOTIONAL_PHRASE: 1.5,
        DetectionMethod.SHOCKING_STATEMENT: 1.5,
        DetectionMethod.HOOK_DETECTION: 1.5,
        DetectionMethod.MOTION: 1.0,
        DetectionMethod.SCENE_CHANGES: 1.0,
        DetectionMethod.OBJECT_DETECTION: 0.5,
        DetectionMethod.ARGUMENT_DETECTION: 0.5,
    },
}

# Whisper model used per processing mode (when whisper_model_name is not set explicitly)
# Measured on 12 min of a Senate hearing against the official transcript (GTX 1650): base 14.6% word
# errors at 0.10x real time, small 8.5% at 0.23x, medium 9.7% at 0.58x. Captions are what viewers read,
# so balanced uses small.
WHISPER_MODEL_BY_MODE = {"fast": "base", "balanced": "small", "full": "medium"}


class ViralityTier(str, Enum):
    TIER_A = "A"
    TIER_B = "B"
    TIER_C = "C"


@dataclass
class DetectionConfig:
    watch_folder: Path
    output_folder: Path
    ffmpeg_path: Path
    ffprobe_path: Path

    min_moment_duration: float = 3.0
    min_clip_sec: float = 15.0          # short moments grow by whole sentences to about this length

    # Per-detector event thresholds (0-100)
    audio_energy_threshold: float = 60.0
    motion_threshold: float = 40.0
    # Absolute reference levels. Detector scores are relative to the video itself, but never
    # above these, so a calm video can't produce "100%" spikes out of noise:
    audio_spike_reference: float = 3.0      # loudness = 3x the video's median scores 100
    motion_reference_flow: float = 2.0      # mean optical flow (px at 480p width) that scores 100
    motion_reference_diff: float = 6.0      # % of pixels changed (fast mode) that scores 100
    scene_change_threshold: float = 35.0
    silence_threshold: float = 20.0

    # ---- Timeline scoring (see scoring.py) ----
    timeline_step: float = 0.5          # seconds per timeline bin
    event_spread_sec: float = 1.5       # each detector event counts this many seconds either side
    smoothing_sec: float = 2.0          # moving-average window on the fused curve
    moment_percentile: float = 80.0     # a bin is "hot" if above this percentile of the video...
    moment_threshold: float = 10.0      # ...and above this absolute floor
    merge_gap_sec: float = 3.0          # hot regions closer than this are merged
    touch_merge_sec: float = 1.0        # final clips this close (after sentence snapping) become one
    max_moments: int = 20               # keep at most this many moments per video
    # A 25-minute talk doesn't have 20 shareable moments: by default the clip count follows the
    # video's length (about one per `minutes_per_clip`, at least `min_clips`), capped by max_moments.
    auto_clip_count: bool = True
    minutes_per_clip: float = 3.5
    min_clips: int = 3

    def clip_count(self, duration_sec: float) -> int:
        """How many clips to keep for a video of this length."""
        if not self.auto_clip_count:
            return self.max_moments
        by_length = round(duration_sec / 60.0 / max(self.minutes_per_clip, 0.1))
        return max(1, min(self.max_moments, max(self.min_clips, by_length)))

    content_profile: ContentProfile | None = None
    _profile_multipliers: dict[DetectionMethod, float] = field(default_factory=dict)

    # Tiers:
    #   "hybrid" (default): rank within the video, but a tier also needs a minimum absolute
    #                       score, so a dull video yields B/C clips instead of always an "A"
    #   "relative":         top fraction of this video's moments, whatever their score
    #   "absolute":         fixed score thresholds only (tier_a/b_threshold)
    tier_mode: str = "hybrid"
    tier_a_fraction: float = 0.2
    tier_b_fraction: float = 0.4
    tier_a_min_score: float = 50.0
    tier_b_min_score: float = 30.0
    corroboration_min_score: float = 40.0   # a detector counts as agreeing if it reaches this in the moment
    agreement_max_share: float = 0.5        # ...and reaches it in at most this share of the video's
                                            # same-length stretches (not 'on' everywhere)
    clip_check: bool = True                 # AI drops intros, moderator handoffs and lone questions
    clip_check_max: int = 120               # check at most this many candidates (best first)
    # Measured on two videos with known viral moments (final runs): Senate hearing "Senator, we run ads"
    # #1 and the monopoly exchange #6 (2 of 5 in the top 20, chance ~0.4); Linus Torvalds' innovation rant
    # #11 (it varies between runs: #3 in another). Adds ~5 min per video.
    clip_compare: bool = True               # AI also compares the top candidates side by side
    clip_compare_pool: int = 40             # ...this many of them
    clip_compare_rounds: int = 6            # ...each in this many groups (x2 orders)
    # Off by default: tried on three videos, the 3B model improved ~4 of 25 clips it changed but cut
    # ~12 mid-sentence or dropped the punchline ("So, it doesn't."). Needs a stronger model.
    clip_trim: bool = False                 # AI tightens each final clip (start on hook, end after payoff)
    tier_a_ai_score: float = 80.0           # when the AI judge ran, an A also needs its rating >= this (8/10)
    # Signals trusted to carry a moment on their own: score >= weight x signal. The AI judge reads
    # the words, so a calm but great moment (a quiet hot take) can still rank: 8/10 -> A, 5-7 -> B.
    standalone_signals: dict[str, float] = field(default_factory=lambda: {"llm_judge": 0.7})
    signal_tiebreak: float = 0.0            # share of the detector score added on top, so clips the AI
                                            # rated the same are ordered by the other evidence

    # ---- AI judge (local LLM via Ollama) ----
    use_llm_judge: bool = True              # falls back to keyword detectors if Ollama isn't running
    llm_model: str = "qwen2.5:3b"
    llm_url: str = "http://127.0.0.1:11434"
    llm_window_sec: float = 40.0            # transcript window judged as one candidate clip
    llm_stride_sec: float = 20.0            # windows overlap by window - stride
    llm_batch_size: int = 4                 # windows judged per request
    llm_min_score: float = 30.0             # windows scoring below this add nothing to the timeline
    llm_timeout_sec: float = 180.0
    tier_a_threshold: float = 80.0
    tier_b_threshold: float = 50.0
    tier_c_threshold: float = 20.0

    hook_penalty_threshold: float = 20.0
    hook_weights: dict[str, float] = field(default_factory=lambda: {
        "audio_energy": 0.2, "motion": 0.1, "scene_changes": 0.1,
        "face_emotion": 0.2, "shocking_statement": 0.2, "emotional_phrase": 0.2
    })

    processing_mode: str = "balanced"   # fast / balanced / full
    enabled_methods: set[DetectionMethod] = field(default_factory=set)
    use_face_emotion: bool = True           # face emotion is the slowest detector; turn off for speed

    supported_formats: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    log_file: str = "viral_detector.log"
    state_file: str = ".processed_videos.json"
    use_gpu: bool = False
    enable_profiling: bool = False

    # Smart boundaries & captions
    smart_boundaries: bool = True
    max_boundary_extend_sec: float = 8.0   # how far a clip may grow to reach a sentence boundary
    question_lookback_sec: float = 20.0    # a clip opening with an answer may grow this far back for its question
    sentence_snap_sec: float = 12.0        # a clip ending mid-sentence may grow this far to finish it
    boundary_pad_sec: float = 0.25
    max_gap_for_same_sentence: float = 1.5
    max_clip_duration: float = 60.0
    min_clip_duration: float = 10.0        # short moments are padded to this length when cut
    add_captions: bool = False
    caption_export_srt: bool = False   # True = .srt only; False = .srt + styled captions burned into the clips
    burn_title: bool = False           # put the AI title in a box at the top of each clip (check it first!)
    credit_line: str = ""              # small credit at the bottom of every clip, e.g. for CC-licensed sources
    vertical_export: bool = False
    vertical_aspect: str = "9:16"          # 9:16 (Shorts/Reels/TikTok), 4:5 or 1:1
    vertical_output_width: int = 1080      # vertical clips are resized to this width at the exact aspect
                                           # (1080x1920 for 9:16); 0 keeps the crop's own size
    vertical_tracking: bool = True         # follow the speaker's face instead of a centre crop
    vertical_fit_wide_shots: bool = True   # two-person wide shots show the whole frame over a blurred
                                           # fill instead of a crop that may hold the wrong person

    # Resource control
    max_detector_workers: int = 4
    max_cutter_workers: int = 1
    min_available_ram_gb: float = 2.0
    frame_queue_size: int = 64

    # Whisper (faster-whisper)
    whisper_model_name: str | None = None   # None = pick from processing_mode
    whisper_language: str | None = None     # None = auto-detect; or a code like "en", "es", "ar"

    # Motion scaling
    use_fixed_motion_scaling: bool = False
    motion_fixed_scale: float = 10.0

    # Feature fusion (boost when several detectors agree strongly)
    fusion_enabled: bool = True
    fusion_boost_factor: float = 1.2
    fusion_high_threshold: float = 70.0

    audio_cache_max: int = 3
    analysis_proxy: bool = True             # heavy videos (over 720p / 30 fps) get a small copy for
                                            # the visual detectors; clips are cut from the original

    # Detector weights (keys are DetectionMethod values)
    detector_weights: dict[str, float] = field(default_factory=lambda: {
        "shocking_statement": 1.5,
        "face_emotion": 1.2,
        "emotional_phrase": 1.2,
        "audio_energy": 1.0,
        "motion_intensity": 0.8,
        "scene_changes": 0.6,
        "silence_detection": 0.2,
        "object_detection": 0.5,
        "argument_detection": 1.0,
        "hook_detection": 1.0,
        "llm_judge": 2.0,
    })


    def __post_init__(self):
        self.validate()
        if self.content_profile is not None:
            weights = PROFILE_WEIGHTS.get(self.content_profile, {})
            self._profile_multipliers = {m: weights.get(m, 1.0) for m in DetectionMethod}
        if not self.whisper_model_name:
            self.whisper_model_name = WHISPER_MODEL_BY_MODE.get(self.processing_mode, "base")

    @classmethod
    def fast(cls, watch_folder: Path, output_folder: Path, **kwargs) -> "DetectionConfig":
        kwargs.setdefault("processing_mode", "fast")
        config = cls(watch_folder, output_folder, **kwargs)
        config.apply_mode()
        return config

    @classmethod
    def balanced(cls, watch_folder: Path, output_folder: Path, **kwargs) -> "DetectionConfig":
        kwargs.setdefault("processing_mode", "balanced")
        config = cls(watch_folder, output_folder, **kwargs)
        config.apply_mode()
        return config

    @classmethod
    def full(cls, watch_folder: Path, output_folder: Path, **kwargs) -> "DetectionConfig":
        kwargs.setdefault("processing_mode", "full")
        config = cls(watch_folder, output_folder, **kwargs)
        config.apply_mode()
        return config

    def apply_mode(self) -> None:
        if self.enabled_methods:
            return
        if self.processing_mode == "fast":
            self.enabled_methods = {DetectionMethod.AUDIO_ENERGY, DetectionMethod.MOTION, DetectionMethod.SCENE_CHANGES}
        elif self.processing_mode == "balanced":
            self.enabled_methods = {
                DetectionMethod.AUDIO_ENERGY, DetectionMethod.MOTION, DetectionMethod.SCENE_CHANGES,
                DetectionMethod.FACE_EMOTION, DetectionMethod.ARGUMENT_DETECTION,
                DetectionMethod.EMOTIONAL_PHRASE, DetectionMethod.SHOCKING_STATEMENT,
                DetectionMethod.HOOK_DETECTION,
            }
            # Object detection is noise for talking-head content ("a person is visible" is true
            # in every frame); it only helps gameplay/action footage.
            if self.content_profile == ContentProfile.GAMING:
                self.enabled_methods.add(DetectionMethod.OBJECT_DETECTION)
        elif self.processing_mode == "full":
            # Everything that works: balanced + silence + objects, a larger Whisper model, and the
            # AI judge reading the transcript twice as densely (windows every 10 s instead of 20 s).
            self.processing_mode = "balanced"
            self.apply_mode()
            self.processing_mode = "full"
            self.enabled_methods |= {DetectionMethod.SILENCE_DETECTION, DetectionMethod.OBJECT_DETECTION}
            if self.use_llm_judge:
                self.llm_stride_sec = min(self.llm_stride_sec, 10.0)
            return
        else:
            self.processing_mode = "balanced"
            self.apply_mode()
            return
        if not self.use_face_emotion:
            self.enabled_methods.discard(DetectionMethod.FACE_EMOTION)
        if self.processing_mode == "balanced" and self.use_llm_judge:
            self.enabled_methods.add(DetectionMethod.LLM_JUDGE)
        if not self.use_llm_judge:
            self.enabled_methods.discard(DetectionMethod.LLM_JUDGE)

    def validate(self) -> None:
        for attr in ["audio_energy_threshold", "motion_threshold", "scene_change_threshold", "silence_threshold"]:
            val = getattr(self, attr)
            if not (0 <= val <= 100):
                raise ValueError(f"{attr} must be between 0 and 100, got {val}")
        if not (0 <= self.tier_c_threshold < self.tier_b_threshold < self.tier_a_threshold <= 100):
            raise ValueError(
                f"Invalid tier thresholds: tier_c={self.tier_c_threshold}, "
                f"tier_b={self.tier_b_threshold}, tier_a={self.tier_a_threshold}. "
                "Must satisfy: 0 <= C < B < A <= 100"
            )
        if self.tier_mode not in ("hybrid", "relative", "absolute"):
            raise ValueError(f"tier_mode must be 'hybrid', 'relative' or 'absolute', got {self.tier_mode!r}")
        if not (0 <= self.tier_b_min_score <= self.tier_a_min_score <= 100):
            raise ValueError("need 0 <= tier_b_min_score <= tier_a_min_score <= 100")
        a, b = self.tier_a_fraction, self.tier_b_fraction
        if not (0 < a and 0 <= b and a + b <= 1):
            raise ValueError("tier fractions must be positive and sum to at most 1")
        if self.vertical_aspect not in ("9:16", "4:5", "1:1"):
            raise ValueError(f"vertical_aspect must be 9:16, 4:5 or 1:1, got {self.vertical_aspect!r}")
        if not (self.vertical_output_width == 0 or 240 <= self.vertical_output_width <= 2160):
            raise ValueError("vertical_output_width must be 0 (keep crop size) or between 240 and 2160")
        if self.timeline_step <= 0:
            raise ValueError("timeline_step must be > 0")
        if not (0 <= self.moment_percentile <= 100):
            raise ValueError("moment_percentile must be between 0 and 100")
        if self.max_clip_duration < self.min_moment_duration:
            raise ValueError("max_clip_duration must be >= min_moment_duration")
