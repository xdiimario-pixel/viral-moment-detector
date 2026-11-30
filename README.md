# 🔥 Viral Moment Detector

Finds the most engaging moments in long videos (podcasts, interviews, streams, reactions) and cuts them into ready-to-post clips, with captions and a short explanation of *why* each moment was picked.

It combines audio, visual and speech signals on a shared timeline, picks the regions where they spike together, snaps the cut points to sentence boundaries, and exports ranked clips with FFmpeg.

```text
$ viral-detector analyze podcast.mp4 --gpu --vertical --captions burn
   1. [A]   24.9s-  41.4s score  85.0  AI: Surprising claim about reducing planning leading to
                                       unexpected success., Sudden audio spike, Rapid motion or action
   -> title: "PLAN LESS? YES, IT WORKS!"  #mindsetshift #productivityhacks #inspiration ...
```

## Features

- **🤖 Local AI judge:** a small LLM running on your own GPU via [Ollama](https://ollama.com) (free, private) reads the transcript in overlapping ~40 s windows and rates each like a short-form editor would: *hook*, *standalone* (makes sense without context), *payoff*, *emotion*, plus a one-line reason. It catches calm hot takes, stories with punchlines and useful tips that keyword rules miss, and it falls back to keyword detectors if Ollama isn't running.
- **Multi-signal detection:** loudness spikes, motion (optical flow), scene cuts, facial emotion (DeepFace), objects (YOLOv8), the AI judge on the transcript (or keyword cues as a fallback), and in full mode silence and object detection.
- **Timeline fusion:** every detector becomes a curve on a 0.5 s grid. Curves are weighted (per content profile), fused, and thresholded *relative to the video itself*, so separate highlights stay separate.
- **Natural cut points:** Whisper word timestamps are regrouped into real sentences, so clips start and end on sentence boundaries. Long moments are split at pauses, never longer than your limit.
- **Vertical clips that follow the speaker:** 9:16 (or 4:5 / 1:1) exports for TikTok, Reels and Shorts. YOLOv8-pose finds each person's head (it works in profile too), and a smoothed virtual camera ignores small movements, pans when the speaker drifts, and cuts instantly when the shot changes. Wide shots of two people far apart, where any crop would show the wrong person half the time, switch to the whole frame over a blurred fill, shot by shot. Vertical clips come out at the platforms' standard size (1080x1920 for 9:16, 1080x1350 for 4:5, 1080x1080 for 1:1) whatever the source resolution; set `vertical_output_width` to 0 in a `--config` file to keep the crop's own size.
- **Honest tiers:** a signal only counts as evidence if it stands out from the rest of the video (motion that's "on" all through a talk proves nothing), and when the AI judge ran, an A also needs it to rate the words 8/10 or more. A calm video yields B/C clips, or none, instead of always an "A".
- **As many clips as the video deserves:** about one per 3.5 minutes of video (at least 3, up to your maximum), so a 25-minute talk gives ~7 strong clips instead of 20 padded with filler. `--fixed-count` (or the dashboard toggle) always makes the maximum.
- **No filler clips:** the AI reads each candidate clip's own words and drops intros, thank-yous and moderator handoffs.
- **The AI compares clips side by side:** a small model can't score one clip reliably, but it can say which of four clips is best. The top candidates are compared in shuffled groups (each shown in both orders) and that order is merged with the score order.
- **Ready to post:** for every clip, an **AI-written title and hashtags**, plus **bold TikTok-style captions burned in with the spoken word highlighted** (sized separately for the wide and vertical versions), an `.srt` file and JSON metadata.
- **A dashboard built for reviewing:** background jobs with a live step tracker, a clickable **virality timeline** of the whole video, a grid of **clip cards** (vertical preview, tier badge, AI title, hashtags, one-click keep/reject), a "why this clip" chart, a manual **Studio** editor, past results, and ZIP download.
- **A manual Studio when the AI isn't quite right:** trim by clicking words in the transcript, cut out words, make your own clip by searching the transcript, fix caption text and style, set the vertical framing, rewrite the title and hashtags, then preview and render, with undo and reset to the AI's version.
- **Three ways to run it:** a Streamlit dashboard, a CLI, and a folder watcher that processes new videos as they arrive.
- **Robust by design:** a missing optional model disables only that detector, and the error is reported in the results instead of crashing the run.

## How it works

```mermaid
flowchart LR
    V[Video] --> P[Probe<br/>ffprobe]
    V --> A[Audio<br/>ffmpeg → 16 kHz]
    V --> F[FrameProvider<br/>decode once, fan out]
    A --> T[Whisper<br/>word timestamps → sentences]
    A --> AD[Audio energy]
    F --> VD[Motion · Scenes · Faces · Objects]
    T --> SD[AI judge via Ollama<br/>or keyword fallback]
    AD & VD & SD --> TL[Timeline fusion<br/>weighted curves, adaptive threshold]
    TL --> R[Refine to sentences<br/>split ≤ max length]
    R --> RK[Rank<br/>agreement · AI judge · hook]
    RK --> CK[AI clip check<br/>drop intros · handoffs]
    CK --> CMP[AI side-by-side<br/>comparison]
    CMP --> TT[AI titles + hashtags]
    CMP --> C[FFmpeg cutter<br/>clips · captions · JSON]
    C --> VR[Vertical reframe<br/>pose tracking → smooth crop path]
```

1. **Decode once.** One `FrameProvider` thread decodes the video and feeds sampled frames to each visual detector through bounded queues. If a detector fails, it is cut off so the others never stall.
2. **Judge the words** ([`llm/judge.py`](src/viral_detector/llm/judge.py)). The transcript is cut into overlapping ~40 s windows on sentence boundaries. Batches of windows go to the local model with a strict rubric and a JSON schema (Ollama structured outputs, temperature 0), so replies always parse. Ratings are cached per (model, text), so re-running a video costs nothing.
3. **Detect.** Each detector emits `(timestamp, score 0–100)` events. Scores are normalized per video (e.g. loudness relative to the video's own loudest 1%).
4. **Fuse** ([`scoring/timeline.py`](src/viral_detector/scoring/timeline.py)). Events are spread onto a 0.5 s grid per detector, weighted, averaged and smoothed. Moments are the regions at or above the video's 80th percentile (and an absolute floor).
5. **Refine.** Each region grows to the nearest sentence boundaries (bounded), and short ones keep growing by whole sentences to about 15 s, so a clip is a complete thought rather than a fragment. Overlapping or touching regions are merged (one thought isn't split in two), and anything longer than `max_clip_duration` is split at the longest pause.
6. **Rank.** The score is (0.6 × peak + 0.4 × mean) × *corroboration*, where corroboration grows with the number of detectors that agree (1 → 0.5, 2 → 0.75, 3 → 0.875…). A detector only *agrees* if it reaches its level in at most half of the video's same-length stretches: in a talk where people gesture constantly, motion at 100 is everywhere and counts for nothing. Detector scores are relative to the video but capped by absolute reference levels (e.g. loudness must be ~3× the normal speaking level, sustained for about a second), so a calm video can't manufacture spikes. The AI judge is trusted to carry a moment on its own (score ≥ 0.7 × its rating), so a quiet but great moment can still rank. Tiers are **hybrid**: by rank within the video (top 20% / next 40% / rest), A needs a score ≥ 50 and B ≥ 30, and when the AI judge ran an A also needs its rating ≥ 8/10.
7. **Check each clip.** The AI reads every candidate clip's own words and labels it *point*, *intro*, *transition* (moderator logistics) or *question*; intros and transitions are dropped. Questions are kept, because the small model also gives that label to sharp question-and-answer exchanges ("How do you make money?" "Senator, we run ads."). It labels rather than rates: asked to score single clips 0–10, a 3B model gave the same clip 80, 0 and 72 on three tries, while its labels were the same 3 times out of 3.
   **Then compare.** The top 40 candidates are ranked by the AI in shuffled groups of four, six rounds, each group shown in both orders to cancel position bias. That order is merged with the score order by reciprocal-rank fusion, so a clip either method rates highly stays near the top. Measured on two videos with known viral moments: in a 150-minute Senate hearing, "Senator, we run ads" ranked #1 and the monopoly exchange #6 (2 of the 5 famous moments in the top 20, where chance would give ~0.4); in a 25-minute Linus Torvalds talk his "innovation is hype" rant ranked #11 (it varies between runs, #3 in another). The other three hearing moments were missed.
8. **Write post text.** For the final clips only, the AI writes a title (≤ 60 characters) and 3–5 hashtags from each clip's exact transcript, one clip per request (batched clips leaked topics into each other's hashtags). Hashtags about things the clip never mentions are dropped, and a "title" that is just hashtags is rejected.
9. **Cut.** Clips are stream-copied losslessly when they start on a real keyframe (read from the container's packet flags) and the source is H.264/HEVC with AAC/MP3 audio; everything else, e.g. VP9/Opus `.webm` downloads, is re-encoded to H.264 + AAC for frame-accurate cuts and phone-friendly files. Styled captions are burned in *after* the vertical crop, so they're never cut off.
10. **Reframe** ([`clipping/reframe.py`](src/viral_detector/clipping/reframe.py)). For vertical exports, the clip is sampled every 0.5 s. YOLOv8-pose finds people and their heads, the tracker sticks with the current speaker, and the positions become a crop path: small movements are ignored, drifts become smooth pans, and shot changes become hard cuts. The path is compiled into a single FFmpeg `crop` expression, so there's one encode pass. Stretches where two similar-sized people sit too far apart for one crop are shown as the whole frame over a blurred, zoomed copy of itself, switched on and off in the same pass.

## Modes

| Mode | Detectors | Whisper | Typical use |
|---|---|---|---|
| `fast` | audio energy, motion, scene cuts | `base` (only for captions) | quick previews, gaming, no speech |
| `balanced` (default) | + face emotion, **AI judge** (or keyword speech detectors as fallback), hook | `small` | podcasts, interviews |
| `full` | + silence and object detection, AI judge reads twice as densely (10 s steps) | `medium` | best quality, slower |

Whisper sizes were chosen by measurement: on 12 minutes of a Senate hearing, scored against the official transcript, `base` got 14.6% of words wrong, `small` 8.5% and `medium` 9.7% (GTX 1650: 0.10×, 0.23× and 0.58× real time).

Content profiles (`podcast`, `gaming`, `reaction`) re-weight the detectors; `gaming` also enables object detection (YOLO), which is noise for talking-head content. Face emotion is the slowest detector, so turn it off with `--no-face` (or the dashboard checkbox) when faces don't matter.

## Performance

Measured on an 82 s test video, GTX 1650 (4 GB), warm model cache:

| Mode | Time | Notes |
|---|---|---|
| fast | ~10 s | CPU-bound decoding |
| balanced | ~14 s | Whisper on GPU. Face emotion runs on face crops only, and TensorFlow loads in the background (it was ~40 s before) |
| + `--vertical` | +5–15 s per clip | pose tracking on GPU + one x264 encode |

Long videos, measured on a GTX 1650 with everything on (AI judge, comparison, vertical clips, captions): a 25-minute 720p talk in ~14 min, a 70-minute 1080p video call in ~29 min, 150 minutes of a 360p hearing in ~33 min. Heavy sources (over 720p or 30 fps, e.g. 1080p60 AV1 downloads) get a small H.264 copy for the visual detectors, made while transcription and the AI judge run: on a 1080p60 AV1 podcast the visual detectors went from 1,402 s to 167 s. Clips are still cut from the original.

GPU transcription needs a PyTorch build whose cuDNN is at least as new as faster-whisper's (9.10), e.g. the `cu126` wheels. With an older PyTorch, Whisper automatically runs on the CPU instead.

The first run downloads model weights (YOLOv8n, Whisper, DeepFace), which adds a few minutes.

## Installation

Requirements: **Python 3.10–3.12**, **FFmpeg**, ~8 GB RAM. An NVIDIA GPU is optional but recommended.

### Windows (one command)

```powershell
winget install Gyan.FFmpeg
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1        # add -Cpu if you have no NVIDIA GPU
```

### AI judge (optional, recommended)

```powershell
winget install Ollama.Ollama          # or download from https://ollama.com
ollama pull qwen2.5:3b                # ~2 GB, fits a 4 GB GPU
```

Set the `OLLAMA_MODELS` environment variable first if you want models stored on another drive. Any Ollama model works (`--ai-model llama3.2:3b`); without Ollama the tool uses its keyword detectors.

### Manual

**Exact tested versions** (Windows, Python 3.11, NVIDIA GPU): every dependency is pinned in
[`requirements-lock.txt`](requirements-lock.txt), so a fresh install gets the combination this project was tested with.

```bash
python -m venv venv
venv\Scripts\activate                         # Linux/macOS: source venv/bin/activate
pip install -r requirements-lock.txt          # pinned, includes CUDA 12.6 PyTorch
pip install -e . --no-deps
```

**Any other OS / Python / CPU-only:** `pip install torch torchvision` (add `--index-url https://download.pytorch.org/whl/cu126` for an NVIDIA GPU), then `pip install -r requirements.txt`. `pyproject.toml` sets minimum versions; in particular, PyTorch ≥ 2.7 is required for GPU transcription (older builds ship a cuDNN that crashes alongside faster-whisper, so the tool falls back to the CPU).

If FFmpeg isn't on your `PATH`, set `FFMPEG_PATH` and `FFPROBE_PATH` to the executables.

## Usage

### Dashboard

```bash
streamlit run app/streamlit_app.py           # or scripts\run_dashboard.bat on Windows
```

A dark-themed dashboard, built to review clips fast:

- **Analyze:** drop in videos and click **Analyze**. Jobs run in the background, one at a time; each shows a live step tracker (Load → Detect → Rank → Titles → Cut → Done) while the page stays usable, so you can queue more or review earlier results.
- **Virality timeline:** the score curve of the whole video with every clip shaded by tier. Click a clip on the timeline to focus it, double-click to reset.
- **Clip cards:** a grid of cards, each with the vertical clip playing inline, a tier badge and score, the AI title, hashtag chips, and one-click ✅ Keep / ❌ Reject (saved to `review.json`).
- **Details per clip:** the AI's verdict, a "why this clip" chart of the signals that fired, a copy box for the title and hashtags, the wide version and captions. **🎛️ Edit in Studio** opens the clip in the Studio.
- **Studio:** hand-edit any clip:
  - **Edit by transcript:** click a word to set the start or end, or switch to *Remove words* and click words to cut them out (the parts are joined in one FFmpeg pass).
  - **Make your own clip:** search the transcript, then click **Clip** to cut a new clip around that sentence (saved under `manual/` with a ✋ Manual badge).
  - **Captions:** bold pop, clean or off; size, position, upper case, words per line and highlight colour; fix misheard words in a table.
  - **Framing:** 9:16, 4:5 or 1:1; follow the speaker, centre, or a manual position with a live crop preview.
  - **Title and hashtags:** edit them, or **✨ New** asks the AI for another pair.
  - **On the video:** a hook title in a box at the top of the clip, and a small credit line at the bottom (Creative Commons videos require one). Both are burned in at the clip's full resolution and work with captions on or off.
  - **👁 Preview** renders a quick 480p vertical draft in a few seconds; **✅ Render** writes the wide, vertical and caption files and updates the report. Every render is saved to `<clip>.spec.json`, so **↩ Undo** goes back a version and **⟲ Reset to AI** restores the AI's cut.
- **Past results:** every analysis in the output folder can be reopened, filtered (to review / kept / not rejected) and downloaded as a ZIP.

Uploads up to 4 GB are allowed; the theme lives in `.streamlit/config.toml`.

### Command line

```bash
viral-detector analyze talk.mp4 interview.mov -o clips/ --gpu --captions srt --vertical
viral-detector batch  -i ~/Videos/inbox -o clips/ --mode fast       # every video in a folder, once
viral-detector analyze talk.mp4 --gpu --no-face                    # skip face emotion for speed
viral-detector analyze talk.mp4 --gpu --ai-model llama3.2:3b       # pick the AI judge model (or --no-ai)
viral-detector watch  -i ~/Videos/inbox -o clips/ --profile podcast # keep watching for new files
viral-detector add-hook "here's the crazy part"                     # custom hook phrase
viral-detector analyze talk.mp4 --vertical 4:5 --no-tracking       # 4:5 centre crop instead of 9:16 tracking
viral-detector analyze charla.mp4 --language es                    # set the spoken language (default: auto-detect)
viral-detector analyze talk.mp4 --max-moments 10 --fixed-count      # exactly 10 clips, whatever the length
viral-detector analyze talk.mp4 --title-on-video --credit "Source: Channel, CC BY 4.0"  # AI title + credit on every clip
viral-detector analyze talk.mp4 --methods audio shocking --no-cut   # pick detectors, analyze only
```

Run `viral-detector <command> --help` for all options. `--config settings.json` overrides any [`DetectionConfig`](src/viral_detector/config.py) field, e.g. `{"moment_percentile": 85, "min_clip_duration": 15}`.

### Python

```python
from pathlib import Path
from viral_detector import DetectionConfig, ViralPipeline

config = DetectionConfig(watch_folder=Path("in"), output_folder=Path("clips"),
                         ffmpeg_path=Path("ffmpeg"), ffprobe_path=Path("ffprobe"), use_gpu=True)
result = ViralPipeline(config).process(Path("in/podcast.mp4"))
for m in result.moments:
    print(m.tier.value, round(m.start_time, 1), round(m.end_time, 1), m.explanations, m.clip_path)
```

## Output

```text
clips/
└── podcast/
    ├── report.json              # summary, every moment and the transcript (dashboard re-cuts use it)
    ├── review.json              # your keep / reject decisions (dashboard)
    ├── podcast_kept.zip         # created when you download from the dashboard
    ├── A/
    │   ├── podcast_A_001.mp4
    │   ├── podcast_A_001_vertical.mp4   # with --vertical (9:16, follows the speaker)
    │   ├── podcast_A_001.srt    # with --captions srt or burn (burn also draws styled captions into the videos)
    │   ├── podcast_A_001.json   # score, timing, AI title/hashtags/verdict, per-detector scores
    │   └── podcast_A_001.spec.json  # Studio edits and their history (only once you edit the clip)
    ├── B/ …
    ├── C/ …
    └── manual/                  # clips you made yourself in the Studio
```

```json
{
  "clip": "podcast_A_001.mp4", "tier": "A", "score": 85.05,
  "start_time": 24.87, "end_time": 41.39, "duration": 16.52, "peak_time": 40.0,
  "title": "PLAN LESS? YES, IT WORKS!",
  "hashtags": ["#mindsetshift", "#productivityhacks", "#lifestyleadvice", "#inspiration", "#lifestyle"],
  "ai_reason": "Surprising claim about reducing planning leading to unexpected success.",
  "method_scores": {"audio_energy": 100.0, "motion_intensity": 100.0, "llm_judge": 70.0},
  "files": {"clip": "podcast_A_001.mp4", "vertical": "podcast_A_001_vertical.mp4", "srt": "podcast_A_001.srt"}
}
```

## Project structure

```text
├── app/                          # dashboard (UI only): streamlit_app.py + studio_view.py
├── src/viral_detector/
│   ├── pipeline.py               # analyze → rank → cut, shared by every interface
│   ├── analyzer.py               # runs detectors in parallel, collects events
│   ├── review.py                 # keep/reject decisions and ZIP export
│   ├── jobs.py                   # background job queue used by the dashboard
│   ├── llm/                      # Ollama client + AI judge (windows, rubric, cache)
│   ├── cli.py · watcher.py       # command line and folder watcher
│   ├── config.py · models.py     # settings and data types
│   ├── dsp.py                    # small numpy signal helpers
│   ├── media/                    # probe, audio extraction, frame fan-out, transcription, file discovery
│   ├── detectors/                # audio, visual, AI judge, keyword fallback, hook + registry
│   ├── scoring/                  # timeline fusion, corroboration, tiers
│   ├── clipping/                 # FFmpeg cutter + re-cut, SRT and styled captions, vertical reframing
│   └── studio/                   # manual editing: clip spec + history, transcript tools, renderer
├── tests/                        # unit tests for the pure logic (numpy only)
├── scripts/                      # Windows setup and launcher
├── requirements-lock.txt         # exact tested versions
└── pyproject.toml
```

## Development

```bash
pip install -e .[dev]
pytest                 # 151 unit tests: scoring and tiers, clip check and comparison, sentence snapping, wide-shot layout, AI judge and titles (fake Ollama), captions, reframing, Studio specs and cuts, jobs and stages, review/ZIP, reports, config, CLI
ruff check src tests app
```

CI runs lint and tests on Python 3.10–3.12 for every push.

## Limitations

- **No ground truth yet.** Detector weights, reference levels and tier floors are hand-tuned on test videos. "Viral" isn't measured against real audience data, so treat scores as a guide, not a prediction.
- A very uniform video can produce no clips at all: by design, nothing is cut unless something rises clearly above the video's baseline.
- The AI judge is a small 3B model: much better than keywords, but it can over- or under-rate moments and miss subtle sarcasm. Bigger models (e.g. 7–8B) judge better if your GPU has the memory.
- Without Ollama, speech is judged by keyword and sentiment rules, which miss stories, sarcasm and calm hot takes.
- The spoken language is auto-detected from the start of the video. If a video opens with music or a different language, set it with `--language es` (or the dashboard's *Spoken language*).
- Face emotion uses OpenCV's frontal face detector, so faces in strong profile aren't analysed (reframing uses pose keypoints and isn't affected).
- Reframing doesn't know *who is speaking*: in a two-person wide shot it shows both people (whole frame) rather than guessing, and in close-ups it follows whoever is on screen.

## Roadmap

- [ ] Evaluation set using real audience retention data (e.g. YouTube "most replayed"), with precision@k against baselines
- [ ] Learn fusion weights from that data instead of hand-tuning
- [x] Local LLM judge of transcript windows with structured output
- [x] AI-generated titles and hashtags per clip
- [x] Styled burned-in captions with word highlighting
- [x] Speaker-following 9:16 reframing
- [x] Manual Studio: transcript editing, caption and framing control, undo
- [ ] Active-speaker detection (lip movement / audio direction) for two-person shots
- [ ] Docker image

## License

MIT, see [LICENSE](LICENSE).
