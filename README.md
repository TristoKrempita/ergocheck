# ErgoCheck

AI-powered workplace ergonomic assessment from phone video. Scores postures using REBA (Rapid Entire Body Assessment) via MediaPipe pose estimation.

## What it does

Point your phone at a worker, record a task, get a REBA risk score with a detailed report.

```
ergocheck ergo video.mp4 --load 10 --grip fair
```

Output:
- `report.html` -- REBA score timeline, risk distribution, segment breakdown
- `reba_scores.csv` -- per-frame scores for further analysis. One NaN-free row per frame; frames where the subject was not detected are filled from the nearest scored frame and flagged `interpolated=True` (the `interpolated` column is present only when there are such frames)
- `summary.json` -- `frames_total` is every frame; `frames_scored` counts only frames with a real score (not interpolated)
- `landmarks.parquet` -- raw pose landmarks

## Setup (Windows)

### Prerequisites

```powershell
winget install Git.Git
winget install Gyan.FFmpeg
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install

```powershell
git clone https://github.com/TristoKrempita/ergocheck.git
cd ergocheck
uv sync
```

### Download the models (pose ~31 MB, face detector ~0.2 MB)

```powershell
uv run python scripts/download_model.py
```

The YuNet face detector runs on every frame so faces are blurred even when the pose model misses a person (faces.json = union of face boxes, pose head boxes and predicted heads).

## Usage

### Ergonomic assessment (REBA)

```powershell
uv run ergocheck ergo path\to\task_video.mp4
```

### Options

```
--assessment TEXT  Assessment type (default: reba)
--load FLOAT      Load held by worker in kg (default: 0)
--grip TEXT        Grip quality: good, fair, poor, unacceptable (default: good)
--out PATH        Output directory (default: out/)
--smoother TEXT    Landmark smoother: savgol or one_euro (default: savgol)
--subject TEXT    Person to analyse: auto, largest, or a track id (default: auto)
--subject-point X,Y  Pick the person at normalised image coords (0-1), e.g. 0.4,0.6
--subject-time SEC   Time for --subject-point (default: each person's first visible frame)
--max-duration SEC   Reject videos longer than this (default: 600; 0 disables)
--num-poses INT   Max people detected per frame, 1-4 (default: 4)
-v/--verbose      Debug logging
```

### Multi-person clips

Up to 4 people are detected per frame and tracked across frames (torso-box IoU plus centroid
distance, gaps up to 0.5 s tolerated, tracks under 0.5 s dropped). Duplicate detections are
merged, skeletons stitched from two people are split or rejected, tracks do not continue
across shot cuts, and fragments of one person are stitched back together (gaps up to 2 s,
including zoom changes within one scene). One person is analysed:

- `--subject auto` (default): the person with the most movement (trunk/leg displacement over
  0.5 s windows normalised by torso length, sway ignored; weighted by coverage, visibility and
  whether the legs are visible; tiny background people are ignored)
- `--subject largest`: biggest person in frame
- `--subject 2`: a track id from `subjects.json` of a previous run
- `--subject-point 0.4,0.6 [--subject-time 3.5]`: the person at that point (tap the worker)

Each run writes `subjects.json` (tracks, frame spans, sampled boxes, motion scores, chosen id
and reason); the chosen subject is also noted in the log, `summary.json` and the report.
Single-person clips behave as before.

### Gym lift analysis (legacy)

```powershell
uv run ergocheck analyze path\to\squat_video.mp4 --lift squat
```

## Camera protocol

For best results:
- Phone on a tripod, **landscape** orientation
- **Side view**, perpendicular to the movement plane
- Roughly hip height, 3-5 m away
- Whole body in frame for the entire task
- 30-60 fps, good lighting, fitted clothing

## REBA risk levels

| Score | Risk | Action |
|-------|------|--------|
| 1 | Negligible | None necessary |
| 2-3 | Low | Change may be needed |
| 4-7 | Medium | Further investigate, change soon |
| 8-10 | High | Investigate and implement change |
| 11+ | Very High | Implement change immediately |

## Development

```powershell
uv run pytest          # run tests 
uv run ruff check .    # lint
uv run ruff format .   # format
```

## License

MIT
