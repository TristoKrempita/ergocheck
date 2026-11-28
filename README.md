# ErgoCheck

AI-powered workplace ergonomic assessment from phone video. Scores postures using REBA (Rapid Entire Body Assessment) via MediaPipe pose estimation.

## What it does

Point your phone at a worker, record a task, get a REBA risk score with a detailed report.

```
ergocheck ergo video.mp4 --load 10 --grip fair
```

Output:
- `report.html` -- REBA score timeline, risk distribution, segment breakdown
- `reba_scores.csv` -- per-frame scores for further analysis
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

### Download the pose model (~31 MB)

```powershell
uv run python scripts/download_model.py
```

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
-v/--verbose      Debug logging
```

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
uv run pytest          # run tests (111 passing)
uv run ruff check .    # lint
uv run ruff format .   # format
```

## License

MIT
