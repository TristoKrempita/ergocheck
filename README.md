# FormCheck

Gym lift form analysis from phone video — pose estimation, rep detection, and form feedback.

## Setup (Windows PowerShell)

### Prerequisites

```powershell
winget install Git.Git
winget install Gyan.FFmpeg
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install

```powershell
git clone <repo-url> formcheck
cd formcheck
uv sync
```

### Download the pose model (~31 MB)

```powershell
uv run python scripts/download_model.py
```

## Usage

```powershell
uv run formcheck analyze path\to\squat_video.mp4 --lift squat
```

Output goes to `out/<date>_squat_<hash>/`:
- `landmarks.parquet` — per-frame, per-landmark coordinates + visibility
- `annotated.mp4` — video with skeleton overlay
- `summary.json` — run metadata

### Options

```
--lift TEXT    Lift type (default: squat)
--load FLOAT  Load in kg
--rpe FLOAT   RPE (1-10)
--view TEXT    Camera view (default: side)
--out PATH    Output directory (default: out/)
-v/--verbose  Debug logging
```

## Camera protocol

For best results:
- Phone on a tripod, **landscape** orientation
- **Side view**, perpendicular to the movement plane
- Roughly hip height, 3-5 m away
- Whole body (and bar) in frame for the entire set
- 30-60 fps, good lighting, fitted clothing

## Development

```powershell
uv run pytest          # run tests
uv run ruff check .    # lint
uv run ruff format .   # format
```
