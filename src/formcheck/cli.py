"""FormCheck CLI — Typer-based command-line interface."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="formcheck",
    help="Gym lift form analysis from phone video.",
    no_args_is_help=True,
)


@app.callback()
def _main() -> None:
    """Gym lift form analysis from phone video."""


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def _video_hash(path: Path) -> str:
    """Short SHA-256 of the video file for unique output folder naming."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:8]


@app.command("analyze")
def analyze(
    video: Annotated[Path, typer.Argument(help="Path to the video file")],
    lift: Annotated[str, typer.Option(help="Lift type")] = "squat",
    load: Annotated[float | None, typer.Option(help="Load in kg")] = None,
    rpe: Annotated[float | None, typer.Option(help="RPE (1-10)")] = None,
    view: Annotated[str, typer.Option(help="Camera view")] = "side",
    out: Annotated[Path, typer.Option(help="Output directory")] = Path("out"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Analyse a gym lift video — extract pose, count reps, flag form issues."""
    _setup_logging(verbose)
    logger = logging.getLogger("formcheck")

    from formcheck.annotate import render_annotated_video
    from formcheck.ingest import prepare_video, read_frames
    from formcheck.pose import estimate_poses, save_landmarks

    # Resolve paths
    video = Path(video).resolve()
    if not video.exists():
        typer.echo(f"Error: video not found: {video}", err=True)
        raise typer.Exit(1)

    # Create output folder: out/<date>_<lift>_<hash>/
    video_h = _video_hash(video)
    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = out / f"{date_str}_{lift}_{video_h}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output -> %s", run_dir)

    # 1. Ingest
    logger.info("Step 1/3: Ingesting video...")
    usable_path, meta = prepare_video(video, run_dir)

    # 2. Read frames
    logger.info("Step 2/3: Reading frames...")
    frames_rgb, timestamps = read_frames(usable_path, meta)
    if not frames_rgb:
        typer.echo("Error: no frames read from video", err=True)
        raise typer.Exit(1)

    # 3. Pose estimation
    logger.info("Step 3/3: Running pose estimation (this may take a moment)...")
    landmarks_df = estimate_poses(frames_rgb, timestamps)

    # Save landmarks
    landmarks_path = run_dir / "landmarks.parquet"
    save_landmarks(landmarks_df, landmarks_path)

    # 4. Annotated video
    logger.info("Rendering annotated skeleton video...")
    annotated_path = run_dir / "annotated.mp4"
    render_annotated_video(frames_rgb, landmarks_df, annotated_path, meta.fps)

    # 5. Summary metadata
    summary = {
        "video": str(video),
        "video_hash": video_h,
        "lift": lift,
        "load_kg": load,
        "rpe": rpe,
        "view": view,
        "date": date_str,
        "fps": meta.fps,
        "frames": len(frames_rgb),
        "duration_s": round(meta.duration_s, 2),
        "resolution": f"{meta.width}x{meta.height}",
        "codec": meta.codec,
        "rotation": meta.rotation,
        "landmarks_file": str(landmarks_path.name),
        "annotated_video": str(annotated_path.name),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    typer.echo(f"\nDone! Output -> {run_dir}")
    typer.echo(f"  landmarks.parquet  ({landmarks_path.stat().st_size / 1e6:.1f} MB)")
    typer.echo(f"  annotated.mp4      ({annotated_path.stat().st_size / 1e6:.1f} MB)")
    typer.echo("  summary.json")
