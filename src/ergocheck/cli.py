"""FormCheck / ErgoCheck CLI -- Typer-based command-line interface."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

app = typer.Typer(
    name="ergocheck",
    help="Pose-based movement analysis: gym lifts and ergonomic assessments.",
    no_args_is_help=True,
)


@app.callback()
def _main() -> None:
    """Pose-based movement analysis: gym lifts and ergonomic assessments."""


DEFAULT_MAX_DURATION_S = 600.0

from ergocheck.ergo import ANGLE_PATHS, DEFAULT_ANGLES  # noqa: E402


def _check_duration(meta, max_duration: float) -> None:
    """Exit with a clear error if the video is longer than max_duration seconds."""
    dur = meta.duration_s or (meta.nb_frames / meta.fps if meta.fps else 0.0)
    if max_duration > 0 and dur > max_duration:
        typer.echo(
            f"Error: video is {dur:.0f} s long, over the {max_duration:.0f} s limit. "
            "Trim it (e.g. ffmpeg -t) or raise --max-duration.",
            err=True,
        )
        raise typer.Exit(1)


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


def _parse_subject(
    subject: str, subject_point: str | None, subject_time: float | None
) -> tuple[str, tuple[float, float] | None]:
    """Validate subject options; returns (subject, point)."""
    point = None
    if subject_point is not None:
        try:
            x, y = (float(v) for v in subject_point.split(","))
        except ValueError:
            raise typer.BadParameter("--subject-point must be X,Y (e.g. 0.4,0.6)")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise typer.BadParameter("--subject-point X,Y must be within 0-1")
        point = (x, y)
    elif subject_time is not None:
        raise typer.BadParameter("--subject-time requires --subject-point")
    if subject not in ("auto", "largest") and not subject.isdigit():
        raise typer.BadParameter("--subject must be auto, largest or a track id")
    return subject, point


@app.command("analyze")
def analyze(
    video: Annotated[Path, typer.Argument(help="Path to the video file")],
    lift: Annotated[str, typer.Option(help="Lift type")] = "squat",
    load: Annotated[float | None, typer.Option(help="Load in kg")] = None,
    rpe: Annotated[float | None, typer.Option(help="RPE (1-10)")] = None,
    view: Annotated[str, typer.Option(help="Camera view")] = "side",
    out: Annotated[Path, typer.Option(help="Output directory")] = Path("out"),
    smoother: Annotated[str, typer.Option(help="Smoother: savgol or one_euro")] = "savgol",
    subject: Annotated[str, typer.Option(help="Person to analyse: auto (most movement), largest, or a track id")] = "auto",
    subject_point: Annotated[str | None, typer.Option(help="Pick the person at X,Y (normalised 0-1 image coords)")] = None,
    subject_time: Annotated[float | None, typer.Option(help="Time (s) for --subject-point; default first visible frame")] = None,
    num_poses: Annotated[int, typer.Option(min=1, max=4, help="Max people detected per frame (1-4)")] = 4,
    detector: Annotated[str, typer.Option(help="Multi-person detection: topdown (person detector + pose per crop), multipose, or rtmpose / rtmpose-2d (GPU YOLOX + RTMPose, evaluation only; needs onnxruntime)")] = "topdown",
    max_duration: Annotated[float, typer.Option(help="Reject videos longer than this many seconds")] = DEFAULT_MAX_DURATION_S,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Analyse a gym lift video -- extract pose, count reps, flag form issues."""
    _setup_logging(verbose)
    logger = logging.getLogger("ergocheck")
    subject, subject_pt = _parse_subject(subject, subject_point, subject_time)
    if detector not in ("topdown", "multipose", "rtmpose", "rtmpose-2d"):
        raise typer.BadParameter("--detector must be topdown, multipose, rtmpose or rtmpose-2d")

    from ergocheck.annotate import render_annotated_video
    from ergocheck.faces import read_faces
    from ergocheck.clean import clean_landmarks
    from ergocheck.features import extract_all_features
    from ergocheck.ingest import prepare_video
    from ergocheck.lifts import get_plugin
    from ergocheck.pose import estimate_subject_poses, save_landmarks, write_subjects
    from ergocheck.report import generate_report, save_reps_csv
    from ergocheck.segment import detect_reps

    # Resolve paths
    video = Path(video).resolve()
    if not video.exists():
        typer.echo(f"Error: video not found: {video}", err=True)
        raise typer.Exit(1)

    # Look up lift plugin
    try:
        plugin = get_plugin(lift)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    # Create output folder: out/<date>_<lift>_<hash>/
    video_h = _video_hash(video)
    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = out / f"{date_str}_{lift}_{video_h}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output -> %s", run_dir)

    # 1. Ingest
    logger.info("Step 1/6: Ingesting video...")
    usable_path, meta = prepare_video(video, run_dir)

    # 2. Read frames
    _check_duration(meta, max_duration)

    # 2-3. Stream frames through pose estimation (frames are never held in memory)
    logger.info("Step 2-3/6: Reading frames + pose estimation...")
    try:
        landmarks_df, selection, timestamps = estimate_subject_poses(
            usable_path, meta, num_poses=num_poses,
            subject=subject, subject_point=subject_pt, subject_time=subject_time,
            faces_path=run_dir / "faces.json", detector=detector,
        )
    except RuntimeError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    timestamps_arr = np.array(timestamps)
    write_subjects(selection, timestamps, run_dir / "subjects.json")

    # Save raw landmarks
    landmarks_path = run_dir / "landmarks.parquet"
    save_landmarks(landmarks_df, landmarks_path)

    # 4. Clean landmarks
    logger.info("Step 4/6: Cleaning landmarks...")
    cleaned_df = clean_landmarks(landmarks_df, smoother=smoother)

    # 5. Segment reps
    logger.info("Step 5/6: Detecting reps...")
    driver = plugin.driver_signal(cleaned_df, timestamps_arr)
    # driver has one value per unique frame
    frame_ts = (
        cleaned_df.groupby("frame_idx")["timestamp_s"]
        .first()
        .sort_index()
        .values
    )
    reps = detect_reps(
        driver, frame_ts,
        signal_direction=plugin.signal_direction,
        fps_hint=meta.fps,
    )

    # 6. Features + flags
    logger.info("Step 6/6: Extracting features and flags...")
    per_rep, set_feats, all_flags = extract_all_features(
        reps, cleaned_df, timestamps_arr, plugin
    )

    # Annotated video (with rep counter + live angles)
    logger.info("Rendering annotated video...")
    annotated_path = run_dir / "annotated.mp4"
    render_annotated_video(
        usable_path, meta, cleaned_df, annotated_path, meta.fps,
        reps=reps, side=set_feats.get("side", "left"),
        faces=read_faces(run_dir / "faces.json"),
    )

    # Report
    report_meta = {
        "date": date_str,
        "lift": lift,
        "load_kg": load,
        "rpe": rpe,
        "view": view,
        "fps": meta.fps,
        "duration_s": round(meta.duration_s, 2),
        "resolution": f"{meta.width}x{meta.height}",
        "subject_note": selection.note(),
    }
    report_path = run_dir / "report.html"
    generate_report(
        per_rep, set_feats, all_flags,
        driver, timestamps_arr, reps,
        report_meta, report_path,
    )

    # Reps CSV
    reps_csv_path = run_dir / "reps.csv"
    save_reps_csv(per_rep, reps_csv_path)

    # Summary JSON
    summary = {
        "video": video.name,
        "video_hash": video_h,
        "lift": lift,
        "load_kg": load,
        "rpe": rpe,
        "view": view,
        "date": date_str,
        "fps": meta.fps,
        "frames": len(timestamps),
        "duration_s": round(meta.duration_s, 2),
        "resolution": f"{meta.width}x{meta.height}",
        "subject": {"id": selection.chosen_id, "method": selection.method, "reason": selection.reason},
        "codec": meta.codec,
        "rotation": meta.rotation,
        "rep_count": set_feats.get("rep_count", 0),
        "flags": all_flags,
        "sheet_row": "\t".join([
            date_str, lift, str(load or ""),
            str(set_feats.get("rep_count", "")),
            str(set_feats.get("avg_depth_diff_m", "")),
            str(set_feats.get("avg_concentric_time_s", "")),
            "; ".join(all_flags) if all_flags else "clean",
        ]),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # Print results
    typer.echo(f"\nDone! Output -> {run_dir}")
    typer.echo(f"  {selection.note()}")
    typer.echo(f"  {set_feats.get('rep_count', 0)} reps detected")
    if all_flags:
        typer.echo(f"  {len(all_flags)} flag(s):")
        for f in all_flags:
            typer.echo(f"    - {f}")
    else:
        typer.echo("  No form flags -- looking good!")
    typer.echo("  report.html, reps.csv, annotated.mp4, landmarks.parquet, subjects.json, faces.json")


GRIPS = ("good", "fair", "poor", "unacceptable")


def _check_grip(grip: str) -> str:
    g = grip.strip().lower()
    if g not in GRIPS:
        raise typer.BadParameter(f"--grip must be one of: {', '.join(GRIPS)}")
    return g


@app.command("ergo")
def ergo(
    video: Annotated[Path, typer.Argument(help="Path to the video file")],
    assessment: Annotated[str, typer.Option(help="Assessment type: reba")] = "reba",
    load_kg: Annotated[float, typer.Option("--load", help="Load held by worker (kg)")] = 0.0,
    grip: Annotated[str, typer.Option(help="Grip quality: good, fair, poor, unacceptable")] = "good",
    out: Annotated[Path, typer.Option(help="Output directory")] = Path("out"),
    smoother: Annotated[str, typer.Option(help="Smoother: savgol or one_euro")] = "savgol",
    subject: Annotated[str, typer.Option(help="Person to analyse: auto (most movement), largest, or a track id")] = "auto",
    subject_point: Annotated[str | None, typer.Option(help="Pick the person at X,Y (normalised 0-1 image coords)")] = None,
    subject_time: Annotated[float | None, typer.Option(help="Time (s) for --subject-point; default first visible frame")] = None,
    num_poses: Annotated[int, typer.Option(min=1, max=4, help="Max people detected per frame (1-4)")] = 4,
    detector: Annotated[str, typer.Option(help="Multi-person detection: topdown (person detector + pose per crop), multipose, or rtmpose / rtmpose-2d (GPU YOLOX + RTMPose, evaluation only; needs onnxruntime)")] = "topdown",
    pose_retry: Annotated[bool, typer.Option("--pose-retry/--no-pose-retry", help="Re-detect missing / upside-down pose frames on rotated crops of the subject (deep bends, crouches)")] = False,
    pose_retry_seeded: Annotated[bool, typer.Option("--pose-retry-seeded/--no-pose-retry-seeded", help="Pose retry (implies --pose-retry) that accepts a retried skeleton only if it agrees with the prediction from the surrounding good frames (lifter 3D + motion model)")] = False,
    pose_predict: Annotated[bool, typer.Option("--pose-predict/--no-pose-predict", help="With the seeded retry, fill gaps no candidate verifies from the prediction; those rows are flagged predicted (and interpolated) in reba_scores.csv, never counted as measured")] = False,
    max_duration: Annotated[float, typer.Option(help="Reject videos longer than this many seconds")] = DEFAULT_MAX_DURATION_S,
    plausibility: Annotated[bool, typer.Option("--plausibility/--no-plausibility", help="Temporal plausibility layer: outlier rejection, Kalman smoother, suspicious.json (replaces --smoother)")] = True,
    fit3d: Annotated[bool, typer.Option("--fit3d/--no-fit3d", help="Experimental: fit a 3D kinematic body model and write landmarks_fit3d.parquet (metres, y up; conf column)")] = False,
    angles: Annotated[str, typer.Option(help="Angle path: 3d (anatomical 3D angles, both sides), 2d (image-plane angles, one side) hybrid (3D, with 2D knee/wrist and side-view neck), fit3d or hybrid_fit (the same on the kinematic body fit)")] = DEFAULT_ANGLES,
    gap_fill: Annotated[str, typer.Option(help="Unscored frames: copy the nearest scored frame (nearest) or the higher-scored of the two frames around the gap (worse; unscored frames are mostly deep bends)")] = "nearest",
    deep_bends: Annotated[bool, typer.Option("--deep-bends/--no-deep-bends", help="Score trunk bends beyond 100 deg (picking from the floor) when the trunk got there continuously, instead of calling them detector inversions")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run an ergonomic assessment (REBA) on a workplace task video."""
    _setup_logging(verbose)
    logger = logging.getLogger("ergocheck")
    subject, subject_pt = _parse_subject(subject, subject_point, subject_time)
    if detector not in ("topdown", "multipose", "rtmpose", "rtmpose-2d"):
        raise typer.BadParameter("--detector must be topdown, multipose, rtmpose or rtmpose-2d")

    grip = _check_grip(grip)

    if assessment != "reba":
        typer.echo(f"Error: unknown assessment '{assessment}'. Available: reba", err=True)
        raise typer.Exit(1)
    if angles not in ANGLE_PATHS:
        raise typer.BadParameter(f"--angles must be one of: {', '.join(ANGLE_PATHS)}")

    from ergocheck.annotate import render_ergo_video
    from ergocheck.faces import read_faces
    from ergocheck.clean import clean_landmarks
    from ergocheck.ergo import angle_method_for, count_scored_frames, score_all_frames
    from ergocheck.ingest import prepare_video
    from ergocheck.pose import estimate_subject_poses, save_landmarks, write_subjects
    from ergocheck.report import generate_ergo_report

    video = Path(video).resolve()
    if not video.exists():
        typer.echo(f"Error: video not found: {video}", err=True)
        raise typer.Exit(1)

    video_h = _video_hash(video)
    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = out / f"{date_str}_ergo_{assessment}_{video_h}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output -> %s", run_dir)

    # 1. Ingest
    logger.info("Step 1/5: Ingesting video...")
    usable_path, meta = prepare_video(video, run_dir)

    # 2. Pose estimation
    _check_duration(meta, max_duration)
    logger.info("Step 2/5: Reading frames + pose estimation...")
    try:
        landmarks_df, selection, timestamps = estimate_subject_poses(
            usable_path, meta, num_poses=num_poses,
            subject=subject, subject_point=subject_pt, subject_time=subject_time,
            faces_path=run_dir / "faces.json", detector=detector,
            retry="predict" if pose_predict else "seeded" if pose_retry_seeded else pose_retry,
        )
    except RuntimeError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    write_subjects(selection, timestamps, run_dir / "subjects.json")
    save_landmarks(landmarks_df, run_dir / "landmarks.parquet")

    # 3. Clean landmarks
    logger.info("Step 3/5: Cleaning landmarks...")
    plaus = None
    if plausibility:
        from ergocheck.plausibility import apply_plausibility, suspicious_frames_json
        plaus = apply_plausibility(landmarks_df, meta.width / meta.height)
        cleaned_df = plaus.df
        # landmarks.parquet stays raw (face blur reads it); scoring and export use the corrected file
        cleaned_df.to_parquet(run_dir / "landmarks_corrected.parquet", index=False)
        suspicious = suspicious_frames_json(plaus, meta.fps, len(timestamps))
        (run_dir / "suspicious.json").write_text(json.dumps(suspicious, separators=(",", ":")))
    else:
        cleaned_df = clean_landmarks(landmarks_df, smoother=smoother)

    fit = None
    if fit3d or angles.endswith("fit3d") or angles in ("hybrid_fit", "lifter_fit"):
        # the plausibility-corrected landmarks (outliers replaced) when available, else the raw ones
        fit_input = cleaned_df
        if angles == "lifter_fit":  # the lifter's 3D (+ confidence) is the fit's direction prior
            from ergocheck.lift.api import lifter_fit_input
            fit_input, _ = lifter_fit_input(cleaned_df, meta.aspect)
        from ergocheck.fit3d import FitConfig, fit_sequence_full, to_long_table
        from ergocheck.fit3d_export import save_fit_export
        logger.info("Fitting 3D kinematic body model...")
        fit = fit_sequence_full(fit_input, aspect=meta.aspect, fps=meta.fps, n_frames=len(timestamps),
                            cfg=FitConfig(deep_bends=deep_bends))
        save_fit_export(fit, run_dir / "fit3d.npz", meta.aspect, meta.fps)  # for the web player
        if fit3d:
            to_long_table(fit.points3d, fit.conf, np.asarray(timestamps, float)).to_parquet(
                run_dir / "landmarks_fit3d.parquet", index=False)
        logger.info("fit3d: %d/%d frames fitted in %.1fs (camera pitch %.0f deg)",
                    int(fit.fitted.sum()), len(timestamps), fit.seconds, fit.cam_pitch_deg)

    # 4. REBA scoring
    logger.info("Step 4/5: Computing REBA scores...")
    scores_df = score_all_frames(cleaned_df, load_kg=load_kg, grip=grip, aspect=meta.aspect, angles=angles, fit=fit, gap_fill=gap_fill, deep_bends=deep_bends)

    if pose_predict:
        from ergocheck.seeded_retry import mark_predicted
        scores_df = mark_predicted(scores_df, landmarks_df)  # predicted frames are never counted as scored

    if scores_df.empty:
        typer.echo("Error: could not score any frames (landmark visibility too low?)", err=True)
        raise typer.Exit(1)

    frames_total = len(timestamps)
    frames_scored = count_scored_frames(scores_df)
    if plaus is not None and "ambiguity_flags" in scores_df.columns:
        from ergocheck.ambiguity import merge_into_suspicious

        merge_into_suspicious(suspicious, scores_df, meta.fps)
        (run_dir / "suspicious.json").write_text(json.dumps(suspicious, separators=(",", ":")))

    # Save scores (every frame has a row; gap frames are filled from the nearest scored
    # frame and flagged interpolated=True -- see README)
    scores_path = run_dir / "reba_scores.csv"
    scores_df.to_csv(scores_path, index=False)

    # Report
    report_meta = {
        "date": date_str,
        "assessment": assessment.upper(),
        "load_kg": load_kg,
        "grip": grip,
        "fps": meta.fps,
        "duration_s": round(meta.duration_s, 2),
        "resolution": f"{meta.width}x{meta.height}",
        "frames_total": frames_total,
        "frames_scored": frames_scored,
        "subject_note": selection.note(),
    }
    report_path = run_dir / "report.html"
    generate_ergo_report(scores_df, report_meta, report_path)

    # 5. Annotated video
    logger.info("Step 5/5: Rendering annotated video...")
    annotated_path = run_dir / "annotated.mp4"
    render_ergo_video(
        usable_path, meta, cleaned_df, scores_df, annotated_path, meta.fps, total=frames_total,
        faces=read_faces(run_dir / "faces.json"),
    )

    # Summary JSON
    _interp = (scores_df["interpolated"].astype(bool) if "interpolated" in scores_df.columns
               else pd.Series(False, index=scores_df.index))
    summary = {
        "video": video.name,
        "video_hash": video_h,
        "assessment": assessment,
        "date": date_str,
        "load_kg": load_kg,
        "grip": grip,
        "fps": meta.fps,
        "duration_s": round(meta.duration_s, 2),
        "resolution": f"{meta.width}x{meta.height}",
        "frames_total": frames_total,
        "frames_scored": frames_scored,
        "aspect": round(meta.aspect, 6),
        "angle_method": angle_method_for(angles),
        "angles": angles,
        "subject": {"id": selection.chosen_id, "method": selection.method, "reason": selection.reason},
        "side_scored": {
            "primary": str(scores_df["side_used"].mode().iloc[0]),
            "frames_by_side": {k: int(v) for k, v in scores_df.loc[~_interp, "side_used"].value_counts().items()},
        },
        "angles_not_measured_frames": {
            k: int(scores_df.loc[~_interp, "angles_not_measured"].fillna("").str.split(",").apply(lambda x, k=k: k in x).sum())
            for k in ("neck", "knee", "upper_arm", "lower_arm", "wrist")
        },
        "plausibility": (
            {"enabled": True, **suspicious["summary"]} if plaus is not None else {"enabled": False}
        ),
        "reba_mean": round(float(scores_df["reba_final"].mean()), 1),
        "reba_max": int(scores_df["reba_final"].max()),
        "reba_p95": int(np.percentile(scores_df["reba_final"], 95)),
        "risk_level_at_p95": scores_df.loc[
            scores_df["reba_final"] >= np.percentile(scores_df["reba_final"], 95),
            "risk_label",
        ].iloc[0],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Print results
    typer.echo(f"\nDone! Output -> {run_dir}")
    typer.echo(f"  {selection.note()}")
    typer.echo(f"  Frames scored: {frames_scored}/{frames_total}")
    typer.echo(f"  REBA mean: {summary['reba_mean']}  max: {summary['reba_max']}  p95: {summary['reba_p95']}")
    typer.echo(f"  Risk at p95: {summary['risk_level_at_p95']}")
    typer.echo("  report.html, annotated.mp4, reba_scores.csv, landmarks.parquet, subjects.json, faces.json"
               + (", landmarks_corrected.parquet, suspicious.json" if plaus is not None else "")
               + (", fit3d.npz" if fit is not None else "")
               + (", landmarks_fit3d.parquet" if fit3d else ""))
