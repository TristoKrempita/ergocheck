"""Pose estimation via MediaPipe Pose Landmarker (Tasks API, VIDEO mode)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd

from ergocheck.tracking import (
    Detection,
    SubjectSelection,
    Track,
    build_tracks,
    detect_cuts,
    select_subject,
)

logger = logging.getLogger(__name__)

DEFAULT_NUM_POSES = 4
SCAN_INTERVAL_S = 0.5  # pre-scan sampling interval
SCAN_MIN_SAMPLES = 2  # samples with 2+ people needed to switch to the multi-pose pass

# MediaPipe landmark names for the 33-point BlazePose model
LANDMARK_NAMES: list[str] = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


def _default_model_path() -> Path:
    """Return the default model path (models/ dir in repo root)."""
    return Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_heavy.task"


def _nan_rows(frame_idx: int, ts: float) -> list[dict]:
    return [{
        "frame_idx": frame_idx, "timestamp_s": ts,
        "landmark_id": lm_id, "landmark_name": lm_name,
        "img_x": np.nan, "img_y": np.nan, "img_z": np.nan, "img_visibility": 0.0,
        "world_x": np.nan, "world_y": np.nan, "world_z": np.nan, "world_visibility": 0.0,
    } for lm_id, lm_name in enumerate(LANDMARK_NAMES)]


def _detect_all(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    model_path: Path | None,
    num_poses: int,
) -> list[list[Detection]]:
    """Run the landmarker; return per-frame detections (payload = (img, world) arrays)."""
    options = _make_options(model_path, num_poses, mp.tasks.vision.RunningMode.VIDEO)

    out: list[list[Detection]] = []
    aspect = frames_rgb[0].shape[1] / frames_rgb[0].shape[0]
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame_idx, (frame, ts) in enumerate(zip(frames_rgb, timestamps_s)):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            # MediaPipe expects timestamps in milliseconds, monotonically increasing
            ts_ms = int(ts * 1000)
            # Ensure strictly increasing timestamps (phone VFR can produce duplicates)
            if frame_idx > 0 and ts_ms <= int(timestamps_s[frame_idx - 1] * 1000):
                ts_ms = int(timestamps_s[frame_idx - 1] * 1000) + 1

            result = landmarker.detect_for_video(mp_image, ts_ms)
            dets = []
            for img_lms, world_lms in zip(result.pose_landmarks, result.pose_world_landmarks):
                img = np.array([[p.x, p.y, p.z, p.visibility] for p in img_lms])
                world = np.array([[p.x, p.y, p.z, p.visibility] for p in world_lms])
                det = Detection(kp=img[:, [0, 1, 3]], payload=(img, world), aspect=aspect)
                dets.append(det)
            out.append(dets)

            if (frame_idx + 1) % 100 == 0:
                logger.info("Processed %d / %d frames", frame_idx + 1, len(frames_rgb))
    return out


def _make_options(model_path: Path | None, num_poses: int, mode):
    if model_path is None:
        model_path = _default_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run: uv run python scripts/download_model.py"
        )
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mode,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )


def _scan_multi_person(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    model_path: Path | None,
    num_poses: int,
    interval_s: float = SCAN_INTERVAL_S,
) -> int:
    """Cheap pre-scan: detect on ~1 frame per interval_s; count samples with 2+ people."""
    options = _make_options(model_path, num_poses, mp.tasks.vision.RunningMode.IMAGE)
    multi = 0
    next_t = -1.0
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame, ts in zip(frames_rgb, timestamps_s):
            if ts < next_t:
                continue
            next_t = ts + interval_s
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
            if len(result.pose_landmarks) >= 2:
                multi += 1
    return multi


def estimate_subject_poses(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    model_path: Path | None = None,
    num_poses: int = DEFAULT_NUM_POSES,
    subject: str | int = "auto",
    subject_point: tuple[float, float] | None = None,
    subject_time: float | None = None,
) -> tuple[pd.DataFrame, SubjectSelection]:
    """Detect up to num_poses people, track them and return the chosen subject's landmarks.

    The DataFrame has one row per (frame, landmark) containing:
        frame_idx, timestamp_s, landmark_id, landmark_name,
        img_x, img_y, img_z, img_visibility,
        world_x, world_y, world_z, world_visibility
    Frames where the subject is not detected have NaN landmarks.
    """
    num_poses = max(1, int(num_poses))
    h, w = frames_rgb[0].shape[:2]
    aspect = w / h

    # Multi-pose mode runs MediaPipe differently from single-pose mode (slower, and landmarks
    # differ slightly). Pre-scan sparsely; if nobody else shows up, use the classic single-pose
    # pass so single-person clips give exactly the same landmarks as before.
    single = num_poses == 1
    if not single:
        multi_samples = _scan_multi_person(frames_rgb, timestamps_s, model_path, num_poses)
        single = multi_samples < SCAN_MIN_SAMPLES
        logger.info(
            "Person scan: %d sample(s) with 2+ people -> %s pass",
            multi_samples, "single-pose" if single else f"multi-pose ({num_poses})",
        )
    detections = _detect_all(frames_rgb, timestamps_s, model_path, 1 if single else num_poses)

    if single:
        # one person by construction: a single track over every detected frame
        t = Track(id=0)
        for f, dets in enumerate(detections):
            if dets:
                t.frames.append(f)
                t.dets.append(dets[0])
        tracks = [t] if t.frames else []
    else:
        cuts, hard = detect_cuts(frames_rgb)
        tracks = build_tracks(
            detections, timestamps_s, aspect=aspect, cuts=cuts, hard_cuts=hard
        )
    selection = select_subject(
        tracks, len(frames_rgb), timestamps_s,
        subject=subject, point=subject_point, point_time=subject_time, aspect=aspect,
    )
    chosen = selection.chosen
    by_frame = dict(zip(chosen.frames, chosen.dets)) if chosen else {}
    logger.info("%s (%d track(s))", selection.note(), len(tracks))

    rows: list[dict] = []
    for frame_idx, ts in enumerate(timestamps_s):
        det = by_frame.get(frame_idx)
        if det is None:
            rows.extend(_nan_rows(frame_idx, ts))
            continue
        img, world = det.payload
        for lm_id, lm_name in enumerate(LANDMARK_NAMES):
            rows.append({
                "frame_idx": frame_idx,
                "timestamp_s": ts,
                "landmark_id": lm_id,
                "landmark_name": lm_name,
                "img_x": img[lm_id, 0],
                "img_y": img[lm_id, 1],
                "img_z": img[lm_id, 2],
                "img_visibility": img[lm_id, 3],
                "world_x": world[lm_id, 0],
                "world_y": world[lm_id, 1],
                "world_z": world[lm_id, 2],
                "world_visibility": world[lm_id, 3],
            })

    logger.info("Pose estimation complete: %d frames, %d landmark rows", len(frames_rgb), len(rows))

    df = pd.DataFrame(rows)
    # Use efficient dtypes
    df["frame_idx"] = df["frame_idx"].astype("int32")
    df["landmark_id"] = df["landmark_id"].astype("int8")
    df["landmark_name"] = df["landmark_name"].astype("category")
    for col in ["img_x", "img_y", "img_z", "img_visibility",
                "world_x", "world_y", "world_z", "world_visibility"]:
        df[col] = df[col].astype("float32")
    return df, selection


def estimate_poses(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    model_path: Path | None = None,
    **subject_kwargs,
) -> pd.DataFrame:
    """Landmarks DataFrame for the chosen subject (see estimate_subject_poses)."""
    return estimate_subject_poses(frames_rgb, timestamps_s, model_path, **subject_kwargs)[0]


def write_subjects(selection: SubjectSelection, timestamps_s: list[float], path: Path) -> None:
    """Write subjects.json."""
    path.write_text(json.dumps(selection.to_dict(timestamps_s), indent=2))


def save_landmarks(df: pd.DataFrame, path: Path) -> None:
    """Save landmarks DataFrame to Parquet."""
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved landmarks -> %s (%.1f MB)", path, path.stat().st_size / 1e6)
