"""Pose estimation via MediaPipe Pose Landmarker (Tasks API, VIDEO mode)."""

from __future__ import annotations

import logging
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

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


def estimate_poses(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Run MediaPipe Pose Landmarker on all frames.

    Returns a DataFrame with one row per (frame, landmark) containing:
        frame_idx, timestamp_s, landmark_id, landmark_name,
        img_x, img_y, img_z, img_visibility,
        world_x, world_y, world_z, world_visibility
    """
    if model_path is None:
        model_path = _default_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run: uv run python scripts/download_model.py"
        )

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    rows: list[dict] = []

    with PoseLandmarker.create_from_options(options) as landmarker:
        for frame_idx, (frame, ts) in enumerate(zip(frames_rgb, timestamps_s)):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            # MediaPipe expects timestamps in milliseconds, monotonically increasing
            ts_ms = int(ts * 1000)
            # Ensure strictly increasing timestamps (phone VFR can produce duplicates)
            if frame_idx > 0 and ts_ms <= int(timestamps_s[frame_idx - 1] * 1000):
                ts_ms = int(timestamps_s[frame_idx - 1] * 1000) + 1

            result = landmarker.detect_for_video(mp_image, ts_ms)

            if not result.pose_landmarks:
                # No pose detected — still record the frame with NaN landmarks
                for lm_id, lm_name in enumerate(LANDMARK_NAMES):
                    rows.append({
                        "frame_idx": frame_idx,
                        "timestamp_s": ts,
                        "landmark_id": lm_id,
                        "landmark_name": lm_name,
                        "img_x": np.nan, "img_y": np.nan, "img_z": np.nan,
                        "img_visibility": 0.0,
                        "world_x": np.nan, "world_y": np.nan, "world_z": np.nan,
                        "world_visibility": 0.0,
                    })
                continue

            img_lms = result.pose_landmarks[0]
            world_lms = result.pose_world_landmarks[0]

            for lm_id, (lm_name, img_lm, world_lm) in enumerate(
                zip(LANDMARK_NAMES, img_lms, world_lms)
            ):
                rows.append({
                    "frame_idx": frame_idx,
                    "timestamp_s": ts,
                    "landmark_id": lm_id,
                    "landmark_name": lm_name,
                    "img_x": img_lm.x,
                    "img_y": img_lm.y,
                    "img_z": img_lm.z,
                    "img_visibility": img_lm.visibility,
                    "world_x": world_lm.x,
                    "world_y": world_lm.y,
                    "world_z": world_lm.z,
                    "world_visibility": world_lm.visibility,
                })

            if (frame_idx + 1) % 100 == 0:
                logger.info("Processed %d / %d frames", frame_idx + 1, len(frames_rgb))

    logger.info("Pose estimation complete: %d frames, %d landmark rows", len(frames_rgb), len(rows))

    df = pd.DataFrame(rows)
    # Use efficient dtypes
    df["frame_idx"] = df["frame_idx"].astype("int32")
    df["landmark_id"] = df["landmark_id"].astype("int8")
    df["landmark_name"] = df["landmark_name"].astype("category")
    for col in ["img_x", "img_y", "img_z", "img_visibility",
                "world_x", "world_y", "world_z", "world_visibility"]:
        df[col] = df[col].astype("float32")
    return df


def save_landmarks(df: pd.DataFrame, path: Path) -> None:
    """Save landmarks DataFrame to Parquet."""
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved landmarks -> %s (%.1f MB)", path, path.stat().st_size / 1e6)
