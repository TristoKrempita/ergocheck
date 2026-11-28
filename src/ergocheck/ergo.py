"""Bridge between MediaPipe landmarks and REBA scoring.

Extracts joint angles per frame from the landmark DataFrame,
then computes REBA scores for each frame.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ergocheck.geometry import joint_angle, pick_visible_side, segment_angle_vs_vertical
from ergocheck.reba import RebaScores, compute_reba

logger = logging.getLogger(__name__)

SIDE_LANDMARKS = {
    "left": {
        "shoulder": "left_shoulder",
        "elbow": "left_elbow",
        "wrist": "left_wrist",
        "hip": "left_hip",
        "knee": "left_knee",
        "ankle": "left_ankle",
        "ear": "left_ear",
        "index": "left_index",
    },
    "right": {
        "shoulder": "right_shoulder",
        "elbow": "right_elbow",
        "wrist": "right_wrist",
        "hip": "right_hip",
        "knee": "right_knee",
        "ankle": "right_ankle",
        "ear": "right_ear",
        "index": "right_index",
    },
}


def _get_coords(frame_df: pd.DataFrame, landmark_name: str) -> np.ndarray | None:
    """Get (img_x, img_y) for a landmark in a single frame. Returns None if missing/NaN."""
    row = frame_df[frame_df["landmark_name"] == landmark_name]
    if row.empty:
        return None
    x, y = float(row.iloc[0]["img_x"]), float(row.iloc[0]["img_y"])
    if np.isnan(x) or np.isnan(y):
        return None
    return np.array([x, y])


def extract_angles_for_frame(
    frame_df: pd.DataFrame, side: str
) -> dict[str, float] | None:
    """Extract REBA-relevant angles from one frame's landmarks.

    Returns dict with keys: trunk_deg, neck_deg, knee_deg, upper_arm_deg,
    lower_arm_deg, wrist_deg. Returns None if key landmarks are missing.
    """
    lm = SIDE_LANDMARKS[side]
    pts = {}
    for key, name in lm.items():
        coord = _get_coords(frame_df, name)
        if coord is None and key in ("shoulder", "hip", "knee", "elbow", "wrist"):
            return None
        pts[key] = coord

    # Also need ear and nose for neck (ear may be missing)
    nose = _get_coords(frame_df, "nose")

    shoulder = pts["shoulder"]
    hip = pts["hip"]
    knee = pts["knee"]
    elbow = pts["elbow"]
    wrist = pts["wrist"]
    ankle = pts.get("ankle")
    ear = pts.get("ear")
    index_finger = pts.get("index")

    # Trunk flexion: angle of shoulder-hip segment vs vertical
    # In image coords (y-down), vertical = (0, 1)
    # 0 deg = upright, positive = forward flexion
    trunk_deg = float(segment_angle_vs_vertical(shoulder, hip))

    # Neck flexion: angle of ear-shoulder segment vs trunk line
    # Approximate: angle of ear/nose to shoulder vs vertical
    neck_deg = 0.0
    neck_ref = ear if ear is not None else nose
    if neck_ref is not None:
        neck_deg = float(segment_angle_vs_vertical(neck_ref, shoulder))
        # Relative to trunk -- subtract trunk angle for flexion relative to trunk
        neck_deg = neck_deg - trunk_deg

    # Knee flexion: hip-knee-ankle angle (180 = straight)
    knee_deg = 0.0
    if ankle is not None:
        raw_knee = float(joint_angle(hip, knee, ankle))
        knee_deg = 180.0 - raw_knee  # Convert from interior angle to flexion

    # Upper arm flexion: angle of shoulder-elbow vs trunk
    upper_arm_deg = float(segment_angle_vs_vertical(shoulder, elbow))
    upper_arm_deg = upper_arm_deg - trunk_deg  # Relative to trunk

    # Lower arm (elbow angle): shoulder-elbow-wrist
    lower_arm_deg = float(joint_angle(shoulder, elbow, wrist))

    # Wrist flexion: elbow-wrist-finger angle (if available)
    wrist_deg = 0.0
    if index_finger is not None:
        raw_wrist = float(joint_angle(elbow, wrist, index_finger))
        wrist_deg = 180.0 - raw_wrist  # Deviation from straight

    return {
        "trunk_deg": trunk_deg,
        "neck_deg": neck_deg,
        "knee_deg": max(0, knee_deg),
        "upper_arm_deg": upper_arm_deg,
        "lower_arm_deg": lower_arm_deg,
        "wrist_deg": wrist_deg,
    }


def score_frame(
    frame_df: pd.DataFrame,
    side: str,
    load_kg: float = 0.0,
    grip: str = "good",
) -> RebaScores | None:
    """Compute REBA score for a single frame."""
    angles = extract_angles_for_frame(frame_df, side)
    if angles is None:
        return None
    return compute_reba(
        neck_deg=angles["neck_deg"],
        trunk_deg=angles["trunk_deg"],
        knee_deg=angles["knee_deg"],
        upper_arm_deg=angles["upper_arm_deg"],
        lower_arm_deg=angles["lower_arm_deg"],
        wrist_deg=angles["wrist_deg"],
        load_kg=load_kg,
        grip=grip,
    )


def score_all_frames(
    landmarks_df: pd.DataFrame,
    load_kg: float = 0.0,
    grip: str = "good",
) -> pd.DataFrame:
    """Compute per-frame REBA scores from a full landmark DataFrame.

    Returns a DataFrame with columns: frame_idx, reba_final, risk_level,
    neck, trunk, legs, upper_arm, lower_arm, wrist, plus the raw angles.
    """
    side = pick_visible_side(
        landmarks_df,
        left_landmarks=["left_shoulder", "left_hip", "left_knee", "left_elbow"],
        right_landmarks=["right_shoulder", "right_hip", "right_knee", "right_elbow"],
    )
    logger.info("Using %s side for REBA scoring", side)

    frames = sorted(landmarks_df["frame_idx"].unique())
    records = []

    for fidx in frames:
        frame_df = landmarks_df[landmarks_df["frame_idx"] == fidx]
        angles = extract_angles_for_frame(frame_df, side)
        if angles is None:
            continue
        reba = compute_reba(
            neck_deg=angles["neck_deg"],
            trunk_deg=angles["trunk_deg"],
            knee_deg=angles["knee_deg"],
            upper_arm_deg=angles["upper_arm_deg"],
            lower_arm_deg=angles["lower_arm_deg"],
            wrist_deg=angles["wrist_deg"],
            load_kg=load_kg,
            grip=grip,
        )
        records.append({
            "frame_idx": fidx,
            "reba_final": reba.final,
            "risk_level": reba.risk_level.name,
            "risk_label": reba.risk_label,
            "neck_score": reba.neck,
            "trunk_score": reba.trunk,
            "legs_score": reba.legs,
            "upper_arm_score": reba.upper_arm,
            "lower_arm_score": reba.lower_arm,
            "wrist_score": reba.wrist,
            "table_a": reba.table_a,
            "table_b": reba.table_b,
            "score_a": reba.score_a,
            "score_b": reba.score_b,
            **{f"angle_{k}": v for k, v in angles.items()},
        })

    if not records:
        logger.warning("No frames could be scored")
        return pd.DataFrame()

    result = pd.DataFrame(records)
    logger.info(
        "Scored %d/%d frames, REBA range %d-%d, mean %.1f",
        len(result), len(frames),
        result["reba_final"].min(), result["reba_final"].max(),
        result["reba_final"].mean(),
    )
    return result
