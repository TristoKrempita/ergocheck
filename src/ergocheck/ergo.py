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


# Version of the angle maths, written to summary.json so results can be told apart.
# 2: angles measured in pixel-proportional space (x scaled by width/height).
# 1: angles on raw normalised image coordinates (distorted on non-square video).
ANGLE_METHOD_VERSION = 2


def _get_coords(frame_df: pd.DataFrame, landmark_name: str, aspect: float = 1.0) -> np.ndarray | None:
    """Get (img_x * aspect, img_y) for a landmark in a single frame. Returns None if missing/NaN.

    img_x / img_y are normalised by width and height separately, so x is multiplied by
    aspect = width / height to make the space pixel-proportional (isotropic) before any
    angle is measured.
    """
    row = frame_df[frame_df["landmark_name"] == landmark_name]
    if row.empty:
        return None
    x, y = float(row.iloc[0]["img_x"]), float(row.iloc[0]["img_y"])
    if np.isnan(x) or np.isnan(y):
        return None
    return np.array([x * aspect, y])


def extract_angles_for_frame(
    frame_df: pd.DataFrame, side: str, aspect: float = 1.0
) -> dict[str, float] | None:
    """Extract REBA-relevant angles from one frame's landmarks.

    Returns dict with keys: trunk_deg, neck_deg, knee_deg, upper_arm_deg,
    lower_arm_deg, wrist_deg. Returns None only if shoulder+hip are both missing.
    Uses neutral defaults for missing limb segments. `aspect` is frame width / height
    (default 1.0 = square, no correction); pass it for any non-square video.
    """
    lm = SIDE_LANDMARKS[side]
    pts = {}
    for key, name in lm.items():
        pts[key] = _get_coords(frame_df, name, aspect)

    nose = _get_coords(frame_df, "nose", aspect)

    shoulder = pts.get("shoulder")
    hip = pts.get("hip")

    # Minimum requirement: shoulder + hip for trunk angle
    if shoulder is None or hip is None:
        return None

    knee = pts.get("knee")
    elbow = pts.get("elbow")
    wrist = pts.get("wrist")
    ankle = pts.get("ankle")
    ear = pts.get("ear")
    index_finger = pts.get("index")

    # Trunk flexion: shoulder-hip segment vs vertical
    trunk_deg = float(segment_angle_vs_vertical(shoulder, hip))

    # Neck flexion: ear/nose to shoulder vs trunk
    neck_deg = 0.0
    neck_ref = ear if ear is not None else nose
    if neck_ref is not None:
        neck_deg = float(segment_angle_vs_vertical(neck_ref, shoulder))
        neck_deg = neck_deg - trunk_deg

    # Knee flexion (needs hip+knee+ankle, default 0 = straight)
    knee_deg = 0.0
    if hip is not None and knee is not None and ankle is not None:
        raw_knee = float(joint_angle(hip, knee, ankle))
        knee_deg = 180.0 - raw_knee

    # Upper arm flexion (needs shoulder+elbow, default 0 = neutral)
    upper_arm_deg = 0.0
    if elbow is not None:
        upper_arm_deg = float(segment_angle_vs_vertical(shoulder, elbow))
        upper_arm_deg = upper_arm_deg - trunk_deg

    # Lower arm / elbow angle (needs shoulder+elbow+wrist, default 80 = neutral)
    lower_arm_deg = 80.0
    if elbow is not None and wrist is not None:
        lower_arm_deg = float(joint_angle(shoulder, elbow, wrist))

    # Wrist flexion (needs elbow+wrist+index, default 0 = neutral)
    wrist_deg = 0.0
    if elbow is not None and wrist is not None and index_finger is not None:
        raw_wrist = float(joint_angle(elbow, wrist, index_finger))
        wrist_deg = 180.0 - raw_wrist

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
    aspect: float = 1.0,
) -> RebaScores | None:
    """Compute REBA score for a single frame."""
    angles = extract_angles_for_frame(frame_df, side, aspect)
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


def count_scored_frames(scores_df: pd.DataFrame) -> int:
    """Number of frames with a real (not gap-filled) score."""
    if scores_df.empty:
        return 0
    if "interpolated" not in scores_df.columns:
        return len(scores_df)
    return int((~scores_df["interpolated"].astype(bool)).sum())


def score_all_frames(
    landmarks_df: pd.DataFrame,
    load_kg: float = 0.0,
    grip: str = "good",
    aspect: float = 1.0,
) -> pd.DataFrame:
    """Compute per-frame REBA scores from a full landmark DataFrame.

    Returns a DataFrame with columns: frame_idx, reba_final, risk_level,
    neck, trunk, legs, upper_arm, lower_arm, wrist, plus the raw angles.

    Contract: the result has one NaN-free row per frame. Frames where the subject has
    no usable landmarks are filled from the nearest scored frame and marked
    interpolated=True (the `interpolated` column exists only when there are such gaps).
    Use count_scored_frames() for the number of frames with a real score.

    `aspect` is frame width / height of the (upright) video; landmarks are normalised per
    axis, so angles are only correct when x is scaled by it. 1.0 means square.
    """
    primary_side = pick_visible_side(
        landmarks_df,
        left_landmarks=["left_shoulder", "left_hip", "left_knee", "left_elbow"],
        right_landmarks=["right_shoulder", "right_hip", "right_knee", "right_elbow"],
    )
    fallback_side = "left" if primary_side == "right" else "right"
    logger.info("Primary side: %s, fallback: %s", primary_side, fallback_side)

    frames = sorted(landmarks_df["frame_idx"].unique())
    records = []
    fallback_count = 0

    for fidx in frames:
        frame_df = landmarks_df[landmarks_df["frame_idx"] == fidx]
        angles = extract_angles_for_frame(frame_df, primary_side, aspect)
        used_side = primary_side
        if angles is None:
            angles = extract_angles_for_frame(frame_df, fallback_side, aspect)
            used_side = fallback_side
            if angles is not None:
                fallback_count += 1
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
            "side_used": used_side,
            **{f"angle_{k}": v for k, v in angles.items()},
        })

    if not records:
        logger.warning("No frames could be scored")
        return pd.DataFrame()

    result = pd.DataFrame(records)
    if fallback_count:
        logger.info("Used fallback side for %d frames", fallback_count)

    # Interpolate gaps: fill missing frames via nearest scored neighbor
    scored_frames = set(result["frame_idx"])
    missing = [f for f in frames if f not in scored_frames]
    if missing and len(result) >= 2:
        scored_arr = result["frame_idx"].values
        interp_records = []
        for mf in missing:
            nearest_idx = int(np.argmin(np.abs(scored_arr - mf)))
            nearest_row = result.iloc[nearest_idx].to_dict()
            nearest_row["frame_idx"] = mf
            nearest_row["interpolated"] = True
            interp_records.append(nearest_row)
        if interp_records:
            interp_df = pd.DataFrame(interp_records)
            result["interpolated"] = False
            result = pd.concat([result, interp_df], ignore_index=True)
            result = result.sort_values("frame_idx").reset_index(drop=True)
            logger.info("Interpolated %d gap frames from nearest scored neighbor", len(interp_records))

    logger.info(
        "Scored %d/%d frames (+ %d interpolated), REBA range %d-%d, mean %.1f",
        len(result) - len(missing), len(frames), min(len(missing), len(result)),
        result["reba_final"].min(), result["reba_final"].max(),
        result["reba_final"].mean(),
    )
    return result
