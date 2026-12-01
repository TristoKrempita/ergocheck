"""Bridge between MediaPipe landmarks and REBA scoring.

Extracts joint angles per frame from the landmark DataFrame,
then computes REBA scores for each frame.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ergocheck.geometry import joint_angle, pick_visible_side, segment_angle_vs_vertical, signed_angle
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
# 6: on the kinematic-fit paths (fit3d / hybrid_fit, the default) the neck is NOT MEASURED: it is scored at an assumed
#    21 deg (REBA neck score 2) and flagged (angles_not_measured, ambiguity_flags bit 64), an upper arm fitted behind
#    the trunk in a frontal view is read as in front, and frames where the depth sign of the arm / the torso lean is
#    not observable carry ambiguity_flags bits 32 / 128 with a capped confidence (ambiguity.py). Other paths: as 5.
# 5: the lower arm (elbow) angle is FLEXION, 180 - the interior angle (0 = straight arm), the convention REBA
#    scores (1 for 60-100 deg, else 2). Methods 1-4 wrote and scored the interior angle (180 = straight) against
#    that band, so flexion 60 scored 2 and flexion 120 scored 1. 2D and 3D paths both say 5.
# 4: anatomical 3D angles (angles3d.py), both sides scored, worse side used; view-aware confidences;
#    twist / side-bend / shoulder-raise / abduction adjustments (the 3D and hybrid paths; the 2D path was 3).
# 3: upper arm is the signed angle between the trunk line and the upper arm (flexion +, extension -), with the
#    facing direction taken from the 2D view; before, the unsigned trunk angle was subtracted from the
#    unsigned arm angle, so a bent trunk with a hanging arm read as extension.
# 2: angles measured in pixel-proportional space (x scaled by width/height).
# 1: angles on raw normalised image coordinates (distorted on non-square video).
ANGLE_METHOD_VERSION = 6
ANGLE_PATHS = ("2d", "3d", "hybrid", "fit3d", "hybrid_fit", "lifter", "lifter_fit")
DEFAULT_ANGLES = "hybrid_fit"  # best overall on the benchmark (PR J2a); "2d" restores the old path


def angle_method_for(angles: str) -> int:
    return ANGLE_METHOD_VERSION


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


# Facing from the trunk lean when the trunk is bent at least this much from vertical (people bend forward).
FACING_LEAN_MIN_DEG = 20.0
# Otherwise from the head: ambiguous (frontal/rear view) when the nose offset is below this fraction of the torso.
FACING_MIN_RATIO = 0.06


def facing_sign(nose, ears, shoulders, shoulder, hip) -> float:
    """Which way the person faces in the image: +1 = towards +x (right), -1 = left, 0 = cannot tell.

    Bent trunk (>= FACING_LEAN_MIN_DEG from vertical): the shoulder lies in front of the hip, so the
    sign of shoulder.x - hip.x. This is the reliable cue exactly where flexion matters; the nose is not
    (in oblique views it can sit on the wrong side of a bent-over worker).
    Upright trunk: the nose lies in front of the head centre (mean of the ears) and of the shoulder
    centre (mean of both shoulders). Using the centres, not the near-side ear and shoulder, keeps the
    lateral offset of one ear or shoulder from cancelling the forward offset in oblique views. The two
    offsets are summed; under FACING_MIN_RATIO of the torso length (frontal or rear view) the answer is 0.
    `ears` and `shoulders` are lists of the available points (any may be empty).
    """
    torso_v = np.asarray(hip, dtype=float) - np.asarray(shoulder, dtype=float)
    torso = float(np.hypot(*torso_v))
    lean = -torso_v[0]
    if torso > 0 and abs(lean) >= np.sin(np.radians(FACING_LEAN_MIN_DEG)) * torso:
        return 1.0 if lean > 0 else -1.0
    if nose is None:
        return 0.0
    sh_x = float(np.mean([p[0] for p in shoulders])) if shoulders else shoulder[0]
    s = nose[0] - sh_x
    if ears:
        s += nose[0] - float(np.mean([p[0] for p in ears]))
    if abs(s) < FACING_MIN_RATIO * torso:
        return 0.0
    return 1.0 if s > 0 else -1.0


def flexion_vs_trunk(trunk, vec, facing: float, trunk_down: bool) -> float:
    """Flexion (+, towards the facing direction) / extension (-) of `vec` relative to the trunk line.

    `trunk` is the trunk direction as a vector: shoulder->hip (trunk_down=True, used for the arm which
    hangs from the shoulder) or hip->shoulder (trunk_down=False, used for the neck which rises from it).
    With facing == 0 (view side unknown) the magnitude is returned, i.e. assumed flexion.
    """
    ang = signed_angle(trunk, vec)
    if facing == 0.0:
        return abs(ang)
    return -facing * ang if trunk_down else facing * ang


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

    # Facing from the 2D view, for the sign of the upper arm (+ = towards the facing direction, flexion).
    def _both(k):
        return [p for p in (_get_coords(frame_df, f"{sd}_{k}", aspect) for sd in ("left", "right")) if p is not None]

    facing = facing_sign(nose, _both("ear"), _both("shoulder"), shoulder, hip)

    # Neck flexion: ear/nose to shoulder vs trunk. Still the unsigned subtraction: a signed version was tried
    # (PR notes) and helped synthetic/hand-labelled data but made the AndyData neck and REBA
    # agreement worse, so it is left for later.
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
        upper_arm_deg = flexion_vs_trunk(hip - shoulder, elbow - shoulder, facing, trunk_down=True)

    # Lower arm / elbow FLEXION (needs shoulder+elbow+wrist; 0 = straight arm; default 80 = neutral). REBA scores
    # 60-100 deg of flexion as 1, so this is 180 - the interior angle (angle method 5; before, the interior angle
    # was scored against the same band).
    lower_arm_deg = 80.0
    if elbow is not None and wrist is not None:
        lower_arm_deg = 180.0 - float(joint_angle(shoulder, elbow, wrist))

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


# Angles that fall back to a neutral default when their landmarks are missing (trunk cannot:
# extract_angles_for_frame returns None without shoulder+hip).
DEFAULTED_ANGLES = ("neck", "knee", "upper_arm", "lower_arm", "wrist")
# Longest run of unmeasured frames bridged by holding/interpolating the neighbouring measured
# angle (about 0.33 s at 30 fps). Longer runs keep the neutral default and are marked not measured.
HOLD_MAX_FRAMES = 10


def measured_angles_for_frame(frame_df: pd.DataFrame, side: str) -> dict[str, bool]:
    """Which defaulted angles were computed from real landmarks (mirrors extract_angles_for_frame)."""
    lm = SIDE_LANDMARKS[side]
    has = {k: _get_coords(frame_df, n) is not None for k, n in lm.items()}
    has["nose"] = _get_coords(frame_df, "nose") is not None
    return {
        "neck": has["ear"] or has["nose"],
        "knee": has["hip"] and has["knee"] and has["ankle"],
        "upper_arm": has["elbow"],
        "lower_arm": has["elbow"] and has["wrist"],
        "wrist": has["elbow"] and has["wrist"] and has["index"],
    }


def hold_short_gaps(values, measured, sides, frame_idx, max_gap=HOLD_MAX_FRAMES):
    """Fill unmeasured stretches of one angle series from measured neighbours.

    values/measured/sides/frame_idx are parallel arrays over the scored frames in order. A run of
    unmeasured samples spanning <= max_gap frames is linearly interpolated between the measured
    neighbours when both exist (same side), else holds the one neighbour. Longer runs, or runs
    with no measured neighbour, stay "not_measured" with their neutral default.
    Returns (filled values, states) with states "measured" | "held" | "not_measured".
    """
    n = len(values)
    out = np.array(values, dtype=float)
    state = np.where(measured, "measured", "not_measured").astype(object)
    i = 0
    while i < n:
        if measured[i]:
            i += 1
            continue
        j = i
        while j < n and not measured[j]:
            j += 1
        span = frame_idx[j - 1] - frame_idx[i] + 1
        before = i - 1 if i > 0 and sides[i - 1] == sides[i] else None
        after = j if j < n and sides[j] == sides[j - 1] else None
        if span <= max_gap and (before is not None or after is not None):
            for k in range(i, j):
                if before is not None and after is not None:
                    f = (frame_idx[k] - frame_idx[before]) / (frame_idx[after] - frame_idx[before])
                    out[k] = out[before] + f * (out[after] - out[before])
                else:
                    out[k] = out[before if before is not None else after]
                state[k] = "held"
        i = j
    return out, state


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
    angles: str = DEFAULT_ANGLES,
    fit=None,
    gap_fill: str = "nearest",
    deep_bends: bool = False,
) -> pd.DataFrame:
    """Per-frame REBA scores; `angles` picks the angle path: "2d" (image-plane angles, one side),
    "3d" (anatomical angles from the 3D body geometry, both sides, worse side scored; see angles3d.py)
    or "hybrid" (3D, with 2D knee / wrist and the 2D neck in side views). "fit3d" / "hybrid_fit" are the same
    two with the 3D points taken from the kinematic body fit (fit3d.py) instead of the raw MediaPipe world
    landmarks (`fit`: an already computed fit3d.FitResult to reuse). "lifter" / "lifter_fit" (experimental, J6):
    hybrid angles on the output of the learned 2D -> 3D lifter (lift/), alone or as the world-landmark prior of the
    kinematic fit; need the lifter weights. Same columns either way, plus the 3D path's extra columns."""
    if angles not in ANGLE_PATHS:
        raise ValueError(f"angles must be one of {ANGLE_PATHS}")
    if angles != "2d":
        from ergocheck.ergo3d import score_all_frames_3d

        source = {"lifter": "lift", "lifter_fit": "lift_fit"}.get(
            angles, "fit" if angles.endswith("fit3d") or angles == "hybrid_fit" else "world")
        return score_all_frames_3d(landmarks_df, load_kg, grip, aspect,
                                   hybrid=angles.startswith(("hybrid", "lifter")), source=source,
                                   fit=fit if source in ("fit", "lift_fit") else None, gap_fill=gap_fill, deep_bends=deep_bends)
    return _score_all_frames_2d(landmarks_df, load_kg, grip, aspect)


def _score_all_frames_2d(
    landmarks_df: pd.DataFrame,
    load_kg: float = 0.0,
    grip: str = "good",
    aspect: float = 1.0,
) -> pd.DataFrame:
    """Compute per-frame REBA scores from a full landmark DataFrame (2D image-plane angles).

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
    per_frame = []   # (frame_idx, side, angles, measured)
    fallback_count = 0

    for fidx, frame_df in landmarks_df.groupby("frame_idx", sort=True):
        angles = extract_angles_for_frame(frame_df, primary_side, aspect)
        used_side = primary_side
        if angles is None:
            angles = extract_angles_for_frame(frame_df, fallback_side, aspect)
            used_side = fallback_side
            if angles is not None:
                fallback_count += 1
        if angles is None:
            continue
        per_frame.append((fidx, used_side, angles, measured_angles_for_frame(frame_df, used_side)))

    # Missing segments must not silently score as neutral: hold/interpolate short gaps, mark the rest.
    states: dict[str, np.ndarray] = {}
    if per_frame:
        fidxs = np.array([r[0] for r in per_frame])
        sides = np.array([r[1] for r in per_frame])
        for k in DEFAULTED_ANGLES:
            vals = np.array([r[2][f"{k}_deg"] for r in per_frame], dtype=float)
            meas = np.array([r[3][k] for r in per_frame], dtype=bool)
            filled, states[k] = hold_short_gaps(vals, meas, sides, fidxs)
            for r, v in zip(per_frame, filled):
                r[2][f"{k}_deg"] = float(v)

    records = []
    for n, (fidx, used_side, angles, _m) in enumerate(per_frame):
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
            # new columns (append-only): which angles are real measurements
            "angles_not_measured": ",".join(k for k in DEFAULTED_ANGLES if states[k][n] == "not_measured"),
            "angles_held": ",".join(k for k in DEFAULTED_ANGLES if states[k][n] == "held"),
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
