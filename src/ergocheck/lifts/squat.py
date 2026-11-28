"""Back squat plugin -- side view analysis.

Driver signal: hip height (world_y).
Per-rep metrics: knee angle, hip angle, depth classification, trunk lean,
                 knee travel, eccentric/concentric tempo, concentric velocity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ergocheck.geometry import (
    joint_angle,
    segment_angle_vs_vertical,
    velocity_from_timestamps,
)

if TYPE_CHECKING:
    from ergocheck.segment import Rep

# --- Thresholds (would live in config.toml in production) ---
# Depth: hip crease vs top of knee. We approximate with hip_y vs knee_y in world coords.
# In world coords, y is vertical (up is negative in MediaPipe world coords).
# "below parallel" = hip lower than knee, "at" = within tolerance, "above" = hip above knee.
DEPTH_TOLERANCE_M = 0.02  # 2cm tolerance for "at parallel"

# Trunk lean flag: if lean increases > this many degrees vs rep 1
TRUNK_LEAN_DRIFT_THRESHOLD_DEG = 8.0

# Velocity loss flag: concentric velocity drops > this fraction from fastest rep
VELOCITY_LOSS_THRESHOLD = 0.30

# "Above parallel" flag
ABOVE_PARALLEL_FLAG = True


class SquatPlugin:
    name = "squat"
    required_view = "side"

    @property
    def signal_direction(self) -> str:
        return "down"

    def driver_signal(
        self, landmarks_df: pd.DataFrame, timestamps: np.ndarray
    ) -> np.ndarray:
        """Hip height per frame via image-space y coordinate (proxy).

        Uses img_y (normalised, 0=top 1=bottom) rather than world_y because
        MediaPipe world landmarks are hip-centred, making world hip_y nearly
        constant. Image y tracks actual vertical position in the frame.

        Signal direction is "down" because img_y INCREASES when the person
        squats (hip moves lower in frame = higher img_y), so we negate to
        get a signal that dips each rep (compatible with signal_direction="down").
        """
        hips = landmarks_df[landmarks_df["landmark_name"].isin(["left_hip", "right_hip"])]
        per_frame = hips.groupby("frame_idx")["img_y"].mean().sort_index()
        # Negate so that squatting = dip (lower value), standing = peak
        return -per_frame.values

    def rep_features(
        self,
        rep: Rep,
        landmarks_df: pd.DataFrame,
        timestamps: np.ndarray,
        side: str,
    ) -> dict:
        """Compute squat-specific metrics for one rep."""
        s = rep.start_idx
        b = rep.bottom_idx
        e = rep.end_idx

        # Helper to get a landmark's coords at a specific frame
        def coords_at(landmark_name: str, frame_idx: int, prefix: str = "world") -> np.ndarray:
            row = landmarks_df[
                (landmarks_df["frame_idx"] == frame_idx)
                & (landmarks_df["landmark_name"] == landmark_name)
            ]
            if row.empty:
                return np.array([np.nan, np.nan, np.nan])
            r = row.iloc[0]
            return np.array([r[f"{prefix}_x"], r[f"{prefix}_y"], r[f"{prefix}_z"]])

        # Pick landmarks based on visible side
        hip = f"{side}_hip"
        knee = f"{side}_knee"
        ankle = f"{side}_ankle"
        shoulder = f"{side}_shoulder"

        # --- Knee angle at bottom (hip-knee-ankle) ---
        hip_pt = coords_at(hip, b)
        knee_pt = coords_at(knee, b)
        ankle_pt = coords_at(ankle, b)
        min_knee_angle = float(joint_angle(hip_pt, knee_pt, ankle_pt))

        # --- Hip angle at bottom (shoulder-hip-knee) ---
        shoulder_pt = coords_at(shoulder, b)
        min_hip_angle = float(joint_angle(shoulder_pt, hip_pt, knee_pt))

        # --- Depth classification ---
        # In MediaPipe world coords, y-axis: more negative = higher.
        # Hip below knee = hip_y > knee_y (more negative means higher, so
        # "below" means hip_y is MORE positive / LESS negative than knee_y).
        # Actually in MediaPipe world landmarks, y increases upward, so
        # hip below knee means hip_y < knee_y.
        hip_y_bottom = hip_pt[1]
        knee_y_bottom = knee_pt[1]
        depth_diff = hip_y_bottom - knee_y_bottom  # positive = hip above knee
        if np.isnan(depth_diff):
            depth = "unknown"
        elif depth_diff > DEPTH_TOLERANCE_M:
            depth = "above_parallel"
        elif depth_diff < -DEPTH_TOLERANCE_M:
            depth = "below_parallel"
        else:
            depth = "at_parallel"

        # --- Trunk lean (shoulder-hip segment vs vertical) at bottom ---
        # World coords: y-up, so we negate y for our segment_angle_vs_vertical
        # which assumes y-down.
        shoulder_2d = np.array([shoulder_pt[0], -shoulder_pt[1]])
        hip_2d = np.array([hip_pt[0], -hip_pt[1]])
        trunk_lean_deg = float(segment_angle_vs_vertical(shoulder_2d, hip_2d))

        # --- Trunk lean at start (for drift comparison) ---
        shoulder_start = coords_at(shoulder, s)
        hip_start = coords_at(hip, s)
        shoulder_start_2d = np.array([shoulder_start[0], -shoulder_start[1]])
        hip_start_2d = np.array([hip_start[0], -hip_start[1]])
        trunk_lean_start = float(segment_angle_vs_vertical(shoulder_start_2d, hip_start_2d))

        # --- Knee travel past toe (horizontal distance) ---
        # Proxy: knee_x vs ankle_x at bottom. Positive = knee past toe.
        knee_travel = float(knee_pt[0] - ankle_pt[0])

        # --- Concentric velocity (hip world_y, bottom -> end) ---
        conc_frames = landmarks_df[
            (landmarks_df["landmark_name"] == hip)
            & (landmarks_df["frame_idx"] >= b)
            & (landmarks_df["frame_idx"] <= e)
        ].sort_values("frame_idx")
        conc_y = conc_frames["world_y"].values
        conc_ts = timestamps[b:e + 1] if e + 1 <= len(timestamps) else timestamps[b:]
        # Trim to match lengths
        min_len = min(len(conc_y), len(conc_ts))
        conc_y = conc_y[:min_len]
        conc_ts = conc_ts[:min_len]

        if len(conc_y) >= 2:
            conc_vel = velocity_from_timestamps(conc_y, conc_ts)
            peak_conc_velocity = float(np.max(np.abs(conc_vel)))
            mean_conc_velocity = float(np.mean(np.abs(conc_vel)))
        else:
            peak_conc_velocity = 0.0
            mean_conc_velocity = 0.0

        return {
            "min_knee_angle_deg": round(min_knee_angle, 1),
            "min_hip_angle_deg": round(min_hip_angle, 1),
            "depth": depth,
            "depth_diff_m": round(float(depth_diff) if not np.isnan(depth_diff) else 0, 4),
            "trunk_lean_at_bottom_deg": round(trunk_lean_deg, 1),
            "trunk_lean_at_start_deg": round(trunk_lean_start, 1),
            "trunk_lean_change_deg": round(trunk_lean_deg - trunk_lean_start, 1),
            "knee_travel_m": round(knee_travel, 4),
            "eccentric_time_s": round(rep.eccentric_time, 2),
            "concentric_time_s": round(rep.concentric_time, 2),
            "peak_concentric_velocity": round(peak_conc_velocity, 4),
            "mean_concentric_velocity": round(mean_conc_velocity, 4),
        }

    def flags(self, rep_feats: dict, rep_number: int, set_feats: dict) -> list[str]:
        """Generate form flags for one rep."""
        flags: list[str] = []

        # Above parallel
        if rep_feats.get("depth") == "above_parallel":
            flags.append(f"Rep {rep_number}: above parallel")

        # Trunk lean drift vs rep 1
        if rep_number > 1:
            rep1_lean = set_feats.get("rep1_trunk_lean_at_bottom_deg", 0)
            current_lean = rep_feats.get("trunk_lean_at_bottom_deg", 0)
            drift = abs(current_lean - rep1_lean)
            if drift > TRUNK_LEAN_DRIFT_THRESHOLD_DEG:
                flags.append(
                    f"Rep {rep_number}: trunk lean +{drift:.0f} deg vs rep 1"
                )

        # Velocity loss
        fastest_vel = set_feats.get("fastest_concentric_velocity", 0)
        if fastest_vel > 0:
            current_vel = rep_feats.get("mean_concentric_velocity", 0)
            loss = 1.0 - (current_vel / fastest_vel) if fastest_vel > 0 else 0
            if loss > VELOCITY_LOSS_THRESHOLD:
                flags.append(
                    f"Rep {rep_number}: concentric velocity loss {loss:.0%} -> near failure"
                )

        # Pause / grind detection: concentric > 2x eccentric
        ecc = rep_feats.get("eccentric_time_s", 1)
        conc = rep_feats.get("concentric_time_s", 1)
        if ecc > 0 and conc > 2.0 * ecc:
            flags.append(
                f"Rep {rep_number}: grind detected "
                f"(concentric {conc:.1f}s vs eccentric {ecc:.1f}s)"
            )

        return flags
