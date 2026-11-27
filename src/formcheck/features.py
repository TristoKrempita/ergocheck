"""Per-rep feature extraction -- common features plus lift plugin delegation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from formcheck.geometry import pick_visible_side
from formcheck.lifts import LiftPlugin
from formcheck.segment import Rep

logger = logging.getLogger(__name__)

# Key landmarks for side selection
LEFT_LANDMARKS = ["left_shoulder", "left_hip", "left_knee", "left_ankle"]
RIGHT_LANDMARKS = ["right_shoulder", "right_hip", "right_knee", "right_ankle"]


def extract_all_features(
    reps: list[Rep],
    landmarks_df: pd.DataFrame,
    timestamps: np.ndarray,
    plugin: LiftPlugin,
) -> tuple[list[dict], dict, list[str]]:
    """Extract per-rep features and set-level features, generate flags.

    Returns:
        (per_rep_features, set_features, all_flags)
    """
    side = pick_visible_side(landmarks_df, LEFT_LANDMARKS, RIGHT_LANDMARKS)
    logger.info("Visible side: %s", side)

    per_rep: list[dict] = []
    all_flags: list[str] = []

    for rep in reps:
        feats = plugin.rep_features(rep, landmarks_df, timestamps, side)
        feats["rep_number"] = rep.rep_number
        feats["start_ts"] = rep.start_ts
        feats["bottom_ts"] = rep.bottom_ts
        feats["end_ts"] = rep.end_ts
        feats["eccentric_time_s"] = rep.eccentric_time
        feats["concentric_time_s"] = rep.concentric_time
        feats["total_time_s"] = rep.total_time
        per_rep.append(feats)

    # Set-level features (always populate all keys the report expects)
    set_feats: dict = {
        "rep_count": len(reps),
        "side": side,
        "rep1_trunk_lean_at_bottom_deg": 0,
        "fastest_concentric_velocity": 0,
        "velocity_loss_pct": 0.0,
        "depth_consistency": True,
        "depths": [],
        "avg_depth_diff_m": 0.0,
        "trunk_lean_drift_deg": 0.0,
        "avg_concentric_time_s": 0.0,
    }

    if per_rep:
        # Store rep 1 trunk lean for drift comparison
        set_feats["rep1_trunk_lean_at_bottom_deg"] = per_rep[0].get("trunk_lean_at_bottom_deg", 0)

        # Fastest concentric velocity
        conc_vels = [r.get("mean_concentric_velocity", 0) for r in per_rep]
        set_feats["fastest_concentric_velocity"] = max(conc_vels) if conc_vels else 0

        # Velocity loss from fastest to slowest
        if set_feats["fastest_concentric_velocity"] > 0 and len(conc_vels) > 1:
            slowest = min(conc_vels)
            set_feats["velocity_loss_pct"] = round(
                (1.0 - slowest / set_feats["fastest_concentric_velocity"]) * 100, 1
            )
        else:
            set_feats["velocity_loss_pct"] = 0.0

        # Depth consistency
        depths = [r.get("depth", "unknown") for r in per_rep]
        set_feats["depth_consistency"] = len(set(depths)) == 1
        set_feats["depths"] = depths

        # Average depth diff
        depth_diffs = [r.get("depth_diff_m", 0) for r in per_rep]
        set_feats["avg_depth_diff_m"] = round(float(np.mean(depth_diffs)), 4)

        # Trunk lean drift
        trunk_leans = [r.get("trunk_lean_at_bottom_deg", 0) for r in per_rep]
        if len(trunk_leans) >= 2:
            set_feats["trunk_lean_drift_deg"] = round(trunk_leans[-1] - trunk_leans[0], 1)
        else:
            set_feats["trunk_lean_drift_deg"] = 0.0

        # Average concentric time
        conc_times = [r.get("concentric_time_s", 0) for r in per_rep]
        set_feats["avg_concentric_time_s"] = round(float(np.mean(conc_times)), 2)

    # Generate flags per rep
    for rep_feats in per_rep:
        rep_flags = plugin.flags(rep_feats, rep_feats["rep_number"], set_feats)
        rep_feats["flags"] = rep_flags
        all_flags.extend(rep_flags)

    logger.info("Extracted features for %d reps, %d flags", len(per_rep), len(all_flags))
    return per_rep, set_feats, all_flags
