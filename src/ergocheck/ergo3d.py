"""REBA scoring from the 3D anatomical angles (angles3d.py): both sides, worse side per frame.

Per frame the two body sides are scored independently (trunk and neck are shared, arm, wrist and knee
are per side) and the side with the higher REBA score is reported (`side_used`), i.e. the assessor
looks at the side carrying the greater load. The 3D-only adjustments feed the existing REBA
cut-points: trunk / neck twist and side-bend (+1 each), shoulder raised (+1), upper arm abducted (+1).
An adjustment needs its own angle confidence to be at least ADJ_MIN_CONF, so a twist that the camera
view cannot see (e.g. from a pure side view) never adds a point on a guess.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ergocheck import ambiguity as AM
from ergocheck import angles3d as A
from ergocheck.reba import compute_reba

logger = logging.getLogger(__name__)

# REBA gives no numbers for "twisted / side-flexed": common practice is about 20 deg. Twist is measured
# with ~20-35 deg of noise unless the view is oblique/side (benchmark), and the neck lateral angles come
# from ear/nose points about 15 cm apart, so those cut-offs sit higher than the trunk side-bend one.
TRUNK_TWIST_DEG = 30.0
TRUNK_SIDE_BEND_DEG = 20.0
NECK_TWIST_DEG = 30.0
NECK_SIDE_BEND_DEG = 30.0
SHOULDER_RAISE_DEG = 25.0  # standing workers already read 10-15 deg of tilt from MediaPipe's shoulders
ARM_ABDUCTION_DEG = 30.0
ADJ_MIN_CONF = 0.5
# An angle counts as "measured" when its landmarks were seen (not NaN) and its confidence is at least this
MEASURED_MIN_CONF = 0.2
# A trunk more than this far from vertical means an upside-down detection, not a posture
TRUNK_MAX_DEG = 110.0
# J10 deep bends (fit with FitConfig.deep_bends): the head below the hips is a posture, up to this
TRUNK_MAX_DEEP_DEG = 125.0
# hybrid neck: the 2D angle from side-ish views (benchmark: 13-14 deg MAE vs 26-38 for the 3D head pitch)
HYBRID_NECK_2D_MIN_VIEW = 60.0
# J7: on the kinematic-fit path the neck is NOT MEASURED. Against Xsens the fitted (and the 2D side-view) neck is
# worse than a constant in every view and set (research_notes/j7-ambiguity.md), and within a clip it does not track
# the true neck motion at all, so it is scored at its neutral default and flagged instead of passed off as measured.
FIT_NECK_MEASURED = False
# The angle an unmeasured neck is scored at: a stated assumption (a typical working forward head, REBA neck score 2),
# chosen on the tuning suite where it beats both 0 and the fitted neck on REBA agreement; it is not a measurement.
FIT_NECK_NEUTRAL_DEG = 21.0

DEFAULTS = {"neck": 0.0, "knee": 0.0, "upper_arm": 0.0, "lower_arm": 80.0, "wrist": 0.0}
SIDES = ("left", "right")


def _hold(values, measured, frame_idx):
    from ergocheck.ergo import hold_short_gaps

    return hold_short_gaps(values, measured, np.zeros(len(values), dtype=int), frame_idx)


def estimate_view(world_view, view2d):
    """Camera view per frame (0 frontal .. 90 side): the 3D heading from the world landmarks, which is
    the better of the two estimators on the benchmark (see PR); the 2D shoulder-width ratio fills gaps."""
    return np.where(np.isfinite(world_view), world_view, view2d)


def _angles_2d(landmarks_df, frames, aspect):
    """Per-frame 2D angles (both sides) for the hybrid path: {side: {angle: (T,) array}}."""
    from ergocheck.ergo import extract_angles_for_frame

    keys = ("trunk", "neck", "upper_arm", "knee", "wrist")
    out = {s: {k: np.full(len(frames), np.nan) for k in keys} for s in SIDES}
    pos = {f: i for i, f in enumerate(frames)}
    for fidx, fd in landmarks_df.groupby("frame_idx", sort=True):
        for s in SIDES:
            a = extract_angles_for_frame(fd, s, aspect)
            if a is None:
                continue
            i = pos[fidx]
            for k in keys:
                out[s][k][i] = a[f"{k}_deg"]
    return out


def score_all_frames_3d(
    landmarks_df: pd.DataFrame,
    load_kg: float = 0.0,
    grip: str = "good",
    aspect: float = 1.0,
    hybrid: bool = False,
    source: str = "world",
    fit=None,
    gap_fill: str = "nearest",
    deep_bends: bool = False,
) -> pd.DataFrame:
    """Per-frame REBA from 3D anatomical angles. Same contract as ergo.score_all_frames (one row per
    frame, NaN-free, gap frames filled from the nearest scored frame with interpolated=True), plus the
    columns documented in the README ("reba_scores.csv")."""
    from ergocheck.ergo import DEFAULTED_ANGLES

    if gap_fill not in ("nearest", "worse"):
        raise ValueError("gap_fill must be 'nearest' or 'worse'")
    frames, world, vis, img = A.landmarks_to_arrays(landmarks_df)
    T = len(frames)
    if source in ("lift", "lift_fit"):
        # learned 2D -> 3D lifter (lift/): its output replaces MediaPipe's world landmarks; it is already
        # gravity aligned, so no gravity estimate is needed
        from ergocheck.lift.api import lift_world, lifter_fit_input

        gravity = None
        if source == "lift_fit":
            # the fit's input: the lifter's 3D (and its confidence) in place of MediaPipe's world landmarks;
            # a fit passed in by the caller (cli, which also exports it) was built from the same input
            landmarks_df, world = lifter_fit_input(landmarks_df, aspect)
        else:
            world = lift_world(img, vis, world, aspect)
    else:
        gravity = A.estimate_gravity(world, vis)
    pts, conf, view3 = A.landmarks_to_body(world, vis, gravity=gravity)
    view = estimate_view(view3, A.view_from_2d(img, pts, aspect))
    if source in ("fit", "lift_fit"):
        # the kinematic fit (stage 2b) replaces the raw world landmarks as the 3D input; the camera view
        # still comes from the raw world heading, which the body-centred fit no longer carries
        if fit is None:
            from ergocheck.fit3d import fit_sequence

            ts = landmarks_df.drop_duplicates("frame_idx").sort_values("frame_idx")["timestamp_s"].to_numpy(float)
            dt = np.diff(ts)
            fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else 25.0
            from ergocheck.fit3d import FitConfig, fit_sequence_full

            fit = fit_sequence_full(landmarks_df, aspect=aspect, fps=fps, n_frames=int(frames.max()) + 1,
                                  cfg=FitConfig(deep_bends=deep_bends))
        fp, fc = fit.points3d, fit.conf  # (the caller may pass a fit it computed once and exports for the player)
        pts, conf = fp[frames], np.nan_to_num(fc[frames], nan=0.0)
    res = A.anatomical_angles(pts, conf, view)
    ang, cf = res["angles"], res["conf"]
    amb = None
    if source == "fit" and fit is not None and getattr(fit, "g_points", None) is not None:
        # J7: where the camera cannot see the arm's depth (frontal views) the fitted arm / elbow / trunk angle is not
        # really measured: veto impossible sign flips, cap the confidence and flag the frame (see ambiguity.py)
        from ergocheck.fit3d import landmarks_to_arrays as fit_arrays

        img_fit, _w, _v = fit_arrays(landmarks_df, int(frames.max()) + 1)
        amb = AM.analyze(fit, frames, view, ang, img_fit, aspect)
        for s_ in SIDES:
            ang[f"{s_}_upper_arm_signed"] = amb.upper_arm[s_]
            cf[f"{s_}_upper_arm_signed"] = np.where(amb.arm[s_], np.minimum(cf[f"{s_}_upper_arm_signed"], AM.CONF_CAP),
                                                    cf[f"{s_}_upper_arm_signed"])
        cf["trunk_flexion"] = np.where(amb.trunk, np.minimum(cf["trunk_flexion"], AM.CONF_CAP), cf["trunk_flexion"])
    neck_unmeasured = source == "fit" and not FIT_NECK_MEASURED

    trunk_flex = ang["trunk_flexion"]
    trunk_max = TRUNK_MAX_DEEP_DEG if (deep_bends or getattr(fit, "deep_bends", False)) else TRUNK_MAX_DEG
    ok_trunk = np.isfinite(trunk_flex) & (np.abs(trunk_flex) <= trunk_max)
    a2 = _angles_2d(landmarks_df, frames, aspect) if hybrid else None
    use2d = (view >= HYBRID_NECK_2D_MIN_VIEW) if hybrid else np.zeros(T, bool)  # neck source per frame

    # shared angles
    trunk = np.abs(np.where(ok_trunk, trunk_flex, np.nan))
    neck = ang["neck_flexion"].copy()
    if hybrid:
        # neck: the 2D angle in side-ish views
        n2 = np.where(np.isfinite(a2["left"]["neck"]), a2["left"]["neck"], a2["right"]["neck"])
        neck = np.where(use2d & np.isfinite(n2), n2, neck)

    per_side = {}
    for s in SIDES:
        d = {
            "neck": neck,
            "knee": ang[f"{s}_knee"].copy(),
            "upper_arm": ang[f"{s}_upper_arm_signed"].copy(),
            "lower_arm": ang[f"{s}_elbow"].copy(),
            "wrist": ang[f"{s}_wrist"].copy(),
        }
        if hybrid:
            # knee and wrist: the 2D angles beat the 3D ones on the benchmark at every view (MediaPipe's
            # world depth is weak for legs seen from the front and has no wrist signal at all)
            for k in ("knee", "wrist"):
                d[k] = np.where(np.isfinite(a2[s][k]), a2[s][k], d[k])
        c = {
            "neck": np.zeros(T) if neck_unmeasured else cf["neck_flexion"], "knee": cf[f"{s}_knee"], "upper_arm": cf[f"{s}_upper_arm_signed"],
            "lower_arm": cf[f"{s}_elbow"], "wrist": cf[f"{s}_wrist"],
        }
        if hybrid and source in ("lift", "lift_fit"):
            # the lifter has no hand points, so the 3D wrist confidence is 0: take it from the 2D wrist's own
            # landmarks (same cap as angles3d gives the wrist)
            ids = (13, 15, 19, 17) if s == "left" else (14, 16, 20, 18)
            c2 = np.minimum(vis[:, list(ids)].min(axis=1), A.WRIST_CONF_CAP)
            c["wrist"] = np.where(np.isfinite(a2[s]["wrist"]) & (c["wrist"] < c2), c2, c["wrist"])
        per_side[s] = (d, c)

    idx = np.flatnonzero(ok_trunk)
    # fill unmeasured defaulted angles per side (hold/interpolate short gaps, else neutral default)
    filled, state = {}, {}
    for s in SIDES:
        d, c = per_side[s]
        filled[s], state[s] = {}, {}
        for k in DEFAULTED_ANGLES:
            vals = d[k][idx]
            meas = np.isfinite(vals) & (c[k][idx] >= MEASURED_MIN_CONF)
            dflt = FIT_NECK_NEUTRAL_DEG if (k == "neck" and neck_unmeasured) else DEFAULTS[k]
            v, st = _hold(np.where(meas, vals, dflt), meas, frames[idx])
            filled[s][k], state[s][k] = v, st

    def at(arr, i, default=0.0):
        x = arr[i]
        return float(x) if np.isfinite(x) else default

    records = []
    for n, i in enumerate(idx):
        tw = at(ang["trunk_twist"], i)
        sb = at(ang["trunk_side_bend"], i)
        ntw = at(ang["neck_twist"], i)
        nsb = at(ang["neck_side_bend"], i)
        adj_common = {
            "trunk_twisted": abs(tw) > TRUNK_TWIST_DEG and cf["trunk_twist"][i] >= ADJ_MIN_CONF,
            "trunk_side_bent": abs(sb) > TRUNK_SIDE_BEND_DEG and cf["trunk_side_bend"][i] >= ADJ_MIN_CONF,
            "neck_twisted": not neck_unmeasured and abs(ntw) > NECK_TWIST_DEG and cf["neck_twist"][i] >= ADJ_MIN_CONF,
            "neck_side_bent": not neck_unmeasured and abs(nsb) > NECK_SIDE_BEND_DEG and cf["neck_side_bend"][i] >= ADJ_MIN_CONF,
        }
        rows = {}
        for s in SIDES:
            f = {k: filled[s][k][n] for k in DEFAULTED_ANGLES}
            raise_deg = at(ang[f"{s}_shoulder_raise"], i)
            abd = at(ang[f"{s}_upper_arm_abduction"], i)
            adj = {
                **adj_common,
                "shoulder_raised": raise_deg > SHOULDER_RAISE_DEG and cf[f"{s}_shoulder_raise"][i] >= ADJ_MIN_CONF,
                "upper_arm_abducted": abd > ARM_ABDUCTION_DEG and abs(f["upper_arm"]) > 20
                and cf[f"{s}_upper_arm_abduction"][i] >= ADJ_MIN_CONF,
            }
            reba = compute_reba(
                neck_deg=f["neck"], trunk_deg=float(trunk[i]), knee_deg=max(0.0, f["knee"]),
                upper_arm_deg=f["upper_arm"], lower_arm_deg=f["lower_arm"], wrist_deg=f["wrist"],
                neck_twisted=adj["neck_twisted"], neck_side_bent=adj["neck_side_bent"],
                trunk_twisted=adj["trunk_twisted"], trunk_side_bent=adj["trunk_side_bent"],
                upper_arm_abducted=adj["upper_arm_abducted"], shoulder_raised=adj["shoulder_raised"],
                load_kg=load_kg, grip=grip,
            )
            rows[s] = (reba, f, adj, raise_deg, abd)
        # worse side; on a tie the side whose arm / leg landmarks are better seen
        score = {s: rows[s][0].final for s in SIDES}
        if score["left"] != score["right"]:
            used = max(SIDES, key=lambda s: score[s])
        else:
            mean_c = {s: np.mean([per_side[s][1][k][i] for k in ("upper_arm", "lower_arm", "knee")]) for s in SIDES}
            used = max(SIDES, key=lambda s: mean_c[s])
        reba, f, adj, raise_deg, abd = rows[used]
        c_sel = per_side[used][1]
        rec = {
            "frame_idx": int(frames[i]),
            "reba_final": reba.final, "risk_level": reba.risk_level.name, "risk_label": reba.risk_label,
            "neck_score": reba.neck, "trunk_score": reba.trunk, "legs_score": reba.legs,
            "upper_arm_score": reba.upper_arm, "lower_arm_score": reba.lower_arm, "wrist_score": reba.wrist,
            "table_a": reba.table_a, "table_b": reba.table_b, "score_a": reba.score_a, "score_b": reba.score_b,
            "side_used": used,
            "angle_trunk_deg": float(trunk[i]), "angle_neck_deg": float(f["neck"]), "angle_knee_deg": float(f["knee"]),
            "angle_upper_arm_deg": float(f["upper_arm"]), "angle_lower_arm_deg": float(f["lower_arm"]),
            "angle_wrist_deg": float(f["wrist"]),
            "angles_not_measured": ",".join(k for k in DEFAULTED_ANGLES if state[used][k][n] == "not_measured"),
            "angles_held": ",".join(k for k in DEFAULTED_ANGLES if state[used][k][n] == "held"),
            # --- 3D path, append-only ---
            "angle_source": ("hybrid" if hybrid else "3d") + {"fit": "_fit", "lift": "_lift", "lift_fit": "_lift_fit"}.get(source, ""),
            "view_deg": float(view[i]) if np.isfinite(view[i]) else np.nan,
            "angle_trunk_flexion_deg": float(trunk_flex[i]),
            "angle_trunk_side_bend_deg": sb, "angle_trunk_twist_deg": tw,
            "angle_neck_side_bend_deg": nsb, "angle_neck_twist_deg": ntw,
            "angle_shoulder_raise_deg": raise_deg, "angle_upper_arm_abduction_deg": abd,
            "adj_trunk_twisted": int(adj["trunk_twisted"]), "adj_trunk_side_bent": int(adj["trunk_side_bent"]),
            "adj_neck_twisted": int(adj["neck_twisted"]), "adj_neck_side_bent": int(adj["neck_side_bent"]),
            "adj_shoulder_raised": int(adj["shoulder_raised"]), "adj_upper_arm_abducted": int(adj["upper_arm_abducted"]),
            "conf_trunk": float(cf["trunk_flexion"][i]), "conf_neck": float(c_sel["neck"][i]),
            "conf_upper_arm": float(c_sel["upper_arm"][i]), "conf_lower_arm": float(c_sel["lower_arm"][i]),
            "conf_wrist": float(c_sel["wrist"][i]), "conf_knee": float(c_sel["knee"][i]),
            "conf_trunk_side_bend": float(cf["trunk_side_bend"][i]), "conf_trunk_twist": float(cf["trunk_twist"][i]),
            "conf_neck_side_bend": float(cf["neck_side_bend"][i]), "conf_neck_twist": float(cf["neck_twist"][i]),
            "ambiguity_flags": 0 if amb is None else (
                (AM.FLAG_ARM if amb.arm[used][i] else 0)
                | (AM.FLAG_NECK if neck_unmeasured else 0)
                | (AM.FLAG_TRUNK if amb.trunk[i] else 0)),
            "angles_low_conf": ",".join(
                k for k, v in (("trunk", cf["trunk_flexion"][i]), ("neck", c_sel["neck"][i]),
                               ("upper_arm", c_sel["upper_arm"][i]), ("lower_arm", c_sel["lower_arm"][i]),
                               ("wrist", c_sel["wrist"][i]), ("knee", c_sel["knee"][i])) if v < ADJ_MIN_CONF),
        }
        for s in SIDES:
            r, fs, _a, rd, ab = rows[s]
            rec[f"{s}_reba_final"] = r.final
            rec[f"angle_{s}_upper_arm_deg"] = float(fs["upper_arm"])
            rec[f"angle_{s}_lower_arm_deg"] = float(fs["lower_arm"])
            rec[f"angle_{s}_wrist_deg"] = float(fs["wrist"])
            rec[f"angle_{s}_knee_deg"] = float(fs["knee"])
            rec[f"angle_{s}_shoulder_raise_deg"] = rd
            rec[f"angle_{s}_upper_arm_abduction_deg"] = ab
        records.append(rec)

    if not records:
        logger.warning("No frames could be scored")
        return pd.DataFrame()
    result = pd.DataFrame(records)

    result = fill_gaps(result, frames, gap_fill)
    logger.info("3D angles: scored %d/%d frames, REBA mean %.1f, left/right worse side %s",
                len(records), T, result["reba_final"].mean(), result["side_used"].value_counts().to_dict())
    return result


def fill_gaps(result: pd.DataFrame, frames, gap_fill: str = "nearest") -> pd.DataFrame:
    """Rows for the frames without a score, copied from a scored frame and flagged interpolated=True: the nearest one,
    or with gap_fill="worse" the higher-scored of the two frames bracketing the gap (the frames the engine cannot
    measure are mostly deep bends, so a gap is at least as demanding as its worse neighbour; J10). Ties go to the nearer."""
    scored = set(result["frame_idx"])
    missing = [int(f) for f in frames if int(f) not in scored]
    if not missing or len(result) < 2:
        return result
    arr = result["frame_idx"].to_numpy()
    reba = result["reba_final"].to_numpy()
    interp = []
    for mf in missing:
        k = int(np.argmin(np.abs(arr - mf)))
        if gap_fill == "worse":
            j = int(np.searchsorted(arr, mf))
            cands = [c for c in (j - 1, j) if 0 <= c < len(arr)]
            k = max(cands, key=lambda c: (reba[c], -abs(arr[c] - mf)))
        row = result.iloc[k].to_dict()
        row["frame_idx"] = mf
        row["interpolated"] = True
        interp.append(row)
    result = result.copy()
    result["interpolated"] = False
    return pd.concat([result, pd.DataFrame(interp)], ignore_index=True).sort_values("frame_idx").reset_index(drop=True)
