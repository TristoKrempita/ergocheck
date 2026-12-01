"""Pure metric functions for the accuracy benchmark (numpy/pandas only, no I/O).

Conventions: angle arrays are degrees; NaN means "no value" (GT missing or frame not scored).
`pred - gt` is the signed error everywhere, so bias > 0 means the pipeline over-reads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# REBA cut-points used for time-above-threshold and band metrics.
# JOINT_FLAG[j](x) is True when the angle is in the "elevated" REBA band (sub-score >= 2 for
# trunk/neck/wrist/lower arm, >= 3 for upper arm, knee flexion >= 30 deg).
# ---------------------------------------------------------------------------
JOINT_FLAG = {
    "trunk": lambda x: x > 20,
    "neck": lambda x: x > 20,
    "upper_arm": lambda x: x > 45,
    "lower_arm": lambda x: (x < 60) | (x > 100),
    "wrist": lambda x: x > 15,
    "knee": lambda x: x >= 30,
}
JOINT_FLAG_TEXT = {
    "trunk": "> 20 deg", "neck": "> 20 deg", "upper_arm": "> 45 deg",
    "lower_arm": "outside 60-100 deg", "wrist": "> 15 deg", "knee": ">= 30 deg",
}


def finite_pairs(pred, gt) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    m = np.isfinite(p) & np.isfinite(g)
    return p[m], g[m]


def angle_stats(pred, gt, n_frames: int | None = None) -> dict:
    """Agreement statistics between predicted and ground-truth angle series.

    n          pairs where both exist
    coverage   n / n_frames (n_frames defaults to the GT-valid count): fraction of GT frames
               for which the pipeline produced a value
    mae, rmse, bias (pred - gt), sd (of the differences)
    loa_lo/hi  Bland-Altman 95% limits of agreement (bias +/- 1.96 sd)
    w5/w10/w15 fraction of frames with |error| <= 5/10/15 deg
    r          Pearson correlation
    """
    p, g = finite_pairs(pred, gt)
    n_gt = int(np.isfinite(np.asarray(gt, dtype=float)).sum())
    denom = n_frames if n_frames is not None else n_gt
    out = {"n": int(len(p)), "coverage": (len(p) / denom) if denom else float("nan")}
    if len(p) == 0:
        for k in ("mae", "rmse", "bias", "sd", "loa_lo", "loa_hi", "w5", "w10", "w15", "gross45", "r"):
            out[k] = float("nan")
        return out
    d = p - g
    bias = float(d.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    out.update(
        mae=float(np.abs(d).mean()),
        rmse=float(np.sqrt((d ** 2).mean())),
        bias=bias,
        sd=sd,
        loa_lo=bias - 1.96 * sd,
        loa_hi=bias + 1.96 * sd,
        w5=float((np.abs(d) <= 5).mean()),
        w10=float((np.abs(d) <= 10).mean()),
        w15=float((np.abs(d) <= 15).mean()),
        gross45=float((np.abs(d) > 45).mean()),  # gross failures
        r=float(np.corrcoef(p, g)[0, 1]) if len(p) > 2 and p.std() > 0 and g.std() > 0 else float("nan"),
    )
    return out


def peak_error(pred, gt, q: float = 95.0) -> dict:
    """Error of the peak angle (robust q-th percentile and max), pred - gt, on paired frames."""
    p, g = finite_pairs(pred, gt)
    if len(p) == 0:
        return {"peak_q_err": float("nan"), "peak_max_err": float("nan")}
    return {
        "peak_q_err": float(np.percentile(p, q) - np.percentile(g, q)),
        "peak_max_err": float(p.max() - g.max()),
    }


def time_above_error(pred, gt, flag) -> dict:
    """Fraction of paired frames in the elevated band, pred minus GT (percentage points)."""
    p, g = finite_pairs(pred, gt)
    if len(p) == 0:
        return {"frac_pred": float("nan"), "frac_gt": float("nan"), "frac_err": float("nan"),
                "band_agree": float("nan")}
    fp, fg = flag(p), flag(g)
    return {
        "frac_pred": float(fp.mean()),
        "frac_gt": float(fg.mean()),
        "frac_err": float(fp.mean() - fg.mean()),
        "band_agree": float((fp == fg).mean()),
    }


def weighted_kappa(a, b, labels=None, weights: str = "linear") -> float:
    """Cohen's weighted kappa between two integer rating series (NaN pairs dropped).

    weights: "linear" or "quadratic". Returns NaN when undefined (no pairs, or expected
    disagreement is 0, i.e. one rater is constant and so is the other).
    """
    p, g = finite_pairs(a, b)
    if len(p) == 0:
        return float("nan")
    p = p.astype(int)
    g = g.astype(int)
    if labels is None:
        labels = sorted(set(p.tolist()) | set(g.tolist()))
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    obs = np.zeros((k, k))
    for x, y in zip(p, g):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((k, k))
    w = np.abs(i - j) / max(k - 1, 1)
    if weights == "quadratic":
        w = w ** 2
    den = (w * exp).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - (w * obs).sum() / den)


def reba_agreement(pred_final, gt_final, pred_level, gt_level) -> dict:
    """Frame-level REBA agreement: score exact/within-1, MAE, action-level weighted kappa."""
    pf, gf = finite_pairs(pred_final, gt_final)
    out = {"n": int(len(pf))}
    if len(pf) == 0:
        return {**out, "score_exact": float("nan"), "score_within1": float("nan"),
                "score_mae": float("nan"), "score_bias": float("nan"),
                "level_exact": float("nan"), "kappa_lin": float("nan"), "kappa_quad": float("nan")}
    d = pf - gf
    pl, gl = finite_pairs(pred_level, gt_level)
    out.update(
        score_exact=float((d == 0).mean()),
        score_within1=float((np.abs(d) <= 1).mean()),
        score_mae=float(np.abs(d).mean()),
        score_bias=float(d.mean()),
        level_exact=float((pl == gl).mean()),
        kappa_lin=weighted_kappa(pl, gl, labels=[1, 2, 3, 4, 5], weights="linear"),
        kappa_quad=weighted_kappa(pl, gl, labels=[1, 2, 3, 4, 5], weights="quadratic"),
    )
    return out


def reba_level(final) -> np.ndarray:
    """REBA final score -> action level 1..5 (same bands as ergocheck.reba.RebaScores)."""
    f = np.asarray(final, dtype=float)
    lv = np.full(f.shape, np.nan)
    ok = np.isfinite(f)
    lv[ok & (f <= 1)] = 1
    lv[ok & (f > 1) & (f <= 3)] = 2
    lv[ok & (f > 3) & (f <= 7)] = 3
    lv[ok & (f > 7) & (f <= 10)] = 4
    lv[ok & (f > 10)] = 5
    return lv


def stratified(pairs: pd.DataFrame, by: str, bins=None, labels=None) -> dict[str, dict]:
    """angle_stats per stratum of column `by` (numeric -> cut by `bins`; else groupby).

    `pairs` needs columns pred, gt and `by`. Frames with NaN `by` are dropped.
    """
    df = pairs.dropna(subset=[by])
    if bins is not None:
        df = df.assign(_s=pd.cut(df[by], bins=bins, labels=labels, include_lowest=True))
        key = "_s"
    else:
        key = by
    res = {}
    for name, grp in df.groupby(key, observed=True):
        res[str(name)] = angle_stats(grp["pred"], grp["gt"])
    return res


# ---------------------------------------------------------------------------
# Glitch metrics (from the pose-glitch diagnosis note)
# ---------------------------------------------------------------------------
GLITCH_SPEED_LIMITS = {"wrist": 10.0, "elbow": 6.0, "ankle": 8.0}  # m/s, 3D world
GLITCH_ANG_VEL = 1000.0  # deg/s, elbow / knee
BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle")]


def _side_xyz(lm: pd.DataFrame, side: str, part: str, space: str) -> np.ndarray:
    name = f"{side}_{part}"
    g = lm[lm["landmark_name"] == name].sort_values("frame_idx")
    return g[[f"{space}_x", f"{space}_y", f"{space}_z"]].to_numpy(dtype=float)


def glitch_metrics(lm: pd.DataFrame, side: str, fps: float) -> dict:
    """Frame counts of implausible motion in a landmark table (columns of landmarks.parquet).

    side          "left", "right" or "both" (union of the two sides; independent of which side
                  the pipeline happened to score, so use it to compare pipelines)
    kin_frames    frames where a world-space joint speed exceeds the limit
                  (wrist 10, elbow 6, ankle 8 m/s) or an elbow/knee angular velocity exceeds
                  1000 deg/s
    bone_frames   frames where a limb bone's 3D length deviates > 30% from the clip median
    glitch_frames union of both (as a fraction: glitch_rate)
    events        runs of consecutive glitch frames
    """
    sides = ("left", "right") if side == "both" else (side,)
    flags = [_glitch_flags(lm, s, fps) for s in sides]
    n = flags[0][2]
    if flags[0][0] is None:
        return {"kin_frames": 0, "bone_frames": 0, "glitch_frames": 0, "glitch_rate": 0.0,
                "events": 0, "n_frames": n}
    kin = np.logical_or.reduce([f[0] for f in flags])
    bone = np.logical_or.reduce([f[1] for f in flags])
    both = kin | bone
    events = int(((both[1:]) & (~both[:-1])).sum() + (1 if both[0] else 0))
    return {
        "kin_frames": int(kin.sum()),
        "bone_frames": int(bone.sum()),
        "glitch_frames": int(both.sum()),
        "glitch_rate": float(both.mean()),
        "events": events,
        "n_frames": n,
    }


def _glitch_flags(lm: pd.DataFrame, side: str, fps: float):
    """(kin, bone, n) boolean per-frame flags for one side; (None, None, n) if too short."""
    pts = {p: _side_xyz(lm, side, p, "world") for p in
           ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
    n = len(pts["elbow"])
    if n < 3 or fps <= 0:
        return None, None, n
    kin = np.zeros(n, dtype=bool)
    for part, lim in (("wrist", "wrist"), ("elbow", "elbow"), ("ankle", "ankle")):
        v = np.linalg.norm(np.diff(pts[part], axis=0), axis=1) * fps
        bad = np.nan_to_num(v, nan=0.0) > GLITCH_SPEED_LIMITS[lim]
        kin[1:] |= bad
    for a, b, c in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle")):
        ba = pts[a] - pts[b]
        bc = pts[c] - pts[b]
        cosv = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
        w = np.abs(np.diff(ang)) * fps
        kin[1:] |= np.nan_to_num(w, nan=0.0) > GLITCH_ANG_VEL
    bone = np.zeros(n, dtype=bool)
    for a, b in BONES:
        ln = np.linalg.norm(pts[a] - pts[b], axis=1)
        med = np.nanmedian(ln)
        if np.isfinite(med) and med > 0:
            bone |= np.nan_to_num(np.abs(ln - med) / med, nan=0.0) > 0.30
    return kin, bone, n


def jitter_metrics(angle: np.ndarray, fps: float) -> dict:
    """Frame-to-frame instability of a scored angle series (deg): mean abs second difference
    and the fraction of frames whose step exceeds 25 deg (a physically implausible jump at
    25-30 fps for the joints we score)."""
    a = np.asarray(angle, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return {"jerk": float("nan"), "jump_rate": float("nan")}
    return {
        "jerk": float(np.abs(np.diff(a, 2)).mean()),
        "jump_rate": float((np.abs(np.diff(a)) > 25).mean()),
    }
