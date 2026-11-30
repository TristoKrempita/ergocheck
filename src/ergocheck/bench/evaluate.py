"""Turn (clip, pipeline run) pairs into per-joint metric tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ergocheck.bench import metrics as M
from ergocheck.bench.clip import SIDED
from ergocheck.bench.runner import ClipRun

DEFAULTED = ("neck", "knee", "upper_arm", "lower_arm", "wrist")
SIDE_VIS = {  # landmarks whose visibility gates each joint
    "trunk": ("shoulder", "hip"), "neck": ("shoulder", "ear"),
    "upper_arm": ("shoulder", "elbow"), "lower_arm": ("shoulder", "elbow", "wrist"),
    "wrist": ("elbow", "wrist", "index"), "knee": ("hip", "knee", "ankle"),
}
VIS_BINS = [-0.01, 0.5, 0.8, 1.01]
VIS_LABELS = ["occluded (<0.5)", "partial (0.5-0.8)", "clear (>0.8)"]
RES_BINS = [0, 400, 800, 100000]
RES_LABELS = ["short side <=400 px", "400-800 px", ">800 px"]
VIEW_BINS = [-0.01, 30, 60, 90.01]
VIEW_LABELS = ["frontal (0-30)", "oblique (30-60)", "side (60-90)"]


def _vis_series(lm: pd.DataFrame, side_by_frame: pd.Series, parts: tuple[str, ...], n: int) -> np.ndarray:
    """Mean raw visibility of the used side's landmarks `parts`, per frame (0 if absent)."""
    out = np.zeros(n)
    for side in ("left", "right"):
        names = [f"{side}_{p}" for p in parts]
        g = lm[lm["landmark_name"].isin(names)]
        v = g.groupby("frame_idx")["img_visibility"].mean().reindex(np.arange(n)).fillna(0.0).to_numpy()
        use = (side_by_frame.to_numpy() == side)
        out[use] = v[use]
    return out


def build_pairs(run: ClipRun, view: pd.Series | None = None) -> pd.DataFrame:
    """Long table: one row per (frame, joint) with pred, gt, side, view, vis, flags."""
    clip, sc, lm = run.clip, run.scores, run.landmarks
    gt = clip.gt.set_index("frame_idx")
    n = len(gt)
    frames = np.arange(n)
    s = sc.set_index("frame_idx") if len(sc) else pd.DataFrame(index=pd.Index([], name="frame_idx"))
    s = s[~s.index.duplicated()].reindex(frames)
    interp = s["interpolated"].fillna(False).astype(bool) if "interpolated" in s else pd.Series(False, index=frames)
    scored = s["reba_final"].notna()
    side = s["side_used"].fillna("none") if "side_used" in s else pd.Series("none", index=frames)
    not_meas = s["angles_not_measured"].fillna("") if "angles_not_measured" in s else pd.Series("", index=frames)
    view = view if view is not None else clip.view_deg
    rows = []
    for j in clip.joints:
        pred = s.get(f"angle_{j}_deg", pd.Series(np.nan, index=frames)).to_numpy(dtype=float).copy()
        # exact GT side per frame
        if j in SIDED:
            gl, gr = gt[f"left_{j}"].to_numpy(dtype=float), gt[f"right_{j}"].to_numpy(dtype=float)
            g = np.where(side.to_numpy() == "left", gl, np.where(side.to_numpy() == "right", gr, np.nan))
        else:
            g = gt[j].to_numpy(dtype=float)
        unmeasured = np.array([j in x.split(",") for x in not_meas]) if j in DEFAULTED else np.zeros(n, bool)
        keep = scored.to_numpy() & ~interp.to_numpy() & ~unmeasured
        pred_m = np.where(keep, pred, np.nan)
        rows.append(pd.DataFrame({
            "clip": clip.id, "dataset": clip.dataset, "frame_idx": frames, "joint": j,
            "pred": pred_m, "pred_all": np.where(scored.to_numpy() & ~interp.to_numpy(), pred, np.nan),
            "gt": g, "side": side.to_numpy(),
            "view": view.reindex(frames).to_numpy() if view is not None else np.nan,
            "vis": _vis_series(lm, side, SIDE_VIS[j], n),
            "res": float(min(clip.width, clip.height)),
        }))
    return pd.concat(rows, ignore_index=True)


def reba_pairs(run: ClipRun) -> pd.DataFrame:
    """Frame-level REBA: pipeline score vs the engine applied to GT angles (angles only)."""
    from ergocheck.reba import compute_reba

    clip, sc = run.clip, run.scores
    gt = clip.gt.set_index("frame_idx")
    need = {"trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee"}
    if not need <= set(clip.joints):
        return pd.DataFrame()
    s = sc.set_index("frame_idx")
    s = s[~s.index.duplicated()]
    interp = s["interpolated"].fillna(False).astype(bool) if "interpolated" in s else pd.Series(False, index=s.index)
    rec = []
    for fi, row in s[~interp].iterrows():
        if fi not in gt.index:
            continue
        g = gt.loc[fi]
        sd = row["side_used"]
        try:
            vals = {
                "trunk": g["trunk"], "neck": g["neck"], "upper_arm": g[f"{sd}_upper_arm"],
                "lower_arm": g[f"{sd}_lower_arm"], "wrist": g[f"{sd}_wrist"], "knee": g[f"{sd}_knee"],
            }
        except KeyError:
            continue
        if not np.all(np.isfinite(list(vals.values()))):
            continue
        r = compute_reba(
            neck_deg=vals["neck"], trunk_deg=vals["trunk"], knee_deg=vals["knee"],
            upper_arm_deg=vals["upper_arm"], lower_arm_deg=vals["lower_arm"], wrist_deg=vals["wrist"],
        )
        full = _gt_full_reba(g)
        rec.append({"clip": clip.id, "frame_idx": fi, "pred": row["reba_final"], "gt": r.final,
                    "pred_level": row["risk_level"] and int(_LEVEL[row["risk_level"]]),
                    "gt_level": int(r.risk_level),
                    "gt_full": full.final if full is not None else np.nan,
                    "gt_full_level": int(full.risk_level) if full is not None else np.nan})
    return pd.DataFrame(rec)


GT_ADJ = {"twist": 20.0, "side_bend": 20.0, "abduction": 30.0}  # same cut-offs as ergo3d


def _gt_full_reba(g):
    """Fuller reference: both sides scored, the worse one kept, with the adjustments the ground truth can
    supply (trunk twist, trunk side-bend, upper-arm abduction). Neck twist / side-bend and shoulder
    raise have no ground truth, so they are not applied here."""
    from ergocheck.reba import compute_reba

    try:
        twisted = abs(g["trunk_twist"]) > GT_ADJ["twist"]
        bent = abs(g["trunk_side_bend_isb"]) > GT_ADJ["side_bend"]
        best = None
        for sd in ("left", "right"):
            ua = g[f"{sd}_upper_arm"]
            r = compute_reba(
                neck_deg=g["neck"], trunk_deg=g["trunk"], knee_deg=g[f"{sd}_knee"], upper_arm_deg=ua,
                lower_arm_deg=g[f"{sd}_lower_arm"], wrist_deg=g[f"{sd}_wrist"],
                trunk_twisted=bool(twisted), trunk_side_bent=bool(bent),
                upper_arm_abducted=bool(g[f"{sd}_upper_arm_abduction_isb"] > GT_ADJ["abduction"] and abs(ua) > 20),
            )
            if best is None or r.final > best.final:
                best = r
        return best
    except KeyError:
        return None


_LEVEL = {"NEGLIGIBLE": 1, "LOW": 2, "MEDIUM": 3, "HIGH": 4, "VERY_HIGH": 5}


def joint_table(pairs: pd.DataFrame) -> dict[str, dict]:
    """Per-joint headline metrics over all clips pooled (frames weighted equally)."""
    out = {}
    for j, g in pairs.groupby("joint"):
        st = M.angle_stats(g["pred"], g["gt"], n_frames=int(g["gt"].notna().sum()))
        st.update(M.peak_error(g["pred"], g["gt"]))
        st.update(M.time_above_error(g["pred"], g["gt"], M.JOINT_FLAG[j]))
        # accuracy if unmeasured/defaulted frames are included as the product shows them
        st["mae_with_defaults"] = M.angle_stats(g["pred_all"], g["gt"])["mae"]
        out[j] = st
    return out


def clip_peak_table(pairs: pd.DataFrame) -> dict[str, dict]:
    """Peak-flexion error per clip (95th percentile of the series), then averaged per joint."""
    res: dict[str, dict] = {}
    for j, g in pairs.groupby("joint"):
        errs = []
        for _, c in g.groupby("clip"):
            e = M.peak_error(c["pred"], c["gt"])["peak_q_err"]
            if np.isfinite(e):
                errs.append(e)
        res[j] = {"peak_q_err_mean": float(np.mean(errs)) if errs else float("nan"),
                  "peak_q_err_mae": float(np.mean(np.abs(errs))) if errs else float("nan"),
                  "clips": len(errs)}
    return res


def strata_table(pairs: pd.DataFrame) -> dict:
    out: dict = {"view": {}, "visibility": {}, "resolution": {}}
    for j, g in pairs.groupby("joint"):
        if g["view"].notna().any():
            out["view"][j] = M.stratified(g, "view", VIEW_BINS, VIEW_LABELS)
        out["visibility"][j] = M.stratified(g, "vis", VIS_BINS, VIS_LABELS)
        res = M.stratified(g, "res", RES_BINS, RES_LABELS)
        if len(res) > 1:  # only informative when the pooled clips span several resolutions
            out["resolution"][j] = res
    return out


def glitch_table(run: ClipRun) -> dict:
    """Glitch metrics on the cleaned landmarks, both sides (raw count kept), plus angle jitter."""
    sc = run.scores
    if sc.empty:
        return {}
    fps = run.meta.get("fps") or run.clip.fps
    g = M.glitch_metrics(run.cleaned, "both", fps)
    g_raw = M.glitch_metrics(run.landmarks, "both", fps)
    g["raw_glitch_frames"] = g_raw["glitch_frames"]
    nonint = sc if "interpolated" not in sc else sc[~sc["interpolated"].astype(bool)]
    for j in ("trunk", "upper_arm", "lower_arm", "knee"):
        col = f"angle_{j}_deg"
        if col in nonint:
            jm = M.jitter_metrics(nonint[col].to_numpy(), fps)
            g[f"{j}_jerk"] = jm["jerk"]
            g[f"{j}_jump_rate"] = jm["jump_rate"]
    return g


def coverage(run: ClipRun) -> dict:
    n = len(run.clip.gt)
    sc = run.scores
    if sc.empty:
        return {"frames": n, "scored": 0, "scored_frac": 0.0}
    real = sc if "interpolated" not in sc else sc[~sc["interpolated"].astype(bool)]
    return {"frames": n, "scored": int(len(real)), "scored_frac": len(real) / n}
