"""Why are the high-risk frames unscored, and how well are the newly scored ones measured? (J10)

For every GT-valid frame of a suite the engine's path is replayed step by step (raw detection -> plausibility
layer -> kinematic fit -> trunk limit) and the first step that dropped the frame is recorded as its `reason`;
`scored` frames get the reason "scored". The per-frame table also carries the engine's and the GT's angles and REBA,
so two runs (default vs a variant) can be compared on the frames only the variant scores.

    python -m ergocheck.bench.deepbends reasons --suite heldout --camera camera1
    python -m ergocheck.bench.deepbends measure --suite heldout --camera camera1 --out j10-heldout-cam1.pkl
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ergocheck import ergo3d
from ergocheck import fit3d as F
from ergocheck.bench import budget as B

REASONS = ("scored", "no_detection", "plaus_inverted", "plaus_gap", "fit_not_fitted", "fit_inclination",
           "fit_torso_conf", "trunk_limit", "trunk_unmeasured", "other")
JOINTS = ("trunk", "upper_arm", "lower_arm", "wrist", "knee")
HIGH = 8


def replay(clip, pose: str = "default", deep: bool = False):
    """Run the plaus_hybrid_fit pipeline on a clip and keep the intermediates: (scores, info)."""
    from ergocheck.bench import runner
    from ergocheck.ergo import score_all_frames
    from ergocheck.plausibility import apply_plausibility

    lm, meta = runner.landmarks_for(clip, pose)
    aspect = meta.get("aspect") or clip.width / clip.height
    plaus = apply_plausibility(lm.copy(), aspect)
    df = plaus.df
    frames = np.sort(df["frame_idx"].unique())
    ts = df.drop_duplicates("frame_idx").sort_values("frame_idx")["timestamp_s"].to_numpy(float)
    dt = np.diff(ts)
    fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else 25.0
    fit = F.fit_sequence_full(df, aspect=aspect, fps=fps, n_frames=int(frames.max()) + 1,
                              cfg=F.FitConfig(deep_bends=deep))
    scores = score_all_frames(df, aspect=aspect, angles="hybrid_fit", fit=fit, deep_bends=deep)
    from ergocheck.seeded_retry import mark_predicted

    scores = mark_predicted(scores, lm)  # J12 predicted frames are relabelled interpolated (not scored)
    return scores, {"fit": fit, "plaus": plaus, "raw": lm, "frames": frames, "aspect": aspect, "meta": meta}


def _core_valid(df: pd.DataFrame, n: int, vis_min: float = 0.5) -> np.ndarray:
    """(n,) number of core joints (shoulders, hips) with a finite image point and visibility >= vis_min."""
    core = df[df["landmark_id"].isin((11, 12, 23, 24))]
    ok = core[np.isfinite(core["img_x"]) & np.isfinite(core["img_y"]) & (core["img_visibility"] >= vis_min)]
    return ok.groupby("frame_idx").size().reindex(np.arange(n)).fillna(0).to_numpy()


def classify(scores: pd.DataFrame, info: dict, n: int) -> pd.Series:
    """Reason per frame 0..n-1 (see REASONS)."""
    fit, plaus, raw = info["fit"], info["plaus"], info["raw"]
    real = scores[~scores["interpolated"].astype(bool)] if "interpolated" in scores else scores
    scored = np.zeros(n, bool)
    scored[real["frame_idx"].astype(int).to_numpy()] = True
    raw_core = _core_valid(raw, n)
    inv = plaus.flags[plaus.flags["kind"] == "inverted"]["frame_idx"].unique() if len(plaus.flags) else []
    inverted = np.zeros(n, bool)
    inverted[np.asarray(inv, int)] = True
    pl_core = _core_valid(plaus.df, n, 0.0)
    T = len(fit.fitted)
    pad = lambda a, fill: np.concatenate([a, np.full(max(0, n - len(a)), fill)])[:n]  # noqa: E731
    fitted = pad(fit.fitted, False)
    cam = fit.g_points
    incl = np.full(n, np.nan)
    if cam is not None:
        tr = cam[:, F.V_SHC] - cam[:, F.V_HIPC]
        with np.errstate(all="ignore"):
            incl[:T] = np.degrees(np.arccos(np.clip(-tr[:, 1] / np.linalg.norm(tr, axis=1), -1, 1)))[:n]
    cfg = F.FitConfig(deep_bends=bool(fit.deep_bends))
    if fit.deep_bends:
        fit_ok = np.zeros(n, bool)
        fit_ok[:T] = F.trunk_continuity(incl[:T], fit.fitted, cfg.max_trunk_inclination_deg, cfg.deep_max_inclination_deg,
                                        cfg.deep_max_step_deg, cfg.max_gap_frames)[:n]
        upside = np.isfinite(incl) & ~fit_ok
    else:
        upside = np.nan_to_num(incl, nan=0.0) > cfg.max_trunk_inclination_deg
    pts = fit.points3d
    torso = np.zeros(n, bool)
    torso[:T] = np.all(np.isfinite(pts[:, [F.L_SH, F.R_SH, F.L_HIP, F.R_HIP]]), axis=(1, 2))[:n]
    # trunk flexion on the fitted points, as ergo3d reads it
    from ergocheck import angles3d as A

    flex = np.full(n, np.nan)
    ok_f = torso[:T]
    if ok_f.any():
        res = A.anatomical_angles(pts[ok_f], np.nan_to_num(fit.conf[ok_f], nan=0.0), np.full(int(ok_f.sum()), 45.0))
        tmp = np.full(T, np.nan)
        tmp[ok_f] = res["angles"]["trunk_flexion"]
        flex[:T] = tmp[:n]
    out = np.full(n, "other", dtype=object)
    for t in range(n):
        if scored[t]:
            out[t] = "scored"
        elif raw_core[t] < 3 and not inverted[t]:
            out[t] = "no_detection"
        elif inverted[t]:
            out[t] = "plaus_inverted"
        elif pl_core[t] < 3 or not (t < T):
            out[t] = "plaus_gap"
        elif not fitted[t]:
            out[t] = "fit_not_fitted"
        elif upside[t]:
            out[t] = "fit_inclination"
        elif not torso[t]:
            out[t] = "fit_torso_conf"
        elif np.isfinite(flex[t]) and abs(flex[t]) > (ergo3d.TRUNK_MAX_DEEP_DEG if fit.deep_bends else ergo3d.TRUNK_MAX_DEG):
            out[t] = "trunk_limit"
        elif not np.isfinite(flex[t]):
            out[t] = "trunk_unmeasured"
    return pd.Series(out, index=np.arange(n))


def frame_table(clip, pose: str = "default", deep: bool = False, meta_sink: list | None = None) -> pd.DataFrame:
    """One row per GT-valid frame: reason, scored, engine / GT REBA and angles (engine side), GT trunk."""
    scores, info = replay(clip, pose, deep)
    if meta_sink is not None:
        meta_sink.append(info["meta"])
    gt = clip.gt.set_index("frame_idx")
    n = len(gt)
    reasons = classify(scores, info, n)
    real = scores if "interpolated" not in scores else scores[~scores["interpolated"].astype(bool)]
    pred_ids = set()
    if "predicted" in scores:  # J12: predicted frames are not scored, but their values are kept for a separate table
        predrows = scores[scores["predicted"].astype(bool)]
        pred_ids = set(predrows["frame_idx"].astype(int))
        real = pd.concat([real, predrows]).drop_duplicates("frame_idx")
    s = real.set_index("frame_idx")
    rows = []
    for fi in gt.index:
        g = gt.loc[fi]
        try:
            gts = {sd: B.gt_side_inputs(g, sd) for sd in B.SIDES}
        except KeyError:
            continue
        if not all(np.isfinite([v for d in gts.values() for v in d.values() if isinstance(v, float)])):
            continue
        r = {"clip": clip.id, "frame": int(fi), "gt_reba": B._worse(gts), "gt_trunk": float(g["trunk"]),
             "reason": reasons.get(int(fi), "other")}
        r["scored"] = r["reason"] == "scored"
        r["predicted"] = int(fi) in pred_ids
        if int(fi) in s.index:
            e = s.loc[int(fi)]
            sd = e["side_used"]
            r["eng_reba"] = int(e["reba_final"])
            r["eng_trunk"] = float(e["angle_trunk_deg"])
            r["view"] = float(e["view_deg"])
            for j in ("upper_arm", "lower_arm", "wrist", "knee"):
                r[f"eng_{j}"] = float(e[f"angle_{j}_deg"])
                r[f"gt_{j}"] = float(g[f"{sd}_{j}"])
            r["not_measured"] = e["angles_not_measured"]
        rows.append(r)
    return pd.DataFrame(rows)


def suite_table(suite: str, camera: str = "all", subset: str = "full", pose: str = "default",
                dataset: str | None = None, deep: bool = False) -> pd.DataFrame:
    from ergocheck.bench import suite as S

    sub = S.resolve_subset(suite, subset)
    ds = dataset or ("comfi" if suite == "ext2" else "andy")
    clips = S.load_clips(ds, sub, "default", lambda *_: None, camera)
    return pd.concat([frame_table(c, pose, deep) for c in clips], ignore_index=True)


def reasons_table(df: pd.DataFrame) -> dict:
    """Reasons x counts x GT REBA, for all unscored frames and for the high-risk (GT REBA >= 8) ones."""
    out = {}
    uns = df[~df["scored"]]
    for name, d in (("unscored", uns), ("unscored_high", uns[uns["gt_reba"] >= HIGH])):
        g = d.groupby("reason")
        out[name] = {k: {"n": int(len(v)), "gt_reba_mean": float(v["gt_reba"].mean()),
                         "gt_trunk_mean": float(v["gt_trunk"].mean()), "high_frac": float((v["gt_reba"] >= HIGH).mean())}
                     for k, v in g}
    hi = df[df["gt_reba"] >= HIGH]
    out["coverage"] = {"frames": int(len(df)), "scored": int(df["scored"].sum()), "high": int(len(hi)),
                       "high_scored": int(hi["scored"].sum())}
    return out


def measure(df: pd.DataFrame, new: pd.Series | None = None) -> dict:
    """Accuracy of the scored frames in `df` (all, or only those where `new` is True): per-joint MAE / bias and REBA."""
    d = df[df["scored"]] if new is None else df[new & df["scored"]]
    out = {"n": int(len(d))}
    if not len(d):
        return out
    for j in JOINTS:
        if j == "trunk":
            e, g = d["eng_trunk"], d["gt_trunk"]
        else:
            ok = ~d["not_measured"].fillna("").apply(lambda x: j in x.split(","))
            e, g = d.loc[ok, f"eng_{j}"], d.loc[ok, f"gt_{j}"]
        err = e - g
        out[j] = {"mae": float(err.abs().mean()), "bias": float(err.mean()), "n": int(len(err))}
    diff = d["eng_reba"] - d["gt_reba"]
    out["reba"] = {"exact": float((diff == 0).mean()), "within1": float((diff.abs() <= 1).mean()),
                   "mae": float(diff.abs().mean()), "bias": float(diff.mean()),
                   "gt_mean": float(d["gt_reba"].mean()), "eng_mean": float(d["eng_reba"].mean()),
                   "gt_high": float((d["gt_reba"] >= HIGH).mean()), "eng_high": float((d["eng_reba"] >= HIGH).mean())}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("reasons", "measure"))
    p.add_argument("--suite", default="tuning")
    p.add_argument("--camera", default="all")
    p.add_argument("--subset", default="full")
    p.add_argument("--pose", default="default")
    p.add_argument("--out", default=None, help="write the per-frame table (pickle) here")
    p.add_argument("--from-pkl", default=None)
    p.add_argument("--deep", action="store_true", help="fit with FitConfig.deep_bends")
    p.add_argument("--compare", default=None, help="a baseline per-frame pickle: measure the frames only this run scores")
    a = p.parse_args(argv)
    df = pd.read_pickle(a.from_pkl) if a.from_pkl else suite_table(a.suite, a.camera, a.subset, a.pose, deep=a.deep)
    if a.out and not a.from_pkl:
        df.to_pickle(a.out)
    if a.cmd == "reasons":
        print(json.dumps(reasons_table(df), indent=1))
    else:
        res = {"all_scored": measure(df)}
        if a.compare:
            base = pd.read_pickle(a.compare)
            m = df.merge(base[["clip", "frame", "scored"]], on=["clip", "frame"], how="left", suffixes=("", "_base"))
            new = ~m["scored_base"].fillna(False).astype(bool)
            res["newly_scored"] = measure(m.reset_index(drop=True), new)
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
