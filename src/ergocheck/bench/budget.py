"""REBA error budget (J8): which component of the REBA computation drives the frame-level disagreement?

For every scored (non-interpolated) frame the engine's per-side REBA inputs are captured (the keyword arguments of
`compute_reba` as the 3D path called it) and set against the reference built from the ground truth (both sides,
worse one kept, GT twist / side-bend / abduction adjustments, no neck or shoulder adjustment: the GT cannot supply
them). One component at a time the engine's input is replaced by the GT's and the REBA recomputed; the gain in
agreement with the reference is that component's share of the disagreement.

    python -m ergocheck.bench.budget --suite heldout --camera camera1
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ergocheck import reba as R
from ergocheck.bench import metrics as M

SIDES = ("left", "right")
ANGLE_KEYS = ("neck_deg", "trunk_deg", "knee_deg", "upper_arm_deg", "lower_arm_deg", "wrist_deg")
COMPONENTS = {  # name -> compute_reba keyword arguments swapped for the GT's
    "trunk": ("trunk_deg",),
    "neck": ("neck_deg",),
    "legs": ("knee_deg",),
    "upper_arm": ("upper_arm_deg",),
    "lower_arm": ("lower_arm_deg",),
    "wrist": ("wrist_deg",),
    "trunk twist/side-bend": ("trunk_twisted", "trunk_side_bent"),
    "shoulder raised": ("shoulder_raised",),
    "arm abducted": ("upper_arm_abducted",),
    "neck twist/side-bend": ("neck_twisted", "neck_side_bent"),
}
GROUPS = {
    "all angles": ANGLE_KEYS,
    "all adjustments": ("trunk_twisted", "trunk_side_bent", "shoulder_raised", "upper_arm_abducted",
                        "neck_twisted", "neck_side_bent"),
}
GT_ADJ = {"twist": 20.0, "side_bend": 20.0, "abduction": 30.0}  # the reference's cut-offs (evaluate._gt_full_reba)


@contextmanager
def _record_reba():
    """Capture every compute_reba call the 3D scorer makes (left then right, per scored frame)."""
    from ergocheck import ergo3d

    calls: list[dict] = []
    orig = ergo3d.compute_reba

    def rec(**kw):
        calls.append({k: v for k, v in kw.items() if k not in ("load_kg", "grip")})
        return orig(**kw)

    ergo3d.compute_reba = rec
    try:
        yield calls
    finally:
        ergo3d.compute_reba = orig


@contextmanager
def upright_tolerance(tol: float):
    """Score the trunk's 'upright' band (REBA score 1) as |flexion| < tol instead of < 1 deg, for engine and
    reference alike, for the duration of the block. tol <= 1 leaves reba.score_trunk alone."""
    orig = R.score_trunk
    if tol > 1:
        def score_trunk(flexion_deg, is_twisted=False, is_side_bent=False):
            f = 0.0 if abs(flexion_deg) < tol else flexion_deg
            return orig(f, is_twisted, is_side_bent)

        R.score_trunk = score_trunk
    try:
        yield
    finally:
        R.score_trunk = orig


def gt_side_inputs(g: pd.Series, side: str, adj_cut: dict | None = None) -> dict:
    cut = adj_cut or GT_ADJ
    ua = float(g[f"{side}_upper_arm"])
    return {
        "neck_deg": float(g["neck"]), "trunk_deg": float(g["trunk"]), "knee_deg": max(0.0, float(g[f"{side}_knee"])),
        "upper_arm_deg": ua, "lower_arm_deg": float(g[f"{side}_lower_arm"]), "wrist_deg": float(g[f"{side}_wrist"]),
        "trunk_twisted": bool(abs(g["trunk_twist"]) > cut["twist"]),
        "trunk_side_bent": bool(abs(g["trunk_side_bend_isb"]) > cut["side_bend"]),
        "upper_arm_abducted": bool(g[f"{side}_upper_arm_abduction_isb"] > cut["abduction"] and abs(ua) > 20),
        "shoulder_raised": False, "neck_twisted": False, "neck_side_bent": False,
    }


def _final(kw: dict) -> int:
    return R.compute_reba(**kw).final


def _worse(kws: dict) -> int:
    return max(_final(kws[s]) for s in SIDES)


def collect_clip(clip, pipeline: str = "plaus_hybrid_fit", pose: str = "default") -> pd.DataFrame:
    """Per scored frame: engine kwargs and GT kwargs for both sides (as columns holding dicts) + frame meta."""
    from ergocheck.bench import runner

    with _record_reba() as calls:
        run = runner.run_clip(clip, pipeline, pose)
    sc = run.scores
    n_gt = len(clip.gt)
    if sc.empty:
        return pd.DataFrame(), n_gt, 0
    real = sc if "interpolated" not in sc else sc[~sc["interpolated"].astype(bool)]
    assert len(calls) == 2 * len(real), (len(calls), len(real))
    gt = clip.gt.set_index("frame_idx")
    rows = []
    for k, (_, r) in enumerate(real.iterrows()):
        fi = int(r["frame_idx"])
        if fi not in gt.index:
            continue
        g = gt.loc[fi]
        try:
            gts = {s: gt_side_inputs(g, s) for s in SIDES}
        except KeyError:
            continue
        if not all(np.isfinite([v for d in gts.values() for v in d.values() if isinstance(v, float)])):
            continue
        rows.append({"clip": clip.id, "frame": fi, "eng": {s: calls[2 * k + i] for i, s in enumerate(SIDES)},
                     "gt": gts, "reba_final": int(r["reba_final"]), "side_used": r["side_used"],
                     "view": float(r["view_deg"]) if "view_deg" in r and np.isfinite(r["view_deg"]) else np.nan,
                     "gt_scored": True})
    # the GT-valid frames the engine did not score (for the coverage analysis)
    scored = set(real["frame_idx"].astype(int))
    miss = []
    for fi in gt.index:
        if int(fi) in scored:
            continue
        g = gt.loc[fi]
        try:
            gts = {s: gt_side_inputs(g, s) for s in SIDES}
        except KeyError:
            continue
        if all(np.isfinite([v for d in gts.values() for v in d.values() if isinstance(v, float)])):
            miss.append({"clip": clip.id, "frame": int(fi), "gt_final": _worse(gts)})
    return pd.DataFrame(rows), n_gt, pd.DataFrame(miss)


def _agree(pred, ref) -> dict:
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    a = M.reba_agreement(pred, ref, M.reba_level(pred), M.reba_level(ref))
    return {k: a[k] for k in ("n", "score_exact", "score_within1", "score_mae", "score_bias", "level_exact",
                              "kappa_lin", "kappa_quad")}


def budget(df: pd.DataFrame, eng_override=None) -> dict:
    """Component substitution table over the frames in `df` (one row per scored frame)."""
    ref = np.array([_worse(g) for g in df["gt"]])
    base_kw = [e for e in df["eng"]] if eng_override is None else [eng_override(e) for e in df["eng"]]
    base = np.array([_worse(e) for e in base_kw])
    out = {"baseline": _agree(base, ref), "check_engine_final_matches": float(np.mean(base == df["reba_final"].to_numpy()))}
    subs = {**COMPONENTS, **GROUPS}
    for name, keys in subs.items():
        pred = []
        for e, g in zip(base_kw, df["gt"]):
            kws = {s: {**e[s], **{k: g[s][k] for k in keys}} for s in SIDES}
            pred.append(_worse(kws))
        out[name] = _agree(pred, ref)
    # leave-one-out: GT everywhere except this component (what is left when every other error is removed)
    for name, keys in COMPONENTS.items():
        others = [k for k in {*ANGLE_KEYS, *GROUPS["all adjustments"]} if k not in keys]
        pred = []
        for e, g in zip(base_kw, df["gt"]):
            kws = {s: {**e[s], **{k: g[s][k] for k in others}} for s in SIDES}
            pred.append(_worse(kws))
        out["only " + name] = _agree(pred, ref)
    # how often the component SCORE (not the angle) differs between engine and GT, mean of the two sides
    cs = {}
    for comp, fn in (("trunk", lambda k: R.score_trunk(k["trunk_deg"], k["trunk_twisted"], k["trunk_side_bent"])),
                     ("neck", lambda k: R.score_neck(k["neck_deg"], k["neck_twisted"], k["neck_side_bent"])),
                     ("legs", lambda k: R.score_legs(True, k["knee_deg"])),
                     ("upper_arm", lambda k: R.score_upper_arm(k["upper_arm_deg"], k["upper_arm_abducted"], k["shoulder_raised"])),
                     ("lower_arm", lambda k: R.score_lower_arm(k["lower_arm_deg"])),
                     ("wrist", lambda k: R.score_wrist(k["wrist_deg"]))):
        d = [(fn(e[s]) - fn(g[s])) for e, g in zip(base_kw, df["gt"]) for s in SIDES]
        d = np.array(d)
        cs[comp] = {"score_exact": float((d == 0).mean()), "bias": float(d.mean())}
    out["component_scores"] = cs
    # adjustment rates (engine vs GT, per side)
    ar = {}
    for key in ("trunk_twisted", "trunk_side_bent", "shoulder_raised", "upper_arm_abducted"):
        ar[key] = {"engine": float(np.mean([e[s][key] for e in base_kw for s in SIDES])),
                   "gt": float(np.mean([g[s][key] for g in df["gt"] for s in SIDES]))}
    out["adjustment_rates"] = ar
    return out


def reference_variants(df: pd.DataFrame) -> dict:
    """The engine's REBA against differently built references (reference mismatch)."""
    eng = np.array([_worse(e) for e in df["eng"]])
    out = {}

    def ref_of(fn):
        return np.array([fn(g) for g in df["gt"]])

    no_adj = lambda g: {s: {**g[s], "trunk_twisted": False, "trunk_side_bent": False, "upper_arm_abducted": False} for s in SIDES}
    out["full ref (worse side, twist/side-bend/abduction)"] = _agree(eng, ref_of(_worse))
    out["no adjustments, worse side"] = _agree(eng, ref_of(lambda g: _worse(no_adj(g))))
    used = df["side_used"].to_numpy()
    out["no adjustments, engine's side"] = _agree(
        eng, np.array([_final(no_adj(g)[u]) for g, u in zip(df["gt"], used)]))
    # engine with its adjustments switched off against the no-adjustment reference
    noadj_eng = np.array([_worse({s: {**e[s], "trunk_twisted": False, "trunk_side_bent": False, "shoulder_raised": False,
                                      "upper_arm_abducted": False, "neck_twisted": False, "neck_side_bent": False}
                                   for s in SIDES}) for e in df["eng"]])
    out["engine w/o adjustments vs no-adj ref"] = _agree(noadj_eng, ref_of(lambda g: _worse(no_adj(g))))
    # the +-1 deg upright band of REBA's trunk score: engine and/or reference read with a 5 deg upright tolerance
    for et, rt, name in ((0, UPRIGHT_TOL_DEG, "ref upright tol 5, engine strict"), (UPRIGHT_TOL_DEG, UPRIGHT_TOL_DEG, "both upright tol 5"),
                         (UPRIGHT_TOL_DEG, 0, "engine upright tol 5, ref strict")):
        out[name] = _agree(np.array([_worse(_snap(e, et)) for e in df["eng"]]),
                           np.array([_worse(_snap(g, rt)) for g in df["gt"]]))
    return out


UPRIGHT_TOL_DEG = 5.0


def _snap(kws: dict, tol: float) -> dict:
    """Trunk angles below `tol` read as upright (0), the resolution a camera can claim for 'upright'."""
    if not tol:
        return kws
    return {s: {**kws[s], "trunk_deg": 0.0 if kws[s]["trunk_deg"] < tol else kws[s]["trunk_deg"]} for s in SIDES}


def coverage(df: pd.DataFrame, miss, n_gt: int) -> dict:
    ref = np.array([_worse(g) for g in df["gt"]]) if len(df) else np.array([])
    cov = {"gt_frames": int(n_gt), "scored": int(len(df)), "unscored_gt_valid": int(len(miss)) if len(miss) else 0}
    cov["scored_frac"] = len(df) / max(n_gt, 1)
    cov["gt_reba_mean_scored"] = float(ref.mean()) if len(ref) else float("nan")
    cov["gt_reba_mean_unscored"] = float(miss["gt_final"].mean()) if len(miss) else float("nan")
    cov["gt_high_frac_scored"] = float((ref >= 8).mean()) if len(ref) else float("nan")  # action level HIGH+
    cov["gt_high_frac_unscored"] = float((miss["gt_final"] >= 8).mean()) if len(miss) else float("nan")
    # what the product shows for the unscored frames: the nearest scored frame's score, carried over (interpolated=True)
    if len(df) and len(miss):
        eng_f, gt_f = [], []
        for c, m in miss.groupby("clip"):
            d = df[df["clip"] == c].sort_values("frame")
            if d.empty:
                continue
            fr = d["frame"].to_numpy()
            near = np.abs(fr[None, :] - m["frame"].to_numpy()[:, None]).argmin(1)
            eng_f.extend(d["reba_final"].to_numpy()[near])
            gt_f.extend(m["gt_final"].to_numpy())
        eng_f, gt_f = np.array(eng_f), np.array(gt_f)
        cov["filled_frames"] = int(len(eng_f))
        cov["filled_exact"] = float((eng_f == gt_f).mean())
        cov["filled_bias"] = float((eng_f - gt_f).mean())
        cov["filled_kappa_lin"] = _agree(eng_f, gt_f)["kappa_lin"]
        both_e = np.concatenate([df["reba_final"].to_numpy(), eng_f]); both_g = np.concatenate([ref, gt_f])
        a = _agree(both_e, both_g)
        cov["all_frames_exact"], cov["all_frames_kappa_lin"], cov["all_frames_bias"] = (
            a["score_exact"], a["kappa_lin"], a["score_bias"])
        cov["gt_high_frac_all"] = float((both_g >= 8).mean())
        cov["engine_high_frac_all"] = float((both_e >= 8).mean())
        cov["engine_high_frac_scored"] = float((df["reba_final"] >= 8).mean())
    return cov


def run_suite_budget(suite: str, camera: str = "all", subset: str = "full", pipeline: str = "plaus_hybrid_fit",
                     dataset: str | None = None, pkl: str | None = None, pose: str = "default") -> dict:
    from ergocheck.bench import suite as S

    sub = S.resolve_subset(suite, subset)
    ds = dataset or ("comfi" if suite == "ext2" else "andy")
    clips = S.load_clips(ds, sub, "default", lambda *_: None, camera)
    frames, miss, n_gt = [], [], 0
    for c in clips:
        d, n, m = collect_clip(c, pipeline, pose)
        n_gt += n
        if len(d):
            frames.append(d)
        if isinstance(m, pd.DataFrame) and len(m):
            miss.append(m)
    df = pd.concat(frames, ignore_index=True)
    miss = pd.concat(miss, ignore_index=True) if miss else pd.DataFrame({"gt_final": []})
    if pkl:
        pd.to_pickle((df, miss, n_gt), pkl)
    res = {"suite": suite, "camera": camera, "pipeline": pipeline, "clips": len(clips),
           "budget": budget(df), "refs": reference_variants(df), "coverage": coverage(df, miss, n_gt)}
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="tuning")
    p.add_argument("--camera", default="all")
    p.add_argument("--subset", default="full")
    p.add_argument("--pipeline", default="plaus_hybrid_fit")
    p.add_argument("--pose", default="default", help="pose-pass setting (bench.runner.POSE_SETTINGS; retry = J9)")
    p.add_argument("--out", default=None)
    p.add_argument("--pkl", default=None, help="also dump the per-frame table here")
    p.add_argument("--upright-tol", type=float, default=0.0, help="trunk 'upright' band in deg for engine and reference (default 1 = REBA's strict rule)")
    p.add_argument("--from-pkl", default=None, help="skip the engine run, analyse a dumped table")
    a = p.parse_args(argv)
    with upright_tolerance(a.upright_tol):
        res = _main_res(a)
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)
    return 0


def _main_res(a):
    if a.from_pkl:
        df, miss, n_gt = pd.read_pickle(a.from_pkl)
        if isinstance(miss, list):
            miss = pd.concat(miss, ignore_index=True) if miss else pd.DataFrame({"gt_final": []})
        res = {"suite": a.suite, "camera": a.camera, "pipeline": a.pipeline, "budget": budget(df),
               "refs": reference_variants(df), "coverage": coverage(df, miss, n_gt)}
    else:
        res = run_suite_budget(a.suite, a.camera, a.subset, a.pipeline, pkl=a.pkl, pose=a.pose)
    res["upright_tol_deg"] = a.upright_tol or 1.0
    return res


if __name__ == "__main__":
    raise SystemExit(main())
