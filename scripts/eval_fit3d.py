"""Evaluate the 3D kinematic fitter against AndyData Xsens ground truth.

    PYTHONPATH=src python scripts/eval_fit3d.py [--pose single] [--subset quick] [--fps-only]

Both the fitter output and the raw MediaPipe world landmarks go through the same z-up angle
helper (`fit3d.angles_from_points`, the Xsens ground-truth definitions), restricted to the same
frames, so the comparison is like for like. Needs the benchmark data and pose cache
(see `python -m ergocheck.bench`).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ergocheck import fit3d as F
from ergocheck.bench import runner, suite
from ergocheck.bench.evaluate import VIEW_BINS, VIEW_LABELS

# (angle name in the helper, GT column)
PAIRS = [
    ("trunk_flexion", "trunk_flexion"), ("trunk_side_bend", "trunk_side_bend"),
    ("trunk_twist", "trunk_twist"),
    ("left_lower_arm", "left_lower_arm"), ("right_lower_arm", "right_lower_arm"),
    ("left_upper_arm", "left_upper_arm"), ("right_upper_arm", "right_upper_arm"),
    ("left_knee", "left_knee"), ("right_knee", "right_knee"),
]
GROUPS = {
    "trunk flexion": ["trunk_flexion"], "trunk side-bend": ["trunk_side_bend"],
    "trunk twist": ["trunk_twist"], "elbow": ["left_lower_arm", "right_lower_arm"],
    "knee": ["left_knee", "right_knee"], "upper-arm elev.": ["left_upper_arm", "right_upper_arm"],
}


def _init(overrides):
    for k, v in (overrides or {}).items():
        setattr(F, k, v)


def evaluate(pose="single", subset="quick", cfg=None, jobs=4, overrides=None, plaus=True):
    """Fit every clip (in parallel processes) and collect the comparison tables."""
    from concurrent.futures import ProcessPoolExecutor

    n = len(suite.load_clips("andy", subset, pose, log=lambda *a: None))
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(overrides,)) as ex:
        parts = list(ex.map(_eval_clip, [(i, pose, subset, cfg, plaus) for i in range(n)]))
    rows = [p[0] for p in parts]
    jit = [j for p in parts for j in p[1]]
    blen = pd.concat([p[2] for p in parts], ignore_index=True)
    runtimes = [p[3] for p in parts]
    return pd.concat(rows, ignore_index=True), jit, blen, runtimes


def _eval_clip(args):
    i, pose, subset, cfg, plaus = args
    c = suite.load_clips("andy", subset, pose, log=lambda *a: None)[i]
    rows, jit, blen = [], [], []
    if True:
        lm, meta = runner.landmarks_for(c, pose)
        aspect = meta.get("aspect") or c.width / c.height
        T = len(c.gt)
        fit_in = lm
        if plaus:  # the plausibility layer's corrected landmarks, as `ergocheck ergo --fit3d` feeds them
            from ergocheck.plausibility import apply_plausibility
            fit_in = apply_plausibility(lm.copy(), aspect).df
        res = F.fit_sequence_full(fit_in, aspect=aspect, fps=c.fps, cfg=cfg, n_frames=T)
        runtime = (c.id, T, res.seconds, int(res.fitted.sum()), res.cam_pitch_deg)
        img, world, wvis = F.landmarks_to_arrays(lm, T)
        a_fit = F.angles_from_points(F.body_to_zup(res.points3d))
        raw_pts = world.copy()
        raw_pts[wvis < 0.5] = np.nan
        a_raw = F.angles_from_points(F.camera_to_zup(raw_pts))
        view = c.view_deg.reindex(np.arange(T)).to_numpy() if c.view_deg is not None else np.full(T, np.nan)
        for name, gcol in PAIRS:
            gt = c.gt[gcol].to_numpy(float)
            for src, a in (("raw", a_raw), ("fit", a_fit)):
                err = a[name] - gt
                if name == "trunk_twist":
                    err = (err + 180) % 360 - 180
                rows.append(pd.DataFrame({"clip": c.id, "angle": name, "src": src, "frame": np.arange(T),
                                          "err": err, "view": view, "pred": a[name], "gt": gt}))
            # angular velocity of the predictions
        for name in ("trunk_flexion", "left_lower_arm", "right_lower_arm", "left_knee", "right_knee"):
            for src, a in (("raw", a_raw), ("fit", a_fit)):
                d = np.abs(np.diff(a[name])) * 1.0
                jit.append({"clip": c.id, "angle": name, "src": src, "d": d})
            g = np.abs(np.diff(c.gt[name if name != "trunk_flexion" else "trunk_flexion"].to_numpy(float)))
            jit.append({"clip": c.id, "angle": name, "src": "gt", "d": g})
        # bone-length variance
        for seg, (a, b) in {"upper_arm": (F.L_SH, F.L_EL), "forearm": (F.L_EL, F.L_WR),
                            "thigh": (F.L_HIP, F.L_KNEE), "shank": (F.L_KNEE, F.L_ANK),
                            "trunk-side shoulder width": (F.L_SH, F.R_SH)}.items():
            for src, p in (("raw", raw_pts), ("fit", res.points3d)):
                d = np.linalg.norm(p[:, a] - p[:, b], axis=-1)
                d = d[np.isfinite(d)]
                if len(d) > 10:
                    blen.append({"clip": c.id, "seg": seg, "src": src, "cv": float(np.std(d) / np.mean(d)),
                                 "p95_over_p5": float(np.percentile(d, 95) / np.percentile(d, 5))})
    return pd.concat(rows, ignore_index=True), jit, pd.DataFrame(blen), runtime


def view_bin(v):
    return pd.cut(v, VIEW_BINS, labels=VIEW_LABELS)


def report(rows, jit, blen, runtimes):
    out = []
    ok = rows.groupby(["clip", "angle", "frame"])["err"].transform(lambda s: s.notna().all())
    common = rows[ok].copy()  # frames where raw, fit and GT all exist
    common["bin"] = view_bin(common["view"])
    out.append("### MAE (deg) on frames where raw, fit and GT are all available\n")
    out.append("| angle | view | n | raw world | fit3d | change |")
    out.append("|---|---|---|---|---|---|")
    for gname, cols in GROUPS.items():
        g = common[common["angle"].isin(cols)]
        for lab in ["all"] + VIEW_LABELS:
            h = g if lab == "all" else g[g["bin"] == lab]
            r, f = h[h["src"] == "raw"]["err"].abs(), h[h["src"] == "fit"]["err"].abs()
            if len(r) == 0:
                continue
            out.append(f"| {gname} | {lab} | {len(r)} | {r.mean():.1f} | {f.mean():.1f} | {f.mean() - r.mean():+.1f} |")
    out.append("\n### Bias (deg, pred - GT), all views\n")
    out.append("| angle | raw | fit3d |")
    out.append("|---|---|---|")
    for gname, cols in GROUPS.items():
        g = common[common["angle"].isin(cols)]
        out.append(f"| {gname} | {g[g['src']=='raw']['err'].mean():+.1f} | {g[g['src']=='fit']['err'].mean():+.1f} |")
    out.append("\n### Coverage (share of GT frames with a value)\n")
    cov = rows.dropna(subset=["gt"]).copy()
    cov["has"] = cov["pred"].notna()
    cv = cov.groupby(["angle", "src"])["has"].mean().unstack()
    out.append(cv.round(3).to_string())
    out.append("\n### Jitter: |frame-to-frame change| of the angle (deg/frame)\n")
    out.append("| angle | src | p50 | p99 | share > 10 deg/frame |")
    out.append("|---|---|---|---|---|")
    jd = {}
    for j in jit:
        jd.setdefault((j["angle"], j["src"]), []).append(j["d"])
    for (a, s), v in sorted(jd.items()):
        d = np.concatenate(v)
        d = d[np.isfinite(d)]
        out.append(f"| {a} | {s} | {np.percentile(d, 50):.2f} | {np.percentile(d, 99):.1f} | {100 * (d > 10).mean():.2f}% |")
    out.append("\n### Bone-length variation over the clip (coefficient of variation, mean over clips)\n")
    out.append(blen.groupby(["seg", "src"])[["cv", "p95_over_p5"]].mean().round(3).to_string())
    out.append("\n### Runtime\n")
    for cid, T, s, n, ph in runtimes:
        out.append(f"{cid}: {T} frames, {n} fitted, pitch {ph:.0f} deg, {s:.1f} s ({60 * T / max(s, 1e-9):.0f} frames/min)")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="single")
    ap.add_argument("--subset", default="quick")
    ap.add_argument("--raw-input", action="store_true", help="fit the raw landmarks instead of the plausibility-corrected ones")
    a = ap.parse_args()
    print(report(*evaluate(a.pose, a.subset, plaus=not a.raw_input)))
