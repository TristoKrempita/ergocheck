"""J12 evaluation: per suite x pose setting, coverage, per-joint MAE, REBA kappa (scored / all frames), newly scored
frames alone, predicted frames alone, runtime. One engine replay per (suite, pose); everything from the per-frame table.

    python scripts/j12_eval.py --suite heldout --camera camera1 --poses default,retry,seeded,seeded_fill --out j12-held1.json
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from ergocheck.bench import deepbends as D
from ergocheck.bench import metrics as M
from ergocheck.bench import suite as S


def clips_of(suite, camera):
    sub = S.resolve_subset(suite, "full" if suite == "tuning" else suite)
    ds = "comfi" if suite == "ext2" else "andy"
    return S.load_clips(ds, sub, "default", lambda *_: None, camera)


def table(clips, pose):
    metas, parts, t0 = [], [], time.time()
    for c in clips:
        parts.append(D.frame_table(c, pose, meta_sink=metas))
    return pd.concat(parts, ignore_index=True), metas, time.time() - t0


def filled_kappa(df, use_pred):
    """All GT-valid frames: scored frames as scored; the others take their predicted value (when use_pred) or the nearest
    scored frame's score (the product's fill)."""
    eng, gt = [], []
    for _, d in df.groupby("clip"):
        d = d.sort_values("frame")
        sc = d[d["scored"]]
        if sc.empty:
            continue
        fr = sc["frame"].to_numpy()
        for _, r in d.iterrows():
            if r["scored"]:
                e = r["eng_reba"]
            elif use_pred and r.get("predicted", False) and np.isfinite(r.get("eng_reba", np.nan)):
                e = r["eng_reba"]
            else:
                e = sc["eng_reba"].to_numpy()[np.abs(fr - r["frame"]).argmin()]
            eng.append(e); gt.append(r["gt_reba"])
    eng, gt = np.array(eng, float), np.array(gt, float)
    lv = lambda x: M.reba_level(x)  # noqa: E731
    a = M.reba_agreement(eng, gt, lv(eng), lv(gt))
    return float(a["kappa_lin"]), float(a["score_bias"])


def summarize(df, base, metas):
    sc = df[df["scored"]]
    hi = df[df["gt_reba"] >= D.HIGH]
    out = {"frames": int(len(df)), "scored": int(len(sc)), "scored_frac": float(len(sc) / len(df)),
           "high": int(len(hi)), "high_scored": int(hi["scored"].sum()),
           "high_cov": float(hi["scored"].mean()) if len(hi) else float("nan")}
    a = M.reba_agreement(sc["eng_reba"].to_numpy(float), sc["gt_reba"].to_numpy(float),
                         M.reba_level(sc["eng_reba"].to_numpy(float)), M.reba_level(sc["gt_reba"].to_numpy(float)))
    out["kappa_scored"], out["exact"], out["reba_bias"] = float(a["kappa_lin"]), float(a["score_exact"]), float(a["score_bias"])
    out["kappa_all"], out["all_bias"] = filled_kappa(df, False)
    out["measure"] = D.measure(df)
    if base is not None:
        m = df.merge(base[["clip", "frame", "scored"]], on=["clip", "frame"], how="left", suffixes=("", "_base"))
        new = ~m["scored_base"].fillna(False).astype(bool)
        out["newly"] = D.measure(m.reset_index(drop=True), new)
    if "predicted" in df and df["predicted"].any():
        p = df[df["predicted"]].copy()
        p["scored"] = True
        out["predicted"] = D.measure(p)
        out["kappa_all_with_predicted"], out["all_bias_with_predicted"] = filled_kappa(df, True)
        hip = df[df["predicted"] & (df["gt_reba"] >= D.HIGH)]
        out["predicted_high"] = {"gt_high": int(len(hip)), "eng_high": int((hip["eng_reba"] >= D.HIGH).sum())}
    rs = [m.get("retry") for m in metas if m.get("retry")]
    if rs:
        out["retry"] = {k: float(sum(r.get(k, 0) for r in rs)) for k in ("bad", "candidates", "verified", "rejected", "predicted", "calls", "retry_s")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--camera", default="all")
    ap.add_argument("--poses", default="default,retry,seeded,seeded_fill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pkl-prefix", default=None)
    a = ap.parse_args()
    clips = clips_of(a.suite, a.camera)
    res, base = {}, None
    for pose in a.poses.split(","):
        df, metas, dt = table(clips, pose)
        if a.pkl_prefix:
            df.to_pickle(f"{a.pkl_prefix}.{pose}.pkl")
        if base is None:
            base = df
        res[pose] = summarize(df, base if pose != a.poses.split(",")[0] else None, metas)
        res[pose]["replay_s"] = dt
        print(pose, json.dumps({k: v for k, v in res[pose].items() if k not in ("measure", "newly", "predicted")}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
