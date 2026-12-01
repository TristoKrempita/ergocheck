"""Calibrate (tuning suite only) and validate (held-out, ext2) the J4a per-joint uncertainty.

    python -m ergocheck.bench.uncertainty collect --out DIR      # per-frame table of every suite (cached pose)
    python -m ergocheck.bench.uncertainty fit --data DIR         # fit on tuning only, writes uncertainty_calibration.json
    python -m ergocheck.bench.uncertainty report --data DIR      # coverage tables, REBA range, fixed-band comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck import uncertainty as U

SUITES = {  # name -> (dataset, bench suite/subset, camera)
    "tuning": ("andy", "full", "all"),
    "heldout_cam1": ("andy", "heldout", "camera1"),
    "heldout_cam2": ("andy", "heldout", "camera2"),
    "ext2_cam0": ("comfi", "ext2", "cam0"),
    "ext2_cam4": ("comfi", "ext2", "cam4"),
    "val_cam1": ("andy", "val", "camera1"),
    "val_cam2": ("andy", "val", "camera2"),
}
# the platform's current fixed review bands (web/src/lib/review.ts), +- deg
FIXED_BAND = {"trunk": 8.0, "upper_arm": 8.0, "knee": 8.0, "neck": 12.0, "lower_arm": 12.0, "wrist": 15.0}
LEVELS = (0.6827, 0.95)


def collect_clip(run, suite: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long per-joint table, per-frame REBA table) of one clip run. Rows of interpolated frames are kept and flagged."""
    from ergocheck.bench import evaluate as E

    sc = run.scores
    if sc.empty:
        return pd.DataFrame(), pd.DataFrame()
    pairs = E.build_pairs(run)  # gt of the scored side per frame
    sc = sc.reset_index(drop=True)
    feats = U.joint_features(sc)
    sig = U.sigmas(sc)
    by_frame = sc.drop_duplicates("frame_idx").set_index("frame_idx")
    rows = []
    for j in U.JOINTS:
        g = pairs[pairs["joint"] == j].set_index("frame_idx")
        f = pd.DataFrame({"frame_idx": sc["frame_idx"].to_numpy(), "pred": sc[f"angle_{j}_deg"].to_numpy(float),
                          "sigma_default": sig[j], **{k: v for k, v in feats[j].items()}})
        f["gt"] = g["gt"].reindex(f["frame_idx"]).to_numpy()
        f["joint"], f["clip"], f["suite"] = j, run.clip.id, suite
        f["interp"] = sc["interpolated"].astype(bool).to_numpy() if "interpolated" in sc else False
        rows.append(f)
    long = pd.concat(rows, ignore_index=True)
    long["err"] = long["pred"] - long["gt"]
    rp = E.reba_pairs(run)
    if len(rp):
        rp["suite"] = suite
    return long, rp


def collect(out: Path, only: list[str] | None = None, pipeline: str = "plaus_hybrid_fit") -> None:
    from ergocheck.bench import runner, suite

    out.mkdir(parents=True, exist_ok=True)
    for name, (dataset, subset, camera) in SUITES.items():
        if only and name not in only:
            continue
        clips = suite.load_clips(dataset, subset, "default", print, camera)
        longs, rebas, scs = [], [], []
        for c in clips:
            run = runner.run_clip(c, pipeline, "default")
            lg, rp = collect_clip(run, name)
            if len(lg):
                longs.append(lg)
            if len(rp):
                rebas.append(rp)
            s = run.scores.copy()
            s["clip"], s["suite"] = c.id, name
            scs.append(s)
            print(f"{name}: {c.id} frames={len(run.scores)}")
        if longs:
            pd.concat(longs, ignore_index=True).to_parquet(out / f"{name}.long.parquet", index=False)
        if rebas:
            pd.concat(rebas, ignore_index=True).to_parquet(out / f"{name}.reba.parquet", index=False)
        if scs:
            pd.concat(scs, ignore_index=True).to_parquet(out / f"{name}.scores.parquet", index=False)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def fit_joint(d: pd.DataFrame) -> dict:
    """Half-normal NLL fit of sigma = s*(1 + a*view + b*unconf + c*flag + d*jitter + e*held), all coefficients >= 0,
    then s rescaled so that 68.27% of |err| <= sigma, and k95 so that 95% of |err| <= k95*sigma."""
    from scipy.optimize import minimize

    d = d[np.isfinite(d["err"])]
    err = np.abs(d["err"].to_numpy(float))
    X = np.column_stack([d["view"], d["unconf"], d["flag"], d["jitter"], d["held"]]).astype(float)
    # features without any variation in the data (e.g. no flagged frame) cannot be fitted: fix their coefficient at 0
    active = X.std(axis=0) > 1e-9
    X = np.where(active, X, 0.0)

    def sigma(theta):
        return np.clip(np.exp(theta[0]) * (1.0 + X @ np.where(active, np.exp(theta[1:]) - 1e-3, 0.0)), 0.5, None)

    def nll(theta):
        s = sigma(theta)
        pen = 1e-3 * np.sum(np.where(active, np.exp(theta[1:]), 0.0) ** 2)  # light ridge: keep the mapping small
        return float(np.mean(np.log(s) + err ** 2 / (2 * s ** 2)) + pen)

    best = None
    for start in (-1.0, 0.0):
        th0 = np.concatenate(([np.log(max(np.median(err), 1.0))], np.full(5, start)))
        r = minimize(nll, th0, method="L-BFGS-B", bounds=[(-5, 7)] + [(-6.9, 3.0)] * 5)
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    coef = np.where(active, np.maximum(np.exp(th[1:]) - 1e-3, 0.0), 0.0)
    s0 = np.exp(th[0])
    sg = np.clip(s0 * (1.0 + X @ coef), U.SIGMA_MIN, U.SIGMA_MAX)
    ratio = err / sg
    scale = float(np.quantile(ratio, LEVELS[0]))  # make 68.27% of |err| <= sigma
    s0 *= scale
    sg = np.clip(s0 * (1.0 + X @ coef), U.SIGMA_MIN, U.SIGMA_MAX)
    k95 = float(np.quantile(err / sg, LEVELS[1]))
    names = ("a", "b", "c", "d", "e")
    return {"s": round(float(s0), 4), **{k: round(float(v), 4) for k, v in zip(names, coef)}, "k95": round(k95, 3),
            "n": int(len(err))}


def fit(data: Path, out: Path) -> dict:
    tu = pd.read_parquet(data / "tuning.long.parquet")
    joints = {j: fit_joint(tu[tu["joint"] == j]) for j in U.JOINTS}
    doc = {"name": "j4a-v1 fitted on tuning (AndyData full, camera1) only", "joints": joints}
    out.write_text(json.dumps(doc, indent=1))
    return doc


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _sigma(d: pd.DataFrame, coef: dict) -> np.ndarray:
    return U.sigma_from_features({"view": d["view"].to_numpy(), "unconf": d["unconf"].to_numpy(),
                                  "flag": d["flag"].to_numpy(), "jitter": d["jitter"].to_numpy(),
                                  "held": d["held"].to_numpy()}, coef)


def coverage_table(data: Path, params: dict, suites=None) -> pd.DataFrame:
    rows = []
    for name in suites or SUITES:
        p = data / f"{name}.long.parquet"
        if not p.exists():
            continue
        L = pd.read_parquet(p)
        L = L[np.isfinite(L["err"])]
        for j in U.JOINTS:
            d = L[L["joint"] == j]
            if d.empty:
                continue
            c = params["joints"][j]
            sg = _sigma(d, c)
            ae = d["err"].abs().to_numpy()
            # fixed platform band (+- FIXED_BAND deg): the same coverage question
            rows.append({
                "suite": name, "joint": j, "n": len(d), "mae": ae.mean(), "bias": d["err"].mean(),
                "mean_sigma": sg.mean(), "cov68": float((ae <= sg).mean()), "cov95": float((ae <= c["k95"] * sg).mean()),
                "fixed_band": FIXED_BAND[j], "cov_fixed": float((ae <= FIXED_BAND[j]).mean()),
            })
    return pd.DataFrame(rows)


def sigma_error_corr(data: Path, params: dict) -> pd.DataFrame:
    """Does sigma rank the errors? Spearman(|err|, sigma) and mean |err| in the lowest / highest sigma tercile."""
    rows = []
    for name in SUITES:
        p = data / f"{name}.long.parquet"
        if not p.exists():
            continue
        L = pd.read_parquet(p)
        L = L[np.isfinite(L["err"])]
        for j in U.JOINTS:
            d = L[L["joint"] == j]
            if len(d) < 30:
                continue
            sg = _sigma(d, params["joints"][j])
            ae = d["err"].abs().to_numpy()
            rho = float(pd.Series(ae).corr(pd.Series(sg), method="spearman"))
            q1, q2 = np.quantile(sg, [1 / 3, 2 / 3])
            rows.append({"suite": name, "joint": j, "spearman": rho, "mae_low_tercile": ae[sg <= q1].mean(),
                         "mae_high_tercile": ae[sg >= q2].mean(), "sigma_low": sg[sg <= q1].mean(), "sigma_high": sg[sg >= q2].mean()})
    return pd.DataFrame(rows)


def reba_range_table(data: Path, params: dict) -> pd.DataFrame:
    """Per suite: share of frames with an unstable action level, mean range width, and how often the reference
    REBA (engine on GT angles, evaluate.reba_pairs) lies inside the engine's [reba_min, reba_max] vs the point score."""
    rows = []
    for name in SUITES:
        sp, rp = data / f"{name}.scores.parquet", data / f"{name}.reba.parquet"
        if not sp.exists():
            continue
        S = pd.read_parquet(sp)
        R_ = pd.read_parquet(rp) if rp.exists() else pd.DataFrame()
        agg = {"suite": name, "frames": 0, "unstable68": 0, "unstable95": 0, "w68": 0.0, "w95": 0.0,
               "in68": 0, "in95": 0, "exact": 0, "n_ref": 0, "lvl_in68": 0, "lvl_in95": 0, "lvl_exact": 0,
               "fixed_unstable": 0, "fixed_n": 0}
        for clip, sc in S.groupby("clip", sort=False):
            sc = sc.reset_index(drop=True)
            if not U.applicable(sc):
                continue
            doc = U.build(sc, 30.0, len(sc), params=params)
            real = ~sc["interpolated"].astype(bool).to_numpy() if "interpolated" in sc else np.ones(len(sc), bool)
            lo, hi = np.array(doc["reba_min"]), np.array(doc["reba_max"])
            lo95, hi95 = np.array(doc["reba_min95"]), np.array(doc["reba_max95"])
            agg["frames"] += int(real.sum())
            agg["unstable68"] += int((~np.array(doc["level_stable"], bool) & real).sum())
            agg["unstable95"] += int((~np.array(doc["level_stable95"], bool) & real).sum())
            agg["w68"] += float(((hi - lo)[real]).sum())
            agg["w95"] += float(((hi95 - lo95)[real]).sum())
            # the platform's fixed bands as intervals
            fs = {j: np.full(len(sc), FIXED_BAND[j]) for j in U.JOINTS}
            flo, fhi = U.reba_range(sc, fs, 1.0)
            agg["fixed_unstable"] += int(((U.level_of(flo) != U.level_of(fhi)) & real).sum())
            agg["fixed_n"] += int(real.sum())
            if len(R_):
                ref = R_[R_["clip"] == clip].set_index("frame_idx")
                fi = sc["frame_idx"].to_numpy()
                m = real & np.isin(fi, ref.index.to_numpy())
                g = ref["gt"].reindex(fi[m]).to_numpy()
                gl = ref["gt_level"].reindex(fi[m]).to_numpy()
                own = sc["reba_final"].to_numpy()[m]
                agg["n_ref"] += int(m.sum())
                agg["in68"] += int(((g >= lo[m]) & (g <= hi[m])).sum())
                agg["in95"] += int(((g >= lo95[m]) & (g <= hi95[m])).sum())
                agg["exact"] += int((g == own).sum())
                agg["lvl_exact"] += int((gl == U.level_of(own)).sum())
                agg["lvl_in68"] += int(((gl >= U.level_of(lo[m])) & (gl <= U.level_of(hi[m]))).sum())
                agg["lvl_in95"] += int(((gl >= U.level_of(lo95[m])) & (gl <= U.level_of(hi95[m]))).sum())
        n, nr = max(agg["frames"], 1), max(agg["n_ref"], 1)
        rows.append({"suite": name, "frames": agg["frames"], "unstable68": agg["unstable68"] / n,
                     "unstable95": agg["unstable95"] / n, "fixed_band_unstable": agg["fixed_unstable"] / max(agg["fixed_n"], 1),
                     "width68": agg["w68"] / n, "width95": agg["w95"] / n, "ref_n": agg["n_ref"],
                     "score_exact": agg["exact"] / nr, "ref_in_range68": agg["in68"] / nr, "ref_in_range95": agg["in95"] / nr,
                     "level_exact": agg["lvl_exact"] / nr, "level_in_range68": agg["lvl_in68"] / nr,
                     "level_in_range95": agg["lvl_in95"] / nr})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def report(data: Path, params: dict) -> str:
    cov = coverage_table(data, params)
    parts = ["## Coverage of |error| (frames with GT; interpolated / held / not-measured frames included, they are in the product)\n",
             "cov68 / cov95 = share of frames with |err| <= sigma / <= k95*sigma; cov_fixed = within the platform's fixed band.\n",
             _md(cov[["suite", "joint", "n", "mae", "bias", "mean_sigma", "cov68", "cov95", "fixed_band", "cov_fixed"]], "{:.2f}"),
             "\n## Does sigma rank the errors?\n", _md(sigma_error_corr(data, params), "{:.2f}"),
             "\n## REBA range and action-level stability\n", _md(reba_range_table(data, params), "{:.3f}")]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ergocheck.bench.uncertainty")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--only", default=None)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", default=str(U.CAL_PATH))
    r = sub.add_parser("report")
    r.add_argument("--data", required=True)
    r.add_argument("--params", default=str(U.CAL_PATH))
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect(Path(a.out), a.only.split(",") if a.only else None)
    elif a.cmd == "fit":
        print(json.dumps(fit(Path(a.data), Path(a.out)), indent=1))
    else:
        print(report(Path(a.data), json.loads(Path(a.params).read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
