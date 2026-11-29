"""Glitch metrics + REBA comparison for one run dir (needs landmarks.parquet + reba_scores.csv).

usage: metrics.py <run_dir> [name]   -> writes <run_dir>/metrics.json
"""
import sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from ergocheck.clean import clean_landmarks
from ergocheck.ergo import score_all_frames
from ergocheck.plausibility import (apply_plausibility, Params, pivot, bone_deviation, torso_len, fix_swaps, LIMB_BONES)

KEY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def angle3(a, b, c):
    u, v = a - b, c - b
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def runs(mask):
    n, i = 0, 0
    while i < len(mask):
        if mask[i]:
            n += 1
            while i < len(mask) and mask[i]:
                i += 1
        else:
            i += 1
    return n


def glitch_metrics(df, aspect):
    frames, ts, img, vis, world, wvis = pivot(df)
    T = len(frames)
    valid = np.isfinite(img[..., 0]) & (vis >= 0.5)
    w = np.where(valid[..., None], world, np.nan)
    dt = np.diff(ts, prepend=ts[0]); dt[0] = 1
    out = {}
    # bone length (3D)
    dev = bone_deviation(world, valid)
    bone = np.zeros(T, bool)
    for k, v in dev.items():
        bone |= np.nan_to_num(v) > 0.30
    out["bone3d_frames"] = int(bone.sum())
    # bone length 2D normalised by torso
    tl = torso_len(np.where(valid[..., None], img, np.nan), aspect)
    p2 = np.where(valid[..., None], img[..., :2], np.nan) * np.array([aspect, 1.0]) / tl
    b2 = np.zeros(T, bool)
    for (a, b) in LIMB_BONES.values():
        L = np.linalg.norm(p2[:, a] - p2[:, b], axis=1)
        ok = np.isfinite(L)
        if ok.sum() > 5:
            med = np.median(L[ok])
            # 2D lengths legitimately shrink with foreshortening, only count stretches
            b2 |= np.nan_to_num((L - med) / (med + 1e-9)) > 0.5
    out["bone2d_stretch_frames"] = int(b2.sum())
    # speed
    spd = np.zeros(T, bool)
    for lm, lim in ((15, 10.0), (16, 10.0), (13, 6.0), (14, 6.0), (27, 8.0), (28, 8.0)):
        s = np.linalg.norm(np.diff(w[:, lm], axis=0, prepend=np.nan), axis=1) / np.maximum(dt, 1e-3)
        spd |= np.nan_to_num(s) > lim
    out["speed_frames"] = int(spd.sum())
    # angular velocity
    av = np.zeros(T, bool)
    for (a, b, c) in ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)):
        ang = angle3(w[:, a], w[:, b], w[:, c])
        s = np.abs(np.diff(ang, prepend=np.nan)) / np.maximum(dt, 1e-3)
        av |= np.nan_to_num(s) > 1000
    out["angvel_frames"] = int(av.sum())
    out["kin_frames"] = int((spd | av).sum())
    g = bone | spd | av
    out["glitch_frames"] = int(g.sum())
    out["glitch_pct"] = round(100 * g.mean(), 2)
    out["glitch_events"] = runs(g)
    # swaps (continuity) -- run on a copy
    i2, w2, v2, wv2, val2 = img.copy(), world.copy(), vis.copy(), wvis.copy(), valid.copy()
    sw = fix_swaps(i2, w2, v2, wv2, val2, aspect, tl, Params())
    out["swap_frames"] = len({t for t, _ in sw})
    # visibility
    kv = valid[:, KEY]
    out["key_vis_drop_pct"] = round(100 * float((~kv).mean()), 2)
    out["vis_gaps_gt5"] = int(sum(1 for j in range(kv.shape[1]) for _ in _long_runs(~kv[:, j], 6)))
    out["vis_gaps_1to5"] = int(sum(1 for j in range(kv.shape[1]) for (a, b) in _long_runs(~kv[:, j], 1) if b - a <= 5))
    out["glitch_mask"] = g
    return out


def _long_runs(mask, n):
    i = 0
    while i < len(mask):
        if mask[i]:
            s = i
            while i < len(mask) and mask[i]:
                i += 1
            if i - s >= n:
                yield (s, i)
        else:
            i += 1


def reba_stats(sc):
    return {"mean": round(float(sc.reba_final.mean()), 3), "p95": float(sc.reba_final.quantile(0.95)),
            "max": int(sc.reba_final.max()),
            "risk_p95": sc.loc[(sc.reba_final - sc.reba_final.quantile(0.95)).abs().idxmin(), "risk_level"]}


def main():
    run = sys.argv[1]
    summ = json.load(open(run + "/summary.json"))
    w, h = [int(x) for x in summ["resolution"].split("x")]
    aspect = w / h
    raw = pd.read_parquet(run + "/landmarks.parquet")
    sg = clean_landmarks(raw)
    res = apply_plausibility(raw, aspect)
    cor = res.df
    out = {"name": sys.argv[2] if len(sys.argv) > 2 else run, "frames": int(raw.frame_idx.nunique()), "aspect": aspect}
    gm = {}
    for tag, d in (("raw", raw), ("savgol", sg), ("plaus", cor)):
        gm[tag] = glitch_metrics(d, aspect)
    out["glitch"] = {k: {kk: vv for kk, vv in v.items() if kk != "glitch_mask"} for k, v in gm.items()}
    # REBA
    base = score_all_frames(sg)
    prop = score_all_frames(cor)
    # same-length compare
    m = base.merge(prop, on="frame_idx", suffixes=("_b", "_p"))
    # frames with no usable subject are copied from the nearest scored frame: not comparable
    interp = pd.Series(False, index=m.index)
    for c in ("interpolated_b", "interpolated_p"):
        if c in m.columns:
            interp |= m[c].fillna(False).astype(bool)
    n_interp = int(interp.sum())
    m = m[~interp].reset_index(drop=True)
    diff = m.reba_final_b != m.reba_final_p
    lvl = m.risk_level_b != m.risk_level_p
    out["reba"] = {"base": reba_stats(base), "plaus": reba_stats(prop),
                   "frames_diff": int(diff.sum()), "frames_diff_ge2": int(((m.reba_final_b - m.reba_final_p).abs() >= 2).sum()),
                   "risk_level_changed_frames": int(lvl.sum()),
                   "mean_abs_diff": round(float((m.reba_final_b - m.reba_final_p).abs().mean()), 4),
                   "side_base": base.side_used.iloc[0], "side_plaus": prop.side_used.iloc[0]}
    # glitch-window attribution: frames flagged by raw detector where baseline REBA differs from proposed
    gmask = gm["raw"]["glitch_mask"]
    gi = set(np.nonzero(gmask)[0])
    out["reba"]["compared_frames"] = int(len(m))
    out["reba"]["interpolated_frames_excluded"] = n_interp
    out["reba"]["diff_in_raw_glitch_frames"] = int(sum(1 for f, d in zip(m.frame_idx.values, diff.values) if d and f in gi))
    # aspect-corrected scoring variant (side finding)
    asp = cor.copy(); asp["img_x"] = asp["img_x"] * aspect
    pa = score_all_frames(asp)
    ma = prop.merge(pa, on="frame_idx", suffixes=("_p", "_a"))
    out["reba"]["aspect_variant"] = {"stats": reba_stats(pa), "frames_diff_vs_plaus": int((ma.reba_final_p != ma.reba_final_a).sum()),
                                     "risk_changed": int((ma.risk_level_p != ma.risk_level_a).sum())}
    # event summary
    ev = pd.DataFrame(res.events)
    out["events"] = len(res.events)
    out["events_by_kind"] = ev.kind.value_counts().to_dict() if len(ev) else {}
    out["flag_frames"] = int(res.flags[~res.flags.kind.isin(["bridged"])].frame_idx.nunique())
    scored_side = base.side_used.iloc[0]
    out["events_on_scored_side"] = int(sum(1 for e in res.events if e["part"].startswith(scored_side) or e["part"] in ("torso", "head")))
    # smoothing difference on non-flagged frames (how close are the scores where nothing was wrong)
    flagged = set(res.flags[~res.flags.kind.isin(["bridged"])].frame_idx.unique())
    clean_rows = m[~m.frame_idx.isin(flagged)]
    out["reba"]["unflagged_frames"] = int(len(clean_rows))
    out["reba"]["unflagged_diff"] = int((clean_rows.reba_final_b != clean_rows.reba_final_p).sum())
    out["reba"]["unflagged_angle_mae"] = {c: round(float((clean_rows[c + "_b"] - clean_rows[c + "_p"]).abs().mean()), 3)
                                           for c in ["angle_trunk_deg", "angle_neck_deg", "angle_upper_arm_deg", "angle_lower_arm_deg", "angle_knee_deg"]}
    json.dump(out, open(run + "/metrics.json", "w"), indent=1, default=str)
    res.df.to_parquet(run + "/corrected.parquet")
    pd.DataFrame(res.events).to_json(run + "/events.json", orient="records", indent=1)
    print(json.dumps(out, indent=1, default=str))


main()
