"""Propagate a (perturbed) seed forward with each method; compare with the top-down reference."""
import sys, json, pickle, numpy as np
from pathlib import Path
from common import *
from ergocheck.reseed import *
from ergocheck.ingest import probe_video, iter_frames

SEED_F = int(sys.argv[1]) if len(sys.argv) > 1 else 322
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
METHODS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["crop", "crop+lk", "pick", "lk"]
SCEN = sys.argv[4].split(",") if len(sys.argv) > 4 else ["exact", "swap", "arm", "jitter", "hybrid"]
meta = probe_video(Path(SEG))
ref = load_lm(TD)
side = pick_side(ref)
raw = pickle.load(open("raw_mp.pkl", "rb"))
rng = np.random.default_rng(0)


def seed_for(name):
    s = ref[SEED_F].copy()
    if name == "exact":
        return s
    if name == "swap":
        return swap_lr(s)
    if name == "arm":
        return displace_limb(s, "left", 0.05, -0.10)
    if name == "jitter":
        sc = scale_of(s, ASPECT)
        j = rng.normal(0, 0.10 * sc, (33, 2))
        s[:, :2] += j / [ASPECT, 1.0]
        return s
    if name.startswith("shift"):
        dx = {"shift5": 0.05, "shift10": 0.10, "shift15": 0.15}[name]
        s[:, 0] += dx
        return s
    if name == "small":
        c = s[[23, 24], :2].mean(0)
        s[:, :2] = c + 0.6 * (s[:, :2] - c)
        return s
    if name == "hybrid":
        return raw[SEED_F][0]


def frames_after(seed_f, n):
    for fi, (fr, ts) in enumerate(iter_frames(Path(SEG), meta)):
        if fi < seed_f:
            continue
        if fi == seed_f:
            yield ("seed", fr, fi)
            continue
        if fi > seed_f + n:
            break
        yield ("f", fr, fi)


def run(method, seed):
    it = frames_after(SEED_F, N)
    _, sfr, _ = next(it)
    gen = ((fr, fi) for _, fr, fi in it)
    if method == "lk":
        return lk_propagate(gen, seed, sfr, ASPECT)
    tr = CropTracker(Path(POSE_MODEL), mode=method)
    try:
        if method == "crop+lk":
            # crop+lk needs the seed frame's gray as the first 'previous'
            pass
        r = tr.run(_prepend(sfr, gen) if method == "crop+lk" else gen, seed, ASPECT)
    finally:
        tr.close()
    return r


def _prepend(sfr, gen):
    return gen


def evaluate(res, label):
    fs = sorted(res.kps)
    dist = {}
    for f in fs:
        if np.isnan(ref[f][11, 0]) or np.isnan(res.kps[f][11, 0]):
            continue
        dist[f] = float(np.nanmean(kp_dist(res.kps[f], ref[f], ASPECT)))
    valid = sorted(dist)
    good = [f for f in valid if dist[f] < 0.15]
    # first divergence: 5 consecutive frames with dist > 0.3
    div = None
    for i in range(len(valid) - 4):
        if all(dist[valid[j]] > 0.3 and valid[j] == valid[i] + (j - i) for j in range(i, i + 5)):
            div = valid[i]
            break
    err = angle_err(np.array([res.kps.get(f, np.full((33, 4), np.nan)) for f in range(len(ref))]), ref, valid, side) if valid else np.zeros((0, 5))
    lost = sum(1 for f in fs if np.isnan(res.kps[f][11, 0]))
    out = dict(label=label, frames=len(fs), compared=len(valid), mean_dist=round(float(np.mean([dist[f] for f in valid])), 3) if valid else None,
               frac_good=round(len(good) / max(len(valid), 1), 3), first_divergence=div, lost=lost,
               ang_mean=np.nanmean(err, 0).round(1).tolist() if len(err) else None,
               ang_p95=np.nanpercentile(err, 95, axis=0).round(1).tolist() if len(err) else None,
               sec=round(res.seconds, 1), s_per_frame=round(res.seconds / max(len(fs), 1), 3), pose_calls=res.n_pose_calls)
    return out, dist


results = {}
dists = {}
for sc in SCEN:
    seed = seed_for(sc)
    for m in METHODS:
        res = run(m, seed)
        o, d = evaluate(res, f"{sc}/{m}")
        print(json.dumps(o), flush=True)
        results[(sc, m)] = res
        dists[(sc, m)] = d
pickle.dump({k: v.kps for k, v in results.items()}, open(f"prop_{SEED_F}.pkl", "wb"))
