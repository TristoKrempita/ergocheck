"""Estimate MediaPipe noise statistics from raw landmark caches of the TUNING clips only (participants 5124, 909).

    python scripts/lifter_noise_stats.py <bench cache dir> <out.json>

Per joint (lifter joint set), all lengths in torso lengths (2D mid-shoulder to mid-hip):
  jitter_sd       white-noise sd from the robust 2nd difference of visible frames
  jitter_sd_low   same for frames with visibility < 0.5 (detector guesses)
  p_low, run_low  fraction of low-visibility frames and mean run length (frames)
  vis_mean_hi     mean visibility of confident frames
and the left/right swap rate and single-frame jump rate.
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

from ergocheck.lift import mocap as M

ASPECT = 16 / 9
PAIRS = [(M.J["l_shoulder"], M.J["r_shoulder"]), (M.J["l_elbow"], M.J["r_elbow"]),
         (M.J["l_wrist"], M.J["r_wrist"]), (M.J["l_hip"], M.J["r_hip"]),
         (M.J["l_knee"], M.J["r_knee"]), (M.J["l_ankle"], M.J["r_ankle"])]


def clip_arrays(df):
    T = int(df.frame_idx.max()) + 1
    xy = np.full((T, 33, 2), np.nan)
    vis = np.zeros((T, 33))
    f, lid = df.frame_idx.to_numpy(), df.landmark_id.to_numpy()
    xy[f, lid, 0] = df.img_x.to_numpy() * ASPECT
    xy[f, lid, 1] = df.img_y.to_numpy()
    vis[f, lid] = np.nan_to_num(df.img_visibility.to_numpy())
    return xy[:, list(M.JOINT_IDS)], vis[:, list(M.JOINT_IDS)]


def runs(mask):
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def robust_sd(chunks):
    v = np.concatenate(chunks) if chunks else np.zeros(0)
    if len(v) < 50:
        return None
    return float(1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(6))


def tuning_clips(cache):
    files = []
    for tag in ("s20_d45", "s80_d45", "s30_d45", "s90_d45"):
        for pid in ("5124", "909"):
            files += glob.glob(f"{cache}/Participant_{pid}_*.{tag}.*.default.*.landmarks.parquet")
    print(len(files), "tuning clips")
    for fn in files:
        yield clip_arrays(pd.read_parquet(fn))


def compute(clips):
    """clips: iterable of (xy (T,NJ,2) image-height units with aspect applied, NaN = missing; vis (T,NJ)) -> stats dict."""
    nj = M.NJ
    d2_hi = [[] for _ in range(nj)]
    d2_lo = [[] for _ in range(nj)]
    low_frames = np.zeros(nj)
    all_frames = np.zeros(nj)
    run_lens = [[] for _ in range(nj)]
    vis_hi = [[] for _ in range(nj)]
    swaps = jumps = frames = 0
    swap_runs = []
    n_clips = 0
    for xy, vis in clips:
        sh_c = 0.5 * (xy[:, M.J["l_shoulder"]] + xy[:, M.J["r_shoulder"]])
        hp_c = 0.5 * (xy[:, M.J["l_hip"]] + xy[:, M.J["r_hip"]])
        torso = np.nanmedian(np.linalg.norm(sh_c - hp_c, axis=1))
        if not np.isfinite(torso) or torso < 0.05:
            continue
        xy = xy / torso
        T = len(xy)
        frames += T
        n_clips += 1
        d2 = xy[2:] - 2 * xy[1:-1] + xy[:-2]
        for j in range(nj):
            lo = vis[:, j] < 0.5
            low_frames[j] += lo.sum()
            all_frames[j] += T
            run_lens[j] += runs(lo)
            vis_hi[j].append(vis[~lo, j])
            ok = np.isfinite(d2[:, j]).all(1)
            hi_m = ok & ~lo[1:-1] & ~lo[:-2] & ~lo[2:]
            lo_m = ok & lo[1:-1] & lo[:-2] & lo[2:]
            d2_hi[j].append(np.linalg.norm(d2[hi_m, j], axis=1))
            d2_lo[j].append(np.linalg.norm(d2[lo_m, j], axis=1))
        med = np.nanmedian(np.stack([np.roll(xy, k, 0) for k in (-3, -2, 2, 3)]), axis=0)
        sw = np.zeros(T, bool)
        for a, b in PAIRS:
            ok = (vis[:, a] > 0.5) & (vis[:, b] > 0.5)
            keep = np.linalg.norm(xy[:, a] - med[:, a], axis=1) + np.linalg.norm(xy[:, b] - med[:, b], axis=1)
            swap = np.linalg.norm(xy[:, a] - med[:, b], axis=1) + np.linalg.norm(xy[:, b] - med[:, a], axis=1)
            sw |= ok & (swap < 0.5 * keep) & (np.linalg.norm(xy[:, a] - xy[:, b], axis=1) > 0.3)
        swaps += int(sw.sum())
        swap_runs += runs(sw)
        for j in range(nj):
            dj = np.linalg.norm(xy[:, j] - med[:, j], axis=1)
            jumps += int(np.sum((dj > 0.35) & (vis[:, j] > 0.5)))
    stats = {
        "joints": list(M.JOINT_NAMES),
        "jitter_sd": [robust_sd(d2_hi[j]) or 0.01 for j in range(nj)],
        "jitter_sd_low": [robust_sd(d2_lo[j]) or 0.05 for j in range(nj)],
        "p_low": (low_frames / np.maximum(all_frames, 1)).tolist(),
        "run_low": [float(np.mean(r)) if r else 5.0 for r in run_lens],
        "vis_mean_hi": [float(np.concatenate(v).mean()) for v in vis_hi],
        "swap_rate": float(swaps / max(frames, 1)),
        "swap_run": float(np.mean(swap_runs)) if swap_runs else 3.0,
        "jump_rate_per_joint_frame": float(jumps / max(frames * nj, 1)),
        "n_frames": int(frames), "n_clips": n_clips,
    }
    return stats


def main(cache, out):
    stats = compute(tuning_clips(cache))
    with open(out, "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
