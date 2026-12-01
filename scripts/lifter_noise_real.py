"""Real detector error vs the synthetic noise model, on the real pairs (training participants only).

For every pair: the 2D error of the engine's input (MediaPipe after the plausibility layer) against the Xsens skeleton
projected through the fitted camera, in 2D torso lengths, per joint; and the same statistics for the synthetic noise
model applied to the same Xsens motion and the same camera. The real error contains the landmark-definition offset
between MediaPipe and Xsens (e.g. MediaPipe's hip is not the Xsens hip joint) and the camera/sync fit error, so it is
an upper bound of the detector noise; the comparison tells where the analytic model is clearly too optimistic.

    python scripts/lifter_noise_real.py <pairs_dir> <xsens_dir> [--max-pairs N]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ergocheck.lift import realpairs as RP
from ergocheck.lift import synth
from ergocheck.lift.mocap import J, JOINT_NAMES


def torso2d(P):
    sh = 0.5 * (P[:, J["l_shoulder"]] + P[:, J["r_shoulder"]])
    hp = 0.5 * (P[:, J["l_hip"]] + P[:, J["r_hip"]])
    return np.median(np.linalg.norm(sh - hp, axis=-1))


def stats(err, vis):
    out = {}
    for k, n in enumerate(JOINT_NAMES):
        ok = vis[:, k] >= 0.5
        e = err[:, k][ok]
        out[n] = {"seen": float(ok.mean()), "p50": float(np.median(e)) if len(e) else np.nan,
                  "p90": float(np.percentile(e, 90)) if len(e) else np.nan,
                  "gross": float((e > 0.5).mean()) if len(e) else np.nan}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("xsens")
    ap.add_argument("--max-pairs", type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    noise = synth.NoiseModel()
    real_e, real_v, syn_e, syn_v = [], [], [], []
    for jf in sorted(Path(a.pairs).glob("Participant_*.json"))[: a.max_pairs]:
        info = json.loads(jf.read_text())
        if info.get("status") != "ok" or not info.get("sync_ok_reproj"):
            continue
        d = np.load(jf.with_suffix(".npz"))
        xs = np.load(Path(a.xsens) / (jf.stem.split(".camera")[0] + ".npz"))
        c = info["cam"]
        cam = RP.CameraFit(np.radians(c["yaw_deg"]), np.radians(c["pitch_deg"]), np.radians(c["roll_deg"]), np.array(c["pos"]), c["f"])
        n = len(d["uv"])
        w, inside = RP.interp_world(xs["joints"].astype(float), xs["t"], np.arange(n) / info["fps"] + info["offset"])
        P = RP.project(cam, w)
        ts = torso2d(P[inside])
        e_real = np.linalg.norm(d["uv"] - P, axis=-1) / ts
        m = inside[:, None] & np.isfinite(e_real)
        real_e.append(np.where(m, e_real, np.nan))
        real_v.append(np.where(m, d["vis"], 0.0))
        # synthetic noise on the same clean projection, in windows of 250 frames
        T = 250
        for s in range(0, n - T, T):
            if not inside[s:s + T].all():
                continue
            uv_n, vis_n = noise.apply(P[None, s:s + T].copy(), np.array([ts]), rng)
            syn_e.append(np.linalg.norm(uv_n[0] - P[s:s + T], axis=-1) / ts)
            syn_v.append(vis_n[0])
    re, rv = np.concatenate(real_e), np.concatenate(real_v)
    se, sv = np.concatenate(syn_e), np.concatenate(syn_v)
    R, S = stats(np.nan_to_num(re, nan=9.0), rv), stats(se, sv)
    print(f"{len(real_e)} pairs, {len(re)} real frames, {len(se)} synthetic windows")
    print("| joint | seen real | seen synth | p50 real | p50 synth | p90 real | p90 synth | >0.5 torso real % | synth % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in JOINT_NAMES:
        r, s = R[n], S[n]
        print(f"| {n} | {r['seen']:.2f} | {s['seen']:.2f} | {r['p50']:.3f} | {s['p50']:.3f} | {r['p90']:.3f} | {s['p90']:.3f} | "
              f"{100 * r['gross']:.1f} | {100 * s['gross']:.1f} |")


if __name__ == "__main__":
    main()
