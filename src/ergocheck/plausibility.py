"""Temporal plausibility layer.

MediaPipe sometimes attaches a limb to a background object (a wall sign, a fuse box) for a few
frames with high visibility, so a visibility filter cannot catch it. The Savitzky-Golay smoother
used before turned such a 2-frame spike into a 7-frame wobble. This layer sits between pose
estimation and scoring/export and works on the long-format landmark DataFrame the rest of the
pipeline uses (frame_idx, timestamp_s, landmark_id, landmark_name, img_*, world_*):

    raw landmarks
      1. valid samples          visibility >= vis_threshold; frames with an upside-down
                                skeleton (shoulders below the hips) are dropped, kind "inverted"
      2. L/R swap detection     FLAG ONLY (not corrected, see Params.swap_*)
      3. outlier rejection      Hampel (rolling median) + bone-length rule (jump gated)
      4. structural drops       wrist without elbow, ankle without knee, short islands
      5. speed check            flag only (we cannot tell which side of a jump is right)
      6. Kalman + RTS smoother  constant velocity, noise from visibility, short gaps bridged
      -> corrected landmarks (+ conf, corrected) + per-landmark flags + merged events

Rejected samples become gaps and are bridged by the smoother when short; longer gaps stay
missing (NaN). The layer never invents motion: bridged values are the straight line between the
smoothed neighbours, never an extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NL = 33
COLS = ["img_x", "img_y", "img_z", "world_x", "world_y", "world_z"]

SWAP_GROUPS = {
    "head": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "torso": [(11, 12), (23, 24)],
    "arms": [(13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(25, 26), (27, 28), (29, 30), (31, 32)],
}

# (proximal, distal) bones used for 3D length constraints. Proximal joint is trusted.
LIMB_BONES = {
    "left_upper_arm": (11, 13), "left_forearm": (13, 15),
    "right_upper_arm": (12, 14), "right_forearm": (14, 16),
    "left_thigh": (23, 25), "left_shin": (25, 27),
    "right_thigh": (24, 26), "right_shin": (26, 28),
}
# landmarks that move rigidly with a distal joint (masked together with it)
DEPENDENTS = {15: [17, 19, 21], 16: [18, 20, 22], 27: [29, 31], 28: [30, 32],
              13: [15, 17, 19, 21], 14: [16, 18, 20, 22], 25: [27, 29, 31], 26: [28, 30, 32]}

PART_OF = {}
for _i, _n in enumerate(["nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
                         "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
                         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
                         "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
                         "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
                         "right_heel", "left_foot_index", "right_foot_index"]):
    side = "left" if _n.startswith("left") else "right" if _n.startswith("right") else "center"
    if _i <= 10:
        part = "head"
        side = "center"
    elif _i in (11, 12, 23, 24):
        part = "torso"
    elif 13 <= _i <= 22:
        part = "arm"
    else:
        part = "leg"
    PART_OF[_i] = (side, part)


@dataclass
class Params:
    """Tunable constants. Units are seconds, metres (MediaPipe world, hip-relative) and torso
    lengths (2D, aspect corrected) so that 25/30 fps and different framings behave alike.

    vis_threshold: same 0.5 as the old cleaner; below it a sample is a gap, not a measurement.
    swap_*: a group is "swapped" when relabelling it matches the last valid positions at less than
        swap_ratio x the cost of keeping the labels and the mean displacement exceeds swap_min_cost
        torso lengths. Only flagged: unverified at low resolution (rendered mannequin test clip),
        and a wrong relabel would move a real limb. swap_max_age bounds how stale the reference may be.
    hampel_*: centred rolling median over 2*half+1 frames (11 = 0.37 s at 30 fps, longer than the
        longest background attachment we saw, 9 frames, so the median stays on the true track).
        A sample is rejected when it deviates more than max(sigma x robust MAD sigma, floor).
        Floors stop a perfectly still limb (MAD ~ 0) from rejecting normal jitter: 0.30 torso
        lengths (about 0.15 m) in 2D, 0.14 m in 3D.
    bone_tol / jump_*: a limb bone whose 3D length leaves +/-30% of the track median is blamed on
        its distal joint, but only if the violation starts or ends with a one-frame step larger
        than jump_2d torso lengths or jump_3d metres. Without the jump gate the rule removed a
        legitimate overhead reach in test clip 02 (foreshortened arm, slow drift into the pose).
    speed_limit_*: physiological upper bounds in m/s used for flagging only.
    min_island: kept runs shorter than this that sit between rejected/missing samples carry no
        motion information and are dropped.
    max_gap: longest masked gap (frames) bridged by the smoother; 8 frames = 0.27 s at 30 fps.
    sigma_meas_* / accel_*: Kalman measurement noise at visibility 1 and white-acceleration
        process noise. Measurement sigma is divided by max(visibility, min_vis_weight) so shaky
        samples are trusted less. Accel 40 torso-lengths/s^2 and 25 m/s^2 allow fast lifting
        moves yet suppress frame-to-frame jitter. Not optimised against ground truth.
    """
    vis_threshold: float = 0.5
    # L/R swap
    swap_ratio: float = 0.6          # swapped cost must be < ratio * keep cost
    swap_min_cost: float = 0.30      # torso lengths of mean displacement before a swap is considered
    swap_max_age: int = 8            # frames a previous position stays a valid reference
    # Hampel (centered rolling median)
    hampel_half: int = 5             # window = 2*half+1 frames
    hampel_sigma: float = 3.0
    hampel_floor_2d: float = 0.30    # torso lengths
    hampel_floor_3d: float = 0.14    # metres
    # bone-length constraint (3D world, relative to the track's median)
    bone_tol: float = 0.30
    jump_2d: float = 0.35            # torso lengths: step that marks the entry/exit of a violation as a glitch
    jump_3d: float = 0.15            # metres
    # physiological speed limits (m/s, world, hip-relative) used for flagging only
    speed_limit_wrist: float = 10.0
    speed_limit_elbow: float = 6.0
    speed_limit_leg: float = 8.0
    min_island: int = 3
    max_gap: int = 8                 # longest masked gap bridged by the smoother
    # RTS smoother
    sigma_meas_2d: float = 0.02      # torso lengths at visibility 1
    accel_2d: float = 40.0           # torso lengths / s^2 (process noise, white acceleration)
    sigma_meas_3d: float = 0.015     # metres
    accel_3d: float = 25.0           # m / s^2
    min_vis_weight: float = 0.35
    # inverted skeleton (crouched / occluded worker: the detector puts the hips above the shoulders)
    inv_peak: float = 160.0          # a run of frames reaching this trunk angle from vertical-up is inverted
    inv_ramp: float = 120.0          # contiguous frames above this join the run (deep bends stay below it)
    inv_gap_s: float = 1.0           # a run continues across missing frames shorter than this


@dataclass
class Result:
    df: pd.DataFrame                 # corrected landmarks (same schema + conf, corrected)
    flags: pd.DataFrame              # one row per (frame, landmark) problem
    events: list[dict] = field(default_factory=list)


def pivot(df: pd.DataFrame):
    """Long frame -> arrays. Returns frames, ts, img (T,33,3), vis (T,33), world (T,33,3), wvis (T,33)."""
    d = df.sort_values(["frame_idx", "landmark_id"])
    frames = d["frame_idx"].unique()
    T = len(frames)
    img = d[["img_x", "img_y", "img_z"]].to_numpy(np.float64).reshape(T, NL, 3)
    world = d[["world_x", "world_y", "world_z"]].to_numpy(np.float64).reshape(T, NL, 3)
    vis = d["img_visibility"].to_numpy(np.float64).reshape(T, NL)
    wvis = d["world_visibility"].to_numpy(np.float64).reshape(T, NL)
    ts = d.groupby("frame_idx")["timestamp_s"].first().to_numpy(np.float64)
    return frames, ts, img, vis, world, wvis


def unpivot(template: pd.DataFrame, img, world, vis, conf, corrected):
    d = template.sort_values(["frame_idx", "landmark_id"]).copy()
    d["img_x"] = img[..., 0].reshape(-1).astype(np.float32)
    d["img_y"] = img[..., 1].reshape(-1).astype(np.float32)
    d["img_z"] = img[..., 2].reshape(-1).astype(np.float32)
    d["world_x"] = world[..., 0].reshape(-1).astype(np.float32)
    d["world_y"] = world[..., 1].reshape(-1).astype(np.float32)
    d["world_z"] = world[..., 2].reshape(-1).astype(np.float32)
    d["img_visibility"] = vis.reshape(-1).astype(np.float32)
    d["conf"] = conf.reshape(-1).astype(np.float32)
    d["corrected"] = corrected.reshape(-1).astype(np.int8)
    return d.reset_index(drop=True)


def torso_len(img, aspect):
    """Median shoulder-mid to hip-mid distance in image height units (aspect corrected)."""
    p = img[..., :2] * np.array([aspect, 1.0])
    sh = (p[:, 11] + p[:, 12]) / 2
    hp = (p[:, 23] + p[:, 24]) / 2
    d = np.linalg.norm(sh - hp, axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else 0.3


def _bone_len(world, a, b):
    return np.linalg.norm(world[:, a] - world[:, b], axis=1)


def bone_deviation(world, valid):
    """{bone: relative deviation (T,)} vs the median over frames where both ends are valid."""
    out = {}
    for name, (a, b) in LIMB_BONES.items():
        L = _bone_len(world, a, b)
        ok = valid[:, a] & valid[:, b] & np.isfinite(L)
        if ok.sum() < 5:
            out[name] = np.full(len(L), np.nan)
            continue
        med = np.median(L[ok])
        dev = np.abs(L - med) / (med + 1e-9)
        dev[~ok] = np.nan
        out[name] = dev
    return out


def _rolling_median(x, half):
    """Centered nan-median over axis 0 with window 2*half+1. x: (T, ...)."""
    T = x.shape[0]
    pad = np.full((half,) + x.shape[1:], np.nan)
    xp = np.concatenate([pad, x, pad], axis=0)
    win = np.lib.stride_tricks.sliding_window_view(xp, 2 * half + 1, axis=0)  # (T, ..., W)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(win, axis=-1), win


def detect_inverted(img, valid, aspect, ts, p: Params):
    """Frames whose skeleton is upside down: shoulder midpoint far below the hip midpoint.

    The trunk angle from vertical-up in the image (aspect corrected) is 0 when upright, about 90
    when bent horizontally and 180 when the shoulders are straight below the hips. Real work
    postures, even deep stoops, stay under about 120; a detector that mistakes a crouched or
    partly hidden worker reads 165-180 for seconds. A run of consecutive frames (across short
    missing stretches) that reaches inv_peak is inverted as a whole, including the ramp frames
    above inv_ramp next to the peak; runs that only reach 120-160 are legitimate deep bends.
    """
    T = len(ts)
    out = np.zeros(T, bool)
    torso = valid[:, [11, 12, 23, 24]].all(axis=1)
    if not torso.any():
        return out
    sh = img[:, [11, 12], :2].mean(axis=1)
    hp = img[:, [23, 24], :2].mean(axis=1)
    d = (sh - hp) * np.array([aspect, 1.0])
    ang = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))
    ang = np.where(torso & (np.hypot(d[:, 0], d[:, 1]) > 1e-4), ang, np.nan)
    idx = np.nonzero(np.isfinite(ang))[0]
    run: list[int] = []

    def close():
        if run and np.nanmax(ang[run]) >= p.inv_peak:
            out[run] = True
        run.clear()

    for t in idx:
        if run and ts[t] - ts[run[-1]] > p.inv_gap_s:
            close()
        if ang[t] > p.inv_ramp:
            run.append(t)
        else:
            close()
    close()
    return out


def detect_swaps(img, valid, aspect, tl, p: Params):
    """Per-group continuity matching. FLAG ONLY: arrays are not modified.

    Returns a list of (frame_index, group) where the swapped labelling fits the recent valid
    positions much better than the current one.
    """
    T = img.shape[0]
    scale = np.array([aspect, 1.0]) / tl
    swaps = []
    last_pos = np.full((NL, 2), np.nan)
    last_t = np.full(NL, -10**6)
    for t in range(T):
        pos2 = img[t, :, :2] * scale
        for g, pairs in SWAP_GROUPS.items():
            keep, swap, n = 0.0, 0.0, 0
            for a, b in pairs:
                if not (valid[t, a] and valid[t, b]):
                    continue
                if t - last_t[a] > p.swap_max_age or t - last_t[b] > p.swap_max_age:
                    continue
                if not (np.isfinite(last_pos[a]).all() and np.isfinite(last_pos[b]).all()):
                    continue
                keep += np.linalg.norm(pos2[a] - last_pos[a]) + np.linalg.norm(pos2[b] - last_pos[b])
                swap += np.linalg.norm(pos2[a] - last_pos[b]) + np.linalg.norm(pos2[b] - last_pos[a])
                n += 2
            if n >= 2 and keep / n > p.swap_min_cost and swap < p.swap_ratio * keep:
                swaps.append((t, g))
        ok = valid[t]
        last_pos[ok] = pos2[ok]
        last_t[ok] = t
    return swaps


def detect_outliers(img, world, valid, aspect, tl, p: Params):
    """Boolean (T,33) masks: hampel, bone. Plus the bone deviation dict."""
    T = img.shape[0]
    p2 = img[..., :2] * np.array([aspect, 1.0]) / tl
    p2 = np.where(valid[..., None], p2, np.nan)
    pw = np.where(valid[..., None], world, np.nan)
    hamp = np.zeros((T, NL), bool)
    for arr, floor in ((p2, p.hampel_floor_2d), (pw, p.hampel_floor_3d)):
        med, win = _rolling_median(arr, p.hampel_half)
        dev = np.linalg.norm(arr - med, axis=-1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mad = np.nanmedian(np.abs(win - med[..., None]), axis=-1) * 1.4826
        s = np.linalg.norm(mad, axis=-1)
        thr = np.maximum(p.hampel_sigma * s, floor)
        hamp |= np.nan_to_num(dev, nan=0.0) > thr
    # bone-length constraint on 3D world coords
    bone = np.zeros((T, NL), bool)
    devs = bone_deviation(world, valid & ~hamp)
    ok_pt = valid & ~hamp

    def step(t1, t2, lm):
        d2 = np.linalg.norm(p2[t1, lm] - p2[t2, lm])
        d3 = np.linalg.norm(pw[t1, lm] - pw[t2, lm])
        return d2 > p.jump_2d or d3 > p.jump_3d

    for name, (a, b) in LIMB_BONES.items():
        bad = np.nan_to_num(devs[name], nan=0.0) > p.bone_tol
        t = 0
        while t < T:
            if not bad[t]:
                t += 1
                continue
            s0 = t
            while t < T and bad[t]:
                t += 1
            e0 = t - 1
            # a real glitch enters/leaves the violation with a jump; a slow drift into an extreme
            # posture (overhead reach, foreshortened arm) does not
            prev = next((u for u in range(s0 - 1, max(s0 - 4, -1), -1) if ok_pt[u, b] and not bad[u]), None)
            nxt = next((u for u in range(e0 + 1, min(e0 + 4, T)) if ok_pt[u, b] and not bad[u]), None)
            jump = (prev is not None and step(prev, s0, b)) or (nxt is not None and step(e0, nxt, b))
            if jump:
                bone[s0:t, b] = True
                for dep in DEPENDENTS.get(b, []):
                    bone[s0:t, dep] = True
    return hamp, bone, devs


def rts_smooth(y, var, dt, accel, max_gap, v0var=4.0):
    """Constant-velocity RTS smoother, vectorised over trailing axes.

    y: (T, N) measurements (NaN = missing), var: (T, N) measurement variance,
    dt: (T,) step (dt[0] unused), accel: white-acceleration std.
    Returns (smoothed (T,N), bridged mask (T,N): True where no measurement but a value was output).
    """
    T, N = y.shape
    xs = np.zeros((T, N, 2)); Ps = np.zeros((T, N, 3))   # P stored as (p00, p01, p11)
    xp = np.zeros((T, N, 2)); Pp = np.zeros((T, N, 3))
    miss_run = np.zeros(N, int)
    runlen = np.zeros((T, N), int)
    rflag = np.zeros((T, N), bool)
    x = np.zeros((N, 2)); P = np.zeros((N, 3))
    started = np.zeros(N, bool)
    q = accel ** 2
    for t in range(T):
        h = dt[t] if t > 0 else 0.0
        # predict
        if t == 0:
            xpred = x.copy(); Ppred = P.copy()
        else:
            xpred = np.stack([x[:, 0] + h * x[:, 1], x[:, 1]], axis=1)
            p00 = P[:, 0] + 2 * h * P[:, 1] + h * h * P[:, 2] + q * h ** 4 / 4
            p01 = P[:, 1] + h * P[:, 2] + q * h ** 3 / 2
            p11 = P[:, 2] + q * h * h
            Ppred = np.stack([p00, p01, p11], axis=1)
        xp[t], Pp[t] = xpred, Ppred
        z = y[t]
        has = np.isfinite(z)
        # (re)start filters that have no state or were lost for too long
        miss_run = np.where(has, 0, miss_run + 1)
        restart = has & (~started | (runlen[t - 1] > max_gap if t > 0 else ~started))
        rflag[t] = restart
        started |= has
        xpred[restart] = np.stack([z[restart], np.zeros(restart.sum())], axis=1)
        Ppred[restart] = np.array([1e-3, 0.0, v0var])
        xp[t], Pp[t] = xpred, Ppred
        R = np.where(has, var[t], 1.0)
        S = Ppred[:, 0] + R
        K0 = Ppred[:, 0] / S; K1 = Ppred[:, 1] / S
        innov = np.where(has, z - xpred[:, 0], 0.0)
        xn = np.stack([xpred[:, 0] + K0 * innov, xpred[:, 1] + K1 * innov], axis=1)
        pn00 = (1 - K0) * Ppred[:, 0]; pn01 = (1 - K0) * Ppred[:, 1]; pn11 = Ppred[:, 2] - K1 * Ppred[:, 1]
        xn = np.where(has[:, None], xn, xpred)
        Pn = np.where(has[:, None], np.stack([pn00, pn01, pn11], axis=1), Ppred)
        x, P = xn, Pn
        xs[t], Ps[t] = x, P
        runlen[t] = miss_run
    # RTS backward pass
    xsm = xs.copy()
    for t in range(T - 2, -1, -1):
        h = dt[t + 1]
        P_f = Ps[t]; Pn = Pp[t + 1]
        # C = P_f F^T Pn^-1 ; F=[[1,h],[0,1]]
        # P_f F^T = [[p00+h p01, p01],[p01+h p11, p11]]
        a00 = P_f[:, 0] + h * P_f[:, 1]; a01 = P_f[:, 1]
        a10 = P_f[:, 1] + h * P_f[:, 2]; a11 = P_f[:, 2]
        det = Pn[:, 0] * Pn[:, 2] - Pn[:, 1] ** 2 + 1e-18
        i00 = Pn[:, 2] / det; i01 = -Pn[:, 1] / det; i11 = Pn[:, 0] / det
        c00 = a00 * i00 + a01 * i01; c01 = a00 * i01 + a01 * i11
        c10 = a10 * i00 + a11 * i01; c11 = a10 * i01 + a11 * i11
        z0 = rflag[t + 1]  # filter restarted at t+1: nothing to smooth back
        c00 = np.where(z0, 0, c00); c01 = np.where(z0, 0, c01); c10 = np.where(z0, 0, c10); c11 = np.where(z0, 0, c11)
        d0 = xsm[t + 1, :, 0] - xp[t + 1, :, 0]; d1 = xsm[t + 1, :, 1] - xp[t + 1, :, 1]
        xsm[t, :, 0] = xs[t, :, 0] + c00 * d0 + c01 * d1
        xsm[t, :, 1] = xs[t, :, 1] + c10 * d0 + c11 * d1
    out = xsm[..., 0].copy()
    # gaps longer than max_gap stay missing; leading/trailing too
    miss = ~np.isfinite(y)
    gap = np.zeros((T, N), int)
    # length of the full missing run each sample belongs to
    for n in range(N):
        t = 0
        while t < T:
            if miss[t, n]:
                s = t
                while t < T and miss[t, n]:
                    t += 1
                if t - s > max_gap or s == 0 or t == T:
                    out[s:t, n] = np.nan
            else:
                t += 1
    bridged = miss & np.isfinite(out)
    # never extrapolate across a gap: bridged samples are the line between the smoothed neighbours
    for n in range(N):
        b = bridged[:, n]
        if not b.any():
            continue
        good = np.isfinite(out[:, n]) & ~b
        idx = np.arange(T)
        out[b, n] = np.interp(idx[b], idx[good], out[good, n])
    return out, bridged


def apply_plausibility(df: pd.DataFrame, aspect: float, p: Params | None = None, smooth: bool = True) -> Result:
    p = p or Params()
    frames, ts, img, vis, world, wvis = pivot(df)
    T = len(frames)
    img = img.copy(); world = world.copy(); vis = vis.copy(); wvis = wvis.copy()
    valid = np.isfinite(img[..., 0]) & np.isfinite(img[..., 1]) & (vis >= p.vis_threshold)
    tl = torso_len(np.where(valid[..., None], img, np.nan), aspect)

    flag_rows = []
    def flag(t, lm, kind, **kw):
        flag_rows.append({"frame_idx": int(frames[t]), "landmark_id": int(lm), "kind": kind, **kw})

    # 0. upside-down skeletons are not measurements: the whole frame becomes a gap (not scored)
    inverted = detect_inverted(img, valid, aspect, ts, p)
    for t in np.nonzero(inverted)[0]:
        for lm in (11, 12, 23, 24):
            flag(t, lm, "inverted")
    valid = valid & ~inverted[:, None]

    # 1. L/R swaps (flag only; the data is left as the detector produced it)
    swaps = detect_swaps(img, valid, aspect, tl, p)
    for t, g in swaps:
        for a, b in SWAP_GROUPS[g]:
            flag(t, a, "lr_swap"); flag(t, b, "lr_swap")

    # 2. outliers
    hamp, bone, devs = detect_outliers(img, world, valid, aspect, tl, p)
    # a rejected wrist/ankle takes its hand/foot landmarks with it
    for lm, deps in DEPENDENTS.items():
        if lm in (15, 16, 27, 28):
            for d in deps:
                hamp[:, d] |= hamp[:, lm]
    reject = (hamp | bone) & valid
    for t, lm in zip(*np.nonzero(reject)):
        flag(t, lm, "outlier" if hamp[t, lm] else "bone_length")
    kept = valid & ~reject
    # a distal joint with an invalid proximal joint is unsupported (wrist without elbow, ankle without knee)
    for prox, dist in ((13, 15), (14, 16), (25, 27), (26, 28)):
        uns = kept[:, dist] & ~kept[:, prox]
        for t in np.nonzero(uns)[0]:
            flag(t, dist, "unsupported")
        for d in [dist] + DEPENDENTS.get(dist, []):
            kept[:, d] &= ~uns
            reject[:, d] |= uns & valid[:, d]
    # isolated islands (<3 kept frames between gaps) carry no usable motion information
    for lm in range(NL):
        col = kept[:, lm]
        t = 0
        while t < T:
            if col[t]:
                s0 = t
                while t < T and col[t]:
                    t += 1
                if t - s0 < p.min_island and (s0 > 0 or t < T) and (reject[s0:t, lm].sum() == 0):
                    # only drop islands bounded by rejected/invalid samples on both sides
                    kept[s0:t, lm] = False
                    reject[s0:t, lm] = True
                    for tt in range(s0, t):
                        flag(tt, lm, "isolated")
            else:
                t += 1

    # 3. impossible-speed flags on the kept samples (flag only)
    dt = np.diff(ts, prepend=ts[0]); dt[0] = 1.0
    for lm, lim in ((15, p.speed_limit_wrist), (16, p.speed_limit_wrist), (13, p.speed_limit_elbow),
                    (14, p.speed_limit_elbow), (27, p.speed_limit_leg), (28, p.speed_limit_leg)):
        w = np.where(kept[:, lm, None], world[:, lm], np.nan)
        sp = np.linalg.norm(np.diff(w, axis=0, prepend=np.nan), axis=1) / np.maximum(dt, 1e-3)
        for t in np.nonzero(np.nan_to_num(sp) > lim)[0]:
            flag(t, lm, "impossible_speed", speed=float(sp[t]))

    # 4. smoothing / gap bridging
    out_img = np.where(kept[..., None], img, np.nan)
    out_world = np.where(kept[..., None], world, np.nan)
    conf = np.where(kept, np.clip(vis, 0, 1), 0.0)
    bridged = np.zeros((T, NL), bool)
    if smooth:
        w_ = np.maximum(vis, p.min_vis_weight)
        # 2D in torso units (aspect corrected) so isotropic noise; z follows x/y noise model
        sc = np.array([aspect, 1.0, aspect]) / tl
        y2 = (out_img * sc).reshape(T, NL * 3)
        v2 = np.repeat(((p.sigma_meas_2d / w_) ** 2)[..., None], 3, axis=-1).reshape(T, NL * 3)
        s2, br2 = rts_smooth(y2, v2, dt, p.accel_2d, p.max_gap)
        out_img = (s2.reshape(T, NL, 3)) / sc
        y3 = out_world.reshape(T, NL * 3)
        v3 = np.repeat(((p.sigma_meas_3d / np.maximum(wvis, p.min_vis_weight)) ** 2)[..., None], 3, axis=-1).reshape(T, NL * 3)
        s3, br3 = rts_smooth(y3, v3, dt, p.accel_3d, p.max_gap, v0var=1.0)
        out_world = s3.reshape(T, NL, 3)
        bridged = br2.reshape(T, NL, 3)[..., 0]
        conf = np.where(bridged, 0.4 * np.clip(vis, 0.3, 1), conf)
        # NaN where the smoother left a hole
        hole = ~np.isfinite(out_img[..., 0])
        conf = np.where(hole, 0.0, conf)
    still_nan = ~np.isfinite(out_img[..., 0])
    corrected = (reject | bridged) | still_nan & valid
    for t, lm in zip(*np.nonzero(bridged)):
        flag(t, lm, "bridged")
    vis_out = np.where(still_nan, 0.0, np.where(bridged, 0.5, vis))
    res_df = unpivot(df, out_img, out_world, vis_out, conf, corrected)
    flags = pd.DataFrame(flag_rows, columns=["frame_idx", "landmark_id", "kind", "speed"])
    events = build_events(flags, frames, ts, tl, aspect, img, world)
    return Result(res_df, flags, events)


NAMES = {i: n for i, n in enumerate([
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index"])}

KIND_TEXT = {
    "lr_swap": "left and right {part} may be swapped, not corrected",
    "outlier": "{side} {part} jumped to an implausible position for {n} frame(s), corrected",
    "bone_length": "{side} {part} moved to an anatomically impossible position for {n} frame(s), corrected",
    "unsupported": "{side} {part} tracking was unreliable for {n} frame(s), dropped",
    "isolated": "{side} {part} tracking was unreliable for {n} frame(s), dropped",
    "impossible_speed": "{side} {part} moved faster than a person can, not corrected",
    "inverted": "the skeleton was upside down (shoulders below the hips) for {n} frame(s), not scored",
}


UNCORRECTED = ("impossible_speed", "lr_swap")


def build_events(flags, frames, ts, tl, aspect, img, world, bridge_kinds=("bridged",)):
    """Merge per-landmark flags into events: (side, part, kind) runs of consecutive frames."""
    if flags.empty:
        return []
    f = flags[~flags.kind.isin(bridge_kinds)].copy()
    if f.empty:
        return []
    f["side"] = f.landmark_id.map(lambda i: PART_OF[i][0])
    f["part"] = f.landmark_id.map(lambda i: PART_OF[i][1])
    whole = f.kind == "inverted"  # a whole-body problem, one event whatever landmark carried the flag
    f.loc[whole, "side"] = "center"
    f.loc[whole, "part"] = "body"
    idx_of = {int(fr): i for i, fr in enumerate(frames)}
    events = []
    for (side, part, kind), g in f.groupby(["side", "part", "kind"]):
        fr = sorted(g.frame_idx.unique())
        runs, s, prev = [], fr[0], fr[0]
        for x in fr[1:]:
            if x - prev > 2:
                runs.append((s, prev)); s = x
            prev = x
        runs.append((s, prev))
        for a, b in runs:
            ia, ib = idx_of[a], idx_of[b]
            sub = g[(g.frame_idx >= a) & (g.frame_idx <= b)]
            events.append({
                "start_frame": int(a), "end_frame": int(b),
                "t_start": round(float(ts[ia]), 3), "t_end": round(float(ts[ib]), 3),
                "part": f"{side}_{part}" if side != "center" else part,
                "kind": kind,
                "severity": "warn" if kind in SEVERE else "info",
                "corrected": kind not in UNCORRECTED,
                "landmarks": sorted({NAMES[i] for i in sub.landmark_id.unique()}),
                "reason": " ".join(KIND_TEXT[kind].format(side="" if side == "center" else side, part=part, n=b - a + 1).split()),
            })
    events.sort(key=lambda e: e["start_frame"])
    return events


SEVERE = ("outlier", "bone_length", "lr_swap", "impossible_speed", "inverted")


def suspicious_frames_json(res: Result, fps: float, frames_total: int, params: Params | None = None) -> dict:
    """suspicious.json (version 1): events the platform can show as 'check these frames'.

    severity "warn" = a landmark jumped / was swapped / moved impossibly fast (corrected unless
    corrected=false); "info" = tracking was weak or lost for a stretch.
    frames: sparse [frame_idx, confidence 0..100, flag bitmask] for frames with any flag
    (bit0 corrected landmark, bit1 L/R swap, bit2 weak tracking, bit3 uncorrected speed,
    bit4 upside-down skeleton dropped).
    """
    p = params or Params()
    evs = res.events
    df = res.df
    conf = (df[df.landmark_id.isin([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])]
            .groupby("frame_idx")["conf"].mean())
    bits: dict[int, int] = {}
    for r in res.flags.itertuples():
        b = {"outlier": 1, "bone_length": 1, "lr_swap": 2, "isolated": 4, "unsupported": 4,
             "impossible_speed": 8, "inverted": 16}.get(r.kind, 0)
        bits[r.frame_idx] = bits.get(r.frame_idx, 0) | b
    frames = [[int(f), int(round(100 * float(conf.get(f, 0.0)))), int(b)] for f, b in sorted(bits.items()) if b]
    warn_frames = {f for e in evs if e["severity"] == "warn" for f in range(e["start_frame"], e["end_frame"] + 1)}
    return {
        "version": 1, "fps": fps, "frames_total": frames_total,
        "method": {"name": "plausibility-v1", "bone_tol": p.bone_tol, "hampel_half": p.hampel_half,
                   "hampel_sigma": p.hampel_sigma, "smoother": "rts-cv", "swap_correction": False},
        "frame_cols": ["frame_idx", "confidence", "flags"],
        "frames": frames,
        "events": evs,
        "summary": {"warn_events": sum(1 for e in evs if e["severity"] == "warn"),
                    "info_events": sum(1 for e in evs if e["severity"] == "info"),
                    "warn_frames": len(warn_frames)},
    }
