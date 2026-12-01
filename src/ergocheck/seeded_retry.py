"""Lifter-seeded pose retry (J12): verify retry candidates against a prediction made from the surrounding good frames.

J9's retry (retry.py) re-detects the subject's missing / upside-down frames on rotated crops, and takes the first
candidate that passes shape gates. Those frames are recovered but measured poorly (trunk bias +14 deg), because a gate on
the shape of one skeleton cannot tell a real crouch from a mangled detection. Here every rotation's candidate is kept and
judged against what the rest of the clip says about that moment:

* PREDICTION. From the good frames bracketing the gap (at most MAX_GAP_S away) the learned 2D-to-3D lifter (J6) gives the
  3D trunk inclination from vertical and its per-bone uncertainty. The motion model across the gap: the inclination is
  interpolated between the two edges and may drift from that by the clip's own 95th-percentile trunk angular speed times
  the time to the nearest edge. The hip centre in the image is interpolated the same way (clip's own hip speed).
* VERIFY. A candidate is accepted only if its own lifted trunk inclination is within the combined tolerance (edge
  uncertainty, the candidate's lifter uncertainty, motion allowance, a floor) of the prediction AND its hip centre is
  within the hip tolerance. Among the verified rotations the one most consistent with the prediction wins.
* PREDICT (optional, `predict=True`). Gap frames with no verified candidate are filled by interpolating the bracketing
  good skeletons (both sides needed). They carry `predicted=True` in the landmark table and low visibility; the scores of
  such frames are re-labelled `interpolated=True, predicted=True` by `mark_predicted`: never counted as measured.

The expensive part (detector calls on every rotation of every gap frame) is separated from the cheap part (verification),
so thresholds can be tuned on cached candidates.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck import retry as R

logger = logging.getLogger(__name__)

MAX_GAP_S = 3.0  # prediction needs a good frame at most this far away
TOL_SCALE = 1.0  # multiplier on every tolerance (the single knob tuned on the tuning suite)
INCL_FLOOR_DEG = 15.0  # lifter / pose noise floor on the 3D trunk inclination
RATE_FLOOR_DEG_S = 30.0  # angular speed allowed even in a clip with no fast moves
HIP_FLOOR = 0.6  # hip-centre tolerance floor, in median torso lengths
HIP_SPEED_FLOOR = 1.0  # torso lengths per second allowed
PRED_VIS = 0.6  # visibility of filled (predicted) landmarks: above the 0.5 gate so the engine reads them, flagged separately
PRED_MAX_GAP_S = 2.0  # predicted fill only for gaps this short, bracketed on both sides
LIFT_CHUNK_PAD = 0


@dataclass
class SeedStats:
    bad: int = 0
    candidates: int = 0  # frames with at least one gate-passing candidate
    verified: int = 0
    rejected: int = 0  # had candidates, none consistent with the prediction
    no_prediction: int = 0  # candidates but no good frame within MAX_GAP_S: kept as J9 would (first / best)
    predicted: int = 0
    by_rotation: dict = field(default_factory=dict)
    calls: int = 0
    collect_s: float = 0.0
    select_s: float = 0.0


def trunk_inclination(world: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lifter world landmarks (T,33,3) in MediaPipe world axes (y down) -> trunk inclination from vertical (deg, T) and
    its 1-sigma (deg) from the lifter's confidence of the trunk joints (conf 1 -> sigma 15, conf 0 -> sigma 60)."""
    sh = 0.5 * (world[:, 11] + world[:, 12])
    hp = 0.5 * (world[:, 23] + world[:, 24])
    v = sh - hp
    n = np.linalg.norm(v, axis=-1)
    with np.errstate(all="ignore"):
        incl = np.degrees(np.arccos(np.clip(-v[:, 1] / n, -1, 1)))
    c = np.minimum(conf[:, [11, 12, 23, 24]].min(axis=1), 1.0)
    sigma = 60.0 - 45.0 * np.clip(c, 0, 1)
    return incl, sigma


def _lift(img: np.ndarray, aspect: float):
    """Lift a (T,33,4) image-landmark array (NaN = missing). Returns inclination (T,), sigma deg (T,), hip centre (T,2)."""
    from ergocheck.lift.api import lift_world

    vis = np.nan_to_num(img[..., 3])
    wr = np.full((len(img), 33, 3), np.nan)  # no MediaPipe world: nominal torso scale (only the angle is used)
    world, conf = lift_world(img[..., :2], vis, wr, aspect, return_conf=True)
    incl, sigma = trunk_inclination(world, conf)
    return incl, sigma


def _hip_xy(img: np.ndarray, aspect: float) -> np.ndarray:
    return 0.5 * (img[:, 23, :2] + img[:, 24, :2]) * np.array([aspect, 1.0])


def _rate(values: np.ndarray, ts: np.ndarray, ok: np.ndarray, floor: float) -> float:
    """95th percentile of |d value / dt| over consecutive good frames (<= 0.5 s apart), at least `floor`."""
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return floor
    dt = np.diff(ts[idx])
    dv = np.abs(np.diff(values[idx], axis=0))
    if dv.ndim > 1:
        dv = np.hypot(dv[:, 0], dv[:, 1])
    m = (dt > 0) & (dt <= 0.5) & np.isfinite(dv)
    if m.sum() < 3:
        return floor
    return float(max(floor, np.percentile(dv[m] / dt[m], 95)))


def _bracket(good_idx: np.ndarray, ts: np.ndarray, t: int):
    """Indices (a, b) of the nearest good frames before / after t within MAX_GAP_S (None when absent)."""
    n = int(good_idx.searchsorted(t))
    a = int(good_idx[n - 1]) if n > 0 and ts[t] - ts[good_idx[n - 1]] <= MAX_GAP_S else None
    b = int(good_idx[n]) if n < len(good_idx) and ts[good_idx[n]] - ts[t] <= MAX_GAP_S else None
    return a, b


def _interp(t: int, a, b, ts, vals):
    """Value at t from bracketing frames (linear), or the one available. vals (T,...)."""
    if a is not None and b is not None:
        w = (ts[t] - ts[a]) / max(ts[b] - ts[a], 1e-9)
        return (1 - w) * vals[a] + w * vals[b]
    return vals[a if a is not None else b]


def select(img: np.ndarray, world: np.ndarray, ts: np.ndarray, bad: np.ndarray, cands: dict, aspect: float,
           torso_med: float, tol_scale: float | None = None, diag: list | None = None):
    """Choose per bad frame the candidate consistent with the prediction, or none.

    img (T,33,4) / world (T,33,4) are the base arrays (not modified); cands maps frame row -> list of
    (rot, img33x4, world33x4) already mapped to frame coordinates. Returns (chosen {t: (img, world, rot)}, SeedStats
    fields filled for the selection, diag rows appended to `diag`)."""
    tol_scale = TOL_SCALE if tol_scale is None else tol_scale
    st = SeedStats(bad=int(bad.sum()))
    good = R._good(img, bad)
    gi = np.flatnonzero(good)
    base = img.copy()
    base[~good] = np.nan
    chosen: dict[int, tuple] = {}
    if not len(gi) or not cands:
        return chosen, st
    incl0, sig0 = _lift(base, aspect)
    hip0 = _hip_xy(base, aspect)
    rate = _rate(incl0, ts, good & np.isfinite(incl0), RATE_FLOOR_DEG_S)
    hip_rate = _rate(hip0, ts, good, HIP_SPEED_FLOOR * max(torso_med, 1e-3)) / max(torso_med, 1e-3) \
        if torso_med > 0 else HIP_SPEED_FLOOR
    rots = sorted({c[0] for cs in cands.values() for c in cs})
    lifted = {}
    for rot in rots:
        seq = base.copy()
        for t, cs in cands.items():
            for c in cs:
                if c[0] == rot:
                    seq[t] = c[1]
        lifted[rot] = _lift(seq, aspect) + (_hip_xy(seq, aspect),)
    for t, cs in cands.items():
        st.candidates += 1
        a, b = _bracket(gi, ts, t)
        if a is None and b is None:
            st.no_prediction += 1
            continue  # nothing to verify against: the frame stays lost (J9 would take it; this mode is the strict one)
        dt_edge = min(ts[t] - ts[a] if a is not None else 9e9, ts[b] - ts[t] if b is not None else 9e9)
        edges = [x for x in (a, b) if x is not None and np.isfinite(incl0[x])]
        if not edges:
            st.no_prediction += 1
            continue
        incl_pred = _interp(t, a if a in edges else None, b if b in edges else None, ts, incl0)
        sig_edge = float(np.max(sig0[edges]))
        hip_pred = _interp(t, a, b, ts, hip0)
        best = None
        for rot, cimg, cworld in cs:
            incl_c, sig_c, hip_c = lifted[rot][0][t], lifted[rot][1][t], lifted[rot][2][t]
            if not np.isfinite(incl_c):
                continue
            tol_i = tol_scale * np.sqrt(INCL_FLOOR_DEG ** 2 + sig_edge ** 2 + sig_c ** 2 + (rate * dt_edge) ** 2)
            tol_h = tol_scale * torso_med * (HIP_FLOOR + hip_rate * dt_edge)
            zi = abs(incl_c - incl_pred) / tol_i
            zh = float(np.hypot(*(hip_c - hip_pred))) / max(tol_h, 1e-6)
            z = max(zi, zh)
            if diag is not None:
                diag.append({"t": int(t), "rot": rot, "incl": float(incl_c), "pred": float(incl_pred), "tol_i": float(tol_i),
                             "zi": float(zi), "zh": float(zh), "dt": float(dt_edge)})
            if z <= 1.0 and (best is None or z < best[0]):
                best = (z, rot, cimg, cworld)
        if best is None:
            st.rejected += 1
            continue
        _, rot, cimg, cworld = best
        chosen[t] = (cimg, cworld, rot)
        st.verified += 1
        st.by_rotation[rot] = st.by_rotation.get(rot, 0) + 1
    return chosen, st


def predicted_fill(img: np.ndarray, world: np.ndarray, ts: np.ndarray, bad: np.ndarray, filled: np.ndarray):
    """Interpolate the bracketing good skeletons into bad frames that are still empty (not in `filled`), for gaps
    bracketed on both sides and at most PRED_MAX_GAP_S long. Returns (frame rows, img (n,33,4), world (n,33,4))."""
    good = R._good(img, bad | filled)
    gi = np.flatnonzero(good)
    rows, oi, ow = [], [], []
    for t in np.flatnonzero(bad & ~filled):
        n = int(gi.searchsorted(t))
        if n == 0 or n >= len(gi):
            continue
        a, b = int(gi[n - 1]), int(gi[n])
        if ts[b] - ts[a] > PRED_MAX_GAP_S:
            continue
        w = (ts[t] - ts[a]) / max(ts[b] - ts[a], 1e-9)
        ii = (1 - w) * img[a] + w * img[b]
        ww = (1 - w) * world[a] + w * world[b]
        ii[:, 3] = np.minimum(ii[:, 3], PRED_VIS)
        ww[:, 3] = np.minimum(ww[:, 3], PRED_VIS)
        rows.append(int(t)); oi.append(ii); ow.append(ww)
    return rows, oi, ow


def collect_candidates(df: pd.DataFrame, path: Path, meta, model_path: Path | None = None, rotations=R.ROTATIONS):
    """The detector half of the retry: every rotation of every bad frame, gate-passing candidates in frame coordinates.
    Returns (cands {row t: [(rot, img, world)]}, SeedStats with bad / calls / collect_s)."""
    import mediapipe as mp

    from ergocheck.ingest import iter_frames
    from ergocheck.pose import _default_model_path

    t0 = time.time()
    st = SeedStats()
    frames, ts, img, world = R.arrays_from_df(df)
    aspect = meta.aspect
    W, H = int(meta.width), int(meta.height)
    missing, inv = R.find_bad(img, ts, aspect)
    bad = missing | inv
    st.bad = int(bad.sum())
    cands: dict[int, list] = {}
    if not bad.any():
        return cands, st
    boxes = R.expected_boxes(img, ts, bad, W, H)
    good = R._good(img, bad)
    bone_med = np.nanmedian(R.bone_lengths(img, aspect)[good], axis=0) if good.any() else None
    sh = img[:, [11, 12], :2].mean(axis=1)
    hp = img[:, [23, 24], :2].mean(axis=1)
    tor = np.hypot((sh[:, 0] - hp[:, 0]) * aspect, sh[:, 1] - hp[:, 1])
    torso_med = float(np.nanmedian(tor[good])) if good.any() else 0.0
    todo = {int(frames[t]): t for t in boxes}
    if not todo:
        return cands, st
    vision = mp.tasks.vision
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path or _default_model_path())),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3))
    last = max(todo)
    try:
        for fi, (frame, _ts) in enumerate(iter_frames(path, meta)):
            if fi in todo:
                t = todo[fi]
                box = boxes[t]
                crop, geo = R._crop_square(frame, box)
                if crop is not None:
                    for rot in rotations:
                        st.calls += 1
                        for cimg, cworld in R._detect_candidates(pose, mp, crop, rot):
                            g = R.gate(cimg, box, geo, W, H, torso_med, aspect, bone_med)
                            if g is not None:
                                cands.setdefault(t, []).append((rot, g[0], cworld))
            if fi >= last:
                break
    finally:
        pose.close()
    st.collect_s = time.time() - t0
    return cands, st


def apply_selection(df: pd.DataFrame, cands: dict, meta, predict: bool = False,
                    tol_scale: float | None = None, diag: list | None = None):
    """Verification half: choose candidates, optionally fill predicted frames, return (landmark table, SeedStats)."""
    t0 = time.time()
    frames, ts, img, world = R.arrays_from_df(df)
    aspect = meta.aspect
    missing, inv = R.find_bad(img, ts, aspect)
    bad = missing | inv
    good = R._good(img, bad)
    sh = img[:, [11, 12], :2].mean(axis=1)
    hp = img[:, [23, 24], :2].mean(axis=1)
    tor = np.hypot((sh[:, 0] - hp[:, 0]) * aspect, sh[:, 1] - hp[:, 1])
    torso_med = float(np.nanmedian(tor[good])) if good.any() else 0.0
    chosen, st = select(img, world, ts, bad, cands, aspect, torso_med, tol_scale, diag)
    st.bad = int(bad.sum())
    out_img, out_world = img.copy(), world.copy()
    for t, (cimg, cworld, rot) in chosen.items():
        ci, cw = cimg.copy(), cworld.copy()
        ci[:, 3] *= R.RETRY_VIS_SCALE
        cw[:, 3] *= R.RETRY_VIS_SCALE
        out_img[t], out_world[t] = ci, cw
    pred_rows = np.zeros(len(frames), bool)
    if predict:
        filled = np.zeros(len(frames), bool)
        filled[list(chosen)] = True
        rows, oi, ow = predicted_fill(img, world, ts, bad, filled)
        for t, ii, ww in zip(rows, oi, ow):
            out_img[t], out_world[t] = ii, ww
            pred_rows[t] = True
        st.predicted = len(rows)
    out = df.sort_values(["frame_idx", "landmark_id"]).copy()
    for j, c in enumerate(("img_x", "img_y", "img_z", "img_visibility")):
        out[c] = out_img[:, :, j].reshape(-1).astype(out[c].dtype)
    for j, c in enumerate(("world_x", "world_y", "world_z", "world_visibility")):
        out[c] = out_world[:, :, j].reshape(-1).astype(out[c].dtype)
    if predict:
        out["predicted"] = np.repeat(pred_rows, R.NL)
    st.select_s = time.time() - t0
    logger.info("Seeded retry: %d bad frames, %d with candidates, %d verified %s, %d rejected, %d predicted (%.1fs)",
                st.bad, st.candidates, st.verified, st.by_rotation, st.rejected, st.predicted, st.select_s)
    return out.reset_index(drop=True), st


def augment_landmarks_seeded(df: pd.DataFrame, path: Path, meta, model_path: Path | None = None,
                             predict: bool = False):
    """Engine entry (pose.py): collect candidates on every rotation, verify against the prediction, optionally fill."""
    cands, c = collect_candidates(df, path, meta, model_path)
    out, st = apply_selection(df, cands, meta, predict)
    st.calls, st.collect_s = c.calls, c.collect_s
    return out, st


def predicted_frame_ids(landmarks: pd.DataFrame) -> set[int]:
    if "predicted" not in landmarks.columns:
        return set()
    return set(landmarks.loc[landmarks["predicted"].astype(bool), "frame_idx"].astype(int))


def mark_predicted(scores: pd.DataFrame, landmarks: pd.DataFrame) -> pd.DataFrame:
    """Re-label the score rows of predicted frames: `predicted=True` and `interpolated=True` (never counted as measured).
    Adds the `predicted` column (all False) when the landmark table has none, so the schema is stable behind the flag."""
    pf = predicted_frame_ids(landmarks)
    if not pf or scores.empty:
        if "predicted" in landmarks.columns:
            scores = scores.copy()
            scores["predicted"] = False
        return scores
    scores = scores.copy()
    m = scores["frame_idx"].astype(int).isin(pf)
    scores["predicted"] = m
    if "interpolated" in scores:
        scores.loc[m, "interpolated"] = True
    return scores
