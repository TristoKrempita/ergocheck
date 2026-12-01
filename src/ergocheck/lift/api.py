"""Glue between the engine's landmark arrays and the lifter (numpy only, weights loaded lazily)."""

from __future__ import annotations

import numpy as np

from ergocheck.lift.mocap import J, JOINT_IDS
from ergocheck.lift.skeleton import BI, JOINT_BONE

NOMINAL_TORSO_M = 0.5
# bone-direction uncertainty (deg) -> confidence in [0, 1]: <= SIGMA_OK_DEG fully trusted, >= SIGMA_BAD_DEG ignored
SIGMA_OK_DEG = 15.0
SIGMA_BAD_DEG = 60.0
# how much of the fit's visibility ramp the lifter confidence may remove (see `fit_world_visibility`)
CONF_FLOOR = 0.3


def sigma_to_conf(sigma_rad: np.ndarray) -> np.ndarray:
    """Bone-direction uncertainty (radians, any shape) -> confidence in [0, 1] (linear in degrees)."""
    deg = np.rad2deg(sigma_rad)
    return np.clip((SIGMA_BAD_DEG - deg) / (SIGMA_BAD_DEG - SIGMA_OK_DEG), 0.0, 1.0)


def joint_conf(sigma: np.ndarray) -> np.ndarray:
    """Per-bone sigma (T,NB) -> per-lifter-joint confidence (T,NJ); a joint takes its parent bone's uncertainty
    (the shoulder takes the shoulder-width bone, the elbow the upper arm, ...)."""
    names = list(J)
    idx = [BI[JOINT_BONE[n]] for n in names]
    return sigma_to_conf(sigma[:, idx])


def fit_world_visibility(world_vis: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """World-landmark visibility handed to the kinematic fit (it gates the direction prior with a 0.25 -> 0.75 ramp):
    the original visibility, scaled by CONF_FLOOR + (1 - CONF_FLOOR) * conf. conf = 1 leaves it unchanged."""
    return world_vis * (CONF_FLOOR + (1.0 - CONF_FLOOR) * conf)


def lift_world(img: np.ndarray, vis: np.ndarray, world_raw: np.ndarray, aspect: float,
               weights=None, fill_from_raw: bool = False, return_conf: bool = False):
    """Lifter 3D joints as MediaPipe-world-style landmarks.

    img (T,33,2) normalised image x,y (NaN = missing), vis (T,33), world_raw (T,33,3) MediaPipe world
    (used only for the metric scale of the person and, with fill_from_raw, for the landmarks the lifter
    does not predict). Returns (T,33,3) metres in MediaPipe world axes (x right, y down, z away), hip
    centred, NaN for landmarks the lifter does not predict (unless fill_from_raw).
    With return_conf: also (T,33) confidence from the lifter's own uncertainty (1 where the weights give none)."""
    from ergocheck.lift.infer import Lifter

    ids = list(JOINT_IDS)
    uv = np.stack([(img[:, ids, 0] - 0.5) * aspect, img[:, ids, 1] - 0.5], -1)
    v = np.nan_to_num(vis[:, ids])
    res = Lifter.load(weights).predict_full(uv, v)
    rel = res["joints"]  # (T,NJ,3) torso units, camera axes
    sh = 0.5 * (world_raw[:, 11] + world_raw[:, 12]) - 0.5 * (world_raw[:, 23] + world_raw[:, 24])
    torso = np.linalg.norm(sh, axis=-1)
    torso = float(np.nanmedian(torso)) if np.isfinite(torso).any() else NOMINAL_TORSO_M
    if not 0.3 < torso < 0.8:
        torso = NOMINAL_TORSO_M
    out = np.full((len(img), 33, 3), np.nan)
    if fill_from_raw:
        out[:] = world_raw
    out[:, ids] = rel * torso
    if not return_conf:
        return out
    conf = np.ones((len(img), 33))
    if np.isfinite(res["sigma"]).all():
        conf[:, ids] = joint_conf(res["sigma"])
    return out, conf


def lifter_fit_input(landmarks_df, aspect: float, weights=None):
    """Landmark table for the kinematic fit with the lifter as its world-landmark prior (`--angles lifter_fit`).

    The world columns hold the lifter's 3D (MediaPipe's own world landmarks only where the lifter has none, e.g. feet)
    and `world_visibility` is the original visibility scaled by the lifter's confidence (`fit_world_visibility`), so
    the fit trusts the prior less where the lifter says it is unsure. Returns (table, world (T,33,3) over the sorted
    frame ids of `ergocheck.angles3d.landmarks_to_arrays`)."""
    from ergocheck import angles3d as A

    frames, world, vis, img = A.landmarks_to_arrays(landmarks_df)
    world, conf = lift_world(img, vis, world, aspect, weights, fill_from_raw=True, return_conf=True)
    df = landmarks_df.copy()
    fi = np.searchsorted(frames, df["frame_idx"].to_numpy())
    li = df["landmark_id"].to_numpy()
    for k, c in enumerate(("world_x", "world_y", "world_z")):
        df[c] = world[fi, li, k]
    wv = df["world_visibility"].to_numpy(float) if "world_visibility" in df else df["img_visibility"].to_numpy(float)
    df["world_visibility"] = fit_world_visibility(np.nan_to_num(wv), conf[fi, li])
    return df, world
