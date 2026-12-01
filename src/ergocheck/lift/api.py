"""Glue between the engine's landmark arrays and the lifter (numpy only, weights loaded lazily)."""

from __future__ import annotations

import numpy as np

from ergocheck.lift.mocap import JOINT_IDS, NJ

NOMINAL_TORSO_M = 0.5


def lift_world(img: np.ndarray, vis: np.ndarray, world_raw: np.ndarray, aspect: float,
               weights=None, fill_from_raw: bool = False) -> np.ndarray:
    """Lifter 3D joints as MediaPipe-world-style landmarks.

    img (T,33,2) normalised image x,y (NaN = missing), vis (T,33), world_raw (T,33,3) MediaPipe world
    (used only for the metric scale of the person and, with fill_from_raw, for the landmarks the lifter
    does not predict). Returns (T,33,3) metres in MediaPipe world axes (x right, y down, z away), hip
    centred, NaN for landmarks the lifter does not predict (unless fill_from_raw)."""
    from ergocheck.lift.infer import Lifter

    ids = list(JOINT_IDS)
    uv = np.stack([(img[:, ids, 0] - 0.5) * aspect, img[:, ids, 1] - 0.5], -1)
    v = np.nan_to_num(vis[:, ids])
    rel = Lifter.load(weights).predict(uv, v)  # (T,NJ,3) torso units, camera axes
    sh = 0.5 * (world_raw[:, 11] + world_raw[:, 12]) - 0.5 * (world_raw[:, 23] + world_raw[:, 24])
    torso = np.linalg.norm(sh, axis=-1)
    torso = float(np.nanmedian(torso)) if np.isfinite(torso).any() else NOMINAL_TORSO_M
    if not 0.3 < torso < 0.8:
        torso = NOMINAL_TORSO_M
    out = np.full((len(img), 33, 3), np.nan)
    if fill_from_raw:
        out[:] = world_raw
    out[:, ids] = rel * torso
    return out
