"""Kinematic tree of the lifter's 15 joints (numpy only; the torch model mirrors it in model2.py).

Structured output of lifter v2: per frame a unit direction for each of `NB` bones, plus one constant length per
bone for the whole clip. Joints are rebuilt by walking the tree, so bone lengths are constant over time and
left/right pelvis and shoulder widths are symmetric by construction.

Virtual nodes: M = mid-hip (the root, origin of the output), S = mid-shoulder.
    bone  parent -> child            note
    0     M -> l_hip                 pelvis half width, r_hip = M - this
    1     M -> S                     trunk
    2     S -> l_shoulder            shoulder half width, r_shoulder = S - this
    3,4,5 S -> nose, l_ear, r_ear
    6,7   l_shoulder -> l_elbow -> l_wrist
    8,9   r_shoulder -> r_elbow -> r_wrist
    10,11 l_hip -> l_knee -> l_ankle
    12,13 r_hip -> r_knee -> r_ankle
"""

from __future__ import annotations

import numpy as np

from ergocheck.lift.mocap import J, NJ

BONE_NAMES = ("pelvis", "trunk", "shoulders", "nose", "l_ear", "r_ear", "l_upper_arm", "l_forearm",
              "r_upper_arm", "r_forearm", "l_thigh", "l_shank", "r_thigh", "r_shank")
NB = len(BONE_NAMES)
BI = {n: i for i, n in enumerate(BONE_NAMES)}


def bone_vectors(p: np.ndarray) -> np.ndarray:
    """Joints (..., NJ, 3) -> (..., NB, 3) bone vectors (pelvis / shoulders are half widths: left minus right over 2)."""
    mid_hip = 0.5 * (p[..., J["l_hip"], :] + p[..., J["r_hip"], :])
    mid_sh = 0.5 * (p[..., J["l_shoulder"], :] + p[..., J["r_shoulder"], :])

    def d(a, b):
        return p[..., J[b], :] - p[..., J[a], :]

    return np.stack([
        p[..., J["l_hip"], :] - mid_hip,
        mid_sh - mid_hip,
        p[..., J["l_shoulder"], :] - mid_sh,
        p[..., J["nose"], :] - mid_sh,
        p[..., J["l_ear"], :] - mid_sh,
        p[..., J["r_ear"], :] - mid_sh,
        d("l_shoulder", "l_elbow"), d("l_elbow", "l_wrist"),
        d("r_shoulder", "r_elbow"), d("r_elbow", "r_wrist"),
        d("l_hip", "l_knee"), d("l_knee", "l_ankle"),
        d("r_hip", "r_knee"), d("r_knee", "r_ankle"),
    ], axis=-2)


def joints_from_bones(vec: np.ndarray) -> np.ndarray:
    """Bone vectors (..., NB, 3) -> joints (..., NJ, 3) with the mid-hip at the origin (inverse of `bone_vectors`)."""
    out = np.zeros(vec.shape[:-2] + (NJ, 3), vec.dtype)
    b = lambda n: vec[..., BI[n], :]  # noqa: E731
    out[..., J["l_hip"], :] = b("pelvis")
    out[..., J["r_hip"], :] = -b("pelvis")
    mid_sh = b("trunk")
    out[..., J["l_shoulder"], :] = mid_sh + b("shoulders")
    out[..., J["r_shoulder"], :] = mid_sh - b("shoulders")
    out[..., J["nose"], :] = mid_sh + b("nose")
    out[..., J["l_ear"], :] = mid_sh + b("l_ear")
    out[..., J["r_ear"], :] = mid_sh + b("r_ear")
    for side in "lr":
        sh, hp = out[..., J[f"{side}_shoulder"], :], out[..., J[f"{side}_hip"], :]
        out[..., J[f"{side}_elbow"], :] = sh + b(f"{side}_upper_arm")
        out[..., J[f"{side}_wrist"], :] = out[..., J[f"{side}_elbow"], :] + b(f"{side}_forearm")
        out[..., J[f"{side}_knee"], :] = hp + b(f"{side}_thigh")
        out[..., J[f"{side}_ankle"], :] = out[..., J[f"{side}_knee"], :] + b(f"{side}_shank")
    return out


def structured(dirs: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Unit directions (..., NB, 3) x constant lengths (NB,) or (..., NB) -> joints (..., NJ, 3)."""
    n = np.linalg.norm(dirs, axis=-1, keepdims=True)
    u = dirs / np.maximum(n, 1e-9)
    return joints_from_bones(u * np.asarray(lengths)[..., None])


# joint -> the bone whose uncertainty applies to it (for per-landmark confidence)
JOINT_BONE = {"nose": "nose", "l_ear": "l_ear", "r_ear": "r_ear", "l_shoulder": "shoulders", "r_shoulder": "shoulders",
              "l_elbow": "l_upper_arm", "r_elbow": "r_upper_arm", "l_wrist": "l_forearm", "r_wrist": "r_forearm",
              "l_hip": "pelvis", "r_hip": "pelvis", "l_knee": "l_thigh", "r_knee": "r_thigh",
              "l_ankle": "l_shank", "r_ankle": "r_shank"}
