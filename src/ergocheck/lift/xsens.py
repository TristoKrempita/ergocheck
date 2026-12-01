"""Xsens MVN (AndyData-lab-onePerson, CC BY 4.0) segment data -> the lifter's 15 joints.

Xsens global frame: x forward-ish, y left, z up (metres). Lifter mocap frame (see synth.py): x left, y up, z forward,
so (x_l, y_u, z_f) = (Y, Z, X), a cyclic permutation (handedness kept). Segment origins: UpperArm = shoulder,
Forearm = elbow, Hand = wrist, UpperLeg = hip, LowerLeg = knee, Foot = ankle, Head = C1 (skull base).
Nose / ears are synthesised from the head origin and head orientation (heuristic head model, like for CMU).
"""

from __future__ import annotations

import numpy as np

from ergocheck.lift.mocap import EAR_HALF_WIDTH, J, NJ, NOSE_DOWN, NOSE_FWD

SEG_FOR = {"l_shoulder": "LeftUpperArm", "r_shoulder": "RightUpperArm", "l_elbow": "LeftForearm",
           "r_elbow": "RightForearm", "l_wrist": "LeftHand", "r_wrist": "RightHand", "l_hip": "LeftUpperLeg",
           "r_hip": "RightUpperLeg", "l_knee": "LeftLowerLeg", "r_knee": "RightLowerLeg", "l_ankle": "LeftFoot",
           "r_ankle": "RightFoot"}
EAR_UP = 0.075  # ear height above the C1 origin along the head's up axis (m), heuristic


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(T,4) w,x,y,z -> (T,3,3)."""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    R[:, 1] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    R[:, 2] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return R


def _conv(p: np.ndarray) -> np.ndarray:
    """Xsens (x fwd, y left, z up) -> lifter frame (left, up, fwd)."""
    return np.stack([p[..., 1], p[..., 2], p[..., 0]], -1)


def joints_from_xsens(pos: dict[str, np.ndarray], head_q: np.ndarray) -> np.ndarray:
    """pos: segment name -> (T,3) Xsens global metres (incl. 'Head'); head_q (T,4) w,x,y,z of the Head segment.
    Returns (T,NJ,3) in the lifter mocap frame (x left, y up, z forward)."""
    T = len(head_q)
    out = np.zeros((T, NJ, 3))
    for k, seg in SEG_FOR.items():
        out[:, J[k]] = _conv(pos[seg])
    R = quat_to_mat(head_q)
    up = _conv(R[:, :, 2])        # head local z = up
    fwd = _conv(R[:, :, 0])       # head local x = forward
    left = np.cross(up, fwd)
    left /= np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-9)
    fwd = np.cross(left, up)
    ear_c = _conv(pos["Head"]) + EAR_UP * up
    out[:, J["l_ear"]] = ear_c + EAR_HALF_WIDTH * left
    out[:, J["r_ear"]] = ear_c - EAR_HALF_WIDTH * left
    out[:, J["nose"]] = ear_c + NOSE_FWD * fwd - NOSE_DOWN * up
    return out
