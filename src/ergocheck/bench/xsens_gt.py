"""Ground-truth ergonomic angles from Xsens MVN segment positions (global frame, z up).

Pure numpy functions: they take a dict of (N, 3) position arrays keyed by Xsens segment name
(`Pelvis`, `RightUpperArm`, ...) and return (N,) angle arrays in degrees. The segment origin of
`UpperArm` is the shoulder joint, `Forearm` the elbow, `Hand` the wrist, `UpperLeg` the hip,
`LowerLeg` the knee, `Foot` the ankle.

Definitions (3D, independent of where the camera is):
  trunk_flexion      sagittal lean of the hip-centre -> shoulder-centre axis from vertical,
                     positive forward, in the body frame given by the hip line
  trunk_side_bend    frontal-plane lean of the same axis, positive to the subject's right
  trunk_twist        signed yaw of the shoulder line relative to the hip line
  neck_flexion       sagittal angle of C7 -> head origin relative to the trunk axis
  upper_arm_elev     angle between the upper arm and the trunk's downward axis (0 = hanging)
  upper_arm_flexion  sagittal component of the same, positive forward
  upper_arm_abduction frontal component, positive away from the body
  elbow              flexion = 180 - interior angle shoulder-elbow-wrist (0 = straight), as ergo.py measures
  knee               180 - interior angle hip-knee-ankle (0 = straight)
  wrist              magnitude of Xsens wrist deviation + flexion (joint angle), when supplied
"""

from __future__ import annotations

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _horiz(v: np.ndarray) -> np.ndarray:
    h = v.copy()
    h[..., 2] = 0.0
    return _unit(h)


def interior_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b between b->a and b->c, degrees in [0, 180]."""
    u = _unit(a - b)
    v = _unit(c - b)
    return np.degrees(np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)))


def body_frame(pos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-frame body axes: forward / right (horizontal, from the hip line) and trunk axis."""
    hips_r = pos["RightUpperLeg"]
    hips_l = pos["LeftUpperLeg"]
    right = _horiz(hips_r - hips_l)
    fwd = _unit(np.cross(UP, right))
    hip_c = 0.5 * (hips_r + hips_l)
    sh_c = 0.5 * (pos["RightUpperArm"] + pos["LeftUpperArm"])
    trunk = _unit(sh_c - hip_c)
    return {"right": right, "fwd": fwd, "trunk": trunk, "hip_c": hip_c, "sh_c": sh_c}


def _sagittal(v: np.ndarray, fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(np.sum(v * fwd, -1), np.sum(v * up, -1)))


def trunk_angles(pos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    f = body_frame(pos)
    flex = _sagittal(f["trunk"], f["fwd"], UP)
    side = np.degrees(np.arctan2(np.sum(f["trunk"] * f["right"], -1), np.sum(f["trunk"] * UP, -1)))
    sh_line = _horiz(pos["RightUpperArm"] - pos["LeftUpperArm"])
    cross_z = np.cross(f["right"], sh_line)[..., 2]
    twist = np.degrees(np.arctan2(cross_z, np.sum(f["right"] * sh_line, -1)))
    side_isb = np.degrees(np.arcsin(np.clip(np.sum(f["trunk"] * f["right"], -1), -1, 1)))
    return {"trunk_flexion": flex, "trunk_side_bend": side, "trunk_twist": twist, "trunk_side_bend_isb": side_isb}


def neck_flexion(pos: dict[str, np.ndarray]) -> np.ndarray:
    f = body_frame(pos)
    neck_axis = _unit(pos["Head"] - pos["Neck"])
    return _sagittal(neck_axis, f["fwd"], UP) - _sagittal(f["trunk"], f["fwd"], UP)


def arm_angles(pos: dict[str, np.ndarray], side: str) -> dict[str, np.ndarray]:
    s = "Right" if side == "right" else "Left"
    f = body_frame(pos)
    sh, el, wr = pos[f"{s}UpperArm"], pos[f"{s}Forearm"], pos[f"{s}Hand"]
    a = _unit(el - sh)
    down = -f["trunk"]
    elev = np.degrees(np.arccos(np.clip(np.sum(a * down, -1), -1, 1)))
    # trunk-aligned lateral/forward axes
    fwd_t = _unit(f["fwd"] - np.sum(f["fwd"] * f["trunk"], -1, keepdims=True) * f["trunk"])
    right_t = _unit(np.cross(fwd_t, f["trunk"]))
    a_down = np.sum(a * down, -1)
    flex = np.degrees(np.arctan2(np.sum(a * fwd_t, -1), a_down))
    lateral = np.sum(a * right_t, -1) * (1.0 if side == "right" else -1.0)
    abd = np.degrees(np.arctan2(lateral, a_down))
    abd_isb = np.degrees(np.arcsin(np.clip(np.sum(a * right_t, -1) * (1.0 if side == "right" else -1.0), -1, 1)))
    return {
        "upper_arm_abduction_isb": abd_isb,
        "upper_arm_elev": elev,
        "upper_arm_flexion": flex,
        "upper_arm_abduction": abd,
        "elbow": 180.0 - interior_angle(sh, el, wr),
    }


def knee_flexion(pos: dict[str, np.ndarray], side: str) -> np.ndarray:
    s = "Right" if side == "right" else "Left"
    return 180.0 - interior_angle(pos[f"{s}UpperLeg"], pos[f"{s}LowerLeg"], pos[f"{s}Foot"])


SEGMENTS = [
    "Pelvis", "Neck", "Head",
    "RightUpperArm", "RightForearm", "RightHand", "LeftUpperArm", "LeftForearm", "LeftHand",
    "RightUpperLeg", "RightLowerLeg", "RightFoot", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
]


def ergonomic_angles(pos: dict[str, np.ndarray], wrist_joint: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """All GT series for both sides. Keys: trunk_*, neck_flexion, `{side}_{joint}`."""
    out: dict[str, np.ndarray] = {}
    out.update(trunk_angles(pos))
    out["neck_flexion"] = neck_flexion(pos)
    for side in ("left", "right"):
        for k, v in arm_angles(pos, side).items():
            out[f"{side}_{k}"] = v
        out[f"{side}_knee"] = knee_flexion(pos, side)
        if wrist_joint is not None and side in wrist_joint:
            out[f"{side}_wrist"] = wrist_joint[side]
    return out


def wrist_magnitude(dev_x: np.ndarray, flex_z: np.ndarray) -> np.ndarray:
    """Xsens wrist joint angles (x = ulnar/radial deviation, z = flexion/extension), deg."""
    return np.sqrt(np.asarray(dev_x, float) ** 2 + np.asarray(flex_z, float) ** 2)
