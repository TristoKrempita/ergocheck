"""CMU Graphics Lab Motion Capture (ASF/AMC) reader: forward kinematics to the lifter's joint set.

Data: http://mocap.cs.cmu.edu (allasfamc.zip). Terms (quoted in research_notes/lifter-data-licences.md):
free for use, may be included in commercially sold products, may not be resold directly.

Output joints follow the MediaPipe landmark ids the engine uses (`JOINT_IDS`), in metres, y up,
x = subject's left at rest, so the arrays feed `synth.py` directly.
"""

from __future__ import annotations

import re

import numpy as np

# MediaPipe landmark ids the lifter predicts (order = network order)
JOINT_IDS = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
JOINT_NAMES = ("nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
               "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
J = {n: i for i, n in enumerate(JOINT_NAMES)}
NJ = len(JOINT_NAMES)
CMU_UNIT_M = 2.54 / 100.0 / 0.45  # ASF length unit -> metres (0.45 inch per unit)

# head landmarks are synthesised from the head bone: MediaPipe ear/nose geometry on an average head
EAR_HALF_WIDTH = 0.075
EAR_FRAC = 0.5      # ear height along the head bone
NOSE_FWD = 0.095    # nose in front of the ear line
NOSE_DOWN = 0.017   # nose below the ear line (neutral head slopes ~10 deg)


def euler_xyz(ax, ay, az):
    """R = Rz Ry Rx (static axes), batched: angles are scalars or (T,) arrays, result (3,3) or (T,3,3)."""
    ax, ay, az = np.broadcast_arrays(*(np.asarray(v, float) for v in (ax, ay, az)))
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    R = np.empty(ax.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sy, cy * sx, cy * cx
    return R


class Bone:
    def __init__(self, name):
        self.name = name
        self.direction = np.zeros(3)
        self.length = 0.0
        self.axis = np.zeros(3)
        self.dof: list[str] = []
        self.parent: str | None = None
        self.children: list[str] = []


def parse_asf(text: str) -> dict[str, Bone]:
    bones = {"root": Bone("root")}
    sec = text.split(":bonedata")[1].split(":hierarchy")[0]
    for blk in re.split(r"begin\s", sec)[1:]:
        blk = blk.split("end")[0]
        toks = {}
        key = None
        for line in blk.strip().splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] in ("id", "name", "direction", "length", "axis", "dof", "limits"):
                key = parts[0]
                toks[key] = parts[1:]
        b = Bone(toks["name"][0])
        b.direction = np.array(toks["direction"], float)
        b.length = float(toks["length"][0]) * CMU_UNIT_M
        b.axis = np.deg2rad(np.array(toks["axis"][:3], float))
        b.dof = toks.get("dof", [])
        bones[b.name] = b
    hier = text.split(":hierarchy")[1].split("end")[0]
    for line in hier.strip().splitlines()[1:]:
        p = line.split()
        if len(p) >= 2:
            for c in p[1:]:
                bones[c].parent = p[0]
                bones[p[0]].children.append(c)
    return bones


def parse_amc(text: str) -> dict[str, np.ndarray]:
    """AMC -> {bone: (T, ndof) array}."""
    cols: dict[str, list] = {}
    for line in text.splitlines():
        p = line.split()
        if not p or p[0][0] in "#:" or (len(p) == 1 and p[0].isdigit()):
            continue
        cols.setdefault(p[0], []).append([float(v) for v in p[1:]])
    return {k: np.array(v) for k, v in cols.items()}


def _order(bones):
    out, queue = [], ["root"]
    while queue:
        n = queue.pop(0)
        out.append(n)
        queue += bones[n].children
    return out


def forward_kinematics(bones: dict[str, Bone], motion: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """End point (T,3) of every bone (key = bone name, 'root' = pelvis) and the global rotation
    matrices (T,3,3) under '<name>_R', in metres. Vectorised over time."""
    order = _order(bones)
    T = len(motion["root"])
    pos, rot = {}, {}
    for n in order:
        b = bones[n]
        vals = motion.get(n, np.zeros((T, 6)))
        if n == "root":
            pos[n] = vals[:, :3] * CMU_UNIT_M
            rot[n] = euler_xyz(*np.deg2rad(vals[:, 3:6]).T)
            continue
        ang = np.zeros((T, 3))
        for k, d in enumerate(b.dof):
            ang[:, "xyz".index(d[1])] = np.deg2rad(vals[:, k])
        C = euler_xyz(*b.axis)
        R = rot[b.parent] @ C @ euler_xyz(*ang.T) @ C.T
        rot[n] = R
        pos[n] = pos[b.parent] + b.length * (R @ b.direction)
    out = dict(pos)
    out.update({f"{n}_R": rot[n] for n in order})
    return out


def joints_from_fk(fk: dict[str, np.ndarray]) -> np.ndarray:
    """(T, NJ, 3) joints in metres. Head landmarks synthesised from the head bone and the hip line."""
    T = fk["root"].shape[0]
    out = np.zeros((T, NJ, 3))
    out[:, J["l_hip"]], out[:, J["r_hip"]] = fk["lhipjoint"], fk["rhipjoint"]
    out[:, J["l_knee"]], out[:, J["r_knee"]] = fk["lfemur"], fk["rfemur"]
    out[:, J["l_ankle"]], out[:, J["r_ankle"]] = fk["ltibia"], fk["rtibia"]
    out[:, J["l_shoulder"]], out[:, J["r_shoulder"]] = fk["lclavicle"], fk["rclavicle"]
    out[:, J["l_elbow"]], out[:, J["r_elbow"]] = fk["lhumerus"], fk["rhumerus"]
    out[:, J["l_wrist"]], out[:, J["r_wrist"]] = fk["lradius"], fk["rradius"]
    base, tip = fk["upperneck"], fk["head"]
    up = tip - base
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    # the head's lateral axis: the head bone frame carries the global x axis of the rest pose
    left = fk["head_R"] @ np.array([1.0, 0.0, 0.0])
    left = left - up * np.sum(left * up, -1, keepdims=True)
    left /= np.linalg.norm(left, axis=-1, keepdims=True)
    fwd = np.cross(left, up)
    ear_c = base + EAR_FRAC * (tip - base)
    out[:, J["l_ear"]] = ear_c + EAR_HALF_WIDTH * left
    out[:, J["r_ear"]] = ear_c - EAR_HALF_WIDTH * left
    out[:, J["nose"]] = ear_c + NOSE_FWD * fwd - NOSE_DOWN * up
    return out


def resample(j: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    t_in = np.arange(len(j)) / fps_in
    t_out = np.arange(0.0, t_in[-1], 1.0 / fps_out)
    idx = np.clip(np.searchsorted(t_in, t_out, side="right") - 1, 0, len(j) - 2)
    w = ((t_out - t_in[idx]) * fps_in)[:, None, None]
    return j[idx] * (1 - w) + j[idx + 1] * w


def load_motion(asf_text: str, amc_text: str, fps_out: float = 25.0, fps_in: float = 120.0) -> np.ndarray:
    """One ASF + AMC -> (T, NJ, 3) joints (m, y up) at fps_out."""
    bones = parse_asf(asf_text)
    fk = forward_kinematics(bones, parse_amc(amc_text))
    return resample(joints_from_fk(fk), fps_in, fps_out)
