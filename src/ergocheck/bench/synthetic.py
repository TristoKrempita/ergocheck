"""Synthetic ground truth: a parametric 3D skeleton with exactly known angles, projected by a
pinhole camera into MediaPipe-schema landmarks.

This isolates the GEOMETRY stage (2D projection, view-angle dependence, smoothing/plausibility
behaviour on glitches) from detector error: the "detector" returns the exact projected joints
(optionally with pixel noise and injected glitches). GT angles are computed from the 3D joints
with the same functions used for the Xsens GT (`xsens_gt`), so definitions cannot drift.

No rendered mannequin: it would add detector error again (and needs a licence-clean body
model/assets), so rendering is left to a later stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ergocheck.bench import xsens_gt
from ergocheck.bench.clip import Clip
from ergocheck.pose import LANDMARK_NAMES

W, H = 1280, 720
FOCAL = 900.0
CAM_DIST = 3.5
CAM_H = 1.2
FPS = 30.0

# segment lengths (m)
HIP_HALF, SH_HALF = 0.09, 0.19
TRUNK_L, UARM_L, FARM_L, THIGH_L, SHANK_L, HEAD_L = 0.50, 0.30, 0.27, 0.43, 0.42, 0.20


@dataclass
class Pose:
    """Joint parameters in degrees. Arm params apply to both sides unless *_r/_l overridden."""

    trunk_flex: float = 0.0
    trunk_side: float = 0.0
    trunk_twist: float = 0.0
    neck_flex: float = 0.0
    arm_elev: float = 0.0     # upper arm from hanging (0) towards overhead (180)
    arm_az: float = 20.0      # 0 = forward flexion plane, 90 = abduction plane (20 avoids the elbow-bend-plane singularity at 90 deg elevation)
    elbow_flex: float = 80.0  # 180 - interior angle... see below: interior = 180 - elbow_bend
    elbow_bend: float = 100.0  # bend of the forearm away from straight (0 = straight arm)
    wrist_dev: float = 0.0
    knee_flex: float = 0.0


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def skeleton(p: Pose) -> dict[str, np.ndarray]:
    """3D joint positions (m) in a z-up world, person facing +y, right = +x, hips at z = 0.95."""
    ex, ey, ez = np.eye(3)
    hip_c = np.array([0.0, 0.0, 0.95])
    # trunk axis: lean forward about x, side-bend about y
    R_tr = _rot(ey, p.trunk_side) @ _rot(ex, -p.trunk_flex)
    up_t = R_tr @ ez
    right_t = _rot(up_t, -p.trunk_twist) @ (R_tr @ ex)  # shoulder line twists about the trunk axis
    fwd_t = np.cross(up_t, right_t)  # up x right = forward
    pos: dict[str, np.ndarray] = {}
    pos["RightUpperLeg"] = hip_c + HIP_HALF * ex
    pos["LeftUpperLeg"] = hip_c - HIP_HALF * ex
    pos["Pelvis"] = hip_c.copy()
    sh_c = hip_c + TRUNK_L * up_t
    pos["RightUpperArm"] = sh_c + SH_HALF * right_t
    pos["LeftUpperArm"] = sh_c - SH_HALF * right_t
    pos["Neck"] = sh_c.copy()
    # neck flexion bends the head forward about the shoulder line
    neck_dir = _rot(right_t, -p.neck_flex) @ up_t
    pos["Head"] = sh_c + HEAD_L * neck_dir
    # arms
    for side, sg in (("Right", 1.0), ("Left", -1.0)):
        out = sg * right_t
        e = np.radians(p.arm_elev)
        az = np.radians(p.arm_az)
        a = -up_t * np.cos(e) + np.sin(e) * (np.cos(az) * fwd_t + np.sin(az) * out)
        a /= np.linalg.norm(a)
        sh = pos[f"{side}UpperArm"]
        el = sh + UARM_L * a
        # forearm bends towards the front of the upper arm
        pr = fwd_t - np.dot(fwd_t, a) * a
        if np.linalg.norm(pr) < 1e-6:
            pr = out
        pr /= np.linalg.norm(pr)
        b = np.radians(p.elbow_bend)
        f = np.cos(b) * a + np.sin(b) * pr
        f /= np.linalg.norm(f)
        wr = el + FARM_L * f
        w = np.radians(p.wrist_dev)
        side_ax = np.cross(f, pr)
        hand = np.cos(w) * f + np.sin(w) * side_ax
        pos[f"{side}Forearm"] = el
        pos[f"{side}Hand"] = wr
        pos[f"{side}_index"] = wr + 0.09 * hand
        pos[f"{side}_pinky"] = wr + 0.07 * hand + 0.02 * out
        pos[f"{side}_thumb"] = wr + 0.06 * hand - 0.02 * out
    # legs: thigh vertical, shank rotates backwards by knee flexion
    for side, sg in (("Right", 1.0), ("Left", -1.0)):
        hip = pos[f"{side}UpperLeg"]
        knee = hip - THIGH_L * ez
        kf = np.radians(p.knee_flex)
        shank = -np.cos(kf) * ez - np.sin(kf) * ey
        pos[f"{side}LowerLeg"] = knee
        pos[f"{side}Foot"] = knee + SHANK_L * shank
        pos[f"{side}_heel"] = pos[f"{side}Foot"] - 0.03 * ez - 0.03 * ey
        pos[f"{side}_foot_index"] = pos[f"{side}Foot"] + 0.12 * ey - 0.03 * ez
    # head landmarks
    head = pos["Head"]
    hf = _rot(right_t, -p.neck_flex) @ fwd_t
    hr = right_t
    pos["nose"] = head + 0.09 * hf
    pos["Rear"] = head + 0.08 * hr
    pos["Lear"] = head - 0.08 * hr
    return pos


# Mapping skeleton -> MediaPipe landmark
_LM_SRC = {
    "nose": "nose", "left_ear": "Lear", "right_ear": "Rear",
    "left_shoulder": "LeftUpperArm", "right_shoulder": "RightUpperArm",
    "left_elbow": "LeftForearm", "right_elbow": "RightForearm",
    "left_wrist": "LeftHand", "right_wrist": "RightHand",
    "left_index": "Left_index", "right_index": "Right_index",
    "left_pinky": "Left_pinky", "right_pinky": "Right_pinky",
    "left_thumb": "Left_thumb", "right_thumb": "Right_thumb",
    "left_hip": "LeftUpperLeg", "right_hip": "RightUpperLeg",
    "left_knee": "LeftLowerLeg", "right_knee": "RightLowerLeg",
    "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "left_heel": "Left_heel", "right_heel": "Right_heel",
    "left_foot_index": "Left_foot_index", "right_foot_index": "Right_foot_index",
}
_HEAD_FALLBACK = ("left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
                  "right_eye_outer", "mouth_left", "mouth_right")


def _lm_point(pos: dict[str, np.ndarray], name: str) -> np.ndarray:
    if name in _LM_SRC:
        return pos[_LM_SRC[name]]
    return pos["nose"]  # eyes / mouth: only used by plausibility torso/head scaling


def project(pos: dict[str, np.ndarray], yaw_deg: float) -> dict[str, tuple[float, float, float]]:
    """Person yawed by yaw_deg about the vertical (0 = back to camera, 90 = side view) ->
    (x_px, y_px, depth_m) per skeleton point. Camera looks along +y at height CAM_H."""
    Rz = _rot(np.array([0, 0, 1.0]), yaw_deg)
    out = {}
    for k, v in pos.items():
        w = Rz @ (v - np.array([0, 0, 0.95]))  # rotate about the hip axis
        depth = w[1] + CAM_DIST
        x = W / 2 + FOCAL * w[0] / depth
        y = H / 2 - FOCAL * (w[2] + 0.95 - CAM_H) / depth
        out[k] = (x, y, depth)
    return out


def _landmark_rows(frames: list[dict[str, tuple[float, float, float]]], worlds: list[dict],
                   noise_px: float, rng: np.random.Generator, fps: float) -> pd.DataFrame:
    rows = []
    for fi, (proj, world) in enumerate(zip(frames, worlds)):
        for lid, name in enumerate(LANDMARK_NAMES):
            src = _LM_SRC.get(name, "nose")
            x, y, d = proj[src]
            if noise_px:
                x += rng.normal(0, noise_px)
                y += rng.normal(0, noise_px)
            wx, wy, wz = world[src]
            rows.append({
                "frame_idx": fi, "timestamp_s": fi / fps, "landmark_id": lid, "landmark_name": name,
                "img_x": x / W, "img_y": y / H, "img_z": 0.0, "img_visibility": 1.0,
                "world_x": wx, "world_y": wy, "world_z": wz, "world_visibility": 1.0,
            })
    df = pd.DataFrame(rows)
    df["frame_idx"] = df["frame_idx"].astype("int32")
    df["landmark_name"] = df["landmark_name"].astype("category")
    return df


def _world(pos: dict[str, np.ndarray], yaw_deg: float) -> dict[str, tuple[float, float, float]]:
    """MediaPipe-like world coordinates: hip-centred metres, camera-aligned axes, y down."""
    Rz = _rot(np.array([0, 0, 1.0]), yaw_deg)
    out = {}
    for k, v in pos.items():
        w = Rz @ (v - np.array([0, 0, 0.95]))
        out[k] = (w[0], -w[2], w[1])  # x right, y down, z away from the camera (a proper rotation, like MediaPipe)
    return out


def gt_from_skeleton(pos: dict[str, np.ndarray], wrist_dev: float) -> dict[str, float]:
    p3 = {k: np.asarray(v, float)[None, :] for k, v in pos.items() if k in xsens_gt.SEGMENTS}
    wr = {"left": np.array([abs(wrist_dev)]), "right": np.array([abs(wrist_dev)])}
    ang = xsens_gt.ergonomic_angles(p3, wr)
    g = {"trunk": abs(float(ang["trunk_flexion"][0])), "neck": float(ang["neck_flexion"][0]),
         "trunk_flexion": float(ang["trunk_flexion"][0]),
         "trunk_side_bend": float(ang["trunk_side_bend"][0]),
         "trunk_twist": float(ang["trunk_twist"][0])}
    for s in ("left", "right"):
        g[f"{s}_upper_arm"] = float(ang[f"{s}_upper_arm_elev"][0])
        g[f"{s}_upper_arm_flexion"] = float(ang[f"{s}_upper_arm_flexion"][0])
        g[f"{s}_upper_arm_abduction"] = float(ang[f"{s}_upper_arm_abduction"][0])
        g[f"{s}_lower_arm"] = float(ang[f"{s}_elbow"][0])
        g[f"{s}_wrist"] = float(ang[f"{s}_wrist"][0])
        g[f"{s}_knee"] = float(ang[f"{s}_knee"][0])
    return g


@dataclass
class Scenario:
    name: str
    start: Pose
    end: Pose
    frames: int = 90
    joints: tuple[str, ...] = ("trunk",)
    # glitch injection: frames where the left wrist/elbow jump to a wrong place
    glitch_frames: tuple[int, ...] = ()


def _lerp_pose(a: Pose, b: Pose, t: float) -> Pose:
    return Pose(**{k: getattr(a, k) + t * (getattr(b, k) - getattr(a, k)) for k in a.__dict__})


SCENARIOS = {
    "trunk_flex": Scenario("trunk_flex", Pose(), Pose(trunk_flex=85), joints=("trunk", "neck")),
    "arm_flex": Scenario("arm_flex", Pose(elbow_bend=20), Pose(arm_elev=150, elbow_bend=20),
                         joints=("upper_arm", "lower_arm")),
    "arm_abd": Scenario("arm_abd", Pose(elbow_bend=20), Pose(arm_elev=130, arm_az=90, elbow_bend=20),
                        joints=("upper_arm",)),
    "elbow": Scenario("elbow", Pose(elbow_bend=10), Pose(elbow_bend=140), joints=("lower_arm",)),
    "knee": Scenario("knee", Pose(), Pose(knee_flex=95), joints=("knee",)),
    "neck": Scenario("neck", Pose(), Pose(neck_flex=50), joints=("neck",)),
    "wrist": Scenario("wrist", Pose(elbow_bend=60), Pose(elbow_bend=60, wrist_dev=45), joints=("wrist",)),
    "twist": Scenario("twist", Pose(trunk_flex=20), Pose(trunk_flex=20, trunk_twist=45), joints=("trunk",)),
    "lift": Scenario("lift", Pose(trunk_flex=75, arm_elev=60, elbow_bend=30, knee_flex=40),
                     Pose(trunk_flex=10, arm_elev=100, elbow_bend=70, knee_flex=5),
                     joints=("trunk", "neck", "upper_arm", "lower_arm", "knee")),
}


def make_clip(scenario: str, yaw_deg: float = 90.0, noise_px: float = 0.0, seed: int = 0,
              glitch: bool = False) -> Clip:
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    projs, worlds, gts = [], [], []
    for i in range(sc.frames):
        t = i / max(sc.frames - 1, 1)
        pose = _lerp_pose(sc.start, sc.end, t)
        pos = skeleton(pose)
        projs.append(project(pos, yaw_deg))
        worlds.append(_world(pos, yaw_deg))
        gts.append(gt_from_skeleton(pos, pose.wrist_dev))
    if glitch:
        # the left arm jumps to the wall above the head for 2 frames, twice (the failure
        # mode seen on real footage); scored side is chosen by visibility (left on ties)
        for gf in (30, 31, 60, 61):
            for key in ("LeftForearm", "LeftHand", "Left_index", "Left_pinky", "Left_thumb"):
                x, y, d = projs[gf][key]
                projs[gf][key] = (x + 60.0, y - 250.0, d)
                wx, wy, wz = worlds[gf][key]
                worlds[gf][key] = (wx + 0.2, wy - 0.5, wz)
    lm = _landmark_rows(projs, worlds, noise_px, rng, FPS)
    gt = pd.DataFrame(gts)
    gt.insert(0, "frame_idx", np.arange(sc.frames))
    gt.insert(1, "t", np.arange(sc.frames) / FPS)
    view = 90.0 - abs((yaw_deg % 180) - 90)  # 0 at yaw 0/180 (frontal), 90 at yaw 90
    tag = f"syn_{scenario}_v{int(yaw_deg)}" + (f"_n{noise_px:g}" if noise_px else "") + ("_glitch" if glitch else "")
    return Clip(
        id=tag, dataset="synthetic", video=None, gt=gt, fps=FPS, width=W, height=H,
        tags={"scenario": scenario, "yaw": yaw_deg, "noise_px": noise_px, "glitch": glitch},
        gt_dims="synthetic", joints=list(sc.joints),
        view_deg=pd.Series(np.full(sc.frames, view), index=np.arange(sc.frames)),
        landmarks=lm,
    )


def list_clips(subset: str = "quick") -> list[Clip]:
    clips = []
    if subset == "quick":
        views = (90.0, 45.0, 0.0)
        for s in ("trunk_flex", "arm_flex", "arm_abd", "elbow", "knee", "neck", "wrist", "twist"):
            for v in views:
                clips.append(make_clip(s, v))
        clips.append(make_clip("lift", 90.0))
        clips.append(make_clip("lift", 60.0, noise_px=2.0))
        clips.append(make_clip("lift", 90.0, glitch=True))
        clips.append(make_clip("trunk_flex", 90.0, noise_px=3.0, glitch=True))
    else:
        for s in SCENARIOS:
            for v in (90.0, 75.0, 60.0, 45.0, 30.0, 15.0, 0.0):
                clips.append(make_clip(s, v))
                clips.append(make_clip(s, v, noise_px=2.0, seed=1))
        clips.append(make_clip("lift", 90.0, glitch=True))
        clips.append(make_clip("lift", 45.0, glitch=True, noise_px=2.0))
    return clips
