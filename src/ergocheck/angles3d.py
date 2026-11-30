"""Ergonomic joint angles from 3D body geometry, in anatomical frames (stage 2a of the motion engine).

Input contract (shared with the kinematic fitter, stage 2b): per frame a (33, 3) float array of 3D joint
positions in metres for the MediaPipe 33 landmark ids, in a body-centred frame

    x = to the subject's LEFT, y = UP, z = FORWARD (the way the pelvis faces)

(right-handed: x cross y = z), NaN for unknown joints, plus a per-joint confidence (33,) in 0..1.
`anatomical_angles(points3d, conf, view_deg=None)` accepts (33, 3) or (N, 33, 3). MediaPipe world
landmarks are converted into this frame by `landmarks_to_body()`.

Frames (all derived from the points, nothing assumed about the camera):
  pelvis   X = right hip -> left hip, Y = up, Z = X cross Y (forward).
  thorax   Y = hip centre -> shoulder centre (trunk axis), X = shoulder line (right -> left) made
           perpendicular to Y, Z = X cross Y (forward).
  head     forward = ear centre -> nose, lateral = right ear -> left ear.

Angle definitions (degrees; sign conventions are documented per field and match the AndyData
ground truth in `bench/xsens_gt.py`):
  trunk_flexion      lean of the trunk axis from vertical in the sagittal plane, + forward, - backward
  trunk_side_bend    ISB-style lateral bend: angle of the trunk axis out of the sagittal plane (asin of its right
                     component), + towards the subject's right; well conditioned when the trunk is flexed
  trunk_twist        rotation of the shoulder line about the trunk axis relative to the hip line, + to the left
  neck_flexion       pitch of the head forward vector relative to the thorax plane, (nose below the
                     ear line = flexion; a neutral head reads about 10 deg; confidence capped, indicative only), + forward, - extension
  neck_side_bend     roll of the ear line relative to the thorax, + towards the right
  neck_twist         yaw of the head relative to the thorax about the trunk axis, + to the left
  <side>_upper_arm_elev        angle between the upper arm and the thorax down axis (0 = hanging), 0..180
  <side>_upper_arm_flexion     angle of the arm out of the frontal plane, + forward (arm in front of the trunk)
  <side>_upper_arm_abduction   angle of the arm out of the sagittal plane, + away from the body
  <side>_upper_arm_signed      REBA upper-arm angle: the elevation, negative when the arm is behind the trunk
  <side>_shoulder_raise        tilt of the shoulder line towards that side, + when that shoulder is higher
  <side>_elbow         flexion = 180 - interior angle shoulder-elbow-wrist (0 = straight), as the 2D path measures it
  <side>_wrist         angle between the forearm and the hand (wrist -> middle of index/pinky), magnitude
  <side>_knee          180 - interior angle hip-knee-ankle (0 = straight)

Confidence per angle = the lowest joint confidence it uses, times a view factor: planar angles are only
observable from some camera views (sagittal flexion and twist need a side-ish view, frontal-plane bend a
frontal-ish view), so they are down-weighted instead of reported as exact (see `view_factors`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# MediaPipe BlazePose landmark ids
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 2, 5, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX = 17, 18, 19, 20
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
NL = 33

# Pitch subtracted from the nose-ear line. 0: a neutral head already slopes ~10 deg down on that line,
# which sits inside REBA's 0-20 deg band, so no offset is applied.
NECK_NEUTRAL_DEG = 0.0
NECK_CONF_CAP = 0.5  # head pitch from the face landmarks is weak (about 10 deg noise): indicative only
# Landmarks below this visibility are treated as unknown.
VIS_MIN = 0.5
# Floor of the view factor: the 3D depth estimate carries some information even when the view is unfavourable.
SAGITTAL_FLOOR = 0.35
FRONTAL_FLOOR = 0.35
TWIST_FLOOR = 0.1
WRIST_CONF_CAP = 0.3  # MediaPipe hand points carry no usable wrist signal (benchmark corr ~0): never trusted


# ---------------------------------------------------------------------------
# small vector helpers (all work on (..., 3) arrays and keep NaN)
# ---------------------------------------------------------------------------
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, v / np.where(n > 1e-9, n, 1.0), np.nan)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _signed(axis, a, b):
    """Signed angle (deg) from a to b about `axis` (right-hand rule); all (..., 3)."""
    return np.degrees(np.arctan2(_dot(axis, np.cross(a, b)), _dot(a, b)))


def _perp(v, axis):
    return v - _dot(v, axis)[..., None] * axis


def _interior(a, b, c):
    u, v = _unit(a - b), _unit(c - b)
    return np.degrees(np.arccos(np.clip(_dot(u, v), -1.0, 1.0)))


def _mid(*pts):
    return np.mean(np.stack(pts, axis=0), axis=0)


# ---------------------------------------------------------------------------
# MediaPipe world landmarks -> contract frame
# ---------------------------------------------------------------------------
def landmarks_to_arrays(df: pd.DataFrame):
    """Long landmark frame -> (frame_ids (T,), world (T,33,3) raw MediaPipe, vis (T,33), img (T,33,2)).

    MediaPipe world frame (measured on the benchmark clips, see tests): hip-centred metres, x towards
    the image right, y DOWN, z away from the camera, i.e. a right-handed camera-aligned frame in which
    `forward = (left - right shoulder) x (hip -> shoulder)` points towards the nose.
    """
    frames = np.sort(df["frame_idx"].unique())
    T = len(frames)
    idx = pd.MultiIndex.from_product([frames, np.arange(NL)], names=["frame_idx", "landmark_id"])
    d = df.drop_duplicates(["frame_idx", "landmark_id"]).set_index(["frame_idx", "landmark_id"]).reindex(idx)
    world = d[["world_x", "world_y", "world_z"]].to_numpy(np.float64).reshape(T, NL, 3)
    vis = d["img_visibility"].to_numpy(np.float64).reshape(T, NL)
    img = d[["img_x", "img_y"]].to_numpy(np.float64).reshape(T, NL, 2)
    vis = np.nan_to_num(vis, nan=0.0)
    return frames, world, vis, img


def _to_camera_up(world: np.ndarray) -> np.ndarray:
    """MediaPipe world (x right, y down, z away) -> right-handed camera frame (x right, y up, z towards camera)."""
    return np.asarray(world, dtype=np.float64) * np.array([1.0, -1.0, -1.0])


def estimate_gravity(world: np.ndarray, vis: np.ndarray | None = None, min_frames: int = 30):
    """Gravity-up direction in the camera-up frame, from the legs of a clip. None if it cannot be told.

    MediaPipe's world axes follow the camera, not gravity: a camera looking down on the scene tilts the
    whole body, and the depth difference between the two shoulders then shows up as a fake height
    difference. People stand on straight legs for much of any clip, so the median hip -> ankle direction
    over frames with both legs seen and nearly straight is the vertical. Needs `min_frames` such frames
    and a median within 35 deg of the camera's up axis (else the legs are bent or it is not a standing
    clip, and no correction is applied).
    """
    w = np.asarray(world, dtype=np.float64)
    if w.ndim == 2:
        w = w[None]
    c = _to_camera_up(w)
    conf = np.ones(w.shape[:2]) if vis is None else np.asarray(vis, dtype=np.float64)
    vecs = []
    for hip, kn, an in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        ok = (conf[:, hip] >= VIS_MIN) & (conf[:, kn] >= VIS_MIN) & (conf[:, an] >= VIS_MIN) & np.isfinite(c[:, [hip, kn, an]]).all((1, 2))
        with np.errstate(invalid="ignore"):
            straight = _interior(c[:, hip], c[:, kn], c[:, an]) > 165.0
        sel = ok & straight
        if sel.any():
            vecs.append(_unit(c[sel, hip] - c[sel, an]))
    if not vecs:
        return None
    v = np.concatenate(vecs, axis=0)
    v = v[np.isfinite(v).all(1)]
    if len(v) < min_frames:
        return None
    g = _unit(np.median(v, axis=0))
    if np.degrees(np.arccos(np.clip(g[1], -1, 1))) > 35.0:
        return None
    return g


def _align_up(up: np.ndarray) -> np.ndarray:
    """Rotation matrix taking the unit vector `up` to (0, 1, 0) by the shortest rotation."""
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(up, y)
    sn, cs = np.linalg.norm(axis), float(up @ y)
    if sn < 1e-9:
        return np.eye(3)
    axis = axis / sn
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sn * K + (1 - cs) * (K @ K)


def landmarks_to_body(world: np.ndarray, vis: np.ndarray | None = None, vis_min: float = VIS_MIN, gravity=None):
    """MediaPipe world landmarks (N,33,3) -> (points3d (N,33,3), conf (N,33), view_deg (N,)).

    points3d is in the contract frame (x left, y up, z forward, origin = hip centre, yaw taken from the
    hip line, y = up). `gravity` is the up direction in the camera-up frame (see `estimate_gravity`);
    None assumes the camera is level. `view_deg` is the camera view relative to the subject:
    0 = the subject faces / turns its back to the camera (frontal), 90 = the camera sees a side view.
    """
    w = np.asarray(world, dtype=np.float64)
    single = w.ndim == 2
    if single:
        w = w[None]
        vis = None if vis is None else np.asarray(vis)[None]
    conf = np.ones(w.shape[:2]) if vis is None else np.clip(np.asarray(vis, dtype=np.float64), 0.0, 1.0)
    w = np.where((conf >= vis_min)[..., None], w, np.nan)
    c = _to_camera_up(w)  # rotate 180 deg about x: y up, z towards the camera (right-handed)
    cam_axis = np.array([0.0, 0.0, 1.0])
    if gravity is not None:
        Rg = _align_up(np.asarray(gravity, dtype=np.float64))
        c = c @ Rg.T
        cam_axis = Rg @ cam_axis
    cam_h = cam_axis * np.array([1.0, 0.0, 1.0])
    cam_h = cam_h / max(np.linalg.norm(cam_h), 1e-9)
    lh, rh = c[:, L_HIP], c[:, R_HIP]
    origin = _mid(lh, rh)
    hipline = lh - rh
    hipline = np.where(np.isfinite(hipline), hipline, c[:, L_SH] - c[:, R_SH])  # hips missing: shoulders
    x = _unit(hipline * np.array([1.0, 0.0, 1.0]))  # horizontal (camera-up is gravity)
    y = np.broadcast_to(np.array([0.0, 1.0, 0.0]), x.shape)
    z = np.cross(x, y)
    rel = c - origin[:, None, :]
    pts = np.stack([_dot(rel, x[:, None]), _dot(rel, y[:, None]), _dot(rel, z[:, None])], axis=-1)
    with np.errstate(invalid="ignore"):
        view = np.degrees(np.arccos(np.clip(np.abs(z @ cam_h), 0.0, 1.0)))  # forward . camera axis (horizontal)
    if single:
        return pts[0], conf[0], view[0]
    return pts, conf, view


def view_from_2d(img: np.ndarray, pts3d: np.ndarray, aspect: float = 1.0) -> np.ndarray:
    """Alternative view estimate: image shoulder width / torso length vs the same ratio in 3D.

    The image width of the shoulders shrinks with |cos(view)|; the 3D ratio is the unforeshortened
    one. Returns degrees (N,), NaN where the landmarks are missing. img is (N,33,2) normalised.
    """
    def d2(a, b):
        return np.hypot((img[:, a, 0] - img[:, b, 0]) * aspect, img[:, a, 1] - img[:, b, 1])

    sh2 = d2(L_SH, R_SH)
    sc = _mid(img[:, L_SH], img[:, R_SH])
    hc = _mid(img[:, L_HIP], img[:, R_HIP])
    torso2 = np.hypot((sc[:, 0] - hc[:, 0]) * aspect, sc[:, 1] - hc[:, 1])
    sh3 = np.linalg.norm(pts3d[:, L_SH] - pts3d[:, R_SH], axis=-1)
    torso3 = np.linalg.norm(_mid(pts3d[:, L_SH], pts3d[:, R_SH]) - _mid(pts3d[:, L_HIP], pts3d[:, R_HIP]), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosv = (sh2 / torso2) / (sh3 / torso3)
    return np.degrees(np.arccos(np.clip(cosv, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# view factors: which angles a given camera view can support
# ---------------------------------------------------------------------------
def view_factors(view_deg: np.ndarray | None, n: int) -> dict[str, np.ndarray]:
    """Per-frame multipliers (0..1) for the confidence of sagittal, frontal-plane and twist angles.

    sagittal (flexion): ~sin(view); frontal-plane (side bend, shoulder raise, abduction): ~cos(view);
    twist (shoulder line yaw vs hip line): ~sin^2(view), see below. Floors keep the 3D depth cue from being discarded entirely.
    Unknown view (None / NaN): 0.6 for all (neither confirmed nor excluded).
    """
    if view_deg is None:
        v = np.full(n, np.nan)
    else:
        v = np.asarray(view_deg, dtype=np.float64)
    s, c = np.sin(np.radians(v)), np.cos(np.radians(v))
    sag = SAGITTAL_FLOOR + (1 - SAGITTAL_FLOOR) * s
    fro = FRONTAL_FLOOR + (1 - FRONTAL_FLOOR) * c
    # twist: the yaw of the shoulder line against the hip line is a first-order image-plane signal only when
    # those lines point along the camera axis (side view); from the front it is a depth difference
    # (benchmark: MediaPipe twist error 37 deg frontal, 18 deg oblique, 8 deg side)
    twi = TWIST_FLOOR + (1 - TWIST_FLOOR) * s * s
    unk = np.isnan(v)
    sag, fro, twi = np.where(unk, 0.6, sag), np.where(unk, 0.6, fro), np.where(unk, 0.3, twi)
    return {"sagittal": sag, "frontal": fro, "twist": twi, "none": np.ones(n)}


# ---------------------------------------------------------------------------
# the angles
# ---------------------------------------------------------------------------
def anatomical_angles(points3d: np.ndarray, conf: np.ndarray, view_deg=None) -> dict:
    """Ergonomic angles from 3D joint positions in the contract frame.

    points3d: (33,3) or (N,33,3) metres, x left / y up / z forward, NaN = unknown.
    conf: (33,) or (N,33) in 0..1.   view_deg: optional scalar / (N,) camera view (0 frontal, 90 side).
    Returns {"angles": {name: (N,) deg (or scalar for one frame)}, "conf": {name: (N,) 0..1}}; names as in the
    module docstring, with `left_`/`right_` prefixes for the sided ones. NaN angle = not measurable.
    """
    p = np.asarray(points3d, dtype=np.float64)
    single = p.ndim == 2
    if single:
        p = p[None]
    cf = np.broadcast_to(np.asarray(conf, dtype=np.float64), p.shape[:2]) if np.ndim(conf) else np.full(p.shape[:2], float(conf))
    cf = np.where(np.isfinite(p).all(-1), np.nan_to_num(cf, nan=0.0), 0.0)
    N = p.shape[0]
    vf = view_factors(None if view_deg is None else np.broadcast_to(np.asarray(view_deg, dtype=np.float64), (N,)), N)

    ang: dict[str, np.ndarray] = {}
    cnf: dict[str, np.ndarray] = {}

    def put(name, value, joints, kind="none", cap=1.0):
        ang[name] = np.asarray(value, dtype=np.float64)
        base = np.min(np.stack([cf[:, j] for j in joints], axis=0), axis=0)
        c = np.minimum(base * vf[kind], cap)
        cnf[name] = np.where(np.isfinite(ang[name]), c, 0.0)

    sh_c, hip_c = _mid(p[:, L_SH], p[:, R_SH]), _mid(p[:, L_HIP], p[:, R_HIP])
    t = _unit(sh_c - hip_c)  # thorax Y: trunk axis
    s_line = p[:, L_SH] - p[:, R_SH]
    xt = _unit(_perp(s_line, t))
    zt = np.cross(xt, t)
    trunk_j = [L_SH, R_SH, L_HIP, R_HIP]

    put("trunk_flexion", np.degrees(np.arctan2(t[:, 2], t[:, 1])), trunk_j, "sagittal")
    put("trunk_side_bend", np.degrees(np.arcsin(np.clip(-t[:, 0], -1, 1))), trunk_j, "frontal")
    h_perp = _unit(_perp(p[:, L_HIP] - p[:, R_HIP], t))
    put("trunk_twist", _signed(t, h_perp, _unit(_perp(s_line, t))), trunk_j, "twist")

    # head / neck relative to the thorax
    ear_c = _mid(p[:, L_EAR], p[:, R_EAR])
    f = p[:, NOSE] - ear_c
    e = p[:, L_EAR] - p[:, R_EAR]

    def in_thorax(v):
        return _dot(v, xt), _dot(v, t), _dot(v, zt)

    fx, fy, fz = in_thorax(f)
    pitch = np.degrees(np.arctan2(-fy, np.hypot(fx, fz)))
    head_j = trunk_j + [NOSE, L_EAR, R_EAR]
    put("neck_flexion", pitch - NECK_NEUTRAL_DEG, head_j, "sagittal", cap=NECK_CONF_CAP)
    ex, ey, ez = in_thorax(e)
    put("neck_side_bend", np.degrees(np.arctan2(ey, np.hypot(ex, ez))), head_j, "frontal")
    yaw_nose = np.degrees(np.arctan2(fx, fz))
    yaw_ears = np.degrees(np.arctan2(-ez, ex))
    yaw_ears = np.where(np.abs(yaw_ears - yaw_nose) > 180, np.nan, yaw_ears)
    yaw = np.where(np.isfinite(yaw_ears), 0.5 * (yaw_nose + yaw_ears), yaw_nose)
    put("neck_twist", yaw, head_j, "twist")

    tilt = np.degrees(np.arcsin(np.clip(_dot(_unit(s_line), t), -1, 1)))  # + when the left shoulder is higher
    for side, sh, el, wr, hip, kn, an, ix, pk, sgn in (
        ("left", L_SH, L_EL, L_WR, L_HIP, L_KNEE, L_ANK, L_INDEX, L_PINKY, 1.0),
        ("right", R_SH, R_EL, R_WR, R_HIP, R_KNEE, R_ANK, R_INDEX, R_PINKY, -1.0),
    ):
        a = _unit(p[:, el] - p[:, sh])
        ax_, ay_, az_ = in_thorax(a)
        down = -ay_
        lat = sgn * ax_
        elev = np.degrees(np.arctan2(np.hypot(ax_, az_), down))
        behind = (az_ < 0) & (np.abs(az_) > np.abs(lat))
        arm_j = [sh, el] + [L_SH, R_SH, L_HIP, R_HIP]
        put(f"{side}_upper_arm_elev", elev, arm_j, "none")
        put(f"{side}_upper_arm_signed", np.where(behind, -elev, elev), arm_j, "none")
        # angle of the arm out of the frontal plane (flexion) / out of the sagittal plane (abduction): well
        # conditioned for a horizontal arm, where the atan2(component, down) form is not
        put(f"{side}_upper_arm_flexion", np.degrees(np.arcsin(np.clip(az_, -1, 1))), arm_j, "sagittal")
        put(f"{side}_upper_arm_abduction", np.degrees(np.arcsin(np.clip(lat, -1, 1))), arm_j, "frontal")
        put(f"{side}_shoulder_raise", sgn * tilt, [L_SH, R_SH, L_HIP, R_HIP], "frontal")
        put(f"{side}_elbow", 180.0 - _interior(p[:, sh], p[:, el], p[:, wr]), [sh, el, wr], "none")
        hand = _mid(p[:, ix], p[:, pk]) - p[:, wr]
        fore = p[:, wr] - p[:, el]
        wrist_dev = np.degrees(np.arccos(np.clip(_dot(_unit(fore), _unit(hand)), -1, 1)))
        put(f"{side}_wrist", wrist_dev, [el, wr, ix, pk], "none", cap=WRIST_CONF_CAP)
        put(f"{side}_knee", 180.0 - _interior(p[:, hip], p[:, kn], p[:, an]), [hip, kn, an], "sagittal")

    if single:
        return {"angles": {k: float(v[0]) for k, v in ang.items()}, "conf": {k: float(v[0]) for k, v in cnf.items()}}
    return {"angles": ang, "conf": cnf}
