"""In-house 3D kinematic body fitter (motion engine stage 2b, J2).

Licence-clean by construction: a small articulated skeleton (no SMPL, no learned body model) is
fitted per frame to MediaPipe's outputs with scipy least squares, then smoothed on the joint
angles with a constant-velocity RTS smoother.

Public contract
---------------
    points3d, conf = fit_sequence(landmarks_df, aspect=..., fps=...)

    points3d  (n_frames, 33, 3) float, metres, MediaPipe's 33 landmark ids.
              Body-centred frame: origin at the pelvis (mid-hip), y = up (gravity, camera assumed
              upright), x = the subject's left, z = forward (where the pelvis faces, projected on
              the horizontal plane). NaN where a joint is unknown (never invented).
    conf      (n_frames, 33) float in 0..1 (visibility x fit residual); 0 where points3d is NaN.

Model
-----
Pelvis root (position + yaw/roll/pitch) -> trunk (3 DOF) -> neck/head (3 DOF); shoulders ->
upper arm (3 DOF ball) -> elbow (hinge) -> wrist (3 DOF) ; hips -> thigh (3 DOF ball) -> knee
(hinge) -> ankle (2 DOF). Segment lengths are constant per person (robust medians of the world
landmarks over confident frames, left/right symmetric, anthropometric fallback) so bone length
is constant by construction.

Per-frame objective (all weighted by landmark visibility, robust soft-L1 loss):
  * 2D reprojection of every landmark through a pinhole camera (focal from a phone FOV
    assumption), in image-height units so the aspect ratio is respected;
  * agreement of bone *directions* with MediaPipe's world landmarks (supplies the depth sign);
  * joint limits (hard box bounds for hinges/spine/neck, penalties for hip/shoulder ranges);
  * weak pose prior and weak frame-to-frame term; warm start from the previous frame.
Afterwards each parameter channel is smoothed by an RTS smoother (so bone lengths stay constant
and the smoothing acts on angles, not positions).

Axes: internally the camera is OpenCV style (x right, y down, z away) and MediaPipe world
landmarks are taken to be axis-aligned with it (they are, for an upright camera).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

logger = logging.getLogger(__name__)

N_LM = 33
(NOSE, L_EYE_IN, L_EYE, L_EYE_OUT, R_EYE_IN, R_EYE, R_EYE_OUT, L_EAR, R_EAR, L_MOUTH, R_MOUTH,
 L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB,
 L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_FOOT, R_FOOT) = range(33)
# virtual points appended to the 33 landmarks (used only for direction terms)
V_HIPC, V_SHC, V_EARC = 33, 34, 35

# ---------------------------------------------------------------------------
# Parameter layout (38 values per frame)
# ---------------------------------------------------------------------------
P_T = slice(0, 3)  # pelvis position in the camera frame (m)
P_YAW, P_ROLL, P_PITCH = 3, 4, 5  # pelvis orientation, body axes (yaw about up, roll about fwd, pitch about left)
P_TRUNK = slice(6, 9)  # flexion (about x), lateral bend (about z), twist (about y)
P_NECK = slice(9, 12)  # flexion, lateral bend, twist
P_ARM = {"L": 12, "R": 19}  # shoulder rotvec(3), elbow flex, wrist pronation/flexion/deviation
P_LEG = {"L": 26, "R": 32}  # hip rotvec(3), knee flex, ankle plantar/inversion
N_P = 38

D2R = np.pi / 180.0
# box limits (radians) -- anatomical ranges
_LO = np.full(N_P, -np.inf)
_HI = np.full(N_P, np.inf)


def _setb(i, lo, hi):
    _LO[i], _HI[i] = lo, hi


_setb(P_YAW, -4 * np.pi, 4 * np.pi)
_setb(P_ROLL, -60 * D2R, 60 * D2R)
_setb(P_PITCH, -60 * D2R, 110 * D2R)
for _i, (_lo, _hi) in enumerate([(-35, 100), (-45, 45), (-60, 60)]):
    _setb(P_TRUNK.start + _i, _lo * D2R, _hi * D2R)
for _i, (_lo, _hi) in enumerate([(-50, 70), (-45, 45), (-80, 80)]):
    _setb(P_NECK.start + _i, _lo * D2R, _hi * D2R)
for _s, _o in P_ARM.items():
    for _i in range(3):
        _setb(_o + _i, -np.pi, np.pi)
    _setb(_o + 3, 0.0, 150 * D2R)  # elbow: no hyperextension
    _setb(_o + 4, -90 * D2R, 90 * D2R)  # forearm pronation
    _setb(_o + 5, -70 * D2R, 70 * D2R)  # wrist flexion
    _setb(_o + 6, -30 * D2R, 30 * D2R)  # wrist deviation
for _s, _o in P_LEG.items():
    for _i in range(3):
        _setb(_o + _i, -np.pi, np.pi)
    _setb(_o + 3, 0.0, 160 * D2R)  # knee: no hyperextension
    _setb(_o + 4, -50 * D2R, 30 * D2R)  # ankle plantar(-)/dorsi flexion
    _setb(_o + 5, -25 * D2R, 25 * D2R)  # inversion
LOWER = _LO
UPPER = _HI
# J10 deep bends: trunk flexion up to 130 deg (the head below the hips: picking from the floor)
UPPER_DEEP = _HI.copy()
UPPER_DEEP[P_TRUNK.start] = 130 * D2R

# per-parameter prior standard deviations (rad) pulling towards the neutral pose; joint
# angles that are poorly observed (twist, wrist) get the tightest priors
PRIOR_SD = np.full(N_P, 3.0)
PRIOR_SD[P_NECK] = [2.0, 1.5, 1.0]
for _o in P_ARM.values():
    PRIOR_SD[_o:_o + 3] = 3.0
    PRIOR_SD[_o + 4:_o + 7] = [0.8, 0.6, 0.4]
for _o in P_LEG.values():
    PRIOR_SD[_o:_o + 3] = 3.0
    PRIOR_SD[_o + 4:_o + 6] = [1.0, 0.5]
PRIOR_SD[P_T] = 1e3  # no prior on position / yaw
PRIOR_SD[P_YAW] = 1e3

# ---------------------------------------------------------------------------
# Skeleton (segment lengths)
# ---------------------------------------------------------------------------
# Anthropometric priors as fractions of stature (Drillis-Contini style), used as the fallback
# and to shrink noisy estimates; stature default 1.72 m.
STATURE = 1.72
_FRAC = {
    "hip_w": 0.105,  # hip joint centre to hip joint centre (MediaPipe hips)
    "sh_w": 0.215,  # shoulder joint to shoulder joint
    "trunk": 0.288,  # mid-hip to mid-shoulder
    "neck": 0.115,  # mid-shoulder to mid-ear
    "upper_arm": 0.186,
    "forearm": 0.146,
    "thigh": 0.245,
    "shank": 0.246,
}
SEGMENTS = tuple(_FRAC)


@dataclass
class Skeleton:
    """Per-person constant segment lengths (metres)."""

    lengths: dict[str, float] = field(default_factory=lambda: {k: v * STATURE for k, v in _FRAC.items()})
    n_obs: dict[str, int] = field(default_factory=dict)  # confident frames behind each estimate
    scale: float = 1.0  # person size relative to the prior (1.0 = 1.72 m)

    def __getitem__(self, k):
        return self.lengths[k]

    @property
    def s(self) -> float:
        """Body scale used for the fixed head/hand/foot offsets."""
        return self.scale


def estimate_skeleton(world: np.ndarray, vis: np.ndarray, min_vis: float = 0.6,
                      min_frames: int = 15) -> Skeleton:
    """Robust constant segment lengths from MediaPipe world landmarks.

    world (T, 33, 3) metres, vis (T, 33). Each length is the median over frames where both
    end landmarks are confident, pooled over left and right. The overall person scale is the
    median ratio of measured to prior lengths; per-segment estimates are clipped to
    [0.75, 1.25] x scale x prior, and fall back to scale x prior when unobserved.
    """
    T = world.shape[0]
    vis = np.nan_to_num(vis)

    def seg(a, b):
        d = np.linalg.norm(world[:, a] - world[:, b], axis=-1)
        ok = (vis[:, a] >= min_vis) & (vis[:, b] >= min_vis) & np.isfinite(d)
        return d[ok]

    def mid_dist(a1, a2, b1, b2):
        ma = 0.5 * (world[:, a1] + world[:, a2])
        mb = 0.5 * (world[:, b1] + world[:, b2])
        d = np.linalg.norm(ma - mb, axis=-1)
        ok = np.min(vis[:, [a1, a2, b1, b2]], axis=1) >= min_vis
        return d[ok & np.isfinite(d)]

    samples = {
        "hip_w": [seg(L_HIP, R_HIP)],
        "sh_w": [seg(L_SH, R_SH)],
        "trunk": [mid_dist(L_HIP, R_HIP, L_SH, R_SH)],
        "neck": [mid_dist(L_SH, R_SH, L_EAR, R_EAR)],
        "upper_arm": [seg(L_SH, L_EL), seg(R_SH, R_EL)],
        "forearm": [seg(L_EL, L_WR), seg(R_EL, R_WR)],
        "thigh": [seg(L_HIP, L_KNEE), seg(R_HIP, R_KNEE)],
        "shank": [seg(L_KNEE, L_ANK), seg(R_KNEE, R_ANK)],
    }
    meas, n_obs = {}, {}
    for k, parts in samples.items():
        pooled = np.concatenate(parts) if parts else np.zeros(0)
        n_obs[k] = int(len(pooled))
        if len(pooled) >= min_frames:
            meas[k] = float(np.median(pooled))
    prior = {k: v * STATURE for k, v in _FRAC.items()}
    ratios = [meas[k] / prior[k] for k in ("trunk", "upper_arm", "forearm", "thigh", "shank") if k in meas]
    scale = float(np.clip(np.median(ratios), 0.8, 1.25)) if len(ratios) >= 2 else 1.0
    lengths = {}
    for k in SEGMENTS:
        p = prior[k] * scale
        lengths[k] = float(np.clip(meas[k], 0.75 * p, 1.25 * p)) if k in meas else p
    # symmetric lower limb / upper limb ratios are already pooled; nothing more to do
    del T
    return Skeleton(lengths=lengths, n_obs=n_obs, scale=scale)


# ---------------------------------------------------------------------------
# Rotations and forward kinematics (batched over the leading axis)
# ---------------------------------------------------------------------------
def _rx(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = 1.0
    R[..., 1, 1] = c
    R[..., 1, 2] = -s
    R[..., 2, 1] = s
    R[..., 2, 2] = c
    return R


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 1, 1] = 1.0
    R[..., 0, 0] = c
    R[..., 0, 2] = s
    R[..., 2, 0] = -s
    R[..., 2, 2] = c
    return R


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 2, 2] = 1.0
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    return R


def _expmap(rv):
    """Rodrigues: rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    th = np.linalg.norm(rv, axis=-1)
    a = np.sinc(th / np.pi)  # sin(th)/th
    b = 0.5 * np.sinc(th / (2 * np.pi)) ** 2  # (1-cos th)/th^2
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -rv[..., 2], rv[..., 1]
    K[..., 1, 0], K[..., 1, 2] = rv[..., 2], -rv[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -rv[..., 1], rv[..., 0]
    I = np.broadcast_to(np.eye(3), K.shape)
    return I + a[..., None, None] * K + b[..., None, None] * (K @ K)


# camera <- body when the subject faces the camera upright: body x_left -> cam +x, y_up -> cam -y,
# z_fwd -> cam -z
R0 = np.diag([1.0, -1.0, -1.0])

# Fixed offsets in local segment frames (metres, for stature 1.72; scaled by skeleton.scale).
_HEAD = {  # relative to the mid-ear head centre, axes x_left, y_up, z_fwd
    NOSE: (0.0, -0.02, 0.110),
    L_EYE_IN: (0.017, 0.035, 0.088), L_EYE: (0.032, 0.035, 0.084), L_EYE_OUT: (0.047, 0.035, 0.076),
    R_EYE_IN: (-0.017, 0.035, 0.088), R_EYE: (-0.032, 0.035, 0.084), R_EYE_OUT: (-0.047, 0.035, 0.076),
    L_EAR: (0.075, 0.0, 0.0), R_EAR: (-0.075, 0.0, 0.0),
    L_MOUTH: (0.025, -0.075, 0.088), R_MOUTH: (-0.025, -0.075, 0.088),
}
_HAND = {  # left hand, relative to the wrist in the hand frame (palm medial = -x for the left)
    "pinky": (-0.012, -0.080, -0.030),
    "index": (-0.012, -0.095, 0.022),
    "thumb": (-0.012, -0.060, 0.050),
}
_FOOT = {"heel": (0.0, -0.080, -0.060), "toe": (0.0, -0.070, 0.150)}  # from the ankle, foot frame
_NECK_REST_ANGLE = 12 * D2R  # head centre sits slightly forward of the shoulder centre


_HEAD_IDS = np.array(list(_HEAD))
_HEAD_OFF = np.array([_HEAD[i] for i in _HEAD_IDS], float)  # (11, 3)
_HAND_OFF = np.array([_HAND[k] for k in ("pinky", "index", "thumb")], float)  # (3, 3)
_ARM_IDS = np.array([[L_EL, L_WR, L_PINKY, L_INDEX, L_THUMB], [R_EL, R_WR, R_PINKY, R_INDEX, R_THUMB]])
_LEG_IDS = np.array([[L_KNEE, L_ANK, L_HEEL, L_FOOT], [R_KNEE, R_ANK, R_HEEL, R_FOOT]])
_SIDE_SGN = np.array([1.0, -1.0])
_ARM_O = np.array([P_ARM["L"], P_ARM["R"]])
_LEG_O = np.array([P_LEG["L"], P_LEG["R"]])
# parameter index grids: (side, 7) for the arms, (side, 6) for the legs
_ARM_IX = _ARM_O[:, None] + np.arange(7)
_LEG_IX = _LEG_O[:, None] + np.arange(6)
_FOOT_OFF = np.array([_FOOT["heel"], _FOOT["toe"]], float)  # (2, 3)


class _FkConsts:
    """Per-skeleton constants of the forward kinematics (lengths and scaled fixed offsets), built
    once instead of on every evaluation."""

    def __init__(self, sk: Skeleton):
        L, s = sk.lengths, sk.s
        self.hw2, self.sw2 = L["hip_w"] / 2, L["sh_w"] / 2
        self.trunk = L["trunk"]
        self.neck_v = np.array([0.0, L["neck"] * np.cos(_NECK_REST_ANGLE), L["neck"] * np.sin(_NECK_REST_ANGLE)])
        self.head_off = (_HEAD_OFF * s).T  # (3, 11)
        self.ua, self.fa = L["upper_arm"], L["forearm"]
        self.th, self.sh = L["thigh"], L["shank"]
        # hand points per side: (2, 3 xyz, 3 points), the x offset mirrored for the right hand
        ho = np.empty((2, 3, 3))
        for i, sgn in enumerate(_SIDE_SGN):
            ho[i] = (_HAND_OFF * np.array([sgn, 1.0, 1.0]) * s).T
        self.hand_off = ho
        self.foot_off = (_FOOT_OFF * s).T  # (3, 2)


def _fk_consts(sk: Skeleton) -> _FkConsts:
    key = (tuple(sk.lengths.items()), sk.scale)
    c = getattr(sk, "_fk_cache", None)
    if c is None or c[0] != key:
        c = (key, _FkConsts(sk))
        sk._fk_cache = c
    return c[1]


def forward_kinematics(P: np.ndarray, sk: Skeleton) -> tuple[np.ndarray, dict]:
    """Params (B, 38) -> landmark positions (B, 36, 3) in the camera frame (33 + hip, shoulder,
    ear centres) and aux quantities for the joint-limit terms."""
    P = np.atleast_2d(P)
    B = P.shape[0]
    k = _fk_consts(sk)
    out = np.zeros((B, 36, 3))
    t = P[:, P_T]
    Rr = R0 @ _ry(P[:, P_YAW]) @ _rz(P[:, P_ROLL]) @ _rx(P[:, P_PITCH])
    out[:, L_HIP] = t + k.hw2 * Rr[:, :, 0]
    out[:, R_HIP] = t - k.hw2 * Rr[:, :, 0]
    out[:, V_HIPC] = t
    tr = P[:, P_TRUNK]
    Rt = Rr @ _ry(tr[:, 2]) @ _rz(tr[:, 1]) @ _rx(tr[:, 0])
    shc = t + k.trunk * Rt[:, :, 1]
    out[:, V_SHC] = shc
    out[:, L_SH] = shc + k.sw2 * Rt[:, :, 0]
    out[:, R_SH] = shc - k.sw2 * Rt[:, :, 0]
    nk = P[:, P_NECK]
    Rn = Rt @ _ry(nk[:, 2]) @ _rz(nk[:, 1]) @ _rx(nk[:, 0])
    head = shc + Rn @ k.neck_v
    out[:, V_EARC] = head
    out[:, _HEAD_IDS] = (head[:, None, :] + (Rn @ k.head_off).transpose(0, 2, 1))
    # limbs, both sides at once on a leading side axis: (2, B, ...)
    AP = P[:, _ARM_IX].transpose(1, 0, 2)  # (2, B, 7)
    LP = P[:, _LEG_IX].transpose(1, 0, 2)  # (2, B, 6)
    E = _expmap(np.concatenate([AP[..., :3], LP[..., :3]], axis=0))  # (4, B, 3, 3)
    Ea, El = E[:2], E[2:]
    sh = out[:, [L_SH, R_SH]].transpose(1, 0, 2)  # (2, B, 3)
    Rs = Rt[None] @ Ea
    el = sh - k.ua * Rs[..., :, 1]
    Rf = Rs @ _rx(-AP[..., 3])
    wr = el - k.fa * Rf[..., :, 1]
    Rh = Rf @ _ry(AP[..., 4]) @ _rx(AP[..., 5]) @ _rz(AP[..., 6])
    hand = wr[:, :, None, :] + (Rh @ k.hand_off[:, None]).transpose(0, 1, 3, 2)  # (2, B, 3, 3)
    arm_pts = np.concatenate([el[:, :, None], wr[:, :, None], hand], axis=2)  # (2, B, 5, 3)
    out[:, _ARM_IDS] = arm_pts.transpose(1, 0, 2, 3)
    hip = out[:, [L_HIP, R_HIP]].transpose(1, 0, 2)
    Rhp = Rr[None] @ El
    kn = hip - k.th * Rhp[..., :, 1]
    Rk = Rhp @ _rx(LP[..., 3])
    an = kn - k.sh * Rk[..., :, 1]
    Rf2 = Rk @ _rx(LP[..., 4]) @ _rz(LP[..., 5])
    foot = an[:, :, None, :] + (Rf2 @ k.foot_off).transpose(0, 1, 3, 2)  # (2, B, 2, 3)
    leg_pts = np.concatenate([kn[:, :, None], an[:, :, None], foot], axis=2)  # (2, B, 4, 3)
    out[:, _LEG_IDS] = leg_pts.transpose(1, 0, 2, 3)
    # unit-direction columns (thorax / pelvis frame) for the joint-limit terms
    aux = {"arm_loc": -Ea[..., :, 1], "leg_loc": -El[..., :, 1]}  # (2, B, 3) each
    return out, aux


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
SIGMA_IMG = 0.008  # image-height units (~6 px at 720p): MediaPipe localisation noise
SIGMA_DIR = 0.10  # world-direction unit-vector noise (tuned: 0.25 let the 2D terms dominate depth)
SIGMA_TEMPORAL = 0.30  # rad / frame
VIS_LO, VIS_HI = 0.25, 0.75  # visibility -> weight ramp

# image-landmark base weights (face and hand points are less reliable than the body joints)
W_IMG = np.ones(N_LM)
for _i in (L_EYE_IN, L_EYE, L_EYE_OUT, R_EYE_IN, R_EYE, R_EYE_OUT, L_MOUTH, R_MOUTH):
    W_IMG[_i] = 0.4
W_IMG[[NOSE, L_EAR, R_EAR]] = 0.8
for _i in (L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB):
    W_IMG[_i] = 0.35
for _i in (L_HEEL, R_HEEL, L_FOOT, R_FOOT):
    W_IMG[_i] = 0.6

# bones whose direction is compared with the world landmarks: (from, to, weight)
DIR_BONES = [
    (V_HIPC, V_SHC, 1.0), (V_SHC, V_EARC, 0.6), (R_HIP, L_HIP, 0.8), (R_SH, L_SH, 0.8),
    (L_SH, L_EL, 1.0), (L_EL, L_WR, 1.0), (R_SH, R_EL, 1.0), (R_EL, R_WR, 1.0),
    (L_HIP, L_KNEE, 1.0), (L_KNEE, L_ANK, 1.0), (R_HIP, R_KNEE, 1.0), (R_KNEE, R_ANK, 1.0),
    (L_ANK, L_FOOT, 0.5), (R_ANK, R_FOOT, 0.5), (V_EARC, NOSE, 0.4),
]
_BA = np.array([b[0] for b in DIR_BONES])
_BB = np.array([b[1] for b in DIR_BONES])
_BW = np.array([b[2] for b in DIR_BONES])
MAX_TRUNK_INCLINATION = 105 * D2R  # trunk axis vs gravity
MAX_TRUNK_INCLINATION_DEEP = 130 * D2R
N_RES = 2 * N_LM + 3 * len(DIR_BONES) + 9 + N_P + N_P  # reproj, dirs, limits, prior, temporal


@dataclass
class FrameObs:
    """Everything the objective needs for one frame."""

    uv: np.ndarray  # (33, 2) image coords in height units (x already times aspect), centred
    w_img: np.ndarray  # (33,) weights in 0..1
    wdir: np.ndarray  # (nb, 3) unit world-landmark directions (NaN when unavailable)
    w_dir: np.ndarray  # (nb,)
    prev: np.ndarray | None  # previous-frame params for the temporal term
    w_prev: float = 1.0
    Rcam: np.ndarray = field(default_factory=lambda: np.eye(3))  # camera <- gravity frame (pitch)
    deep: bool = False  # J10: allow trunk inclinations up to 130 deg


def _gate(vis: np.ndarray) -> np.ndarray:
    return np.clip((np.nan_to_num(vis) - VIS_LO) / (VIS_HI - VIS_LO), 0.0, 1.0)


_SGN_COL = _SIDE_SGN[:, None]  # (2, 1)


def _limit_terms(aux: dict) -> np.ndarray:
    """Anatomical range penalties (radians of violation / 0.05), shape (B, 8): per side (left,
    right) shoulder extension, arm across the chest, hip flexion, hip abduction."""
    d = aux["arm_loc"]  # (2, B, 3) thorax frame; (x_left, y_up, z_fwd)
    flex = np.arctan2(d[..., 2], -d[..., 1])  # + forward, 0 hanging
    out = _SGN_COL * d[..., 0]  # + away from the body
    h = aux["leg_loc"]
    hflex = np.arctan2(h[..., 2], -h[..., 1])
    hout = _SGN_COL * h[..., 0]
    cols = np.stack([
        np.maximum(0.0, -60 * D2R - flex) * (d[..., 1] < 0.7),  # shoulder extension
        np.maximum(0.0, -np.sin(30 * D2R) - out),  # arm across the chest
        np.maximum(0.0, hflex - 130 * D2R) + np.maximum(0.0, -25 * D2R - hflex),
        np.maximum(0.0, hout - np.sin(50 * D2R)) + np.maximum(0.0, -np.sin(30 * D2R) - hout),
    ], axis=-1)  # (2, B, 4)
    return cols.transpose(1, 0, 2).reshape(cols.shape[1], 8) / 0.05


_TMP_SCALE = np.ones(N_P)
_TMP_SCALE[P_T] = 0.2
_TMP_SCALE[P_YAW] = 0.2


def residuals(P: np.ndarray, obs: FrameObs, sk: Skeleton, f: float) -> np.ndarray:
    """Batched residual vector, shape (B, N_RES)."""
    P = np.atleast_2d(P)
    B = P.shape[0]
    pts, aux = forward_kinematics(P, sk)
    pc = pts[:, :N_LM] @ obs.Rcam.T  # gravity frame -> camera frame
    z = np.maximum(pc[:, :, 2], 1e-3)
    r = np.empty((B, N_RES))
    r[:, :N_LM] = (f * pc[:, :, 0] / z - obs.uv[:, 0]) * obs.w_img / SIGMA_IMG
    r[:, N_LM:2 * N_LM] = (f * pc[:, :, 1] / z - obs.uv[:, 1]) * obs.w_img / SIGMA_IMG
    d = pts[:, _BB] - pts[:, _BA]
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    wd = np.nan_to_num(obs.wdir)
    c0 = 2 * N_LM
    c1 = c0 + 3 * len(DIR_BONES)
    r[:, c0:c1] = ((d - wd[None]) * (obs.w_dir[None, :, None])).reshape(B, -1) / SIGMA_DIR
    r[:, c1:c1 + 8] = _limit_terms(aux)
    # gravity prior: the trunk is never upside down (shoulders below the hips)
    tr = pts[:, V_SHC] - pts[:, V_HIPC]
    incl = np.arccos(np.clip(-tr[:, 1] / np.maximum(np.linalg.norm(tr, axis=1), 1e-9), -1, 1))
    r[:, c1 + 8] = np.maximum(0.0, incl - (MAX_TRUNK_INCLINATION_DEEP if obs.deep else MAX_TRUNK_INCLINATION)) / 0.05
    c2 = c1 + 9
    r[:, c2:c2 + N_P] = P / PRIOR_SD
    if obs.prev is not None:
        r[:, c2 + N_P:] = (P - obs.prev) * obs.w_prev / SIGMA_TEMPORAL * _TMP_SCALE
    else:
        r[:, c2 + N_P:] = 0.0
    return r


_EPS_FD = 1e-6
_FD_STEPS = _EPS_FD * np.eye(N_P)


class _Problem:
    """Residual and finite-difference Jacobian of one frame's fit for scipy. The solver asks for the
    residual at a trial point and then, if the step is accepted, for the Jacobian at that same point:
    both come out of one batched evaluation of the point and its 38 perturbations (the evaluation
    cost is dominated by numpy call overhead, not by the batch size)."""

    def __init__(self, obs: FrameObs, sk: Skeleton, f: float):
        self.obs, self.sk, self.f = obs, sk, f
        self._x = None
        self._R = None

    def _eval(self, x: np.ndarray) -> np.ndarray:
        if self._x is None or not np.array_equal(self._x, x):
            R = residuals(np.vstack([x[None], x[None] + _FD_STEPS]), self.obs, self.sk, self.f)
            self._x, self._R = x.copy(), R
        return self._R

    def fun(self, x: np.ndarray) -> np.ndarray:
        return self._eval(x)[0]

    def jac(self, x: np.ndarray) -> np.ndarray:
        R = self._eval(x)
        return ((R[1:] - R[0][None]) / _EPS_FD).T


def _jacobian(x: np.ndarray, r0: np.ndarray, obs: FrameObs, sk: Skeleton, f: float) -> np.ndarray:
    X = np.repeat(x[None], N_P, axis=0) + _FD_STEPS
    R = residuals(X, obs, sk, f)
    return ((R - r0[None]) / _EPS_FD).T


def _solve(x0: np.ndarray, obs: FrameObs, sk: Skeleton, f: float, max_nfev: int):
    """Robust (soft-L1) bounded trust-region least squares of one frame from x0."""
    prob = _Problem(obs, sk, f)
    return least_squares(prob.fun, x0, jac=prob.jac, bounds=(LOWER, UPPER_DEEP if obs.deep else UPPER), method="trf",
                         loss="soft_l1", f_scale=2.0, max_nfev=max_nfev, x_scale=1.0)


# ---------------------------------------------------------------------------
# Initialisation from the world landmarks
# ---------------------------------------------------------------------------
def _euler_from_matrix(M: np.ndarray) -> tuple[float, float, float]:
    """M = Ry(yaw) Rz(roll) Rx(pitch) -> (yaw, roll, pitch)."""
    roll = np.arcsin(np.clip(M[1, 0], -1, 1))
    yaw = np.arctan2(-M[2, 0], M[0, 0])
    pitch = np.arctan2(-M[1, 2], M[1, 1])
    return yaw, roll, pitch


def initial_params(obs_uv: np.ndarray, vis: np.ndarray, world: np.ndarray, f: float,
                   sk: Skeleton, Rcam: np.ndarray | None = None) -> np.ndarray:
    """Neutral pose, oriented from the world landmarks (left/right hip line gives the facing
    direction incl. the facing-away case), placed by back-projecting the mid-hip pixel at the
    depth that matches the trunk length."""
    P = np.zeros(N_P)
    ok_world = np.all(np.isfinite(world[[L_HIP, R_HIP]]))
    xb = None
    if ok_world:
        xb = world[L_HIP] - world[R_HIP]
    elif np.all(np.isfinite(world[[L_SH, R_SH]])):
        xb = world[L_SH] - world[R_SH]
    if xb is not None and np.linalg.norm(xb) > 1e-6:
        xb = xb / np.linalg.norm(xb)
        yb = np.array([0.0, -1.0, 0.0])
        yb = yb - xb * (yb @ xb)
        if np.linalg.norm(yb) > 1e-3:
            yb /= np.linalg.norm(yb)
            zb = np.cross(xb, yb)
            Rr = np.stack([xb, yb, zb], axis=1)
            yaw, roll, pitch = _euler_from_matrix(R0.T @ Rr)
            P[P_YAW], P[P_ROLL], P[P_PITCH] = yaw, np.clip(roll, -1.0, 1.0), pitch
    hipc = np.nanmean(obs_uv[[L_HIP, R_HIP]], axis=0)
    shc = np.nanmean(obs_uv[[L_SH, R_SH]], axis=0)
    img_trunk = np.linalg.norm(shc - hipc)
    zdepth = f * sk["trunk"] / max(img_trunk, 0.02) if np.isfinite(img_trunk) else 4.0
    zdepth = float(np.clip(zdepth, 1.0, 15.0))
    t_cam = np.array([hipc[0] * zdepth / f, hipc[1] * zdepth / f, zdepth])
    P[P_T] = t_cam if Rcam is None else Rcam.T @ t_cam
    for o in P_ARM.values():
        P[o + 3] = 0.15
    for o in P_LEG.values():
        P[o + 3] = 0.05
    return P


# ---------------------------------------------------------------------------
# RTS smoother (constant velocity, per channel)
# ---------------------------------------------------------------------------
def rts_smooth(y: np.ndarray, valid: np.ndarray, sigma: np.ndarray, accel_sd: np.ndarray,
               dt: float, mult: np.ndarray | None = None, gate: float = 3.5) -> np.ndarray:
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother, vectorised over channels.

    y (T, C) measurements, valid (T,) bool, sigma (C,) measurement sd, accel_sd (C,) process
    (acceleration) sd, mult (T,) optional measurement-noise multiplier per frame. Innovations
    beyond `gate` sd inflate the measurement variance (robust against 1-2 frame outliers).
    Frames where `valid` is False are bridged by prediction. Returns (T, C).
    """
    T, C = y.shape
    q = accel_sd ** 2
    Q00, Q01, Q11 = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt
    x = np.zeros((T, C, 2))
    Pm = np.zeros((T, C, 2, 2))  # filtered cov
    xp = np.zeros((T, C, 2))
    Pp = np.zeros((T, C, 2, 2))
    started = False
    xk = np.zeros((C, 2))
    Pk = np.zeros((C, 2, 2))
    for t in range(T):
        if started:
            xk = np.stack([xk[:, 0] + dt * xk[:, 1], xk[:, 1]], axis=1)
            a, b, c, d = Pk[:, 0, 0], Pk[:, 0, 1], Pk[:, 1, 0], Pk[:, 1, 1]
            n00 = a + dt * (b + c) + dt * dt * d + Q00
            n01 = b + dt * d + Q01
            n10 = c + dt * d + Q01
            n11 = d + Q11
            Pk = np.stack([np.stack([n00, n01], 1), np.stack([n10, n11], 1)], 1)
        xp[t], Pp[t] = xk, Pk
        if valid[t]:
            if not started:
                xk = np.stack([y[t], np.zeros(C)], axis=1)
                Pk = np.zeros((C, 2, 2))
                Pk[:, 0, 0] = sigma ** 2
                Pk[:, 1, 1] = (accel_sd * 5 * dt) ** 2
                started = True
            else:
                Rm = sigma ** 2 * (1.0 if mult is None else mult[t])
                innov = y[t] - xk[:, 0]
                S = Pk[:, 0, 0] + Rm
                zscore = np.abs(innov) / np.sqrt(S)
                Rm = np.where(zscore > gate, Rm * (zscore / gate) ** 2, Rm)
                S = Pk[:, 0, 0] + Rm
                K0, K1 = Pk[:, 0, 0] / S, Pk[:, 1, 0] / S
                xk = np.stack([xk[:, 0] + K0 * innov, xk[:, 1] + K1 * innov], axis=1)
                P00 = Pk[:, 0, 0] * (1 - K0)
                P01 = Pk[:, 0, 1] * (1 - K0)
                P10 = Pk[:, 1, 0] - K1 * Pk[:, 0, 0]
                P11 = Pk[:, 1, 1] - K1 * Pk[:, 0, 1]
                Pk = np.stack([np.stack([P00, P01], 1), np.stack([P10, P11], 1)], 1)
        x[t], Pm[t] = xk, Pk
    xs = x.copy()
    Ps = Pm.copy()
    F = np.array([[1.0, dt], [0.0, 1.0]])
    for t in range(T - 2, -1, -1):
        Pp1 = Pp[t + 1]
        det = Pp1[:, 0, 0] * Pp1[:, 1, 1] - Pp1[:, 0, 1] * Pp1[:, 1, 0]
        det = np.where(np.abs(det) < 1e-30, 1e-30, det)
        inv = np.stack([np.stack([Pp1[:, 1, 1], -Pp1[:, 0, 1]], 1),
                        np.stack([-Pp1[:, 1, 0], Pp1[:, 0, 0]], 1)], 1) / det[:, None, None]
        G = np.einsum("cij,jk,ckl->cil", Pm[t], F.T, inv)
        xs[t] = x[t] + np.einsum("cij,cj->ci", G, xs[t + 1] - xp[t + 1])
        Ps[t] = Pm[t] + G @ (Ps[t + 1] - Pp[t + 1]) @ np.swapaxes(G, 1, 2)
    return xs[:, :, 0]


# ---------------------------------------------------------------------------
# Sequence fitting
# ---------------------------------------------------------------------------
@dataclass
class FitConfig:
    fov_diag_f: float = 0.60  # focal length / image diagonal (26 mm-equivalent phone main camera)
    min_core_joints: int = 3  # of shoulders+hips (4) with weight > 0 needed to fit a frame
    min_total_weight: float = 6.0  # sum of image weights needed (guards near-empty frames)
    max_nfev: int = 25
    smooth: bool = True
    max_gap_frames: int = 12  # unfitted gaps longer than this are not bridged
    accel_sd_joint: float = 12.0  # rad/s^2
    accel_sd_root: float = 6.0
    conf_floor: float = 0.1  # landmarks below this confidence are returned as NaN
    cam_pitch_deg: float | None = None  # camera pitch down; None = estimate from the clip
    pitch_grid_deg: tuple = (0.0, 10.0, 20.0, 30.0, 40.0)  # camera looks level or down
    pitch_frames: int = 24  # frames used for the pitch search
    max_trunk_inclination_deg: float = 100.0  # frames beyond this are returned as unknown
    # J10: score deep bends. Beyond max_trunk_inclination_deg a frame is still kept (up to deep_max_inclination_deg)
    # when the trunk got there continuously (a bend ramps in; a detector inversion jumps), see trunk_continuity
    deep_bends: bool = False
    deep_max_inclination_deg: float = 130.0
    deep_max_step_deg: float = 25.0  # largest frame-to-frame trunk inclination change of a continuous ramp


@dataclass
class FitResult:
    points3d: np.ndarray  # (T, 33, 3) body frame (y up, x left, z fwd), NaN unknown
    conf: np.ndarray  # (T, 33)
    params: np.ndarray  # (T, 38) smoothed params (NaN rows where unfitted)
    raw_params: np.ndarray  # (T, 38) per-frame solutions before smoothing
    fitted: np.ndarray  # (T,) bool
    cost: np.ndarray  # (T,) final per-frame robust cost
    skeleton: Skeleton
    focal: float
    seconds: float = 0.0
    cam_pitch_deg: float = 0.0
    g_points: np.ndarray | None = None  # (T, 36, 3) gravity-aligned camera-axes frame
    deep_bends: bool = False  # fitted with cfg.deep_bends (the trunk may be beyond 100 deg)


def landmarks_to_arrays(df: pd.DataFrame, n_frames: int | None = None):
    """landmarks.parquet-style long table -> img (T,33,3: x,y,vis), world (T,33,3), world_vis."""
    T = int(df["frame_idx"].max()) + 1 if n_frames is None else n_frames
    img = np.full((T, N_LM, 3), np.nan)
    world = np.full((T, N_LM, 3), np.nan)
    wvis = np.zeros((T, N_LM))
    fi = df["frame_idx"].to_numpy()
    li = df["landmark_id"].to_numpy()
    keep = (fi < T) & (li < N_LM)
    fi, li = fi[keep], li[keep]
    img[fi, li, 0] = df["img_x"].to_numpy(float)[keep]
    img[fi, li, 1] = df["img_y"].to_numpy(float)[keep]
    img[fi, li, 2] = df["img_visibility"].to_numpy(float)[keep]
    world[fi, li] = df[["world_x", "world_y", "world_z"]].to_numpy(float)[keep]
    wv = "world_visibility" if "world_visibility" in df else "img_visibility"
    wvis[fi, li] = df[wv].to_numpy(float)[keep]
    img[..., 2] = np.nan_to_num(img[..., 2])
    return img, world, np.nan_to_num(wvis)


def _frame_obs(img_t, world_t, wvis_t, aspect):
    xy = img_t[:, :2]
    vis = img_t[:, 2]
    uv = np.stack([(xy[:, 0] - 0.5) * aspect, xy[:, 1] - 0.5], axis=1)
    finite = np.all(np.isfinite(uv), axis=1)
    w = _gate(vis) * W_IMG * finite
    uv = np.nan_to_num(uv)
    # world directions (incl. virtual points)
    w3 = np.concatenate([world_t, np.stack([
        0.5 * (world_t[L_HIP] + world_t[R_HIP]),
        0.5 * (world_t[L_SH] + world_t[R_SH]),
        0.5 * (world_t[L_EAR] + world_t[R_EAR])])])
    v3 = np.concatenate([wvis_t, [min(wvis_t[L_HIP], wvis_t[R_HIP]), min(wvis_t[L_SH], wvis_t[R_SH]),
                                  min(wvis_t[L_EAR], wvis_t[R_EAR])]])
    d = w3[_BB] - w3[_BA]
    n = np.linalg.norm(d, axis=1)
    okd = np.isfinite(n) & (n > 1e-4)
    wdir = np.where(okd[:, None], d / np.where(okd, n, 1.0)[:, None], np.nan)
    wd = _gate(np.minimum(v3[_BA], v3[_BB])) * _BW * okd
    return uv, w, wdir, wd


def _body_frame_points(cam: np.ndarray) -> np.ndarray:
    """Camera-frame points (T, N, 3) -> body frame (y up = -y_cam, z fwd = pelvis facing projected
    on the horizontal plane, x left), origin at the mid-hip. Camera assumed upright."""
    T = cam.shape[0]
    out = np.full(cam.shape, np.nan)
    up = np.array([0.0, -1.0, 0.0])
    for t in range(T):
        p = cam[t]
        if not np.all(np.isfinite(p[[L_HIP, R_HIP]])):
            continue
        left = p[L_HIP] - p[R_HIP]
        left = left - up * (left @ up)
        n = np.linalg.norm(left)
        if n < 1e-6:
            continue
        left /= n
        fwd = np.cross(left, up)  # x_left x y_up = z_fwd
        origin = 0.5 * (p[L_HIP] + p[R_HIP])
        B = np.stack([left, up, fwd], axis=1)  # columns = body axes in the camera frame
        out[t] = (p - origin) @ B
    return out


def _lm_conf(res_px_units: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Per-landmark confidence from visibility and the normalised reprojection residual."""
    g = np.clip((np.nan_to_num(vis) - 0.15) / 0.6, 0.0, 1.0)
    return g * np.exp(-0.5 * (res_px_units / 4.0) ** 2)


def fit_sequence_full(landmarks: pd.DataFrame | tuple, aspect: float = 16 / 9, fps: float = 25.0,
                      cfg: FitConfig | None = None, n_frames: int | None = None) -> FitResult:
    """Fit the kinematic body to a clip. `landmarks` is the landmarks.parquet table, or a tuple
    (img (T,33,3: x,y,vis in 0..1), world (T,33,3 metres), world_vis (T,33))."""
    import time

    cfg = cfg or FitConfig()
    t0 = time.time()
    if isinstance(landmarks, pd.DataFrame):
        img, world, wvis = landmarks_to_arrays(landmarks, n_frames)
    else:
        img, world, wvis = landmarks
    T = img.shape[0]
    f = cfg.fov_diag_f * float(np.sqrt(1.0 + aspect ** 2))
    sk = estimate_skeleton(world, wvis)
    if cfg.cam_pitch_deg is not None:
        pitch = cfg.cam_pitch_deg * D2R
    else:
        pitch = estimate_cam_pitch(img, world, wvis, aspect, f, sk, cfg)
    Rcam = _rx(np.array(pitch))
    raw = np.full((T, N_P), np.nan)
    cost = np.full(T, np.nan)
    fitted = np.zeros(T, bool)
    resid_norm = np.full((T, N_LM), np.inf)
    prev = None
    prev_t = -10 ** 9
    for t in range(T):
        uv, w, wdir, wd = _frame_obs(img[t], world[t], wvis[t], aspect)
        core = (w[[L_SH, R_SH, L_HIP, R_HIP]] > 0).sum()
        if core < cfg.min_core_joints or w.sum() < cfg.min_total_weight:
            continue
        use_prev = prev is not None and (t - prev_t) <= cfg.max_gap_frames
        obs = FrameObs(uv=uv, w_img=w, wdir=wdir, w_dir=wd, prev=prev if use_prev else None,
                       w_prev=1.0, Rcam=Rcam, deep=cfg.deep_bends)
        starts = []
        if use_prev:
            starts.append(prev)
        starts.append(initial_params(np.where(w[:, None] > 0, uv, np.nan), img[t, :, 2], world[t], f, sk, Rcam))
        best = None
        for x0 in starts:
            x0 = np.clip(x0, LOWER + 1e-9, UPPER - 1e-9)
            sol = _solve(x0, obs, sk, f, cfg.max_nfev)
            if best is None or sol.cost < best.cost:
                best = sol
            if use_prev and sol.cost < 25.0 + 2.0 * w.sum():  # warm start fits: skip the cold start
                break
        x = best.x
        raw[t] = x
        cost[t] = best.cost
        fitted[t] = True
        prev, prev_t = x, t
        pts, _ = forward_kinematics(x, sk)
        pc = pts[0, :N_LM] @ Rcam.T
        z = np.maximum(pc[:, 2], 1e-3)
        du = (f * pc[:, 0] / z - uv[:, 0]) / SIGMA_IMG
        dv = (f * pc[:, 1] / z - uv[:, 1]) / SIGMA_IMG
        resid_norm[t] = np.hypot(du, dv)

    params = raw.copy()
    if cfg.smooth and fitted.sum() >= 3:
        params = _smooth_params(raw, fitted, cost, fps, cfg)

    cam = np.full((T, 36, 3), np.nan)
    if fitted.any():
        idx = np.where(fitted)[0]
        cam_pts, _ = forward_kinematics(params[idx], sk)
        cam[idx] = cam_pts
    pts_body = _body_frame_points(cam)
    # a trunk beyond the inclination limit is a detector inversion, not a posture: unknown
    tr = cam[:, V_SHC] - cam[:, V_HIPC]
    with np.errstate(all="ignore"):
        incl = np.degrees(np.arccos(np.clip(-tr[:, 1] / np.linalg.norm(tr, axis=1), -1, 1)))
    if cfg.deep_bends:
        upside_down = ~trunk_continuity(incl, fitted, cfg.max_trunk_inclination_deg, cfg.deep_max_inclination_deg,
                                        cfg.deep_max_step_deg, cfg.max_gap_frames)
        upside_down &= np.isfinite(incl)
    else:
        upside_down = incl > cfg.max_trunk_inclination_deg
    pts_body = pts_body[:, :N_LM]

    # confidence: visibility x residual; mid joints inherit support from their neighbours
    vis = img[..., 2]
    conf = np.zeros((T, N_LM))
    ok = fitted[:, None] & np.isfinite(resid_norm)
    conf[ok] = _lm_conf(resid_norm[ok], vis[ok])
    _inherit_conf(conf)
    conf[~fitted | upside_down] = 0.0
    pts_body[conf < cfg.conf_floor] = np.nan
    conf = np.where(np.all(np.isfinite(pts_body), axis=-1), conf, 0.0)
    return FitResult(points3d=pts_body, conf=np.clip(conf, 0, 1), params=params, raw_params=raw,
                     fitted=fitted, cost=cost, skeleton=sk, focal=f, seconds=time.time() - t0,
                     cam_pitch_deg=float(np.degrees(pitch)), g_points=cam, deep_bends=cfg.deep_bends)


def trunk_continuity(incl: np.ndarray, fitted: np.ndarray, limit: float, hard: float, max_step: float,
                     max_gap: int) -> np.ndarray:
    """(T,) True where the trunk inclination (deg from vertical) is acceptable: at most `limit`, or up to `hard`
    when it is reached continuously, i.e. the previous fitted frame (within max_gap frames) was acceptable and the
    inclination moved by at most max_step deg. A genuine deep bend ramps in over several frames; a detector
    inversion flips from upright to upside down in one."""
    T = len(incl)
    ok = np.zeros(T, bool)
    last = None
    for t in range(T):
        if not fitted[t] or not np.isfinite(incl[t]):
            continue
        if incl[t] <= limit:
            ok[t] = True
        elif incl[t] <= hard and last is not None and t - last <= max_gap and ok[last] \
                and abs(incl[t] - incl[last]) <= max_step:
            ok[t] = True
        last = t
    return ok


def estimate_cam_pitch(img, world, wvis, aspect, f, sk, cfg: FitConfig) -> float:
    """Camera pitch (rad, down positive) from the consistency between the 2D landmarks (which
    see the camera tilt) and the world landmarks (gravity aligned): the pitch that minimises the
    summed fit cost over a few well-observed frames. Parabolic refinement of a coarse grid."""
    T = img.shape[0]
    cand = []
    for t in range(T):
        uv, w, wdir, wd = _frame_obs(img[t], world[t], wvis[t], aspect)
        if (w[[L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE]] > 0.5).sum() >= 5 and wd.sum() > 6:
            cand.append(t)
    if len(cand) < 6:
        return 15 * D2R
    sel = np.array(cand)[np.linspace(0, len(cand) - 1, min(cfg.pitch_frames, len(cand))).astype(int)]
    grid = np.array(cfg.pitch_grid_deg) * D2R
    costs = np.zeros(len(grid))
    for gi, ph in enumerate(grid):
        Rc = _rx(np.array(ph))
        for t in sel:
            uv, w, wdir, wd = _frame_obs(img[t], world[t], wvis[t], aspect)
            obs = FrameObs(uv=uv, w_img=w, wdir=wdir, w_dir=wd, prev=None, Rcam=Rc)
            x0 = np.clip(initial_params(np.where(w[:, None] > 0, uv, np.nan), img[t, :, 2], world[t], f, sk, Rc),
                         LOWER + 1e-9, UPPER - 1e-9)
            sol = _solve(x0, obs, sk, f, 15)
            costs[gi] += sol.cost
    k = int(np.argmin(costs))
    if 0 < k < len(grid) - 1:
        a, b, c = costs[k - 1], costs[k], costs[k + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den > 1e-9 else 0.0
        return float(grid[k] + np.clip(off, -1, 1) * (grid[1] - grid[0]))
    return float(grid[k])


def _inherit_conf(conf: np.ndarray) -> None:
    """A joint between two supported joints (elbow, knee) is constrained by both neighbours
    through the constant bone lengths, so it keeps a fraction of their support."""
    for mid, a, b in ((L_EL, L_SH, L_WR), (R_EL, R_SH, R_WR), (L_KNEE, L_HIP, L_ANK),
                      (R_KNEE, R_HIP, R_ANK)):
        conf[:, mid] = np.maximum(conf[:, mid], 0.5 * np.minimum(conf[:, a], conf[:, b]))


def _smooth_params(raw, fitted, cost, fps, cfg: FitConfig) -> np.ndarray:
    T = raw.shape[0]
    dt = 1.0 / fps
    y = raw.copy()
    idx = np.where(fitted)[0]
    y[idx, P_YAW] = np.unwrap(raw[idx, P_YAW])
    y = np.where(np.isfinite(y), y, 0.0)
    sigma = np.full(N_P, 0.06)  # rad measurement sd of a per-frame solution
    sigma[P_T] = 0.03
    accel = np.full(N_P, cfg.accel_sd_joint)
    accel[P_T] = 1.5  # m/s^2
    accel[[P_YAW, P_ROLL, P_PITCH]] = cfg.accel_sd_root
    med = np.nanmedian(cost[fitted]) if fitted.any() else 1.0
    mult = np.ones(T)
    mult[fitted] = np.clip(cost[fitted] / max(med, 1e-6), 1.0, 25.0)
    out = np.full((T, N_P), np.nan)
    # smooth each run of fitted frames (gaps longer than max_gap_frames break the run)
    runs, start, last = [], None, None
    for t in idx:
        if start is None:
            start = last = t
        elif t - last > cfg.max_gap_frames:
            runs.append((start, last))
            start = last = t
        else:
            last = t
    runs.append((start, last))
    for a, b in runs:
        seg = slice(a, b + 1)
        sm = rts_smooth(y[seg], fitted[seg], sigma, accel, dt, mult[seg])
        out[seg] = sm
    out[~fitted] = np.nan
    out = np.where(fitted[:, None], np.clip(out, LOWER, UPPER_DEEP if cfg.deep_bends else UPPER), np.nan)
    return out


def fit_sequence(landmarks: pd.DataFrame | tuple, aspect: float = 16 / 9, fps: float = 25.0,
                 cfg: FitConfig | None = None, n_frames: int | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Contract entry point: returns (points3d (T,33,3) metres, conf (T,33)). See module doc."""
    r = fit_sequence_full(landmarks, aspect=aspect, fps=fps, cfg=cfg, n_frames=n_frames)
    return r.points3d, r.conf


def to_long_table(points3d: np.ndarray, conf: np.ndarray, timestamps: np.ndarray | None = None
                  ) -> pd.DataFrame:
    """(T,33,3)+(T,33) -> long table for landmarks_fit3d.parquet."""
    from ergocheck.pose import LANDMARK_NAMES

    T = points3d.shape[0]
    fi = np.repeat(np.arange(T), N_LM)
    li = np.tile(np.arange(N_LM), T)
    ts = np.repeat(timestamps if timestamps is not None else np.arange(T, dtype=float), N_LM)
    return pd.DataFrame({
        "frame_idx": fi, "timestamp_s": ts, "landmark_id": li,
        "landmark_name": [LANDMARK_NAMES[i] for i in li],
        "x": points3d[:, :, 0].ravel(), "y": points3d[:, :, 1].ravel(),
        "z": points3d[:, :, 2].ravel(), "conf": conf.ravel(),
    })


# ---------------------------------------------------------------------------
# Helpers for tests / evaluation: synthetic data and angle definitions
# ---------------------------------------------------------------------------
def project(cam_pts: np.ndarray, f: float, aspect: float) -> np.ndarray:
    """Camera-frame points (..., 3) -> normalised image coords (0..1, y down)."""
    z = np.maximum(cam_pts[..., 2], 1e-6)
    u = f * cam_pts[..., 0] / z / aspect + 0.5
    v = f * cam_pts[..., 1] / z + 0.5
    return np.stack([u, v], axis=-1)


def body_to_zup(points: np.ndarray) -> np.ndarray:
    """Body frame (x_left, y_up, z_fwd) -> right-handed z-up frame (fwd, left, up) used by the
    benchmark's Xsens angle definitions."""
    return np.stack([points[..., 2], points[..., 0], points[..., 1]], axis=-1)


def camera_to_zup(points: np.ndarray) -> np.ndarray:
    """Camera/MediaPipe-world frame (x right, y down, z away) -> (fwd=z, left=-x, up=-y)."""
    return np.stack([points[..., 2], -points[..., 0], -points[..., 1]], axis=-1)


def angles_from_points(zup: np.ndarray) -> dict[str, np.ndarray]:
    """Trunk flexion/side-bend/twist, elbow, knee and upper-arm elevation from 33-landmark
    positions in a z-up frame, using the same definitions as the Xsens ground truth."""
    from ergocheck.bench import xsens_gt

    pos = {
        "RightUpperLeg": zup[:, R_HIP], "LeftUpperLeg": zup[:, L_HIP],
        "RightUpperArm": zup[:, R_SH], "LeftUpperArm": zup[:, L_SH],
        "RightForearm": zup[:, R_EL], "LeftForearm": zup[:, L_EL],
        "RightHand": zup[:, R_WR], "LeftHand": zup[:, L_WR],
        "RightLowerLeg": zup[:, R_KNEE], "LeftLowerLeg": zup[:, L_KNEE],
        "RightFoot": zup[:, R_ANK], "LeftFoot": zup[:, L_ANK],
    }
    with np.errstate(all="ignore"):
        a = xsens_gt.trunk_angles(pos)
        out = {"trunk_flexion": a["trunk_flexion"], "trunk_side_bend": a["trunk_side_bend"],
               "trunk_twist": a["trunk_twist"]}
        for side in ("left", "right"):
            arm = xsens_gt.arm_angles(pos, side)
            out[f"{side}_upper_arm"] = arm["upper_arm_elev"]
            out[f"{side}_lower_arm"] = arm["elbow"]
            out[f"{side}_knee"] = xsens_gt.knee_flexion(pos, side)
    return out
