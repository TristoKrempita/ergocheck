"""Synthetic training data for the 2D -> 3D lifter: mocap joints -> random camera -> noisy 2D keypoints.

Everything is numpy (no torch), vectorised over a batch of sequences.

Frames
------
mocap world: x = subject's left, y = up, z = forward (right-handed), metres.
camera (gravity-aligned target frame): x right, y down, z away. The MediaPipe world / fit3d convention:
    cam = (-x, -y, z) for a camera looking along +z. A camera pitch (looking down) tilts the *image*
    only; the lifter target stays gravity aligned (what `angles3d` needs).
Image coordinates are in image-height units, origin at the image centre: u = f * x / z, v = f * y / z
(the engine's `(img_x - 0.5) * aspect, img_y - 0.5`), f = 0.5 / tan(vfov / 2).

Noise model: see `NoiseModel`; statistics come from MediaPipe output on the TUNING clips only
(`scripts/lifter_noise_stats.py` -> `noise_stats.json`), the rest are stated heuristics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ergocheck.lift.mocap import J, NJ

# left/right partner of every joint (nose maps to itself)
FLIP = np.array([J["nose"], J["r_ear"], J["l_ear"], J["r_shoulder"], J["l_shoulder"], J["r_elbow"],
                 J["l_elbow"], J["r_wrist"], J["l_wrist"], J["r_hip"], J["l_hip"], J["r_knee"], J["l_knee"],
                 J["r_ankle"], J["l_ankle"]])
PAIRS = [(J["l_ear"], J["r_ear"]), (J["l_shoulder"], J["r_shoulder"]), (J["l_elbow"], J["r_elbow"]),
         (J["l_wrist"], J["r_wrist"]), (J["l_hip"], J["r_hip"]), (J["l_knee"], J["r_knee"]),
         (J["l_ankle"], J["r_ankle"])]
BODY_CORE = [J["l_shoulder"], J["r_shoulder"], J["l_hip"], J["r_hip"]]
HEAD = [J["nose"], J["l_ear"], J["r_ear"]]


def mirror(joints: np.ndarray) -> np.ndarray:
    """Left/right mirror of mocap joints (..., NJ, 3): negate x, swap partners."""
    out = joints[..., FLIP, :].copy()
    out[..., 0] *= -1.0
    return out


# ---------------------------------------------------------------------------
# cameras
# ---------------------------------------------------------------------------
@dataclass
class Camera:
    yaw: np.ndarray       # (B,) deg, subject heading relative to the camera (0 = facing away, 180 = facing camera)
    pitch: np.ndarray     # (B,) deg, camera looking down is positive
    roll: np.ndarray      # (B,) deg
    dist: np.ndarray      # (B,) m, subject-to-camera distance along the optical axis
    height: np.ndarray    # (B,) m, camera height above the floor
    lateral: np.ndarray   # (B,) m, subject offset to the right of the optical axis
    vfov: np.ndarray      # (B,) deg
    aspect: np.ndarray    # (B,) width / height

    @property
    def focal(self) -> np.ndarray:
        return 0.5 / np.tan(np.deg2rad(self.vfov) / 2)


ASPECTS = np.array([16 / 9, 9 / 16, 4 / 3, 3 / 4])


def sample_cameras(rng: np.random.Generator, n: int) -> Camera:
    dist = np.exp(rng.uniform(np.log(1.2), np.log(5.5), n))  # real clips: torso 0.14-0.40 image heights
    height = rng.uniform(0.6, 2.2, n)
    # aimed at roughly mid-body, with some operator error; a few percent look level or up
    aim = np.rad2deg(np.arctan2(height - 1.0, dist))
    pitch = np.clip(aim + rng.normal(0, 4.0, n), -15, 35)
    return Camera(
        yaw=rng.uniform(0, 360, n), pitch=pitch, roll=rng.normal(0, 1.5, n), dist=dist, height=height,
        lateral=rng.normal(0, 0.4, n), vfov=rng.uniform(45, 90, n), aspect=rng.choice(ASPECTS, n),
    )


def _rot_y(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def _rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def to_camera(joints: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Mocap joints (B,T,NJ,3) -> (gravity-aligned camera-axes points relative to the camera position,
    pitched camera-frame points). The sequence start (mid-hip, frame 0) is moved to the camera's
    optical axis at distance `dist` (+ lateral offset); the whole trajectory follows."""
    B = joints.shape[0]
    hip0 = 0.5 * (joints[:, 0, J["l_hip"]] + joints[:, 0, J["r_hip"]])  # (B,3)
    p = joints - np.stack([hip0[:, 0], np.zeros(B), hip0[:, 2]], -1)[:, None, None, :]  # floor stays y=0
    p = np.einsum("bij,btnj->btni", _rot_y(cam.yaw), p)  # heading
    # world (x left, y up, z fwd) -> camera axes (x right, y down, z away): (-x, -y, z)
    p = p * np.array([-1.0, -1.0, 1.0])
    p = p + np.stack([cam.lateral, cam.height, cam.dist], -1)[:, None, None, :]  # camera origin at height
    grav = p
    # pitch (down positive) about the camera x axis, then roll about z
    Rp = _rot_x(cam.pitch)
    Rr = _rot_z(cam.roll)
    pit = np.einsum("bij,btnj->btni", Rr @ Rp, p)
    return grav, pit


def project(cam_pts: np.ndarray, cam: Camera) -> np.ndarray:
    """Camera-frame points (B,T,N,3) -> image-height-unit coordinates (B,T,N,2)."""
    z = np.maximum(cam_pts[..., 2], 0.05)
    f = cam.focal[:, None, None]
    return np.stack([f * cam_pts[..., 0] / z, f * cam_pts[..., 1] / z], -1)


# ---------------------------------------------------------------------------
# detector noise
# ---------------------------------------------------------------------------
STATS_PATH = Path(__file__).with_name("noise_stats.json")


def load_stats() -> dict:
    return json.loads(STATS_PATH.read_text())


@dataclass
class NoiseModel:
    """MediaPipe-like noise. `stats` = measured on the tuning clips; the `h_*` fields are heuristics."""

    stats: dict = field(default_factory=load_stats)
    h_swap_scale: float = 0.5      # measured swap rate is an upper bound (it also flags true fast motion)
    h_jump_rate: float = 0.004     # per joint-frame (measured upper bound is 0.022)
    h_flip_start: float = 0.004    # whole-person left/right flip (front/back confusion) start prob per frame
    h_flip_run: float = 15.0
    h_bias_sd: float = 0.025       # slow smooth landmark offset error, torso units
    h_occl_guess_sd: float = 0.12  # position error of occluded (guessed) joints, torso units
    p_clean: float = 0.4           # share of sequences with the occlusion pattern scaled down (clean scenes)
    p_core_base: float = 0.06      # whole-body non-detection rate (before the per-sequence scale)
    core_run: float = 4.0          # ... and its mean run length (frames)
    run_cap: float = 40.0          # cap of the per-joint low-visibility mean run length (frames)

    @classmethod
    def from_real(cls, path) -> NoiseModel:
        """Noise model whose statistics were measured on the lifter's real input (MediaPipe after the plausibility layer,
        `scripts/lifter_noise_stats_pairs.py`): long occlusion runs, a high share of unseen joints, little jitter."""
        st = json.loads(Path(path).read_text())
        core = float(st["p_low"][J["l_hip"]])
        return cls(stats=st, p_core_base=core, core_run=min(float(st["run_low"][J["l_hip"]]), 100.0), run_cap=100.0, p_clean=0.15,
                   h_jump_rate=float(st.get("jump_rate_per_joint_frame", 0.004)))

    def apply(self, uv: np.ndarray, torso2d: np.ndarray, rng: np.random.Generator,
              in_frame: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """uv (B,T,NJ,2) clean image coords, torso2d (B,) 2D torso length. Returns noisy (uv, vis)."""
        B, T = uv.shape[:2]
        st = self.stats
        sc = torso2d[:, None, None, None]
        uv = uv.copy()
        # --- slow bias + white jitter (scaled per sequence: some detectors/lighting are worse)
        jit = np.array(st["jitter_sd"])[None, None, :, None] * rng.uniform(0.7, 2.0, (B, 1, 1, 1))
        uv += rng.normal(0, 1, uv.shape) * jit * sc
        bias = rng.normal(0, 1, (B, T // 25 + 2, NJ, 2)) * self.h_bias_sd * rng.uniform(0.3, 1.5, (B, 1, 1, 1))
        tt = np.linspace(0, bias.shape[1] - 1.001, T)
        i0, w = tt.astype(int), (tt % 1)[None, :, None, None]
        uv += (bias[:, i0] * (1 - w) + bias[:, i0 + 1] * w) * sc
        # --- occlusion: whole-body dropouts + per-joint Markov processes
        vis_hi = np.array(st["vis_mean_hi"])
        vis = np.clip(vis_hi[None, None, :] + rng.normal(0, 0.06, (B, T, NJ)), 0.5, 1.0)
        low = np.zeros((B, T, NJ), bool)
        p_low = np.array(st["p_low"])
        run_low = np.minimum(np.array(st["run_low"]), self.run_cap)
        scale = np.where(rng.random(B) < self.p_clean, rng.uniform(0.0, 0.5, B), rng.uniform(0.5, 1.3, B))
        p_core = self.p_core_base * scale  # whole-body non-detection (measured 12% on the tuning set incl. desk occlusion)
        extra = np.maximum(p_low - p_low[J["l_hip"]], 0.0)  # extremity occlusion beyond the whole-body drop
        for j in range(NJ):
            p = np.clip(extra[j] * scale, 0, 0.9)
            low[:, :, j] = _markov(rng, B, T, p, run_low[j])
        body = _markov(rng, B, T, p_core, self.core_run)
        low |= body[:, :, None]
        if in_frame is not None:
            low |= ~in_frame & (rng.random((B, T, NJ)) < 0.7)
        vis = np.where(low, rng.uniform(0.0, 0.45, (B, T, NJ)), vis)
        # occluded joints are guessed: smooth large position error
        guess = _smooth(rng.normal(0, 1, (B, T, NJ, 2)), 4)
        uv = uv + low[..., None] * guess * self.h_occl_guess_sd * sc * 2.0
        # --- left/right swaps (pairs) and whole-person flips
        for a, b in PAIRS:
            sw = _markov(rng, B, T, self.stats["swap_rate"] * self.h_swap_scale * scale / 1.5, 1.5)
            _swap(uv, vis, sw, a, b)
        flip = _markov(rng, B, T, self.h_flip_start * self.h_flip_run / (1 + self.h_flip_run) * scale, self.h_flip_run)
        for a, b in PAIRS:
            _swap(uv, vis, flip, a, b)
        # --- single-joint jumps
        jmp = rng.random((B, T, NJ)) < self.h_jump_rate
        jmp = jmp | np.roll(jmp, 1, 1) & (rng.random((B, T, NJ)) < 0.5)
        off = rng.normal(0, 1, uv.shape)
        off = off / np.maximum(np.linalg.norm(off, axis=-1, keepdims=True), 1e-6) * rng.uniform(0.4, 1.6, (B, T, NJ, 1))
        uv = uv + jmp[..., None] * off * sc
        return uv, vis


def _markov(rng, B, T, p, mean_run) -> np.ndarray:
    """Two-state process, stationary P(on) = p (scalar or (B,)), mean on-run length `mean_run` frames."""
    p = np.broadcast_to(np.asarray(p, float), (B,)).copy()
    p = np.clip(p, 0.0, 0.95)
    stay = 1.0 - 1.0 / max(mean_run, 1.0)
    # off->on probability that gives stationary p:  p = a / (a + (1 - stay))
    a = np.where(p > 0, p * (1 - stay) / np.maximum(1 - p, 1e-6), 0.0)
    s = rng.random(B) < p
    out = np.zeros((B, T), bool)
    u = rng.random((B, T))
    for t in range(T):
        out[:, t] = s
        s = np.where(s, u[:, t] < stay, u[:, t] < a)
    return out


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    pad = np.pad(x, ((0, 0), (k, k), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(x)
    for i, w in enumerate(ker):
        out += w * pad[:, i:i + x.shape[1]]
    return out * np.sqrt(2 * k + 1)


def _swap(uv, vis, mask, a, b):
    m = mask[..., None]
    ua, ub = uv[:, :, a].copy(), uv[:, :, b].copy()
    uv[:, :, a] = np.where(m, ub, ua)
    uv[:, :, b] = np.where(m, ua, ub)
    va, vb = vis[:, :, a].copy(), vis[:, :, b].copy()
    vis[:, :, a] = np.where(mask, vb, va)
    vis[:, :, b] = np.where(mask, va, vb)


# ---------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------
@dataclass
class MocapSet:
    joints: np.ndarray     # (N, NJ, 3) concatenated 25 fps sequences
    starts: np.ndarray     # (S,)
    lens: np.ndarray       # (S,)
    subject: np.ndarray    # (S,)
    weight: np.ndarray | None = None  # (S,) sampling multiplier per sequence (default 1)

    @classmethod
    def load(cls, path) -> MocapSet:
        d = np.load(path)
        lens = d["lens"]
        return cls(d["joints"], np.concatenate([[0], np.cumsum(lens)[:-1]]), lens, d["subject"])

    @classmethod
    def concat(cls, parts: list[tuple[MocapSet, float]]) -> MocapSet:
        """Concatenate sets; each set's sequences are sampled with `weight` x their length."""
        joints = np.concatenate([p.joints for p, _ in parts])
        offs = np.cumsum([0] + [len(p.joints) for p, _ in parts[:-1]])
        starts = np.concatenate([p.starts + o for (p, _), o in zip(parts, offs)])
        w = np.concatenate([np.full(len(p.lens), wt) * (1 if p.weight is None else p.weight) for p, wt in parts])
        return cls(joints, starts, np.concatenate([p.lens for p, _ in parts]),
                   np.concatenate([p.subject for p, _ in parts]), w)

    def subset(self, mask: np.ndarray) -> MocapSet:
        idx = np.flatnonzero(mask)
        return MocapSet(self.joints, self.starts[idx], self.lens[idx], self.subject[idx],
                        None if self.weight is None else self.weight[idx])


def sample_windows(ms: MocapSet, rng: np.random.Generator, B: int, T: int, speed=(0.8, 1.25),
                   min_len: int = 90) -> np.ndarray:
    """B windows of T frames of mocap joints (B,T,NJ,3), speed-augmented, left/right mirrored at random.
    Windows may run up to 20% past a sequence end (clamped), like the edge padding at inference."""
    ok = np.flatnonzero(ms.lens >= min_len)
    w = ms.lens[ok].astype(float) * (1.0 if ms.weight is None else ms.weight[ok])
    pick = rng.choice(ok, B, p=w / w.sum())
    out = np.empty((B, T, NJ, 3), np.float32)
    for k, s in enumerate(pick):
        sp = rng.uniform(*speed)
        span = (T - 1) * sp
        lo = -0.1 * span
        t0 = rng.uniform(lo, max(ms.lens[s] - 1 - 0.9 * span, lo))
        t = np.clip(t0 + np.arange(T) * sp, 0, ms.lens[s] - 1.001)
        i0 = t.astype(int)
        f = (t - i0)[:, None, None]
        base = ms.starts[s]
        a, b = ms.joints[base + i0], ms.joints[base + i0 + 1]
        out[k] = a * (1 - f) + b * f
    flip = rng.random(B) < 0.5
    out[flip] = mirror(out[flip])
    return out


def make_batch(ms: MocapSet, rng: np.random.Generator, B: int, T: int, noise: NoiseModel | None = None,
               ) -> dict[str, np.ndarray]:
    """Returns dict: uv (B,T,NJ,2) noisy image coords, vis (B,T,NJ), target (B,T,NJ,3) root-relative gravity-aligned
    camera-axes 3D joints in torso lengths, clean_uv, torso2d (B,), torso3d (B,), cam params."""
    for _ in range(20):
        joints = sample_windows(ms, rng, B, T)
        cam = sample_cameras(rng, B)
        grav, pit = to_camera(joints, cam)
        if (pit[..., 2].min(axis=(1, 2)) > 0.8).all():
            break
        bad = pit[..., 2].min(axis=(1, 2)) <= 0.8  # subject too close / behind: push the camera back
        cam.dist = np.where(bad, cam.dist + 3.0, cam.dist)
        grav, pit = to_camera(joints, cam)
        if (pit[..., 2].min(axis=(1, 2)) > 0.8).all():
            break
    uv_clean = project(pit, cam)
    sh_c = 0.5 * (grav[:, :, J["l_shoulder"]] + grav[:, :, J["r_shoulder"]])
    hip_c = 0.5 * (grav[:, :, J["l_hip"]] + grav[:, :, J["r_hip"]])
    torso3d = np.linalg.norm(sh_c - hip_c, axis=-1).mean(axis=1)
    uv_sh = 0.5 * (uv_clean[:, :, J["l_shoulder"]] + uv_clean[:, :, J["r_shoulder"]])
    uv_hp = 0.5 * (uv_clean[:, :, J["l_hip"]] + uv_clean[:, :, J["r_hip"]])
    torso2d = np.percentile(np.linalg.norm(uv_sh - uv_hp, axis=-1), 90, axis=1)
    in_frame = (np.abs(uv_clean[..., 0]) < 0.5 * cam.aspect[:, None, None]) & (np.abs(uv_clean[..., 1]) < 0.5)
    noise = noise or NoiseModel()
    rng2 = rng
    uv, vis = noise.apply(uv_clean, np.maximum(torso2d, 0.02), rng2, in_frame)
    rel = grav - hip_c[:, :, None, :]
    return {"uv": uv.astype(np.float32), "vis": vis.astype(np.float32),
            "target": (rel / torso3d[:, None, None, None]).astype(np.float32),
            "clean_uv": uv_clean.astype(np.float32), "torso2d": torso2d, "torso3d": torso3d,
            "yaw": cam.yaw, "pitch": cam.pitch, "aspect": cam.aspect}
