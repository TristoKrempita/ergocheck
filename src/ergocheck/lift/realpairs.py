"""Real (MediaPipe 2D -> Xsens 3D) training pairs for the lifter (J6c, numpy + scipy only, no torch).

An AndyData trial gives a video (what the detector sees) and Xsens joints in a world frame (x left, y up, z forward,
metres: the lifter mocap frame of `xsens.py`). To use them as (input, target) pairs two things are missing:

1. the camera: a static pinhole camera, 7 parameters (yaw, pitch, roll, position, focal length), estimated per trial by
   a robust fit of the projected Xsens joints to the detected 2D joints (`fit_camera`);
2. the time offset between video and Xsens (`bench.view.estimate_offset` as the bench does it, then a local refinement
   by the reprojection error of the fitted camera, `refine_offset`).

The target is expressed exactly like the synthetic one (`synth.to_camera`): hip-centred, camera axes (x right, y down,
z away) rotated about the vertical only (gravity aligned: the camera yaw is removed, pitch/roll only affect the 2D).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ergocheck.lift.mocap import J, NJ

# joints used for the camera fit: body joints only (nose / ears of the Xsens set are synthesised, a heuristic)
FIT_JOINTS = [J[n] for n in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
                             "l_knee", "r_knee", "l_ankle", "r_ankle")]
VIS_MIN = 0.5
# the bench rule for a trustworthy offset peak (heldout-validation.md): correlation and margin over the runner-up
SYNC_MIN_R = 0.6
SYNC_MIN_MARGIN = 0.05


def sync_ok(est: dict) -> bool:
    """Rule fixed before any lifter result was seen: `r >= 0.6` and `r - r2 >= 0.05` (r2 = best peak > 1 s away)."""
    r, r2 = est.get("r", np.nan), est.get("r2", np.nan)
    if not np.isfinite(r):
        return False
    return bool(r >= SYNC_MIN_R and (not np.isfinite(r2) or r - r2 >= SYNC_MIN_MARGIN))


@dataclass
class CameraFit:
    yaw: float        # rad, azimuth of the optical axis' horizontal part in the world (x, z) plane: forward_h = (sin, 0, cos)
    pitch: float      # rad, looking down positive
    roll: float       # rad
    pos: np.ndarray   # (3,) camera position in the world frame (x left, y up, z fwd), metres
    f: float          # focal length in image-height units (u = f x / z)
    cost: float = np.nan
    median_err: float = np.nan   # median reprojection error over the fitted points, in torso lengths (2D)
    n: int = 0

    def theta(self) -> np.ndarray:
        return np.array([self.yaw, self.pitch, self.roll, *self.pos, np.log(self.f)])

    @classmethod
    def from_theta(cls, th: np.ndarray, **kw) -> CameraFit:
        return cls(float(th[0]), float(th[1]), float(th[2]), np.asarray(th[3:6], float), float(np.exp(th[6])), **kw)


def _axes(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Rows = camera right, down, forward expressed in the world frame (x left, y up, z fwd)."""
    fh = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(-up, fh)           # down x forward
    fwd = np.cos(pitch) * fh - np.sin(pitch) * up
    down = np.cos(pitch) * (-up) - np.sin(pitch) * fh
    c, s = np.cos(roll), np.sin(roll)   # roll about the optical axis
    return np.stack([c * right + s * down, -s * right + c * down, fwd])


def project(cam: CameraFit, pts: np.ndarray) -> np.ndarray:
    """World points (..., 3) -> image-height-unit coordinates (..., 2) (the engine's `(img_x - 0.5) * aspect, img_y - 0.5`)."""
    pc = (np.asarray(pts, float) - cam.pos) @ _axes(cam.yaw, cam.pitch, cam.roll).T
    z = np.maximum(pc[..., 2], 0.2)
    return cam.f * pc[..., :2] / z[..., None]


def grav_axes(cam: CameraFit) -> np.ndarray:
    """Rows = right, down, away of the gravity-aligned camera frame (yaw only) in the world frame; the lifter target frame."""
    return _axes(cam.yaw, 0.0, 0.0)


def to_grav(pts: np.ndarray, cam: CameraFit) -> np.ndarray:
    """World points (..., NJ, 3) -> hip-centred gravity-aligned camera axes (metres), like `synth.to_camera` + hip centring."""
    pts = np.asarray(pts, float)
    hip = 0.5 * (pts[..., J["l_hip"], :] + pts[..., J["r_hip"], :])
    return (pts - hip[..., None, :]) @ grav_axes(cam).T


def _residuals(th, pts, uv, w, f_prior):
    cam = CameraFit.from_theta(th)
    r = (project(cam, pts) - uv) * np.sqrt(w)[..., None]
    return np.concatenate([r.ravel(), [(th[6] - f_prior) * 0.05]])  # weak prior on log f (vfov about 50 deg)


def fit_camera(world: np.ndarray, uv: np.ndarray, vis: np.ndarray, step: int = 5, n_starts: int = 12,
               f0: float = 1.1, max_pts: int = 12000) -> CameraFit | None:
    """Static camera that maps the Xsens joints `world` (T,NJ,3) onto the detected `uv` (T,NJ,2) (image-height units,
    NaN = missing, `vis` (T,NJ)). Robust (soft-L1) least squares from `n_starts` initial azimuths; returns None when
    fewer than 100 joint observations are usable."""
    idx = np.arange(0, len(world), step)
    W = world[idx][:, FIT_JOINTS]
    U = uv[idx][:, FIT_JOINTS]
    V = np.nan_to_num(vis[idx][:, FIT_JOINTS])
    ok = np.isfinite(U).all(-1) & (V >= VIS_MIN) & np.isfinite(W).all(-1)
    if ok.sum() < 100:
        return None
    pts, obs = W[ok], U[ok]
    if len(pts) > max_pts:
        sel = np.random.default_rng(0).choice(len(pts), max_pts, replace=False)
        pts, obs = pts[sel], obs[sel]
    wts = np.ones(len(pts))
    centre = np.nanmean(world[:, [J["l_hip"], J["r_hip"]]], axis=(0, 1))
    best, best_cost = None, np.inf
    lf0 = float(np.log(f0))
    for a in np.linspace(0, 2 * np.pi, n_starts, endpoint=False):
        fh = np.array([np.sin(a), 0.0, np.cos(a)])
        th0 = np.array([a, 0.1, 0.0, *(centre - 3.5 * fh + np.array([0.0, 0.8, 0.0])), lf0])
        try:
            r = least_squares(_residuals, th0, args=(pts, obs, wts, lf0), loss="soft_l1", f_scale=0.03,
                              max_nfev=60, x_scale=np.array([0.3, 0.1, 0.05, 1, 0.5, 1, 0.2]))
        except Exception:  # noqa: BLE001  (degenerate start)
            continue
        if r.cost < best_cost:
            best, best_cost = r, r.cost
    if best is None:
        return None
    r = least_squares(_residuals, best.x, args=(pts, obs, wts, lf0), loss="soft_l1", f_scale=0.03, max_nfev=200,
                      x_scale=np.array([0.3, 0.1, 0.05, 1, 0.5, 1, 0.2]))
    cam = CameraFit.from_theta(r.x, cost=float(r.cost), n=int(len(pts)))
    cam.median_err = median_error(cam, world, uv, vis)
    return cam


def median_error(cam: CameraFit, world: np.ndarray, uv: np.ndarray, vis: np.ndarray) -> float:
    """Median 2D reprojection error of the fit joints, in 2D torso lengths of the projected Xsens skeleton."""
    P = project(cam, world)
    err = np.linalg.norm(P[:, FIT_JOINTS] - uv[:, FIT_JOINTS], axis=-1)
    sh = 0.5 * (P[:, J["l_shoulder"]] + P[:, J["r_shoulder"]])
    hp = 0.5 * (P[:, J["l_hip"]] + P[:, J["r_hip"]])
    torso = np.median(np.linalg.norm(sh - hp, axis=-1))
    ok = np.isfinite(err) & (np.nan_to_num(vis[:, FIT_JOINTS]) >= VIS_MIN)
    if ok.sum() < 20 or not np.isfinite(torso) or torso < 1e-3:
        return float("nan")
    return float(np.median(err[ok]) / torso)


def interp_world(joints: np.ndarray, t: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Xsens joints (N,NJ,3) at times `t` (N,) -> (len(times),NJ,3) by linear interpolation; mask of times inside [t0, t1]."""
    inside = (times >= t[0]) & (times <= t[-1])
    q = np.clip(times, t[0], t[-1])
    i = np.clip(np.searchsorted(t, q) - 1, 0, len(t) - 2)
    w = ((q - t[i]) / np.maximum(t[i + 1] - t[i], 1e-9))[:, None, None]
    return joints[i] * (1 - w) + joints[i + 1] * w, inside


def offset_scan(cam: CameraFit, joints: np.ndarray, t: np.ndarray, vid_t: np.ndarray, uv: np.ndarray, vis: np.ndarray,
                center: float, span: float, step: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Median reprojection error (2D torso lengths) of the fitted camera for video/Xsens offsets
    center +/- span (Xsens time = video time + offset)."""
    cands = center + np.arange(-span, span + 1e-9, step)
    errs = np.full(len(cands), np.nan)
    for i, o in enumerate(cands):
        w, inside = interp_world(joints, t, vid_t + o)
        if inside.sum() > 50:
            errs[i] = median_error(cam, w[inside], uv[inside], vis[inside])
    return cands, errs


def refine_offset(cam: CameraFit, joints: np.ndarray, t: np.ndarray, vid_t: np.ndarray, uv: np.ndarray, vis: np.ndarray,
                  offset: float, span: float = 1.5, step: float = 0.04) -> tuple[float, float, float]:
    """Search of the offset around `offset` that minimises the reprojection error of the fitted camera.
    Returns (best offset, its median error, error at the input offset)."""
    cands, errs = offset_scan(cam, joints, t, vid_t, uv, vis, offset, span, step)
    if not np.isfinite(errs).any():
        return offset, float("nan"), float("nan")
    k = int(np.nanargmin(errs))
    return float(cands[k]), float(errs[k]), float(errs[int(np.argmin(np.abs(cands - offset)))])


SYNC_MAX_ERR = 0.35      # best median reprojection error (torso lengths) a trial may have
SYNC_MIN_RATIO = 1.3     # ... and the best error at any offset more than 1 s away must be this many times larger


def scan_quality(cands: np.ndarray, errs: np.ndarray) -> dict:
    """Sharpness of the reprojection-error minimum over offsets: best offset / error, the lowest error more than 1 s
    away, their ratio, and the verdict of the rule fixed before any lifter result was seen
    (best <= SYNC_MAX_ERR and ratio >= SYNC_MIN_RATIO)."""
    if not np.isfinite(errs).any():
        return {"offset": float("nan"), "err": float("nan"), "err_far": float("nan"), "ratio": float("nan"), "ok": False}
    k = int(np.nanargmin(errs))
    far = np.abs(cands - cands[k]) > 1.0
    e2 = float(np.nanmin(np.where(far, errs, np.nan))) if np.isfinite(errs[far]).any() else float("nan")
    ratio = e2 / errs[k] if np.isfinite(e2) else float("inf")
    return {"offset": float(cands[k]), "err": float(errs[k]), "err_far": e2, "ratio": float(ratio),
            "ok": bool(errs[k] <= SYNC_MAX_ERR and ratio >= SYNC_MIN_RATIO)}


def landmarks_to_lifter_inputs(cleaned_df, aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What `lift_world` feeds the network: (frame ids (T,), uv (T,NJ,2) image-height units, vis (T,NJ))."""
    from ergocheck import angles3d as A
    from ergocheck.lift.mocap import JOINT_IDS

    frames, _, vis, img = A.landmarks_to_arrays(cleaned_df)
    ids = list(JOINT_IDS)
    uv = np.stack([(img[:, ids, 0] - 0.5) * aspect, img[:, ids, 1] - 0.5], -1)
    return frames, uv, np.nan_to_num(vis[:, ids])


def build_pair(frames: np.ndarray, uv: np.ndarray, vis: np.ndarray, fps: float, n_frames: int, joints: np.ndarray,
               t: np.ndarray, offset: float, cam: CameraFit) -> dict:
    """Dense per-video-frame pair (`n_frames` rows; detector gaps stay NaN / vis 0, Xsens-less frames are masked):
    uv (n,NJ,2), vis (n,NJ), target (n,NJ,3) metres hip-centred gravity-aligned camera axes, valid (n,) bool."""
    uv_d = np.full((n_frames, NJ, 2), np.nan, np.float32)
    vis_d = np.zeros((n_frames, NJ), np.float32)
    keep = frames < n_frames
    uv_d[frames[keep]] = uv[keep]
    vis_d[frames[keep]] = vis[keep]
    w, inside = interp_world(joints, t, np.arange(n_frames) / fps + offset)
    return {"uv": uv_d, "vis": vis_d, "target": to_grav(w, cam).astype(np.float32), "valid": inside}


# ---------------------------------------------------------------------------
# training-side dataset (numpy only; the torch stream lives in scripts/train_lifter3.py)
# ---------------------------------------------------------------------------
@dataclass
class RealSet:
    """Real pairs, one entry per (trial, camera): uv (n,NJ,2), vis (n,NJ), target (n,NJ,3) metres, and the frame range
    [lo, hi) of the longest run with Xsens ground truth."""
    uv: list
    vis: list
    target: list
    lo: np.ndarray
    hi: np.ndarray
    names: list
    participant: np.ndarray

    def __len__(self) -> int:
        return len(self.uv)

    def subset(self, mask: np.ndarray) -> RealSet:
        idx = np.flatnonzero(mask)
        return RealSet([self.uv[i] for i in idx], [self.vis[i] for i in idx], [self.target[i] for i in idx],
                       self.lo[idx], self.hi[idx], [self.names[i] for i in idx], self.participant[idx])

    @property
    def frames(self) -> int:
        return int((self.hi - self.lo).sum())


def longest_run(valid: np.ndarray) -> tuple[int, int]:
    """[start, end) of the longest run of True in a boolean vector ((0, 0) if none)."""
    best, start = (0, 0), None
    for i, v in enumerate(np.append(valid, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def load_realset(pair_dir, participants=None, exclude=(), require_sync: bool = True, max_err: float = np.inf,
                 min_frames: int = 150) -> RealSet:
    """Load the pairs written by `scripts/build_lifter_real.py`. Pairs whose sync/camera status fails the rule
    (`sync_ok_reproj`, `median_err <= max_err`) are dropped when `require_sync`."""
    import json
    from pathlib import Path

    uv, vis, tgt, lo, hi, names, part = [], [], [], [], [], [], []
    for jf in sorted(Path(pair_dir).glob("Participant_*.json")):
        info = json.loads(jf.read_text())
        pid = jf.name.split("_")[1]
        if info.get("status") != "ok" or (participants is not None and pid not in participants) or pid in exclude:
            continue
        if require_sync and not (info.get("sync_ok_reproj") and info.get("median_err", np.inf) <= max_err):
            continue
        d = np.load(jf.with_suffix(".npz"))
        a, b = longest_run(d["valid"])
        if b - a < min_frames:
            continue
        uv.append(d["uv"]), vis.append(d["vis"]), tgt.append(d["target"])
        lo.append(a), hi.append(b), names.append(jf.stem), part.append(pid)
    return RealSet(uv, vis, tgt, np.array(lo, int), np.array(hi, int), names, np.array(part))


def sample_real_windows(rs: RealSet, rng: np.random.Generator, B: int, T: int, mirror_p: float = 0.5, aug: bool = False):
    """B windows of T frames: uv (B,T,NJ,2) float32 (NaN = missing), vis (B,T,NJ), target (B,T,NJ,3) in torso units
    (hip-centred, gravity-aligned camera axes: the synthetic batch's layout). Sequences are drawn proportionally to
    their length; windows may run up to 15% past the ends (edge-clamped, like inference). Left/right mirror augmentation:
    the image is flipped (u -> -u, camera x -> -x) and left/right labels swap."""
    from ergocheck.lift.synth import FLIP

    lens = (rs.hi - rs.lo).astype(float)
    pick = rng.choice(len(rs), B, p=lens / lens.sum())
    uv = np.empty((B, T, NJ, 2), np.float32)
    vis = np.empty((B, T, NJ), np.float32)
    tgt = np.empty((B, T, NJ, 3), np.float32)
    over = int(0.15 * T)
    for k, s in enumerate(pick):
        n = int(lens[s])
        t0 = int(rng.integers(-over, max(n - T + over, -over + 1)))
        idx = np.clip(rs.lo[s] + t0 + np.arange(T), rs.lo[s], rs.hi[s] - 1)
        uv[k], vis[k], tgt[k] = rs.uv[s][idx], rs.vis[s][idx], rs.target[s][idx]
    flip = rng.random(B) < mirror_p
    if flip.any():
        uv[flip] = uv[flip][:, :, FLIP]
        uv[flip, ..., 0] *= -1.0
        vis[flip] = vis[flip][:, :, FLIP]
        tgt[flip] = tgt[flip][:, :, FLIP]
        tgt[flip, ..., 0] *= -1.0
    if aug:
        # the real data has a handful of fixed camera set-ups: hide the absolute image position / size of the person
        # (a shortcut to the camera yaw) with a random zoom and shift of the whole window
        zoom = np.exp(rng.uniform(np.log(0.75), np.log(1.35), B)).astype(np.float32)
        shift = rng.uniform(-0.12, 0.12, (B, 1, 1, 2)).astype(np.float32)
        uv = uv * zoom[:, None, None, None] + shift
    hip = 0.5 * (tgt[:, :, J["l_hip"]] + tgt[:, :, J["r_hip"]])
    sh = 0.5 * (tgt[:, :, J["l_shoulder"]] + tgt[:, :, J["r_shoulder"]])
    torso = np.maximum(np.linalg.norm(sh - hip, axis=-1).mean(axis=1), 0.2)
    return uv, vis, (tgt / torso[:, None, None, None]).astype(np.float32)
