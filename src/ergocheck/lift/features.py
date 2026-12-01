"""Network input features, shared by training (synthetic) and inference (real detections).

Input: image-height-unit 2D keypoints (B,T,NJ,2) (NaN = missing) and visibility (B,T,NJ).
Output: (B,T,F) float32, F = NJ * 3 + 3:
  per joint: (u - root_u) / s, (v - root_v) / s, visibility     (root = mid-hip, s = rolling 2D torso length)
  global:    root_u, root_v, log(s)                               (perspective cue; the focal length is unknown)
"""

from __future__ import annotations

import numpy as np

from ergocheck.lift.mocap import J, NJ

N_FEAT = NJ * 3 + 3
VIS_OK = 0.3
CLIP = 6.0


def _fill(x: np.ndarray, valid: np.ndarray, default: float) -> np.ndarray:
    """Interpolate x (T,) over invalid frames (edge-hold); `default` if nothing valid."""
    if valid.sum() == 0:
        return np.full_like(x, default)
    idx = np.arange(len(x))
    return np.interp(idx, idx[valid], x[valid])


def torso_scale(torso: np.ndarray, valid: np.ndarray, win: int = 150, step: int = 25, q: float = 90.0) -> np.ndarray:
    """Rolling percentile of the valid 2D torso lengths (T,), centred window `win`, evaluated every `step`
    frames and interpolated. Falls back to the clip-wide value, then to 0.2 image heights."""
    T = len(torso)
    allv = torso[valid]
    glob = float(np.percentile(allv, q)) if len(allv) >= 5 else 0.2
    centres = np.arange(0, T + step, step)
    vals = np.empty(len(centres))
    for k, c in enumerate(centres):
        lo, hi = max(0, c - win // 2), min(T, c + win // 2)
        w = torso[lo:hi][valid[lo:hi]]
        vals[k] = np.percentile(w, q) if len(w) >= 5 else glob
    return np.maximum(np.interp(np.arange(T), centres, vals), 0.03)


def build_features(uv: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(B,T,NJ,2),(B,T,NJ) -> features (B,T,F) and the per-frame 2D scale (B,T)."""
    B, T = uv.shape[:2]
    vis = np.nan_to_num(vis, nan=0.0)
    ok = (vis >= VIS_OK) & np.isfinite(uv).all(-1)
    uvz = np.where(ok[..., None], np.nan_to_num(uv), 0.0)
    feats = np.zeros((B, T, N_FEAT), np.float32)
    scales = np.zeros((B, T))
    for b in range(B):
        hips = ok[b, :, J["l_hip"]] & ok[b, :, J["r_hip"]]
        shs = ok[b, :, J["l_shoulder"]] & ok[b, :, J["r_shoulder"]]
        hip_c = 0.5 * (uvz[b, :, J["l_hip"]] + uvz[b, :, J["r_hip"]])
        sh_c = 0.5 * (uvz[b, :, J["l_shoulder"]] + uvz[b, :, J["r_shoulder"]])
        both = hips & shs
        torso = np.linalg.norm(sh_c - hip_c, axis=-1)
        s = torso_scale(torso, both)
        scales[b] = s
        # root: mid-hip when seen, else interpolated; if the hips are never seen, shoulders shifted by one torso
        ru = _fill(hip_c[:, 0], hips, np.nan)
        rv = _fill(hip_c[:, 1], hips, np.nan)
        if not hips.any():
            ru = _fill(sh_c[:, 0], shs, 0.0)
            rv = _fill(sh_c[:, 1], shs, 0.0) + s
        rel = (uvz[b] - np.stack([ru, rv], -1)[:, None, :]) / s[:, None, None]
        rel = np.where(ok[b][..., None], np.clip(rel, -CLIP, CLIP), 0.0)
        feats[b, :, 0:NJ * 3:3] = rel[..., 0]
        feats[b, :, 1:NJ * 3:3] = rel[..., 1]
        feats[b, :, 2:NJ * 3:3] = vis[b]
        feats[b, :, NJ * 3] = ru
        feats[b, :, NJ * 3 + 1] = rv
        feats[b, :, NJ * 3 + 2] = np.log(s)
    return feats, scales
