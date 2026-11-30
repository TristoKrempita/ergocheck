"""Video/mocap time sync and camera view-angle estimation from GT + detected landmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _lm_xy(lm: pd.DataFrame, name: str, n: int, min_vis: float = 0.5):
    g = lm[lm["landmark_name"] == name].sort_values("frame_idx")
    x = g["img_x"].to_numpy(float, copy=True)
    y = g["img_y"].to_numpy(float, copy=True)
    v = g["img_visibility"].to_numpy(float)
    bad = ~(v >= min_vis) | ~np.isfinite(x)
    x[bad] = np.nan
    y[bad] = np.nan
    return x[:n], y[:n]


def estimate_offset(lm: pd.DataFrame, fps: float, xs_t: np.ndarray, xs_z: np.ndarray,
                    start_s: float = 0.0, search=(-10.0, 40.0), step: float = 0.04) -> dict:
    """Find offset o (s) so that Xsens time = start_s + video_time + o, by maximising the
    correlation between the detected shoulder-centre height (image y, flipped) and the Xsens
    shoulder-centre height. Returns {"offset": o, "r": best r, "r2": runner-up r (peak
    sharpness), "n": valid frames}."""
    n = int(lm["frame_idx"].max()) + 1
    xl, yl = _lm_xy(lm, "left_shoulder", n)
    xr, yr = _lm_xy(lm, "right_shoulder", n)
    v = -(yl + yr) / 2.0
    ok = np.isfinite(v)
    if ok.sum() < 50:
        return {"offset": float("nan"), "r": float("nan"), "r2": float("nan"), "n": int(ok.sum())}
    tv = np.arange(n) / fps
    vv, tt = v[ok], tv[ok]
    offsets = np.arange(search[0], search[1] + 1e-9, step)
    rs = np.full(len(offsets), np.nan)
    for i, o in enumerate(offsets):
        q = start_s + tt + o
        inside = (q >= xs_t[0]) & (q <= xs_t[-1])
        if inside.sum() < 50:
            continue
        z = np.interp(q[inside], xs_t, xs_z)
        a = vv[inside]
        if a.std() < 1e-9 or z.std() < 1e-9:
            continue
        rs[i] = np.corrcoef(a, z)[0, 1]
    if not np.isfinite(rs).any():
        return {"offset": float("nan"), "r": float("nan"), "r2": float("nan"), "n": int(ok.sum())}
    k = int(np.nanargmax(rs))
    far = np.abs(offsets - offsets[k]) > 1.0
    r2 = float(np.nanmax(np.where(far, rs, np.nan))) if np.isfinite(rs[far]).any() else float("nan")
    return {"offset": float(offsets[k]), "r": float(rs[k]), "r2": r2, "n": int(ok.sum())}


def estimate_view(lm: pd.DataFrame, heading_deg: np.ndarray, aspect: float) -> pd.Series | None:
    """Per-frame view angle (0 = person frontal/back to camera, 90 = side view).

    The shoulder width seen in the image (relative to torso length) scales with |cos(view)|.
    The static camera azimuth phi is fitted so that |cos(heading - phi)| explains that width
    ratio best; view = arccos(|cos(heading - phi)|). Returns None if the fit is not credible.
    """
    n = len(heading_deg)
    xl, yl = _lm_xy(lm, "left_shoulder", n)
    xr, yr = _lm_xy(lm, "right_shoulder", n)
    xlh, ylh = _lm_xy(lm, "left_hip", n)
    xrh, yrh = _lm_xy(lm, "right_hip", n)
    sh_w = np.hypot((xl - xr) * aspect, yl - yr)
    torso = np.hypot(((xl + xr) / 2 - (xlh + xrh) / 2) * aspect, (yl + yr) / 2 - (ylh + yrh) / 2)
    ratio = sh_w / np.maximum(torso, 1e-6)
    ok = np.isfinite(ratio) & np.isfinite(heading_deg)
    if ok.sum() < 100:
        return None
    r, h = ratio[ok], np.radians(heading_deg[ok])
    best = (np.inf, 0.0)
    for phi in np.radians(np.arange(0, 180, 1.0)):
        c = np.abs(np.cos(h - phi))
        k = (c @ r) / max(c @ c, 1e-9)
        res = float(((r - k * c) ** 2).mean())
        if res < best[0]:
            best = (res, phi)
    phi = best[1]
    c = np.abs(np.cos(h - phi))
    if np.std(c) < 1e-6 or np.corrcoef(c, r)[0, 1] < 0.4:
        return None
    all_h = np.radians(heading_deg)
    view = np.degrees(np.arccos(np.clip(np.abs(np.cos(all_h - phi)), 0, 1)))
    return pd.Series(view, index=np.arange(n))
