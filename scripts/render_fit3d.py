"""Render the fitted 3D skeleton: reprojection on video frames + side/front views.

    PYTHONPATH=src python scripts/render_fit3d.py VIDEO LANDMARKS.parquet OUTDIR FRAME [FRAME ...]
        [--aspect A] [--pitch DEG]

Each output PNG has three panels: the frame with the fitted skeleton reprojected (green) and the
raw MediaPipe 2D landmarks (red dots), a side view (z forward to the right) and a front view of
the 3D skeleton (green = fit, red = raw world landmarks, same pelvis origin).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck import fit3d as F

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30),
         (15, 19), (16, 20), (7, 8), (0, 7), (0, 8)]


def _draw_bones(img, pts2d, color, th=2, dots=True):
    for a, b in BONES:
        if np.all(np.isfinite(pts2d[[a, b]])):
            cv2.line(img, tuple(int(v) for v in pts2d[a]), tuple(int(v) for v in pts2d[b]), color, th, cv2.LINE_AA)
    if dots:
        for p in pts2d:
            if np.all(np.isfinite(p)):
                cv2.circle(img, (int(p[0]), int(p[1])), 3, color, -1, cv2.LINE_AA)


def _panel(points_list, colors, axes, size=480, span=1.1, title=""):
    """Orthographic panel. axes=(h, v) body axes indices (x_left=0, y_up=1, z_fwd=2)."""
    img = np.full((size, size, 3), 255, np.uint8)
    cv2.line(img, (0, size // 2), (size, size // 2), (225, 225, 225), 1)
    cv2.line(img, (size // 2, 0), (size // 2, size), (225, 225, 225), 1)
    sc = size / (2 * span)
    for pts, col in zip(points_list, colors):
        p2 = np.full((33, 2), np.nan)
        p2[:, 0] = size / 2 + pts[:, axes[0]] * sc * (1 if axes[0] == 2 else -1)  # front view: subject's left on image right
        p2[:, 1] = size / 2 - pts[:, axes[1]] * sc
        _draw_bones(img, p2, col, 2, dots=True)
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("landmarks")
    ap.add_argument("outdir")
    ap.add_argument("frames", nargs="+", type=int)
    ap.add_argument("--pitch", type=float, default=None)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    aspect = W / H
    lm = pd.read_parquet(a.landmarks)
    cfg = F.FitConfig(cam_pitch_deg=a.pitch)
    res = F.fit_sequence_full(lm, aspect=aspect, fps=fps, cfg=cfg, n_frames=n)
    print(f"fitted {res.fitted.sum()}/{n} frames in {res.seconds:.1f}s, pitch {res.cam_pitch_deg:.1f}")
    img, world, wvis = F.landmarks_to_arrays(lm, n)
    Rc = F._rx(np.array(np.radians(res.cam_pitch_deg)))
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for fi in a.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        g = res.g_points[fi, :33]
        if np.all(np.isnan(g)):
            cv2.putText(frame, "fit: unknown frame", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            proj = np.full((33, 2), np.nan)
        else:
            c = g @ Rc.T
            uv = F.project(c, res.focal, aspect)
            proj = uv * [W, H]
            # drop landmarks the fit says are unknown
            proj[res.conf[fi] < 0.1] = np.nan
        raw2d = img[fi, :, :2] * [W, H]
        raw2d[img[fi, :, 2] < 0.3] = np.nan
        for p in raw2d:
            if np.all(np.isfinite(p)):
                cv2.circle(frame, (int(p[0]), int(p[1])), max(4, W // 250), (0, 0, 255), 1, cv2.LINE_AA)
        _draw_bones(frame, proj, (0, 200, 0), max(2, W // 300))
        cv2.putText(frame, f"frame {fi}  green=fit3d reprojected  red=raw 2D", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        # raw world landmarks in the same body frame (same conversion the fitter output uses)
        wb = world[fi].copy()
        wb[wvis[fi] < 0.5] = np.nan
        raw_body = F._body_frame_points(wb[None])[0]
        fit_b = res.points3d[fi]
        side = _panel([raw_body, fit_b], [(0, 0, 255), (0, 170, 0)], (2, 1), title="side (z fwd ->)  green=fit red=raw world")
        front = _panel([raw_body, fit_b], [(0, 0, 255), (0, 170, 0)], (0, 1), title="front (subject left = image right)")
        # crop to the person (raw 2D landmarks, 30% margin) so the overlay is legible
        pts_all = raw2d[np.isfinite(raw2d).all(axis=1)]
        if len(pts_all) > 4:
            x0, y0 = pts_all.min(axis=0)
            x1, y1 = pts_all.max(axis=0)
            m = 0.3 * max(x1 - x0, y1 - y0)
            cx0, cx1 = int(max(0, x0 - m)), int(min(W, x1 + m))
            cy0, cy1 = int(max(0, y0 - m)), int(min(H, y1 + m))
            if cx1 - cx0 > 20 and cy1 - cy0 > 20:
                frame = frame[cy0:cy1, cx0:cx1]
        scale = 480 / frame.shape[0]
        fr = cv2.resize(frame, (int(frame.shape[1] * scale), 480))
        cv2.imwrite(str(out / f"fit3d_{fi:04d}.png"), np.hstack([fr, side, front]))
    print("wrote", len(a.frames), "images to", out)


if __name__ == "__main__":
    main()
