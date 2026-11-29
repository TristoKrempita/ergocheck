import cv2
import numpy as np

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]


def draw(frame_rgb, kp, color, side_colors=True, thick=3):
    h, w = frame_rgb.shape[:2]
    img = frame_rgb
    if kp is None or np.isnan(kp[:, 0]).all():
        return img
    P = (kp[:, :2] * [w, h])
    for a, b in BONES:
        if np.isnan(P[a]).any() or np.isnan(P[b]).any():
            continue
        cv2.line(img, tuple(int(v) for v in P[a]), tuple(int(v) for v in P[b]), color, thick, cv2.LINE_AA)
    for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if np.isnan(P[i]).any():
            continue
        c = color
        if side_colors and i % 2 == 1 and i > 10:
            c = (255, 255, 0)  # left = yellow
        cv2.circle(img, tuple(int(v) for v in P[i]), 5, c, -1, cv2.LINE_AA)
    return img


def label(img, text):
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def crop_to(img, kps, pad=0.15, min_w=320):
    h, w = img.shape[:2]
    pts = np.vstack([k[:, :2] for k in kps if k is not None and not np.isnan(k[:, 0]).all()])
    x0, y0 = np.nanmin(pts, 0)
    x1, y1 = np.nanmax(pts, 0)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = max(x0 - pad * bw - 0.02, 0), min(x1 + pad * bw + 0.02, 1)
    y0, y1 = max(y0 - pad * bh - 0.02, 0), min(y1 + pad * bh + 0.02, 1)
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def montage(tiles, cols=3, tile_h=360):
    rs = []
    for t in tiles:
        s = tile_h / t.shape[0]
        rs.append(cv2.resize(t, (int(t.shape[1] * s), tile_h)))
    rows = []
    for i in range(0, len(rs), cols):
        row = rs[i:i + cols]
        rows.append(np.hstack(row))
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
    return np.vstack(rows)
