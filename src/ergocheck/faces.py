"""Head boxes for every detected person, and pixelation of those boxes (privacy)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

FACES_VERSION = 1
HEAD_IDS = tuple(range(11))  # nose, eyes, ears, mouth
LEFT_EAR, RIGHT_EAR = 7, 8
MIN_VISIBILITY = 0.3
PAD_FRAC = 0.6        # padding on every side, fraction of the head extent
TOP_EXTRA_FRAC = 0.4  # extra room above for forehead and hair
MIN_BOX_FRAC = 0.06   # minimum box side, fraction of the shorter frame side
PIXEL_CELLS = 8


def head_box(img: np.ndarray, aspect: float) -> list[float] | None:
    """Padded head box [x0, y0, x1, y1] (normalised 0..1, 4 decimals) from a (33, 4) landmark
    array of x, y, z, visibility; None if no head landmark is visible."""
    pts = img[list(HEAD_IDS)]
    ok = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & (pts[:, 3] >= MIN_VISIBILITY)
    if not ok.any():
        return None
    # work in units of frame height so padding is isotropic
    xs, ys = pts[ok, 0] * aspect, pts[ok, 1]
    ref = float(max(xs.max() - xs.min(), ys.max() - ys.min()))
    if ok[LEFT_EAR] and ok[RIGHT_EAR]:
        ref = max(ref, abs(float(pts[LEFT_EAR, 0] - pts[RIGHT_EAR, 0])) * aspect)
    min_side = MIN_BOX_FRAC * min(1.0, aspect)
    ref = max(ref, min_side / 2)
    pad = PAD_FRAC * ref
    x0, x1 = xs.min() - pad, xs.max() + pad
    y0, y1 = ys.min() - pad - TOP_EXTRA_FRAC * ref, ys.max() + pad
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max((x1 - x0) / 2, min_side / 2), max((y1 - y0) / 2, min_side / 2)
    box = [(cx - hw) / aspect, cy - hh, (cx + hw) / aspect, cy + hh]
    return [round(float(min(1.0, max(0.0, v))), 4) for v in box]


def write_faces(per_frame: list[list[list[float]]], fps: float, path: Path) -> None:
    """Write faces.json: frames[i] is the list of head boxes for frame i (all detections)."""
    doc = {"version": FACES_VERSION, "fps": round(fps, 3), "n_frames": len(per_frame), "frames": per_frame}
    path.write_text(json.dumps(doc, separators=(",", ":")))
    logger.info("Saved head boxes -> %s", path)


def read_faces(path: Path) -> list[list[list[float]]]:
    return json.loads(Path(path).read_text())["frames"]


def pixelate_boxes(frame: np.ndarray, boxes: list[list[float]]) -> None:
    """Mosaic each normalised box in place."""
    h, w = frame.shape[:2]
    for b in boxes:
        x0, y0 = max(0, int(np.floor(b[0] * w))), max(0, int(np.floor(b[1] * h)))
        x1, y1 = min(w, int(np.ceil(b[2] * w))), min(h, int(np.ceil(b[3] * h)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = frame[y0:y1, x0:x1]
        cx = min(PIXEL_CELLS, roi.shape[1])
        cy = max(1, min(PIXEL_CELLS, round(PIXEL_CELLS * roi.shape[0] / roi.shape[1])))
        small = cv2.resize(roi, (cx, cy), interpolation=cv2.INTER_AREA)
        frame[y0:y1, x0:x1] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
