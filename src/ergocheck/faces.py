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

# Independent face detector (YuNet, OpenCV Zoo, ~230 KB ONNX). Runs on every frame at full
# resolution, so it finds faces the pose model misses (merged or occluded people, small
# or distant faces). Low threshold: privacy fails closed, a false positive only costs blur.
FACE_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
FACE_SCORE_THRESHOLD = 0.3
FACE_PAD_FRAC = 0.2   # grow each detected face box by this fraction per side (hair, ears)
# Predicted head (no head box for a tracked person in a frame)
PRED_HEAD_FRAC = 0.22  # head = top fraction of the body box height
PRED_WIDTH_FRAC = 0.4  # blurred width, as a fraction of body box height (widened)
PRED_HOLD_FRAMES = 5   # frames a head is held (at the last position) beyond a track's ends
# Size sanity for face-detector boxes (raw, before padding), fraction of the frame. A head
# taller than 30% of the frame height or wider than 25% of its width is implausible for
# these videos (a pose head box is ~9% x 5%); such a box is dropped unless a pose head box
# overlaps it (then a real close-up). Boxes taller than LARGE_FACE_FRAC need a higher score.
MAX_FACE_H_FRAC, MAX_FACE_W_FRAC = 0.30, 0.25
LARGE_FACE_FRAC, LARGE_FACE_SCORE = 0.15, 0.7
PRED_TYPICAL_SCALE = 1.5  # predicted head at most this times the track's typical pose head box
SRC_POSE, SRC_FACE, SRC_PRED = "pose", "face", "pred"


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


def write_faces(per_frame: list[list[list[float]]], fps: float, path: Path,
                sources: list[list[str]] | None = None) -> None:
    """Write faces.json: frames[i] is the list of head boxes for frame i (all detections).
    Optional sources[i][j] names where frames[i][j] came from (pose, face or pred)."""
    doc = {"version": FACES_VERSION, "fps": round(fps, 3), "n_frames": len(per_frame), "frames": per_frame}
    if sources is not None:
        doc["sources"] = sources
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


def default_face_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / FACE_MODEL_NAME


class FaceDetector:
    """YuNet face detector: detect(frame) -> normalised padded boxes [x0, y0, x1, y1]."""

    def __init__(self, model_path: Path | None = None, score_threshold: float = FACE_SCORE_THRESHOLD):
        path = Path(model_path) if model_path else default_face_model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"Face model not found at {path}. Run: uv run python scripts/download_model.py"
            )
        self._path, self._thr = str(path), score_threshold
        self._det = None
        self._size = None

    def detect(self, frame_rgb: np.ndarray) -> list[list[float]]:
        h, w = frame_rgb.shape[:2]
        if self._det is None or self._size != (w, h):
            self._det = cv2.FaceDetectorYN.create(self._path, "", (w, h), self._thr, 0.3, 5000)
            self._size = (w, h)
        _, res = self._det.detect(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        out = []
        for r in ([] if res is None else res):
            x, y, bw, bh = (float(v) for v in r[:4])
            if bh > LARGE_FACE_FRAC * h and float(r[-1]) < LARGE_FACE_SCORE:
                continue
            px, py = bw * FACE_PAD_FRAC, bh * FACE_PAD_FRAC
            box = [(x - px) / w, (y - py) / h, (x + bw + px) / w, (y + bh + py) / h]
            out.append([round(min(1.0, max(0.0, v)), 4) for v in box])
        return out


def _lerp_box(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def predicted_head(body_box, aspect: float, typical: tuple[float, float] | None = None) -> list[float]:
    """Head region from a normalised body box [x0, y0, x1, y1]: the top PRED_HEAD_FRAC of its
    height, centred horizontally and widened to PRED_WIDTH_FRAC of the body height, with the
    same margin above. `typical` (w, h) is the track's typical pose head box; the prediction is
    capped at PRED_TYPICAL_SCALE times it, anchored at the top of the body, so a tall or hybrid
    body box does not produce a torso-sized blur."""
    x0, y0, x1, y1 = (float(v) for v in body_box)
    bh = max(y1 - y0, 0.0)
    cx = (x0 + x1) / 2
    hw = max(PRED_WIDTH_FRAC * bh / aspect, (x1 - x0) * 0.5) / 2
    top = y0 - 0.1 * bh
    bottom = y0 + PRED_HEAD_FRAC * bh
    if typical is not None:
        hw = min(hw, PRED_TYPICAL_SCALE * typical[0] / 2)
        bottom = min(bottom, top + PRED_TYPICAL_SCALE * typical[1])
    box = [cx - hw, top, cx + hw, bottom]
    return [round(min(1.0, max(0.0, v)), 4) for v in box]


def track_head_boxes(samples: dict[int, tuple[list[float] | None, list[float]]], n_frames: int,
                     aspect: float, hold: int = PRED_HOLD_FRAMES) -> dict[int, list[list[float]]]:
    """Predicted head boxes for one track, for the frames where it has no sample.

    samples: {frame: (pose head box or None, body box)}. Inside a gap the body box is linearly
    interpolated between the neighbouring samples (so the head follows the body) and the head
    is predicted from it; when both neighbours have a pose head box that box is interpolated
    too (both are blurred). Beyond the track's ends the last head is held at most `hold`
    frames, never longer. Returns {frame: [boxes]} for frames absent from `samples`.
    """
    out: dict[int, list[list[float]]] = {}
    if not samples:
        return out
    fr = sorted(samples)
    heads = [h for h, _ in samples.values() if h is not None]
    typical = (float(np.median([h[2] - h[0] for h in heads])),
               float(np.median([h[3] - h[1] for h in heads]))) if heads else None
    for a, b in zip(fr, fr[1:]):
        for f in range(a + 1, b):
            t = (f - a) / (b - a)
            boxes = [predicted_head(_lerp_box(samples[a][1], samples[b][1], t), aspect, typical)]
            if samples[a][0] is not None and samples[b][0] is not None:
                boxes.append(_lerp_box(samples[a][0], samples[b][0], t))
            out[f] = boxes
    for end, rng in ((fr[0], range(max(0, fr[0] - hold), fr[0])),
                     (fr[-1], range(fr[-1] + 1, min(n_frames, fr[-1] + 1 + hold)))):
        head, body = samples[end]
        for f in rng:
            out[f] = [head if head is not None else predicted_head(body, aspect, typical)]
    return out


def _contained(a, b, frac=0.8) -> bool:
    """True if box a lies at least `frac` inside box b."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return iw > 0 and ih > 0 and iw * ih / area >= frac


def union_boxes(*sources: list[tuple[str, list[list[float]]]]) -> tuple[list[list[float]], list[str]]:
    """Union of (source_name, boxes) groups for one frame. A box mostly inside an earlier-kept
    box is dropped (the earlier group has priority). Returns (boxes, source names)."""
    boxes: list[list[float]] = []
    names: list[str] = []
    for name, group in sources:
        for b in group:
            if not any(_contained(b, k) for k in boxes):
                boxes.append(b)
                names.append(name)
    return boxes, names


def filter_faces(face: list[list[float]], pose: list[list[float]]) -> tuple[list[list[float]], int]:
    """Drop implausibly large face-detector boxes (see MAX_FACE_*) unless a pose head box
    overlaps them. Boxes are the detector's padded ones, so the caps are scaled by the padding.
    Returns (kept, number dropped)."""
    k = 1 + 2 * FACE_PAD_FRAC
    kept = []
    for b in face:
        big = (b[3] - b[1]) > MAX_FACE_H_FRAC * k or (b[2] - b[0]) > MAX_FACE_W_FRAC * k
        if big and not any(_iou(b, p) > 0.2 or _contained(p, b, 0.5) for p in pose):
            continue
        kept.append(b)
    return kept, len(face) - len(kept)


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def combine_faces(pose: list[list[list[float]]], face: list[list[list[float]]] | None,
                  pred: dict[int, list[list[float]]]) -> tuple[list[list[list[float]]], list[list[str]]]:
    """Per-frame union of pose head boxes, face-detector boxes and predicted heads."""
    frames, sources = [], []
    dropped = 0
    for i, p in enumerate(pose):
        f, d = filter_faces(face[i] if face and i < len(face) else [], p)
        dropped += d
        boxes, names = union_boxes((SRC_POSE, p), (SRC_FACE, f),
                                   (SRC_PRED, pred.get(i, [])))
        frames.append(boxes)
        sources.append(names)
    if dropped:
        logger.info("Dropped %d implausibly large face-detector box(es)", dropped)
    return frames, sources
