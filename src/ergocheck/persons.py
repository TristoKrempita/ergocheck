"""Top-down multi-person pose: detect people, then run the pose landmarker on each crop.

MediaPipe's multi-pose Pose Landmarker can merge two overlapping people into one hybrid
skeleton. Running a person detector first and the (single-pose) landmarker on every padded
crop gives each person their own skeleton. The geometry helpers are pure numpy so they can
be tested on synthetic data; MediaPipe is only imported where it is used.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PERSON_SCORE_MIN = 0.3
CROP_PAD_X = 0.15  # fraction of the box width added on each side
CROP_PAD_Y = 0.10  # fraction of the box height added top and bottom
MIN_CROP_PX = 64
MAX_PEOPLE = 6
DUP_IOU = 0.7  # person boxes overlapping more than this are the same person


def default_person_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "efficientdet_lite0.tflite"


def pad_box(
    box: tuple[float, float, float, float], width: int, height: int,
    pad_x: float = CROP_PAD_X, pad_y: float = CROP_PAD_Y,
) -> tuple[int, int, int, int]:
    """Pad a pixel box (x0, y0, x1, y1) and clamp to the frame; returns integer pixel bounds."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, x1 = x0 - pad_x * w, x1 + pad_x * w
    y0, y1 = y0 - pad_y * h, y1 + pad_y * h
    ix0, iy0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
    ix1, iy1 = min(int(np.ceil(x1)), width), min(int(np.ceil(y1)), height)
    ix1, iy1 = max(ix1, min(ix0 + MIN_CROP_PX, width)), max(iy1, min(iy0 + MIN_CROP_PX, height))
    return ix0, iy0, ix1, iy1


def map_landmarks_to_frame(
    lm: np.ndarray, crop: tuple[int, int, int, int], width: int, height: int
) -> np.ndarray:
    """Map (N, 4) crop-normalised landmarks (x, y, z, visibility) to frame-normalised ones.

    z shares the scale of x in BlazePose, so it is rescaled by the crop/frame width ratio.
    """
    x0, y0, x1, y1 = crop
    out = np.array(lm, dtype=float, copy=True)
    out[:, 0] = (x0 + lm[:, 0] * (x1 - x0)) / width
    out[:, 1] = (y0 + lm[:, 1] * (y1 - y0)) / height
    out[:, 2] = lm[:, 2] * (x1 - x0) / width
    return out


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedupe_boxes(boxes: list[tuple], scores: list[float], iou_thr: float = DUP_IOU) -> list[tuple]:
    """Drop boxes that mostly coincide with a higher-scoring one."""
    kept: list[tuple] = []
    for i in sorted(range(len(boxes)), key=lambda i: -scores[i]):
        if all(_iou(boxes[i], k) <= iou_thr for k in kept):
            kept.append(boxes[i])
    return kept


def pick_pose_for_box(
    poses: list[np.ndarray], box_crop: tuple[float, float, float, float]
) -> np.ndarray | None:
    """Among poses found in a crop (crop-normalised), pick the one belonging to the box.

    box_crop is the detected person box in crop-normalised coordinates. The pose whose
    visible-keypoint centre is nearest the box centre wins.
    """
    if not poses:
        return None
    cx, cy = (box_crop[0] + box_crop[2]) / 2, (box_crop[1] + box_crop[3]) / 2
    best, best_d = None, None
    for p in poses:
        vis = p[:, 3] >= 0.3
        pts = p[vis, :2] if vis.any() else p[:, :2]
        c = pts.mean(axis=0)
        d = float(np.hypot(c[0] - cx, c[1] - cy))
        if best_d is None or d < best_d:
            best, best_d = p, d
    return best


class TopDownPoser:
    """Person detector + pose landmarker on each padded person crop."""

    def __init__(self, pose_model_path: Path, person_model_path: Path | None = None):
        import mediapipe as mp

        self._mp = mp
        person_model_path = person_model_path or default_person_model_path()
        if not person_model_path.exists():
            raise FileNotFoundError(
                f"Person detector model not found at {person_model_path}. "
                "Run: uv run python scripts/download_model.py"
            )
        vision = mp.tasks.vision
        self._detector = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(person_model_path)),
            running_mode=vision.RunningMode.IMAGE,
            category_allowlist=["person"],
            score_threshold=PERSON_SCORE_MIN,
            max_results=MAX_PEOPLE,
        ))
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=2,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            output_segmentation_masks=False,
        ))

    def close(self) -> None:
        self._detector.close()
        self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def person_boxes(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        mp = self._mp
        res = self._detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
        boxes, scores = [], []
        for d in res.detections:
            b = d.bounding_box
            boxes.append((b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height))
            scores.append(d.categories[0].score)
        return dedupe_boxes(boxes, scores)

    def detect(self, frame: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per person: (img (33,4) in frame coords, world (33,4))."""
        mp = self._mp
        h, w = frame.shape[:2]
        out = []
        for box in self.person_boxes(frame):
            crop = pad_box(box, w, h)
            x0, y0, x1, y1 = crop
            sub = np.ascontiguousarray(frame[y0:y1, x0:x1])
            res = self._pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
            if not res.pose_landmarks:
                continue
            cands = [np.array([[p.x, p.y, p.z, p.visibility] for p in lms]) for lms in res.pose_landmarks]
            bc = ((box[0] - x0) / (x1 - x0), (box[1] - y0) / (y1 - y0),
                  (box[2] - x0) / (x1 - x0), (box[3] - y0) / (y1 - y0))
            k = pick_pose_for_box(cands, bc)
            idx = next(i for i, c in enumerate(cands) if c is k)
            world = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_world_landmarks[idx]])
            out.append((map_landmarks_to_frame(k, crop, w, h), world))
        return out
