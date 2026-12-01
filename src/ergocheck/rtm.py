"""Optional GPU 2D detector backend: YOLOX person boxes + RTMPose (halpe26) via ONNX Runtime.

Evaluation backend (J3), selected with `--detector rtmpose`. MediaPipe stays the default.
Everything that needs onnxruntime / cv2 is imported lazily, so the CLI runs without them; the
geometry, decoding and keypoint-mapping helpers are pure numpy and unit-tested.

Pipeline per frame: YOLOX-s (COCO, Apache-2.0) person boxes -> RTMPose-m/x halpe26 on every
padded box (SimCC decode) -> the 26 keypoints are mapped to the 33 MediaPipe landmark ids the
rest of the engine expects. RTMPose is 2D only, so world (metric 3D) landmarks, which the
fit3d depth cue needs, come from one of two sources (`world=`):

  mediapipe  MediaPipe Pose Landmarker (heavy) is run on the same padded box; its world
             landmarks are kept and so are the image landmarks RTMPose has no counterpart for
             (hands, inner/outer eye corners, mouth). Slower; needed for --angles hybrid_fit.
  none       2D only: world landmarks are NaN with visibility 0 (use --angles 2d).

Licence note (see research_notes/detector-licences.md): the body7/halpe26 weights are NOT
cleared for commercial use; this backend is for evaluation until a clean weight set exists.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# halpe26 keypoint order (RTMPose body7-halpe26 models)
HALPE26 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head_top", "neck", "pelvis",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
]

# MediaPipe landmark id -> halpe26 index (direct counterparts). left_foot_index = big toe.
# Not available from halpe26 (NaN / visibility 0 unless MediaPipe fills them):
#   left/right_eye_inner, left/right_eye_outer, mouth_left/right, pinky, index, thumb (both sides)
MP_FROM_HALPE: dict[int, int] = {
    0: 0, 2: 1, 5: 2, 7: 3, 8: 4,
    11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
    23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
    29: 24, 30: 25, 31: 20, 32: 21,
}
MP_MISSING = [i for i in range(33) if i not in MP_FROM_HALPE]
SCORE_FULL = 0.8  # SimCC score mapped to visibility 1.0 (linear below)

MODEL_DIR_ENV = "ERGOCHECK_RTM_DIR"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "rtm"
POSE_INPUT_W, POSE_INPUT_H = 192, 256
POSE_PAD = 1.25
DET_SIZE = 640
DET_SCORE_MIN = 0.3
DET_NMS_IOU = 0.45
DET_CONTAIN = 0.7  # boxes with more than this share of the smaller one inside a better box are duplicates
MAX_PEOPLE = 6


def model_dir() -> Path:
    return Path(os.environ.get(MODEL_DIR_ENV, DEFAULT_MODEL_DIR))


def _find(patterns: list[str], root: Path) -> Path:
    for pat in patterns:
        hits = sorted(root.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"RTMPose/YOLOX ONNX model not found under {root} (patterns {patterns}). Set {MODEL_DIR_ENV}."
    )


def default_pose_model(size: str = "m") -> Path:
    return _find([f"rtmpose-{size}_simcc-body7*halpe26*/**/end2end.onnx"], model_dir())


def default_det_model() -> Path:
    """YOLOX person detector: ERGOCHECK_RTM_DET (file name pattern) or the Megvii COCO yolox_s."""
    return _find([os.environ.get("ERGOCHECK_RTM_DET", "yolox_s.onnx")], model_dir())


# ---------------------------------------------------------------------------
# Pure numpy helpers
# ---------------------------------------------------------------------------
def bbox_to_center_scale(box, aspect: float = POSE_INPUT_W / POSE_INPUT_H, pad: float = POSE_PAD):
    """(x0, y0, x1, y1) -> centre (2,), scale (w, h) padded and grown to the model aspect ratio."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([w * pad, h * pad])


def crop_matrix(center, scale, out_w: int = POSE_INPUT_W, out_h: int = POSE_INPUT_H) -> np.ndarray:
    """2x3 affine mapping the (center, scale) window of the frame to an out_w x out_h crop."""
    sx, sy = out_w / scale[0], out_h / scale[1]
    return np.array([[sx, 0.0, out_w / 2 - center[0] * sx],
                     [0.0, sy, out_h / 2 - center[1] * sy]])


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, split_ratio: float = 2.0):
    """SimCC logits (K, Wx) / (K, Wy) -> crop-pixel xy (K, 2) and score (K,) (min of the two maxima)."""
    x = simcc_x.argmax(-1)
    y = simcc_y.argmax(-1)
    sx = simcc_x.max(-1)
    sy = simcc_y.max(-1)
    xy = np.stack([x, y], axis=-1).astype(np.float64) / split_ratio
    return xy, np.minimum(sx, sy)


def crop_to_frame(xy: np.ndarray, center, scale, out_w: int = POSE_INPUT_W, out_h: int = POSE_INPUT_H):
    """Crop pixel coordinates -> frame pixel coordinates."""
    out = np.empty_like(xy, dtype=np.float64)
    out[:, 0] = xy[:, 0] / out_w * scale[0] + center[0] - scale[0] / 2
    out[:, 1] = xy[:, 1] / out_h * scale[1] + center[1] - scale[1] / 2
    return out


def halpe26_to_mp33(xy: np.ndarray, score: np.ndarray, width: int, height: int) -> np.ndarray:
    """Frame-pixel halpe26 keypoints (26, 2) + scores (26,) -> (33, 4) x, y (normalised), z=0, vis.

    Landmarks without a halpe26 counterpart get NaN position and visibility 0.
    """
    out = np.full((33, 4), np.nan)
    out[:, 2] = 0.0
    out[:, 3] = 0.0
    for mp_id, h_id in MP_FROM_HALPE.items():
        out[mp_id, 0] = xy[h_id, 0] / width
        out[mp_id, 1] = xy[h_id, 1] / height
        out[mp_id, 3] = float(np.clip(score[h_id] / SCORE_FULL, 0.0, 1.0))
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = DET_NMS_IOU) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(ai + ar - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def dedupe_contained(boxes: np.ndarray, scores: np.ndarray, thr: float = DET_CONTAIN) -> list[int]:
    """Indices kept after dropping boxes mostly inside a better one (intersection over the smaller area).

    Person detectors often return two boxes of different vertical extent for one bent-over worker; plain
    IoU-NMS keeps both and the tracker then sees two people.
    """
    keep: list[int] = []
    for i in np.argsort(-scores):
        bi = boxes[i]
        ai = max((bi[2] - bi[0]) * (bi[3] - bi[1]), 1e-9)
        dup = False
        for k in keep:
            bk = boxes[k]
            iw = min(bi[2], bk[2]) - max(bi[0], bk[0])
            ih = min(bi[3], bk[3]) - max(bi[1], bk[1])
            if iw > 0 and ih > 0:
                ak = max((bk[2] - bk[0]) * (bk[3] - bk[1]), 1e-9)
                if iw * ih / min(ai, ak) > thr:
                    dup = True
                    break
        if not dup:
            keep.append(int(i))
    return keep


def yolox_person_boxes(out: np.ndarray, ratio: float, score_min: float = DET_SCORE_MIN,
                       size: int = DET_SIZE, decoded: bool | None = None):
    """Raw YOLOX output (N, 85) of a size x size letterboxed input -> person boxes in frame pixels.

    Handles both exports: raw head outputs (grid decoding applied here) or already decoded.
    Returns (boxes (M, 4) x0, y0, x1, y1, scores (M,)) after NMS, best first.
    """
    out = np.asarray(out, dtype=np.float64).reshape(-1, out.shape[-1])
    if decoded is None:  # raw w/h are log-space (small numbers), decoded ones are pixels
        decoded = float(np.abs(out[:, 2:4]).max()) > 50.0
    if not decoded:
        grids, strides = [], []
        for s in (8, 16, 32):
            n = size // s
            gx, gy = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack([gx, gy], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        grid, stride = np.concatenate(grids), np.concatenate(strides)
        out = out.copy()
        out[:, :2] = (out[:, :2] + grid) * stride
        out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    score = out[:, 4] * out[:, 5]  # objectness x class 0 (person)
    m = score >= score_min
    if not m.any():
        return np.zeros((0, 4)), np.zeros(0)
    o, s = out[m], score[m]
    boxes = np.stack([o[:, 0] - o[:, 2] / 2, o[:, 1] - o[:, 3] / 2,
                      o[:, 0] + o[:, 2] / 2, o[:, 1] + o[:, 3] / 2], axis=1) / ratio
    keep = nms(boxes, s)
    boxes, s = boxes[keep], s[keep]
    keep = dedupe_contained(boxes, s)[:MAX_PEOPLE]
    return boxes[keep], s[keep]


def end2end_person_boxes(dets: np.ndarray, ratio: float, score_min: float = DET_SCORE_MIN):
    """mmdeploy end2end detector output (N, 5) in letterbox pixels -> (boxes in frame pixels, scores)."""
    dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
    dets = dets[dets[:, 4] >= score_min]
    dets = dets[np.argsort(-dets[:, 4])]
    keep = dedupe_contained(dets[:, :4], dets[:, 4])[:MAX_PEOPLE]
    return dets[keep, :4] / ratio, dets[keep, 4]


def letterbox_params(width: int, height: int, size: int = DET_SIZE) -> float:
    return min(size / height, size / width)


# ---------------------------------------------------------------------------
# ONNX Runtime wrappers
# ---------------------------------------------------------------------------
def make_session(path: Path, providers: list[str] | None = None):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - optional convenience
            pass
    avail = ort.get_available_providers()
    if providers is None:
        providers = [p for p in ("CUDAExecutionProvider",) if p in avail] + ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


class RTMTopDownPoser:
    """YOLOX person boxes + RTMPose halpe26 per box. API matches persons.TopDownPoser."""

    def __init__(self, pose_model_path: Path | None = None, det_model_path: Path | None = None,
                 world: str = "mediapipe", mp_model_path: Path | None = None,
                 providers: list[str] | None = None, det_score_min: float = DET_SCORE_MIN):
        import cv2

        if world not in ("mediapipe", "none"):
            raise ValueError("world must be 'mediapipe' or 'none'")
        self._cv2 = cv2
        self.det_score_min = det_score_min
        self.world = world
        self._det = make_session(det_model_path or default_det_model(), providers)
        self._pose = make_session(pose_model_path or default_pose_model(), providers)
        self.providers = self._pose.get_providers()
        self._mp = None
        self._mp_pose = None
        if world == "mediapipe":
            import mediapipe as mp

            from ergocheck.pose import _default_model_path

            self._mp = mp
            vision = mp.tasks.vision
            self._mp_pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(mp_model_path or _default_model_path())),
                running_mode=vision.RunningMode.IMAGE, num_poses=2,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                output_segmentation_masks=False))
        self.timings = {"detect_s": 0.0, "pose_s": 0.0, "mediapipe_s": 0.0, "frames": 0, "people": 0}

    def close(self) -> None:
        if self._mp_pose is not None:
            self._mp_pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- stages --------------------------------------------------------------
    def person_boxes(self, frame: np.ndarray):
        cv2 = self._cv2
        h, w = frame.shape[:2]
        r = letterbox_params(w, h)
        canvas = np.full((DET_SIZE, DET_SIZE, 3), 114, np.uint8)
        resized = cv2.resize(frame, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)  # RGB frame -> BGR, 0..255
        outs = self._det.run(None, {self._det.get_inputs()[0].name: np.ascontiguousarray(x)})
        if len(outs) == 2:  # mmdeploy end2end export: NMS inside, dets (1, N, 5) x0 y0 x1 y1 score
            return end2end_person_boxes(outs[0][0], r, self.det_score_min)
        return yolox_person_boxes(outs[0][0], r, self.det_score_min)

    def pose_on_box(self, frame: np.ndarray, box):
        cv2 = self._cv2
        center, scale = bbox_to_center_scale(box)
        crop = cv2.warpAffine(frame, crop_matrix(center, scale), (POSE_INPUT_W, POSE_INPUT_H),
                              flags=cv2.INTER_LINEAR)
        x = (crop.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32)) \
            / np.array([58.395, 57.12, 57.375], np.float32)  # frame is RGB already
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        sx, sy = self._pose.run(None, {self._pose.get_inputs()[0].name: x})
        xy, score = decode_simcc(sx[0], sy[0])
        return crop_to_frame(xy, center, scale), score

    def _mediapipe_on_box(self, frame: np.ndarray, box):
        """MediaPipe pose on the padded box: (img (33,4) in frame coords, world (33,4)) or None."""
        from ergocheck.persons import map_landmarks_to_frame, pad_box, pick_pose_for_box

        mp = self._mp
        h, w = frame.shape[:2]
        crop = pad_box(tuple(box), w, h)
        x0, y0, x1, y1 = crop
        sub = np.ascontiguousarray(frame[y0:y1, x0:x1])
        res = self._mp_pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
        if not res.pose_landmarks:
            return None
        cands = [np.array([[p.x, p.y, p.z, p.visibility] for p in lms]) for lms in res.pose_landmarks]
        bc = ((box[0] - x0) / (x1 - x0), (box[1] - y0) / (y1 - y0),
              (box[2] - x0) / (x1 - x0), (box[3] - y0) / (y1 - y0))
        k = pick_pose_for_box(cands, bc)
        idx = next(i for i, c in enumerate(cands) if c is k)
        world = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_world_landmarks[idx]])
        return map_landmarks_to_frame(k, crop, w, h), world

    def detect(self, frame: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per person: (img (33,4) in frame coords, world (33,4))."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        boxes, _ = self.person_boxes(frame)
        t1 = time.perf_counter()
        self.timings["detect_s"] += t1 - t0
        self.timings["frames"] += 1
        out = []
        for box in boxes:
            t1 = time.perf_counter()
            xy, score = self.pose_on_box(frame, box)
            t2 = time.perf_counter()
            self.timings["pose_s"] += t2 - t1
            self.timings["people"] += 1
            img = halpe26_to_mp33(xy, score, w, h)
            world = np.full((33, 4), np.nan)
            world[:, 3] = 0.0
            if self._mp_pose is not None:
                mp_res = self._mediapipe_on_box(frame, box)
                self.timings["mediapipe_s"] += time.perf_counter() - t2
                if mp_res is not None:
                    mp_img, world = mp_res
                    fill = np.array(MP_MISSING)  # hands / eye corners / mouth have no RTM counterpart
                    img[fill] = mp_img[fill]
            out.append((img, world))
        return out
