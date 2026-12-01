"""Rotation-augmented pose retry (J9): re-detect the frames the detector lost or turned upside down.

BlazePose is trained on upright people. A worker bent far forward, crouched or partly hidden behind a shelf
is often returned as no pose at all, or as a skeleton whose shoulders are below its hips. Those frames are
the demanding ones (frames the engine leaves unscored have a ground-truth REBA of 6.3 against 3.7 for the
scored ones on the tuning suite, see research_notes/reba-error-budget.md), so dropping them under-reports
peak and high-risk exposure.

After the normal pose pass, every frame of the chosen subject that is missing or inverted is run again on a
square crop around the subject, upright and rotated by 180 / 90 / 270 degrees. The landmarks of a rotated
detection are rotated back. A candidate replaces the frame only when it passes plausibility gates (core
joints seen, shoulders not below the hips, torso length consistent with the subject's own), so a retry can
add a frame but never replace a good one. Retried landmarks carry their visibility scaled down by
RETRY_VIS_SCALE, so downstream confidence is honest about them. Detector stays MediaPipe, no new model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NL = 33
CORE = (11, 12, 23, 24)
CROP_SIZE = 384  # square side the crop is resized to before detection
CROP_SCALE = 1.35  # crop side = this x the longer side of the expected subject box
NEIGHBOUR_S = 3.0  # an expected box comes from a good frame at most this far away
MIN_CORE_VIS = 0.5
MAX_TRUNK_ANGLE = 120.0  # a retried skeleton with the shoulders this far from up is still upside down
TORSO_RATIO = (0.45, 1.8)  # retried torso length / the subject's median torso length (foreshortening allowed)
MIN_VISIBLE = 10  # of the 18 body landmarks 11..28 a retried pose must show (a torso-only quad is not a pose)
BONE_RATIO = (0.35, 1.7)  # a visible limb bone must keep this share of the subject's own median 2D length
BONES = ((11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28), (11, 12), (23, 24))
ACCEPT_VIS = 0.8  # stop trying further rotations once a candidate this well seen passes the gates
RETRY_VIS_SCALE = 0.85
ROTATIONS = (0, 180, 90, 270)  # degrees clockwise applied to the crop before detection


@dataclass
class RetryStats:
    bad: int = 0
    missing: int = 0
    inverted: int = 0
    recovered: int = 0
    by_rotation: dict = field(default_factory=dict)
    calls: int = 0
    seconds: float = 0.0


def arrays_from_df(df: pd.DataFrame):
    """Long landmark table -> (frame_idx (T,), ts (T,), img (T,33,4: x,y,z,vis), world (T,33,4))."""
    d = df.sort_values(["frame_idx", "landmark_id"])
    frames = d["frame_idx"].to_numpy()[::NL]
    T = len(frames)
    ts = d["timestamp_s"].to_numpy(np.float64)[::NL]
    img = d[["img_x", "img_y", "img_z", "img_visibility"]].to_numpy(np.float64, copy=True).reshape(T, NL, 4)
    world = d[["world_x", "world_y", "world_z", "world_visibility"]].to_numpy(np.float64, copy=True).reshape(T, NL, 4)
    return frames, ts, img, world


def _valid(img: np.ndarray, thr: float = MIN_CORE_VIS) -> np.ndarray:
    return np.isfinite(img[..., 0]) & (np.nan_to_num(img[..., 3]) >= thr)


def trunk_angle(img2: np.ndarray, aspect: float) -> np.ndarray:
    """Per frame angle of the hip -> shoulder axis from image-up, 0 upright, 90 horizontal, 180 upside down
    (aspect corrected); NaN when a core joint is missing. img2: (T,33,>=2)."""
    sh = img2[:, [11, 12], :2].mean(axis=1)
    hp = img2[:, [23, 24], :2].mean(axis=1)
    d = (sh - hp) * np.array([aspect, 1.0])
    with np.errstate(all="ignore"):
        return np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))


def find_bad(img: np.ndarray, ts: np.ndarray, aspect: float):
    """(missing, inverted) bool arrays over frames. Inverted uses the plausibility layer's run rule."""
    from ergocheck.plausibility import Params, detect_inverted

    valid = _valid(img)
    missing = ~np.isfinite(img[:, :, 0]).any(axis=1)
    inv = detect_inverted(img[..., :3], valid, aspect, ts, Params())
    return missing, inv


def _unrotate_xy(x, y, rot: int):
    """Point in the rotated unit square -> point in the original unit square (rot clockwise degrees applied)."""
    if rot == 0:
        return x, y
    if rot == 180:
        return 1 - x, 1 - y
    if rot == 90:  # forward (x, y) -> (1 - y, x)
        return y, 1 - x
    return 1 - y, x  # 270: forward (x, y) -> (y, 1 - x)


def _unrotate_vec(a, b, rot: int):
    """Same for a free vector (world landmarks): rotate back in the image plane."""
    if rot == 0:
        return a, b
    if rot == 180:
        return -a, -b
    if rot == 90:  # forward (x, y) -> (-y, x)
        return b, -a
    return -b, a  # 270: forward (x, y) -> (y, -x)


def _cv_rot(rot: int):
    import cv2

    return {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)


def _good(img: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Frames with a trustworthy full-ish skeleton: not bad, core seen, >= MIN_VISIBLE body landmarks seen."""
    v = _valid(img)
    return ~bad & (v[:, list(CORE)].sum(axis=1) >= 3) & (v[:, 11:29].sum(axis=1) >= MIN_VISIBLE)


def bone_lengths(img: np.ndarray, aspect: float) -> np.ndarray:
    """(T, len(BONES)) 2D bone lengths in image-height units, NaN where an end is not seen."""
    v = _valid(img)
    out = np.full((img.shape[0], len(BONES)), np.nan)
    for j, (a, b) in enumerate(BONES):
        d = (img[:, a, :2] - img[:, b, :2]) * np.array([aspect, 1.0])
        ok = v[:, a] & v[:, b]
        out[ok, j] = np.hypot(d[ok, 0], d[ok, 1])
    return out


def expected_boxes(img: np.ndarray, ts: np.ndarray, bad: np.ndarray, W: int, H: int):
    """Per bad frame an expected subject box (x0, y0, x1, y1 in px): centred where the nearest good frame's
    skeleton is, sized like the subject's median full skeleton (a neighbour that shows only part of the body
    must not shrink the crop). None when there is no good frame within NEIGHBOUR_S."""
    good = _good(img, bad)
    gi = np.flatnonzero(good)
    boxes: dict[int, tuple] = {}
    if not len(gi):
        return boxes
    ext = []
    for k in gi:
        v = _valid(img[k:k + 1], 0.3)[0]
        xs, ys = img[k, v, 0] * W, img[k, v, 1] * H
        ext.append((xs.min(), xs.max(), ys.min(), ys.max()))
    ext = np.array(ext)
    mw, mh = np.median(ext[:, 1] - ext[:, 0]), np.median(ext[:, 3] - ext[:, 2])
    for t in np.flatnonzero(bad):
        n = gi.searchsorted(t)
        near = gi[max(n - 1, 0):n + 1]
        j = int(near[np.abs(ts[near] - ts[t]).argmin()])
        if abs(ts[j] - ts[t]) > NEIGHBOUR_S:
            continue
        x0, x1, y0, y1 = ext[int(np.searchsorted(gi, j))]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = max(mw, x1 - x0), max(mh, y1 - y0)
        boxes[int(t)] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return boxes


def _crop_square(frame: np.ndarray, box, scale: float = CROP_SCALE):
    """Square crop (side scale x the longer box side, centred on the box, zero padded outside the frame),
    resized to CROP_SIZE. Returns (crop, (cx0, cy0, side)) in frame px."""
    import cv2

    H, W = frame.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1], 48.0) * scale
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    canvas = np.zeros((s, s, 3), frame.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 <= sx0 or sy1 <= sy0:
        return None, (x0, y0, s)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA if s > CROP_SIZE else cv2.INTER_LINEAR), (x0, y0, s)


def _detect_candidates(pose, mp, crop: np.ndarray, rot: int):
    """Run the landmarker on the crop rotated by `rot`; returns (img (33,4) crop-normalised upright, world (33,4)) list."""
    import cv2

    im = crop if rot == 0 else cv2.rotate(crop, _cv_rot(rot))
    res = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    out = []
    for lms, wl in zip(res.pose_landmarks, res.pose_world_landmarks):
        a = np.array([[p.x, p.y, p.z, p.visibility] for p in lms])
        w = np.array([[p.x, p.y, p.z, p.visibility] for p in wl])
        a[:, 0], a[:, 1] = _unrotate_xy(a[:, 0], a[:, 1], rot)
        w[:, 0], w[:, 1] = _unrotate_vec(w[:, 0], w[:, 1], rot)
        out.append((a, w))
    return out


def gate(cand_img: np.ndarray, frame_box_px, crop_geo, W: int, H: int, torso_med: float, aspect: float,
         bone_med: np.ndarray | None = None):
    """Map a crop-normalised candidate to frame-normalised coordinates and check it. Returns (img, score) or None."""
    x0, y0, s = crop_geo
    img = cand_img.copy()
    img[:, 0] = (x0 + cand_img[:, 0] * s) / W
    img[:, 1] = (y0 + cand_img[:, 1] * s) / H
    img[:, 2] = cand_img[:, 2] * s / W
    if (img[11:29, 3] >= MIN_CORE_VIS).sum() < MIN_VISIBLE:
        return None
    if bone_med is not None:
        bl = bone_lengths(img[None], aspect)[0]
        ratio = bl / bone_med
        if np.any((ratio < BONE_RATIO[0]) | (ratio > BONE_RATIO[1])):
            return None
    core_vis = img[list(CORE), 3]
    if core_vis.min() < 0.3 or core_vis.mean() < MIN_CORE_VIS:
        return None
    ang = trunk_angle(img[None], aspect)[0]
    if not np.isfinite(ang) or ang > MAX_TRUNK_ANGLE:
        return None
    sh = img[[11, 12], :2].mean(axis=0)
    hp = img[[23, 24], :2].mean(axis=0)
    torso = float(np.hypot((sh[0] - hp[0]) * aspect, sh[1] - hp[1]))
    if torso_med > 0 and not (TORSO_RATIO[0] * torso_med <= torso <= TORSO_RATIO[1] * torso_med):
        return None
    # the hip centre must sit inside the expected region (a pose attached to something else is not the subject)
    bx0, by0, bx1, by1 = frame_box_px
    pad = 0.5 * max(bx1 - bx0, by1 - by0)
    if not (bx0 - pad <= hp[0] * W <= bx1 + pad and by0 - pad <= hp[1] * H <= by1 + pad):
        return None
    return img, float(core_vis.mean())


def augment_landmarks(df: pd.DataFrame, path: Path, meta, model_path: Path | None = None,
                      rotations=ROTATIONS) -> tuple[pd.DataFrame, RetryStats]:
    """Re-detect the missing / inverted frames of the subject's landmark table. See the module doc."""
    import time

    import mediapipe as mp

    from ergocheck.ingest import iter_frames
    from ergocheck.pose import _default_model_path

    t_start = time.time()
    stats = RetryStats()
    frames, ts, img, world = arrays_from_df(df)
    aspect = meta.aspect
    W, H = int(meta.width), int(meta.height)
    missing, inv = find_bad(img, ts, aspect)
    bad = missing | inv
    stats.bad, stats.missing, stats.inverted = int(bad.sum()), int(missing.sum()), int(inv.sum())
    if not bad.any():
        return df, stats
    boxes = expected_boxes(img, ts, bad, W, H)
    good = _good(img, bad)
    bone_med = np.nanmedian(bone_lengths(img, aspect)[good], axis=0) if good.any() else None
    ang = trunk_angle(img, aspect)
    sh = img[:, [11, 12], :2].mean(axis=1)
    hp = img[:, [23, 24], :2].mean(axis=1)
    tor = np.hypot((sh[:, 0] - hp[:, 0]) * aspect, sh[:, 1] - hp[:, 1])
    torso_med = float(np.nanmedian(tor[good])) if good.any() else 0.0
    todo = {int(frames[t]): t for t in boxes}
    if not todo:
        return df, stats
    vision = mp.tasks.vision
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path or _default_model_path())),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3))
    last = max(todo)
    try:
        for fi, (frame, _ts) in enumerate(iter_frames(path, meta)):
            if fi in todo:
                t = todo[fi]
                box = boxes[t]
                crop, geo = _crop_square(frame, box)
                if crop is not None:
                    best = None
                    for rot in rotations:
                        stats.calls += 1
                        for cimg, cworld in _detect_candidates(pose, mp, crop, rot):
                            g = gate(cimg, box, geo, W, H, torso_med, aspect, bone_med)
                            if g is None:
                                continue
                            if best is None or g[1] > best[1]:
                                best = (g[0], g[1], cworld, rot)
                        if best is not None and best[1] >= ACCEPT_VIS:
                            break
                    if best is not None:
                        new_img, _sc, new_world, rot = best
                        new_img[:, 3] *= RETRY_VIS_SCALE
                        new_world[:, 3] *= RETRY_VIS_SCALE
                        img[t], world[t] = new_img, new_world
                        stats.recovered += 1
                        stats.by_rotation[rot] = stats.by_rotation.get(rot, 0) + 1
            if fi >= last:
                break
    finally:
        pose.close()
    out = df.sort_values(["frame_idx", "landmark_id"]).copy()
    for j, c in enumerate(("img_x", "img_y", "img_z", "img_visibility")):
        out[c] = img[:, :, j].reshape(-1).astype(out[c].dtype)
    for j, c in enumerate(("world_x", "world_y", "world_z", "world_visibility")):
        out[c] = world[:, :, j].reshape(-1).astype(out[c].dtype)
    stats.seconds = time.time() - t_start
    logger.info("Pose retry: %d bad frames (%d missing, %d inverted), %d recovered %s, %d detector calls, %.1fs",
                stats.bad, stats.missing, stats.inverted, stats.recovered, stats.by_rotation, stats.calls, stats.seconds)
    return out.reset_index(drop=True), stats
