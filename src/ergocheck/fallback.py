"""Occlusion-robust detector fallback (J11): fill the frames BlazePose lost with a second detector.

BlazePose drops or inverts a worker who is crouched or hidden behind shelving (J10: 85-100% of the unscored
high-risk frames on AndyData are "no detection" or a garbage upside-down skeleton). After the normal pose pass,
every frame of the chosen subject that is missing or inverted is run through a top-down RTMPose on a crop
around the subject's track box. The box comes from the neighbouring good frames, interpolated across the gap.
The 2D keypoints are mapped onto our 33-landmark schema (rtm.halpe26_to_mp33), pass the same plausibility
gates as the J9 retry (core joints, torso and bone lengths against the subject's own, hip inside the expected
region, trunk not upside down), get their visibility scaled by FALLBACK_VIS_SCALE and are tagged in the
`provenance` column (1 = fallback detector, 0 = BlazePose). Frames BlazePose scored are never replaced.

RTMPose is 2D only, so world landmarks of a fallback frame are NaN / visibility 0 (the 3D fit then runs on the
2D keypoints alone for those frames). All gap frames are cropped in one decode pass and run through the network
in batches.

Licence: the available RTMPose weights (body7 / halpe26) are NOT cleared for commercial use, see
research_notes/detector-licences.md. The flag is off by default and evaluation-only until a clean weight set exists.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck import retry as _retry
from ergocheck import rtm

logger = logging.getLogger(__name__)

FALLBACK_VIS_SCALE = 0.8  # visibility multiplier on fallback landmarks (halpe26 SimCC score already maps to 0..1)
NEIGHBOUR_S = 3.0  # a gap frame needs a good frame at most this far away to place its box
BATCH = 32
PROVENANCE_COL = "provenance"
DETECTORS = ("rtmpose",)


@dataclass
class FallbackStats:
    bad: int = 0
    missing: int = 0
    inverted: int = 0
    boxed: int = 0
    recovered: int = 0
    batches: int = 0
    seconds: float = 0.0
    frames: list = field(default_factory=list)


def interpolated_boxes(img: np.ndarray, ts: np.ndarray, bad: np.ndarray, W: int, H: int,
                       neighbour_s: float = NEIGHBOUR_S) -> dict[int, tuple]:
    """Expected subject box (x0, y0, x1, y1 px) for every bad frame, by index into the table.

    The skeleton extent of the good frame before and after a gap is interpolated linearly in time; with a good
    frame on one side only that side is held. The box is never smaller than the subject's median full skeleton
    (a partly seen neighbour must not shrink the crop). Frames with no good frame within neighbour_s are left out.
    """
    good = _retry._good(img, bad)
    gi = np.flatnonzero(good)
    boxes: dict[int, tuple] = {}
    if not len(gi):
        return boxes
    ext = np.empty((len(gi), 4))
    for n, k in enumerate(gi):
        v = _retry._valid(img[k:k + 1], 0.3)[0]
        xs, ys = img[k, v, 0] * W, img[k, v, 1] * H
        ext[n] = (xs.min(), xs.max(), ys.min(), ys.max())
    mw, mh = np.median(ext[:, 1] - ext[:, 0]), np.median(ext[:, 3] - ext[:, 2])
    for t in np.flatnonzero(bad):
        n = int(gi.searchsorted(t))
        prev = n - 1 if n > 0 else None
        nxt = n if n < len(gi) else None
        if prev is not None and ts[t] - ts[gi[prev]] > neighbour_s:
            prev = None
        if nxt is not None and ts[gi[nxt]] - ts[t] > neighbour_s:
            nxt = None
        if prev is None and nxt is None:
            continue
        if prev is None or nxt is None:
            e = ext[prev if nxt is None else nxt]
        else:
            t0, t1 = ts[gi[prev]], ts[gi[nxt]]
            a = 0.0 if t1 <= t0 else float(np.clip((ts[t] - t0) / (t1 - t0), 0.0, 1.0))
            e = (1 - a) * ext[prev] + a * ext[nxt]
        cx, cy = (e[0] + e[1]) / 2, (e[2] + e[3]) / 2
        w, h = max(mw, e[1] - e[0]), max(mh, e[3] - e[2])
        boxes[int(t)] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return boxes


def crop_for_box(frame: np.ndarray, box):
    """Normalised model input (3, 256, 192) float32 and the (center, scale) needed to map keypoints back."""
    import cv2

    center, scale = rtm.bbox_to_center_scale(box)
    crop = cv2.warpAffine(frame, rtm.crop_matrix(center, scale), (rtm.POSE_INPUT_W, rtm.POSE_INPUT_H),
                          flags=cv2.INTER_LINEAR)
    x = (crop.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32)) \
        / np.array([58.395, 57.12, 57.375], np.float32)  # frame is RGB already
    return np.ascontiguousarray(x.transpose(2, 0, 1)), center, scale


def uncrop(simcc_x: np.ndarray, simcc_y: np.ndarray, center, scale, W: int, H: int) -> np.ndarray:
    """SimCC logits of one crop -> (33, 4) landmark rows (x, y normalised to the frame, z = 0, visibility).

    Landmarks the detector has no counterpart for (hands, eye corners, mouth) are NaN with visibility 0.
    """
    xy, score = rtm.decode_simcc(simcc_x, simcc_y)
    return rtm.halpe26_to_mp33(rtm.crop_to_frame(xy, center, scale), score, W, H)


def accept(cand: np.ndarray, box, W: int, H: int, torso_med: float, aspect: float, bone_med):
    """Plausibility gates of the J9 retry applied to a fallback candidate (frame-normalised (33, 4)).

    Returns the candidate with its visibility scaled by FALLBACK_VIS_SCALE and NaN-free for the engine, or None.
    """
    c = cand.copy()
    c[:, 0] *= W  # retry.gate maps crop pixels with geo (0, 0, 1): x / W, y / H
    c[:, 1] *= H
    g = _retry.gate(c, box, (0, 0, 1), W, H, torso_med, aspect, bone_med)
    if g is None:
        return None
    out = cand.copy()
    out[:, 3] *= FALLBACK_VIS_SCALE
    return out


def _session(model: Path | None = None):
    return rtm.make_session(model or rtm.default_pose_model("m"))


def augment_landmarks(df: pd.DataFrame, path: Path, meta, detector: str = "rtmpose",
                      session=None) -> tuple[pd.DataFrame, FallbackStats]:
    """Fill the missing / inverted frames of the subject's landmark table. See the module doc.

    Adds an int8 `provenance` column (0 = BlazePose, 1 = fallback detector). Rows of frames BlazePose scored are
    returned unchanged.
    """
    from ergocheck.ingest import iter_frames

    if detector not in DETECTORS:
        raise ValueError(f"fallback detector must be one of {DETECTORS}")
    t_start = time.time()
    stats = FallbackStats()
    frames, ts, img, world = _retry.arrays_from_df(df)
    aspect = meta.aspect
    W, H = int(meta.width), int(meta.height)
    out = df.sort_values(["frame_idx", "landmark_id"]).reset_index(drop=True)
    prov = np.zeros(len(frames), np.int8)
    missing, inv = _retry.find_bad(img, ts, aspect)
    bad = missing | inv
    stats.bad, stats.missing, stats.inverted = int(bad.sum()), int(missing.sum()), int(inv.sum())
    boxes = interpolated_boxes(img, ts, bad, W, H) if bad.any() else {}
    stats.boxed = len(boxes)
    if boxes:
        good = _retry._good(img, bad)
        bone_med = np.nanmedian(_retry.bone_lengths(img, aspect)[good], axis=0) if good.any() else None
        sh = img[:, [11, 12], :2].mean(axis=1)
        hp = img[:, [23, 24], :2].mean(axis=1)
        tor = np.hypot((sh[:, 0] - hp[:, 0]) * aspect, sh[:, 1] - hp[:, 1])
        torso_med = float(np.nanmedian(tor[good])) if good.any() else 0.0
        sess = session or _session()
        name = sess.get_inputs()[0].name
        todo = {int(frames[t]): t for t in boxes}
        last = max(todo)
        pend: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        def flush():
            if not pend:
                return
            sx, sy = sess.run(None, {name: np.stack([p[1] for p in pend])})
            stats.batches += 1
            for k, (t, _x, center, scale) in enumerate(pend):
                cand = uncrop(sx[k], sy[k], center, scale, W, H)
                ok = accept(cand, boxes[t], W, H, torso_med, aspect, bone_med)
                if ok is None:
                    continue
                img[t] = ok
                world[t] = np.array([np.nan, np.nan, np.nan, 0.0])  # no metric 3D from a 2D detector
                prov[t] = 1
                stats.recovered += 1
                stats.frames.append(int(frames[t]))
            pend.clear()

        for fi, (frame, _ts) in enumerate(iter_frames(path, meta)):
            if fi in todo:
                t = todo[fi]
                x, center, scale = crop_for_box(frame, boxes[t])
                pend.append((t, x, center, scale))
                if len(pend) >= BATCH:
                    flush()
            if fi >= last:
                break
        flush()
    for j, c in enumerate(("img_x", "img_y", "img_z", "img_visibility")):
        out[c] = img[:, :, j].reshape(-1).astype(out[c].dtype)
    for j, c in enumerate(("world_x", "world_y", "world_z", "world_visibility")):
        out[c] = world[:, :, j].reshape(-1).astype(out[c].dtype)
    out[PROVENANCE_COL] = np.repeat(prov, _retry.NL).astype(np.int8)
    stats.seconds = time.time() - t_start
    logger.info("Detector fallback (%s): %d bad frames (%d missing, %d inverted), %d boxed, %d recovered, "
                "%d batches, %.1fs", detector, stats.bad, stats.missing, stats.inverted, stats.boxed,
                stats.recovered, stats.batches, stats.seconds)
    return out, stats
