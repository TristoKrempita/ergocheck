"""RESEARCH PROTOTYPE (I4b): re-seed tracking from a corrected pose and re-analyse forward.

Not wired into the CLI. Provides:
  - helpers to load landmarks.parquet as arrays and compute REBA angles from arrays
  - seed perturbations (swap L/R, displace a limb) to simulate a user-corrected seed
  - propagators: crop tracker (a), candidate picker (b), LK optical flow (d), LK-guided crop (a+d)
  - stop detectors: shot cut, stillness, convergence with the original run, lost track
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck.ergo import extract_angles_for_frame
from ergocheck.persons import TopDownPoser, map_landmarks_to_frame, pad_box
from ergocheck.pose import LANDMARK_NAMES
from ergocheck.tracking import Detection

OVERLAY_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
LR_PAIRS = [(i, i + 1) for i in (1, 4, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)]
ANGLE_KEYS = ["trunk_deg", "neck_deg", "knee_deg", "upper_arm_deg", "lower_arm_deg"]  # wrist excluded (not editable)


# ---------------------------------------------------------------- data helpers

def load_lm(parquet: Path) -> np.ndarray:
    """(n_frames, 33, 4) array of img x, y, z, visibility (NaN where missing)."""
    df = pd.read_parquet(parquet, columns=["frame_idx", "landmark_id", "img_x", "img_y", "img_z", "img_visibility"])
    n = int(df.frame_idx.max()) + 1
    arr = np.full((n, 33, 4), np.nan, dtype=np.float64)
    arr[df.frame_idx.values, df.landmark_id.values] = df[["img_x", "img_y", "img_z", "img_visibility"]].values
    return arr


def frame_df(kp: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"landmark_name": LANDMARK_NAMES, "img_x": kp[:, 0], "img_y": kp[:, 1]})


def angles(kp: np.ndarray, side: str) -> dict | None:
    if np.isnan(kp[:, :2]).all():
        return None
    return extract_angles_for_frame(frame_df(kp), side)


def pick_side(lm: np.ndarray) -> str:
    vis = np.nanmean(lm[:, :, 3], axis=0)
    l = vis[[11, 23, 25, 13]].mean()
    r = vis[[12, 24, 26, 14]].mean()
    return "left" if l >= r else "right"


def scale_of(kp: np.ndarray, aspect: float) -> float:
    sh = kp[[11, 12], :2].mean(0)
    hp = kp[[23, 24], :2].mean(0)
    return max(float(np.linalg.norm((sh - hp) * [aspect, 1.0])), 1e-3)


def kp_dist(a: np.ndarray, b: np.ndarray, aspect: float, ids=OVERLAY_IDS) -> np.ndarray:
    """Per-landmark distance in torso lengths of b."""
    s = scale_of(b, aspect)
    d = (a[ids, :2] - b[ids, :2]) * [aspect, 1.0]
    return np.linalg.norm(d, axis=1) / s


# ---------------------------------------------------------------- seed perturbations

def swap_lr(kp: np.ndarray) -> np.ndarray:
    out = kp.copy()
    for a, b in LR_PAIRS:
        out[[a, b]] = out[[b, a]]
    return out


def displace_limb(kp: np.ndarray, side: str, dx: float, dy: float) -> np.ndarray:
    """Move the arm (elbow, wrist, hand points) of one side by (dx, dy) - a misplaced limb."""
    out = kp.copy()
    ids = [13, 15, 17, 19, 21] if side == "left" else [14, 16, 18, 20, 22]
    out[ids, 0] += dx
    out[ids, 1] += dy
    return out


def displace_leg(kp: np.ndarray, side: str, dx: float, dy: float) -> np.ndarray:
    out = kp.copy()
    ids = [25, 27, 29, 31] if side == "left" else [26, 28, 30, 32]
    out[ids, 0] += dx
    out[ids, 1] += dy
    return out


# ---------------------------------------------------------------- propagators

def _box_of(kp: np.ndarray, aspect: float) -> np.ndarray:
    return Detection(kp=kp[:, [0, 1, 3]], aspect=aspect).box  # normalised x0,y0,x1,y1


def fix_lr(prev: np.ndarray, cur: np.ndarray, aspect: float) -> tuple[np.ndarray, bool]:
    """Swap left/right of cur if that matches prev clearly better (temporal continuity)."""
    ax = np.array([aspect, 1.0])
    ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    sw = swap_lr(cur)
    d0 = np.linalg.norm((cur[ids, :2] - prev[ids, :2]) * ax, axis=1).sum()
    d1 = np.linalg.norm((sw[ids, :2] - prev[ids, :2]) * ax, axis=1).sum()
    if d1 < 0.6 * d0:
        return sw, True
    return cur, False


@dataclass
class Result:
    kps: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> (33,4)
    info: dict[int, str] = field(default_factory=dict)
    seconds: float = 0.0
    n_pose_calls: int = 0


class CropTracker:
    """(a) Crop around the previous skeleton's box and run the single-pose landmarker per frame.

    mode "crop": box = previous pose box, padded.
    mode "crop+lk": box = previous pose box shifted by the LK median flow of its keypoints.
    mode "pick": (b) full top-down detection each frame; choose the candidate nearest the previous pose.
    """

    def __init__(self, pose_model: Path, mode: str = "crop", num_poses: int = 2, pad: float = 0.25, lr_fix: bool = True):
        import mediapipe as mp

        self.mp, self.mode, self.pad, self.lr_fix = mp, mode, pad, lr_fix
        vision = mp.tasks.vision
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model)),
            running_mode=vision.RunningMode.IMAGE, num_poses=num_poses,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            output_segmentation_masks=False))
        self.td = TopDownPoser(pose_model) if mode == "pick" else None

    def close(self):
        self.pose.close()
        if self.td:
            self.td.close()

    def _cands(self, frame, box_norm, pad_x, pad_y):
        mp = self.mp
        h, w = frame.shape[:2]
        pb = (box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h)
        crop = pad_box(pb, w, h, pad_x, pad_y)
        x0, y0, x1, y1 = crop
        sub = np.ascontiguousarray(frame[y0:y1, x0:x1])
        res = self.pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
        out = []
        for lms in res.pose_landmarks:
            a = np.array([[p.x, p.y, p.z, p.visibility] for p in lms])
            out.append(map_landmarks_to_frame(a, crop, w, h))
        return out

    def _pick(self, cands, prev, aspect, max_d=0.9):
        best, bd = None, None
        for c in cands:
            d = float(np.nanmean(kp_dist(c, prev, aspect)))
            if bd is None or d < bd:
                best, bd = c, d
        if best is None or bd > max_d:
            return None, bd
        return best, bd

    def run(self, frames, seed: np.ndarray, aspect: float, stop=None) -> Result:
        """frames: iterator of (frame_rgb, frame_idx) starting AFTER the seed frame."""
        res = Result()
        prev = seed
        prev_gray = None
        t0 = time.perf_counter()
        seed_frame = None
        for frame, fi in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            h, w = frame.shape[:2]
            if self.mode == "pick":
                people = self.td.detect(frame)
                res.n_pose_calls += max(len(people), 1)
                cands = [p[0] for p in people]
            else:
                box = _box_of(prev, aspect)
                if self.mode == "crop+lk" and seed_frame is not None:
                    pts = prev[OVERLAY_IDS, :2] * [w, h]
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(seed_frame, gray, pts.astype(np.float32), None, winSize=(31, 31), maxLevel=3)
                    ok = st.ravel() == 1
                    if ok.sum() >= 5:
                        shift = np.median((nxt[ok] - pts[ok]), axis=0) / [w, h]
                        box = box + np.array([shift[0], shift[1], shift[0], shift[1]])
                cands = self._cands(frame, box, self.pad, self.pad)
                res.n_pose_calls += 1
                if not cands:  # lost: retry with a much larger crop
                    cands = self._cands(frame, box, 0.8, 0.5)
                    res.n_pose_calls += 1
            cur, d = self._pick(cands, prev, aspect)
            seed_frame = gray
            if cur is None:
                res.info[fi] = f"lost(d={d})"
                res.kps[fi] = np.full((33, 4), np.nan)
                if stop and stop(fi, None, res):
                    break
                continue
            cur, swapped = fix_lr(prev, cur, aspect) if self.lr_fix else (cur, False)
            res.info[fi] = "swapfix" if swapped else "ok"
            res.kps[fi] = cur
            prev = cur
            if stop and stop(fi, cur, res):
                break
        res.seconds = time.perf_counter() - t0
        return res


def lk_propagate(frames, seed: np.ndarray, seed_frame_rgb: np.ndarray, aspect: float, stop=None, fb_thr_px: float = 3.0) -> Result:
    """(d) Pure optical-flow propagation of the 15 overlay keypoints (other landmarks follow the median flow)."""
    res = Result()
    cur = seed.copy()
    prev_gray = cv2.cvtColor(seed_frame_rgb, cv2.COLOR_RGB2GRAY)
    t0 = time.perf_counter()
    for frame, fi in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        h, w = frame.shape[:2]
        pts = (cur[:, :2] * [w, h]).astype(np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(31, 31), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, winSize=(31, 31), maxLevel=3)
        fb = np.linalg.norm(back - pts, axis=1)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thr_px)
        new = cur.copy()
        new[ok, :2] = nxt[ok] / [w, h]
        if (~ok).any() and ok.any():  # failed points follow the median flow
            med = np.median(nxt[ok] - pts[ok], axis=0) / [w, h]
            new[~ok, :2] = cur[~ok, :2] + med
        res.kps[fi] = new
        res.info[fi] = f"lk_ok={int(ok.sum())}/33"
        cur, prev_gray = new, gray
        if stop and stop(fi, cur, res):
            break
    res.seconds = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------- stop detectors

def motion_speed(kps: dict[int, np.ndarray], fps: float, aspect: float) -> dict[int, float]:
    """Per-frame mean landmark speed in torso lengths per second (overlay joints)."""
    out = {}
    fs = sorted(kps)
    for a, b in zip(fs, fs[1:]):
        if b != a + 1 or np.isnan(kps[a][:, 0]).all() or np.isnan(kps[b][:, 0]).all():
            continue
        s = scale_of(kps[b], aspect)
        d = np.linalg.norm((kps[b][OVERLAY_IDS, :2] - kps[a][OVERLAY_IDS, :2]) * [aspect, 1.0], axis=1)
        out[b] = float(np.nanmean(d)) / s * fps
    return out


def stillness_end(speed: dict[int, float], fps: float, thr: float = 0.15, hold_s: float = 1.0,
                  win_s: float = 0.4, min_move_s: float = 0.5) -> int | None:
    """First frame at which the subject has been (smoothed) below thr for hold_s, after having moved.

    Returns the frame where the quiet period STARTS (the movement end), or None.
    """
    fs = sorted(speed)
    if not fs:
        return None
    v = np.array([speed[f] for f in fs])
    k = max(int(win_s * fps), 1)
    sm = np.convolve(v, np.ones(k) / k, mode="same")
    quiet = sm < thr
    need = int(hold_s * fps)
    moved = 0
    i = 0
    while i < len(fs):
        if not quiet[i]:
            moved += 1
            i += 1
            continue
        j = i
        while j < len(fs) and quiet[j]:
            j += 1
        if j - i >= need and moved >= min_move_s * fps:
            return fs[i]
        i = j
    return None


def cut_frames(frames_rgb_iter) -> tuple[set[int], set[int], list[tuple[int, float, float]]]:
    """Frame-difference + histogram cut detection (same maths as tracking.CutDetector) with raw scores.

    Returns (cuts, hard, scores) where scores = [(frame, mean_abs_diff, hist_overlap)].
    """
    cuts, hard, scores = set(), set(), []
    prev = prev_hist = None
    for i, frame in enumerate(frames_rgb_iter):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = cv2.calcHist([small], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel()
        hist /= max(float(hist.sum()), 1.0)
        if prev is not None:
            diff = float(np.abs(gray - prev).mean())
            ov = float(np.minimum(hist, prev_hist).sum())
            scores.append((i, diff, ov))
        prev, prev_hist = gray, hist
    return cuts, hard, scores
