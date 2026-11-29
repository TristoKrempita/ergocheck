"""RESEARCH PROTOTYPE (I4b): orchestration, stop rules and patch contract on top of reseed.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck.reseed import CropTracker, OVERLAY_IDS, kp_dist, scale_of

CUT_DIFF = 8.0  # same thumbnail threshold as tracking.CUT_THRESHOLD


def _thumb(frame_rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


def reanalyse(frames_from_seed, seed_kp: np.ndarray, seed_frame: int, fps: float, aspect: float, pose_model: Path,
              orig: np.ndarray | None = None, mode: str = "crop+lk", max_s: float = 20.0,
              stillness: bool = True, converge: bool = True, lost_s: float = 0.5,
              still_thr: float = 0.15, still_hold_s: float = 1.0, converge_k: int = 8, converge_d: float = 0.1) -> dict:
    """Re-analyse forward from seed_frame. frames_from_seed yields (frame_rgb, frame_idx) starting AT seed_frame.

    Stops at the first of: shot cut, track lost for lost_s, max_s, stillness (movement end), convergence with the
    original landmarks `orig` (old result agrees with the new one again for converge_k frames).
    """
    state = {"reason": "end_of_video", "cut_at": None}
    it = iter(frames_from_seed)
    first, f0 = next(it)
    assert f0 == seed_frame
    prev_thumb = [_thumb(first)]

    def gen():
        for frame, fi in it:
            t = _thumb(frame)
            if float(np.abs(t - prev_thumb[0]).mean()) > CUT_DIFF:
                state["reason"], state["cut_at"] = "cut", fi
                return
            prev_thumb[0] = t
            if fi - seed_frame > max_s * fps:
                state["reason"] = "max_duration"
                return
            yield frame, fi

    lost_run = [0]
    conv_run = [0]
    speeds: list[float] = []
    quiet_start = [None]
    moved = [0]

    def stop(fi, cur, res):
        if cur is None:
            lost_run[0] += 1
            if lost_run[0] >= lost_s * fps:
                state["reason"] = "lost"
                return True
            return False
        lost_run[0] = 0
        prevk = res.kps.get(fi - 1, seed_kp)
        if np.isnan(prevk[11, 0]):
            prevk = None
        if prevk is not None and stillness:
            d = np.linalg.norm((cur[OVERLAY_IDS, :2] - prevk[OVERLAY_IDS, :2]) * [aspect, 1.0], axis=1)
            speeds.append(float(np.nanmean(d)) / scale_of(cur, aspect) * fps)
            k = max(int(0.4 * fps), 1)
            sm = float(np.mean(speeds[-k:]))
            if sm >= still_thr:
                moved[0] += 1
                quiet_start[0] = None
            elif quiet_start[0] is None:
                quiet_start[0] = fi
            if quiet_start[0] is not None and fi - quiet_start[0] >= still_hold_s * fps and moved[0] >= 0.5 * fps:
                state["reason"], state["end_override"] = "stillness", quiet_start[0]
                return True
        if converge and orig is not None and fi < len(orig) and not np.isnan(orig[fi][11, 0]):
            if float(np.nanmean(kp_dist(cur, orig[fi], aspect))) < converge_d:
                conv_run[0] += 1
            else:
                conv_run[0] = 0
            if conv_run[0] >= converge_k:
                state["reason"], state["end_override"] = "converged", fi - converge_k + 1
                return True
        else:
            conv_run[0] = 0
        return False

    tr = CropTracker(pose_model, mode=mode)
    try:
        res = tr.run(gen(), seed_kp, aspect, stop=stop)
    finally:
        tr.close()
    kps = {seed_frame: seed_kp}
    kps.update(res.kps)
    end = state.get("end_override", max(kps))
    kps = {f: k for f, k in kps.items() if f <= end}
    while end > seed_frame and np.isnan(kps[end][11, 0]):  # drop trailing lost frames
        kps.pop(end)
        end -= 1
    return dict(kps=kps, end_frame=end, stop_reason=state["reason"], cut_at=state["cut_at"], seconds=res.seconds,
                frames_run=len(res.kps), pose_calls=res.n_pose_calls, info=res.info)


def to_patch(result: dict, seed_frame: int, fps: float) -> dict:
    """JSON-able patch: [x, y, visibility] x 33 per frame (3-4 decimals; z/world not re-estimated)."""
    frames = {}
    for f, kp in sorted(result["kps"].items()):
        if np.isnan(kp[:, 0]).all():
            continue
        frames[str(f)] = [[round(float(x), 4), round(float(y), 4), round(float(v), 3)] for x, y, _z, v in kp]
    return {"version": 1, "seed_frame": seed_frame, "end_frame": result["end_frame"], "stop_reason": result["stop_reason"],
            "cut_at": result["cut_at"], "fps": fps, "frames": frames}


def merge_patch(landmarks_df: pd.DataFrame, patch: dict) -> pd.DataFrame:
    """Replace img_x/img_y/img_visibility of the patched frames in a landmarks table (replaces NaN rows too)."""
    df = landmarks_df.copy()
    for fs, lm in patch["frames"].items():
        f = int(fs)
        m = (df["frame_idx"] == f).values
        order = df.loc[m, "landmark_id"].astype(int).values
        arr = np.array(lm)
        df.loc[m, "img_x"] = arr[order, 0].astype("float32")
        df.loc[m, "img_y"] = arr[order, 1].astype("float32")
        df.loc[m, "img_visibility"] = arr[order, 2].astype("float32")
    return df
