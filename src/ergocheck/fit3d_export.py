"""Save the fitted 3D body (fit3d.FitResult) for display: fit3d.npz in the run dir.

The web player draws the fitted skeleton (constant bone lengths, smoothed) instead of the raw detector
points, and shows it in a rotatable 3D view. The file holds, for EVERY frame 0..T-1 (T = frames_total):

    version     int32 scalar, 1
    frame_idx   (T,)   int32   0..T-1
    fitted      (T,)   bool    False where the fit has no pose (no detection, long gap, upside-down
                               trunk); the other arrays are NaN / 0 on those frames
    ids         (J,)   int32   MediaPipe landmark ids of the stored joints (J = 19):
                               nose, ears, shoulders, elbows, wrists, hips, knees, ankles, heels, toes
    names       (J,)   str     their names
    pos3d       (T,J,3) float32  metres, body-centred frame: origin mid-hip, x = body left, y = up,
                               z = forward (pelvis facing projected on the horizontal plane). Straight
                               from the kinematic model, so bone lengths are constant; no confidence
                               gating (use `conf` to fade joints).
    proj2d      (T,J,2) float32  the same joints projected into the image with the fit's camera
                               (pinhole, focal `focal`, pitch `cam_pitch_deg`), normalised x,y in 0..1 of
                               the upright frame width/height, y down: the convention of the img_x/img_y
                               columns of landmarks.parquet. Can fall slightly outside 0..1.
    conf        (T,J)  float32   0..1 per-joint confidence (visibility x reprojection residual)
    aspect, focal, cam_pitch_deg, fps   float32 scalars (aspect = width / height of the upright frame)
    lengths_keys / lengths_vals         the per-person segment lengths in metres

Load with numpy.load(path, allow_pickle=False). About 270 bytes per frame uncompressed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ergocheck import fit3d as F

VERSION = 1
EXPORT_IDS = (F.NOSE, F.L_EAR, F.R_EAR, F.L_SH, F.R_SH, F.L_EL, F.R_EL, F.L_WR, F.R_WR, F.L_HIP, F.R_HIP,
              F.L_KNEE, F.R_KNEE, F.L_ANK, F.R_ANK, F.L_HEEL, F.R_HEEL, F.L_FOOT, F.R_FOOT)


def project_fit(fit: F.FitResult, aspect: float) -> np.ndarray:
    """Normalised image coordinates (T, 33, 2) of the fitted body (NaN where unfitted), through the
    fit's camera: the gravity-aligned points are rotated by the estimated camera pitch, then projected."""
    Rcam = F._rx(np.array(np.radians(fit.cam_pitch_deg)))
    g = fit.g_points[:, :F.N_LM]
    with np.errstate(all="ignore"):
        return F.project(g @ Rcam.T, fit.focal, aspect)


def fit_export_arrays(fit: F.FitResult, aspect: float, fps: float = 25.0) -> dict:
    from ergocheck.pose import LANDMARK_NAMES

    ids = np.array(EXPORT_IDS, np.int32)
    T = fit.fitted.shape[0]
    pos = F._body_frame_points(fit.g_points)[:, ids].astype(np.float32)
    proj = project_fit(fit, aspect)[:, ids].astype(np.float32)
    conf = fit.conf[:, ids].astype(np.float32)
    fitted = np.asarray(fit.fitted, bool) & (fit.conf.max(axis=1) > 0)
    pos[~fitted] = np.nan
    proj[~fitted] = np.nan
    conf[~fitted] = 0.0
    return {
        "version": np.int32(VERSION),
        "frame_idx": np.arange(T, dtype=np.int32),
        "fitted": fitted,
        "ids": ids,
        "names": np.array([LANDMARK_NAMES[i] for i in ids]),
        "pos3d": pos, "proj2d": proj, "conf": conf,
        "aspect": np.float32(aspect), "focal": np.float32(fit.focal),
        "cam_pitch_deg": np.float32(fit.cam_pitch_deg), "fps": np.float32(fps),
        "lengths_keys": np.array(list(fit.skeleton.lengths)),
        "lengths_vals": np.array(list(fit.skeleton.lengths.values()), np.float32),
    }


def save_fit_export(fit: F.FitResult, path, aspect: float, fps: float = 25.0) -> Path:
    path = Path(path)
    np.savez_compressed(path, **fit_export_arrays(fit, aspect, fps))
    return path
