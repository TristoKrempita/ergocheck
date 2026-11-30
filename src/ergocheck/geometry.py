"""Pure geometry functions -- joint angles, segment angles, velocity, side selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def joint_angle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> float | np.ndarray:
    """Angle at vertex b formed by segments b->a and b->c, in degrees.

    Works with single points (shape (2,) or (3,)) or arrays of points (shape (N, 2/3)).
    Returns angle(s) in [0, 180].
    """
    ba = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    bc = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)

    # Handle both single vectors and batches
    if ba.ndim == 1:
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    else:
        # Batch: row-wise dot product
        dot = np.sum(ba * bc, axis=1)
        norm_ba = np.linalg.norm(ba, axis=1)
        norm_bc = np.linalg.norm(bc, axis=1)
        cos_angle = dot / (norm_ba * norm_bc + 1e-10)

    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def segment_angle_vs_vertical(top: np.ndarray, bottom: np.ndarray) -> float | np.ndarray:
    """Angle of the segment top->bottom relative to the vertical (downward) axis.

    0 deg = perfectly vertical (top directly above bottom).
    Returns angle in [0, 180].

    Uses 2D (x, y) where y increases downward (image coordinates) or
    world coordinates where y increases upward -- caller decides interpretation.
    For world coords (y-up), vertical = (0, -1). For image coords (y-down), vertical = (0, 1).
    This function uses the convention that "vertical" = (0, 1, 0) if 3D or (0, 1) if 2D,
    which matches image coordinates (y-down). For world coordinates, negate y before calling.
    """
    seg = np.asarray(bottom, dtype=np.float64) - np.asarray(top, dtype=np.float64)

    if seg.ndim == 1:
        ndim = seg.shape[0]
        vertical = np.zeros(ndim)
        vertical[1] = 1.0  # y-down
        cos_angle = np.dot(seg, vertical) / (np.linalg.norm(seg) + 1e-10)
    else:
        ndim = seg.shape[1]
        vertical = np.zeros(ndim)
        vertical[1] = 1.0
        dot = seg[:, 1]  # dot with (0, 1, ...) = just the y component
        norm = np.linalg.norm(seg, axis=1)
        cos_angle = dot / (norm + 1e-10)

    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def signed_angle(ref: np.ndarray, vec: np.ndarray) -> float:
    """Signed angle in degrees from direction `ref` to direction `vec`, in [-180, 180].

    2D image space (y down): the result is atan2(cross, dot) with cross = ref.x*vec.y - ref.y*vec.x,
    so it is positive when vec is rotated from ref in the image-clockwise sense (down -> left on screen).
    Callers multiply by the facing sign to get flexion (+) / extension (-).
    """
    r = np.asarray(ref, dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    cross = r[0] * v[1] - r[1] * v[0]
    dot = r[0] * v[0] + r[1] * v[1]
    return float(np.degrees(np.arctan2(cross, dot)))


def velocity_from_timestamps(
    values: np.ndarray, timestamps: np.ndarray
) -> np.ndarray:
    """Compute instantaneous velocity (first derivative) using timestamps.

    Uses central differences with timestamp-based dt (handles variable frame rate).
    Returns array of same length as input (forward/backward diff at edges).
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    n = len(values)
    if n < 2:
        return np.zeros_like(values)

    vel = np.empty(n, dtype=np.float64)

    # Forward difference for first point
    dt0 = timestamps[1] - timestamps[0]
    vel[0] = (values[1] - values[0]) / (dt0 + 1e-10)

    # Central differences for interior
    for i in range(1, n - 1):
        dt = timestamps[i + 1] - timestamps[i - 1]
        vel[i] = (values[i + 1] - values[i - 1]) / (dt + 1e-10)

    # Backward difference for last point
    dt_last = timestamps[-1] - timestamps[-2]
    vel[-1] = (values[-1] - values[-2]) / (dt_last + 1e-10)

    return vel


def acceleration_from_timestamps(
    values: np.ndarray, timestamps: np.ndarray
) -> np.ndarray:
    """Compute acceleration (second derivative) from position + timestamps."""
    vel = velocity_from_timestamps(values, timestamps)
    return velocity_from_timestamps(vel, timestamps)


def pick_visible_side(
    landmarks_df: pd.DataFrame,
    left_landmarks: list[str],
    right_landmarks: list[str],
) -> str:
    """Pick the body side with higher mean visibility across a set of key landmarks.

    Useful for side-view videos where one side is facing the camera.
    Returns "left" or "right".
    """
    left_vis = landmarks_df.loc[
        landmarks_df["landmark_name"].isin(left_landmarks), "img_visibility"
    ].mean()
    right_vis = landmarks_df.loc[
        landmarks_df["landmark_name"].isin(right_landmarks), "img_visibility"
    ].mean()
    return "left" if left_vis >= right_vis else "right"
