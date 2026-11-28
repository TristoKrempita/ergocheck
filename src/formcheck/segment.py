"""Rep segmentation -- detect reps from a driver signal using peak finding."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)


@dataclass
class Rep:
    """A single detected rep with phase boundaries."""

    rep_number: int         # 1-indexed
    start_idx: int          # frame index where rep begins (top of previous rep or start)
    bottom_idx: int         # frame index of the turnaround (bottom for squat)
    end_idx: int            # frame index where rep ends (back to top)
    start_ts: float         # timestamp (s) of start
    bottom_ts: float        # timestamp (s) of bottom
    end_ts: float           # timestamp (s) of end

    @property
    def eccentric_time(self) -> float:
        """Duration of the lowering phase (start -> bottom)."""
        return self.bottom_ts - self.start_ts

    @property
    def concentric_time(self) -> float:
        """Duration of the lifting phase (bottom -> end)."""
        return self.end_ts - self.bottom_ts

    @property
    def total_time(self) -> float:
        return self.end_ts - self.start_ts


def detect_reps(
    signal: np.ndarray,
    timestamps: np.ndarray,
    signal_direction: str = "down",
    min_prominence_frac: float = 0.3,
    min_rep_distance_s: float = 0.8,
    fps_hint: float = 30.0,
) -> list[Rep]:
    """Detect reps from a 1D driver signal (one value per frame).

    Args:
        signal: 1D array, one value per frame (e.g. hip height).
        timestamps: 1D array of timestamps in seconds, same length as signal.
        signal_direction: "down" if the signal dips on each rep (squat: hip goes down),
                          "up" if the signal rises on each rep (pull-up: shoulder goes up).
        min_prominence_frac: Minimum peak prominence as fraction of the signal's
                             total range. Filters noise. Default 0.3 means a rep must
                             cover at least 30% of the set's range of motion.
        min_rep_distance_s: Minimum time between rep bottoms (seconds).
                            Prevents double-counting. Default 0.8s.
        fps_hint: Approximate fps, used to convert min_rep_distance_s to frames.

    Returns:
        List of Rep objects, ordered by time.
    """
    signal = np.asarray(signal, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    if len(signal) < 5:
        logger.warning("Signal too short (%d frames) for rep detection", len(signal))
        return []

    # Bail out if signal is all NaN
    if np.all(np.isnan(signal)):
        logger.warning("Driver signal is all NaN, no reps detected")
        return []

    # Interpolate NaN gaps so find_peaks can operate on a continuous signal.
    # We use linear interpolation for interior gaps and forward/back-fill for
    # leading/trailing NaN values.  The original signal (with NaN) is kept
    # for range calculation so thresholds match real motion amplitude.
    nan_mask = np.isnan(signal)
    nan_count = int(nan_mask.sum())
    if nan_count > 0:
        logger.info(
            "Driver signal has %d/%d NaN frames (%.0f%%), interpolating for peak detection",
            nan_count, len(signal), 100 * nan_count / len(signal),
        )
        valid = np.where(~nan_mask)[0]
        signal_clean = np.interp(
            np.arange(len(signal)),
            valid,
            signal[valid],
        )
    else:
        signal_clean = signal

    # For "down" direction (squat), we look for valleys (negate to find peaks)
    # For "up" direction (pull-up), we look for peaks directly
    if signal_direction == "down":
        search_signal = -signal_clean  # valleys become peaks
    else:
        search_signal = signal_clean.copy()

    # Prominence threshold based on total range of motion (use original signal)
    signal_range = np.nanmax(signal) - np.nanmin(signal)
    if signal_range < 1e-6:
        logger.warning("Signal has near-zero range, no reps detected")
        return []

    min_prominence = min_prominence_frac * signal_range
    min_distance_frames = max(1, int(min_rep_distance_s * fps_hint))

    # Find the rep turnarounds (bottoms for squat, tops for pull-up)
    bottom_indices, properties = find_peaks(
        search_signal,
        prominence=min_prominence,
        distance=min_distance_frames,
    )

    if len(bottom_indices) == 0:
        logger.info("No reps detected (prominence=%.4f, range=%.4f)", min_prominence, signal_range)
        return []

    # Find the tops (start/end of each rep): peaks in the original signal for "down",
    # valleys in the original signal for "up"
    if signal_direction == "down":
        top_search = signal_clean.copy()
    else:
        top_search = -signal_clean

    top_indices, _ = find_peaks(
        top_search,
        prominence=min_prominence * 0.5,  # tops can be less prominent
        distance=max(1, min_distance_frames // 2),
    )

    # Build reps: each rep goes from one top to the next, with a bottom in between
    reps: list[Rep] = []

    for i, bottom_idx in enumerate(bottom_indices):
        # Find the nearest top BEFORE this bottom
        tops_before = top_indices[top_indices < bottom_idx]
        if len(tops_before) > 0:
            start_idx = tops_before[-1]
        else:
            # No top found before first bottom -- use signal start or find the
            # actual local max between start and first bottom
            seg = signal_clean[:bottom_idx] if signal_direction == "down" else -signal_clean[:bottom_idx]
            if len(seg) > 0:
                start_idx = int(np.argmax(seg))
            else:
                start_idx = 0

        # Find the nearest top AFTER this bottom
        tops_after = top_indices[top_indices > bottom_idx]
        if len(tops_after) > 0:
            end_idx = tops_after[0]
        else:
            # No top found after last bottom -- use signal end or find local max
            seg = signal_clean[bottom_idx:] if signal_direction == "down" else -signal_clean[bottom_idx:]
            if len(seg) > 0:
                end_idx = bottom_idx + int(np.argmax(seg))
            else:
                end_idx = len(signal) - 1

        reps.append(Rep(
            rep_number=i + 1,
            start_idx=int(start_idx),
            bottom_idx=int(bottom_idx),
            end_idx=int(end_idx),
            start_ts=float(timestamps[start_idx]),
            bottom_ts=float(timestamps[bottom_idx]),
            end_ts=float(timestamps[end_idx]),
        ))

    logger.info("Detected %d reps", len(reps))
    return reps
