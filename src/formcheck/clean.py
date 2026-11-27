"""Landmark cleaning -- visibility filtering, gap interpolation, smoothing."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)

# --- Defaults (overridable via config) ---
# Landmarks below this visibility are treated as missing
DEFAULT_VIS_THRESHOLD = 0.5
# Max consecutive missing frames to interpolate across
DEFAULT_MAX_GAP = 5
# Savitzky-Golay window (must be odd, in frames). ~7 at 30fps = ~230ms
DEFAULT_SAVGOL_WINDOW = 7
# Savitzky-Golay polynomial order
DEFAULT_SAVGOL_POLYORDER = 2


class OneEuroFilter:
    """One Euro Filter -- low-latency smoothing that adapts cutoff to signal speed.

    Good for real-time-like smoothing: slow movements get heavy smoothing,
    fast movements pass through with minimal lag. Useful alternative to
    Savitzky-Golay when you want speed-adaptive filtering.

    Reference: Casiez et al., "1 Euro Filter", CHI 2012.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = min_cutoff  # min cutoff frequency (Hz), controls jitter
        self.beta = beta              # speed coefficient, controls lag
        self.d_cutoff = d_cutoff      # cutoff for derivative filter
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0:
            return self._x_prev  # type: ignore[return-value]

        # Derivative of the signal
        dx = (x - self._x_prev) / dt  # type: ignore[operator]
        # Smooth the derivative
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev

        # Adaptive cutoff
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev  # type: ignore[operator]

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


def filter_low_visibility(
    df: pd.DataFrame,
    threshold: float = DEFAULT_VIS_THRESHOLD,
) -> pd.DataFrame:
    """Set coordinate columns to NaN where visibility is below threshold."""
    df = df.copy()
    coord_cols = ["img_x", "img_y", "img_z", "world_x", "world_y", "world_z"]
    low_vis = df["img_visibility"] < threshold
    count = low_vis.sum()
    if count > 0:
        logger.info(
            "Filtered %d low-vis readings (threshold=%.2f)", count, threshold
        )
        for col in coord_cols:
            if col in df.columns:
                df.loc[low_vis, col] = np.nan
    return df


def interpolate_gaps(
    df: pd.DataFrame,
    max_gap: int = DEFAULT_MAX_GAP,
) -> pd.DataFrame:
    """Interpolate short gaps (NaN runs <= max_gap frames) per landmark, per coordinate.

    Long gaps are left as NaN to avoid hallucinating data across movements.
    """
    df = df.copy()
    coord_cols = ["img_x", "img_y", "img_z", "world_x", "world_y", "world_z"]

    filled_count = 0
    for lm_name, group in df.groupby("landmark_name"):
        idx = group.index
        for col in coord_cols:
            if col not in df.columns:
                continue
            series = df.loc[idx, col].copy()
            if series.isna().sum() == 0:
                continue

            # Find NaN runs and only interpolate short ones
            is_nan = series.isna().values
            interpolated = series.copy()
            # Linear interpolation
            interpolated = interpolated.interpolate(method="linear", limit=max_gap)

            # But we need to mask back any run > max_gap.
            # Walk through and find runs.
            run_start = None
            for i in range(len(is_nan)):
                if is_nan[i] and run_start is None:
                    run_start = i
                elif not is_nan[i] and run_start is not None:
                    run_len = i - run_start
                    if run_len > max_gap:
                        # Revert this run
                        interpolated.iloc[run_start:i] = np.nan
                    else:
                        filled_count += run_len
                    run_start = None
            # Handle trailing NaN run
            if run_start is not None:
                interpolated.iloc[run_start:] = np.nan

            df.loc[idx, col] = interpolated.values.astype(df[col].dtype)

    if filled_count > 0:
        logger.info(
            "Interpolated %d NaN values (max_gap=%d)", filled_count, max_gap
        )
    return df


def smooth_savgol(
    df: pd.DataFrame,
    window: int = DEFAULT_SAVGOL_WINDOW,
    polyorder: int = DEFAULT_SAVGOL_POLYORDER,
) -> pd.DataFrame:
    """Apply Savitzky-Golay smoothing per landmark, per coordinate.

    Only smooths non-NaN segments. Never smooths across NaN gaps.
    """
    df = df.copy()
    coord_cols = ["img_x", "img_y", "img_z", "world_x", "world_y", "world_z"]

    for lm_name, group in df.groupby("landmark_name"):
        idx = group.index
        for col in coord_cols:
            if col not in df.columns:
                continue
            series = df.loc[idx, col].values.astype(np.float64)
            # Find contiguous non-NaN segments
            not_nan = ~np.isnan(series)
            # Split into runs of non-NaN
            changes = np.diff(not_nan.astype(int))
            starts = np.where(changes == 1)[0] + 1
            ends = np.where(changes == -1)[0] + 1
            # Handle edge cases
            if not_nan[0]:
                starts = np.concatenate([[0], starts])
            if not_nan[-1]:
                ends = np.concatenate([ends, [len(series)]])

            for s, e in zip(starts, ends):
                seg_len = e - s
                if seg_len >= window:
                    series[s:e] = savgol_filter(series[s:e], window, polyorder)
            # Cast back to match DataFrame dtype (float32)
            df.loc[idx, col] = series.astype(df[col].dtype)

    return df


def smooth_one_euro(
    df: pd.DataFrame,
    min_cutoff: float = 1.0,
    beta: float = 0.007,
) -> pd.DataFrame:
    """Apply One Euro filter per landmark, per coordinate.

    Adapts smoothing strength to movement speed: more smoothing when still,
    less when moving fast. Good for preserving sharp transitions (rep turnarounds).
    """
    df = df.copy()
    coord_cols = ["img_x", "img_y", "img_z", "world_x", "world_y", "world_z"]

    for lm_name, group in df.groupby("landmark_name"):
        idx = group.index
        ts = df.loc[idx, "timestamp_s"].values
        for col in coord_cols:
            if col not in df.columns:
                continue
            series = df.loc[idx, col].values.astype(np.float64)
            filt = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
            result = np.empty_like(series)
            for i, (val, t) in enumerate(zip(series, ts)):
                if np.isnan(val):
                    filt.reset()
                    result[i] = np.nan
                else:
                    result[i] = filt(val, t)
            df.loc[idx, col] = result.astype(df[col].dtype)

    return df


def clean_landmarks(
    df: pd.DataFrame,
    vis_threshold: float = DEFAULT_VIS_THRESHOLD,
    max_gap: int = DEFAULT_MAX_GAP,
    smoother: str = "savgol",
    savgol_window: int = DEFAULT_SAVGOL_WINDOW,
    savgol_polyorder: int = DEFAULT_SAVGOL_POLYORDER,
    one_euro_min_cutoff: float = 1.0,
    one_euro_beta: float = 0.007,
) -> pd.DataFrame:
    """Full cleaning pipeline: filter visibility -> interpolate gaps -> smooth.

    Args:
        smoother: "savgol" or "one_euro"
    """
    logger.info(
        "Cleaning landmarks (vis=%.2f, gap=%d, smoother=%s)",
        vis_threshold, max_gap, smoother,
    )
    df = filter_low_visibility(df, threshold=vis_threshold)
    df = interpolate_gaps(df, max_gap=max_gap)
    if smoother == "savgol":
        df = smooth_savgol(df, window=savgol_window, polyorder=savgol_polyorder)
    elif smoother == "one_euro":
        df = smooth_one_euro(df, min_cutoff=one_euro_min_cutoff, beta=one_euro_beta)
    else:
        logger.warning("Unknown smoother '%s', skipping smoothing", smoother)
    return df
