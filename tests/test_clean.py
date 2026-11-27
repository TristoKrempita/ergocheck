"""Tests for landmark cleaning -- visibility filter, gap fill, smoothing."""

import numpy as np
import pandas as pd

from formcheck.clean import (
    OneEuroFilter,
    filter_low_visibility,
    interpolate_gaps,
    smooth_savgol,
)


def _make_landmark_df(n_frames: int = 20, landmark_name: str = "left_hip") -> pd.DataFrame:
    """Create a synthetic landmark DataFrame for one landmark."""
    rows = []
    for i in range(n_frames):
        rows.append({
            "frame_idx": i,
            "timestamp_s": i / 30.0,
            "landmark_id": 23,
            "landmark_name": landmark_name,
            "img_x": 0.5 + 0.01 * np.sin(i * 0.5),
            "img_y": 0.5 + 0.05 * np.sin(i * 0.3),
            "img_z": 0.0,
            "img_visibility": 0.9,
            "world_x": 0.0,
            "world_y": 1.0 + 0.1 * np.sin(i * 0.3),
            "world_z": 0.0,
            "world_visibility": 0.9,
        })
    return pd.DataFrame(rows)


class TestFilterVisibility:
    def test_low_vis_becomes_nan(self):
        df = _make_landmark_df(10)
        # Set some frames to low visibility
        df.loc[3, "img_visibility"] = 0.2
        df.loc[4, "img_visibility"] = 0.1
        result = filter_low_visibility(df, threshold=0.5)
        assert np.isnan(result.loc[3, "img_x"])
        assert np.isnan(result.loc[4, "world_y"])
        # High-vis frames unchanged
        assert not np.isnan(result.loc[0, "img_x"])

    def test_no_change_if_all_visible(self):
        df = _make_landmark_df(10)
        result = filter_low_visibility(df, threshold=0.5)
        assert result["img_x"].isna().sum() == 0


class TestInterpolateGaps:
    def test_short_gap_filled(self):
        df = _make_landmark_df(20)
        # Create a 3-frame gap
        for i in [5, 6, 7]:
            df.loc[i, "img_x"] = np.nan
            df.loc[i, "world_y"] = np.nan
        result = interpolate_gaps(df, max_gap=5)
        # Gap should be filled
        assert not np.isnan(result.loc[6, "img_x"])

    def test_long_gap_preserved(self):
        df = _make_landmark_df(20)
        # Create a 10-frame gap (longer than max_gap=5)
        for i in range(5, 15):
            df.loc[i, "img_x"] = np.nan
        result = interpolate_gaps(df, max_gap=5)
        # Gap should NOT be filled
        assert np.isnan(result.loc[10, "img_x"])

    def test_no_gaps_unchanged(self):
        df = _make_landmark_df(10)
        result = interpolate_gaps(df, max_gap=5)
        pd.testing.assert_frame_equal(result, df)


class TestSmoothSavgol:
    def test_reduces_noise(self):
        """Smoothing should reduce high-frequency noise."""
        np.random.seed(42)
        df = _make_landmark_df(50)
        # Add noise
        noise = np.random.normal(0, 0.02, 50)
        df["img_x"] = df["img_x"] + noise
        original_std = df["img_x"].std()

        result = smooth_savgol(df, window=7, polyorder=2)
        smoothed_std = result["img_x"].std()
        # Smoothed should have less variance than noisy
        assert smoothed_std < original_std


class TestOneEuroFilter:
    def test_smooth_constant(self):
        """Constant signal should pass through unchanged."""
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        results = [filt(5.0, t * 0.033) for t in range(30)]
        # Should converge to 5.0
        assert abs(results[-1] - 5.0) < 0.01

    def test_smooth_reduces_jitter(self):
        """Small oscillations should be dampened."""
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        np.random.seed(42)
        raw = [5.0 + np.random.normal(0, 0.1) for _ in range(100)]
        filtered = [filt(v, i * 0.033) for i, v in enumerate(raw)]
        # Filtered should have less variance
        assert np.std(filtered[10:]) < np.std(raw[10:])

    def test_reset(self):
        filt = OneEuroFilter()
        filt(1.0, 0.0)
        filt(2.0, 0.033)
        filt.reset()
        # After reset, should behave like fresh filter
        result = filt(5.0, 0.0)
        assert result == 5.0
