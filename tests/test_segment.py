"""Tests for rep segmentation -- synthetic sine-wave signals with noise."""

import numpy as np

from ergocheck.segment import detect_reps


class TestDetectReps:
    def _make_sine_signal(self, n_reps: int = 5, fps: float = 30.0, duration_per_rep: float = 2.0):
        """Create a synthetic sine-wave driver signal (like hip height during squats).

        Signal starts high, dips low each rep (direction='down').
        """
        total_frames = int(n_reps * duration_per_rep * fps)
        timestamps = np.linspace(0, n_reps * duration_per_rep, total_frames)
        # Sine wave: 1 cycle per rep. Amplitude 0.3, centered at 1.0
        # High = standing, Low = bottom of squat
        freq = 1.0 / duration_per_rep
        signal = 1.0 + 0.3 * np.cos(2 * np.pi * freq * timestamps)
        return signal, timestamps

    def test_clean_5_reps(self):
        """Clean sine wave should detect exactly 5 reps."""
        signal, ts = self._make_sine_signal(n_reps=5)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 5

    def test_3_reps(self):
        signal, ts = self._make_sine_signal(n_reps=3)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 3

    def test_noisy_signal(self):
        """Adding moderate noise should still detect the correct number of reps."""
        np.random.seed(42)
        signal, ts = self._make_sine_signal(n_reps=5)
        noise = np.random.normal(0, 0.03, len(signal))  # 10% of amplitude
        noisy = signal + noise
        reps = detect_reps(noisy, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 5

    def test_rep_ordering(self):
        """Reps should be in chronological order."""
        signal, ts = self._make_sine_signal(n_reps=4)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        for i in range(1, len(reps)):
            assert reps[i].bottom_ts > reps[i - 1].bottom_ts

    def test_rep_phases(self):
        """Each rep should have start < bottom < end."""
        signal, ts = self._make_sine_signal(n_reps=4)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        for rep in reps:
            assert rep.start_idx <= rep.bottom_idx
            assert rep.bottom_idx <= rep.end_idx
            assert rep.eccentric_time >= 0
            assert rep.concentric_time >= 0

    def test_single_rep(self):
        signal, ts = self._make_sine_signal(n_reps=1, duration_per_rep=3.0)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 1

    def test_flat_signal_no_reps(self):
        """A flat signal should produce zero reps."""
        signal = np.ones(100)
        ts = np.linspace(0, 3, 100)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 0

    def test_up_direction(self):
        """'up' direction (pull-ups): signal rises each rep."""
        n_reps = 4
        fps = 30.0
        total = int(n_reps * 2 * fps)
        ts = np.linspace(0, n_reps * 2, total)
        # Signal goes UP each rep then back down
        signal = 0.5 + 0.3 * np.cos(2 * np.pi * 0.5 * ts)
        # Invert so peaks are the rep turnarounds
        signal = -signal + 1.0
        reps = detect_reps(signal, ts, signal_direction="up", fps_hint=fps)
        assert len(reps) == n_reps

    def test_nan_gaps_interpolated(self):
        """Signal with scattered NaN gaps should still detect reps."""
        signal, ts = self._make_sine_signal(n_reps=5)
        # Knock out ~30% of frames as NaN (similar to real low-visibility gaps)
        np.random.seed(123)
        nan_indices = np.random.choice(len(signal), size=int(0.3 * len(signal)), replace=False)
        signal[nan_indices] = np.nan
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 5

    def test_all_nan_signal(self):
        """All-NaN signal should return zero reps."""
        signal = np.full(100, np.nan)
        ts = np.linspace(0, 3, 100)
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        assert len(reps) == 0

    def test_leading_trailing_nan(self):
        """NaN at start and end of signal (walkout/rerack) should not break detection."""
        signal, ts = self._make_sine_signal(n_reps=5)
        # NaN the first and last 15% of frames (simulating walkout/rerack)
        n = len(signal)
        signal[:int(0.15 * n)] = np.nan
        signal[int(0.85 * n):] = np.nan
        reps = detect_reps(signal, ts, signal_direction="down", fps_hint=30.0)
        # Middle reps are intact; edge reps may lose prominence
        assert len(reps) >= 3
