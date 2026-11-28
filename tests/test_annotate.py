"""Tests for skeleton annotation rendering."""

import numpy as np
import pandas as pd

from ergocheck.annotate import POSE_CONNECTIONS, draw_skeleton_on_frame


class TestDrawSkeleton:
    def test_connections_valid_indices(self):
        """All connection indices should be in [0, 32]."""
        for a, b in POSE_CONNECTIONS:
            assert 0 <= a <= 32, f"Invalid index {a}"
            assert 0 <= b <= 32, f"Invalid index {b}"

    def test_draw_on_blank_frame(self):
        """Should not crash on a blank frame with synthetic landmarks."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Create fake landmarks for a few points
        rows = []
        for i in range(33):
            rows.append({
                "landmark_id": i,
                "img_x": 0.5 + (i % 5) * 0.05,
                "img_y": 0.3 + (i // 5) * 0.05,
                "img_visibility": 0.9,
            })
        df = pd.DataFrame(rows)
        result = draw_skeleton_on_frame(frame, df)
        assert result.shape == (480, 640, 3)
        # Verify something was actually drawn (not all black)
        assert result.sum() > 0
