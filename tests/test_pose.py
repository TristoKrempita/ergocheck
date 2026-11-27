"""Tests for pose estimation module."""

from formcheck.pose import LANDMARK_NAMES


class TestLandmarks:
    def test_landmark_count(self):
        assert len(LANDMARK_NAMES) == 33

    def test_key_landmarks_present(self):
        required = [
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle",
            "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow",
            "left_wrist", "right_wrist",
        ]
        for name in required:
            assert name in LANDMARK_NAMES, f"Missing landmark: {name}"
