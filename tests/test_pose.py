"""Tests for pose estimation module."""

from ergocheck.pose import LANDMARK_NAMES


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


class TestSinglePersonCheck:
    def _det(self, cx, h=0.5):
        import numpy as np
        from ergocheck.tracking import Detection

        kp = np.zeros((33, 3)); kp[:, 2] = 0.9
        kp[:, 0] = cx; kp[:, 1] = 0.5
        w = 0.08 * h
        kp[11] = (cx - w, 0.5 - 0.3 * h, 0.9); kp[12] = (cx + w, 0.5 - 0.3 * h, 0.9)
        kp[23] = (cx - w, 0.5 + 0.05 * h, 0.9); kp[24] = (cx + w, 0.5 + 0.05 * h, 0.9)
        kp[0] = (cx, 0.5 - 0.45 * h, 0.9)
        kp[27] = (cx - w, 0.5 + 0.5 * h, 0.9); kp[28] = (cx + w, 0.5 + 0.5 * h, 0.9)
        return Detection(kp=kp)

    def test_ghost_duplicates_do_not_count_as_a_crowd(self):
        from ergocheck.pose import _multi_fraction

        frames = [[self._det(0.5), self._det(0.51, h=0.3)] for _ in range(10)]
        assert _multi_fraction(frames) == 0.0
        frames = [[self._det(0.3), self._det(0.7)] for _ in range(10)]
        assert _multi_fraction(frames) == 1.0

    def test_single_track_takes_the_first_detection_of_each_frame(self):
        from ergocheck.pose import _single_track

        a, b = self._det(0.5), self._det(0.6)
        tracks = _single_track([[a, b], [], [b]])
        assert len(tracks) == 1 and tracks[0].frames == [0, 2] and tracks[0].dets == [a, b]
