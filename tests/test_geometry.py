"""Tests for geometry module -- known angles, velocity, side selection."""

import numpy as np
import pandas as pd

from formcheck.geometry import (
    acceleration_from_timestamps,
    joint_angle,
    pick_visible_side,
    segment_angle_vs_vertical,
    velocity_from_timestamps,
)


class TestJointAngle:
    def test_right_angle(self):
        """90-degree angle at the origin."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        assert abs(joint_angle(a, b, c) - 90.0) < 0.1

    def test_straight_line(self):
        """180-degree angle (straight line)."""
        a = np.array([-1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 0.0])
        assert abs(joint_angle(a, b, c) - 180.0) < 0.1

    def test_acute_angle_60(self):
        """60-degree angle (equilateral triangle vertex)."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.5, np.sqrt(3) / 2])
        assert abs(joint_angle(a, b, c) - 60.0) < 0.1

    def test_3d_right_angle(self):
        """90 degrees in 3D."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        assert abs(joint_angle(a, b, c) - 90.0) < 0.1

    def test_batch_angles(self):
        """Batch of 2D angles."""
        a = np.array([[1, 0], [1, 0]], dtype=float)
        b = np.array([[0, 0], [0, 0]], dtype=float)
        c = np.array([[0, 1], [1, 0]], dtype=float)
        angles = joint_angle(a, b, c)
        assert abs(angles[0] - 90.0) < 0.1
        assert abs(angles[1] - 0.0) < 0.1  # same direction = 0 degrees


class TestSegmentAngleVsVertical:
    def test_perfectly_vertical(self):
        """Segment pointing straight down = 0 degrees."""
        top = np.array([0.0, 0.0])
        bottom = np.array([0.0, 1.0])
        assert abs(segment_angle_vs_vertical(top, bottom)) < 0.1

    def test_horizontal(self):
        """Segment pointing horizontal = 90 degrees."""
        top = np.array([0.0, 0.0])
        bottom = np.array([1.0, 0.0])
        assert abs(segment_angle_vs_vertical(top, bottom) - 90.0) < 0.1

    def test_45_degrees(self):
        """45-degree lean."""
        top = np.array([0.0, 0.0])
        bottom = np.array([1.0, 1.0])
        assert abs(segment_angle_vs_vertical(top, bottom) - 45.0) < 0.1


class TestVelocity:
    def test_constant_velocity(self):
        """Constant velocity should give uniform output."""
        values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        timestamps = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        vel = velocity_from_timestamps(values, timestamps)
        np.testing.assert_allclose(vel, 1.0, atol=0.01)

    def test_variable_framerate(self):
        """VFR: velocity should use dt from timestamps, not assume constant."""
        values = np.array([0.0, 2.0, 6.0])  # moves 2 in 1s, then 4 in 2s
        timestamps = np.array([0.0, 1.0, 3.0])
        vel = velocity_from_timestamps(values, timestamps)
        # Central difference at index 1: (6 - 0) / (3 - 0) = 2.0
        assert abs(vel[1] - 2.0) < 0.01
        # Forward diff at index 0: (2 - 0) / (1 - 0) = 2.0
        assert abs(vel[0] - 2.0) < 0.01

    def test_acceleration(self):
        """Constant acceleration should give linearly increasing velocity."""
        timestamps = np.linspace(0, 4, 100)
        # x = t^2 -> v = 2t -> a = 2
        values = timestamps ** 2
        accel = acceleration_from_timestamps(values, timestamps)
        # Interior points should be close to 2.0
        np.testing.assert_allclose(accel[5:-5], 2.0, atol=0.1)


class TestPickSide:
    def test_left_more_visible(self):
        rows = []
        for name in ["left_shoulder", "left_hip", "left_knee"]:
            rows.append({"landmark_name": name, "img_visibility": 0.9})
        for name in ["right_shoulder", "right_hip", "right_knee"]:
            rows.append({"landmark_name": name, "img_visibility": 0.3})
        df = pd.DataFrame(rows)
        assert pick_visible_side(df, ["left_shoulder", "left_hip", "left_knee"],
                                     ["right_shoulder", "right_hip", "right_knee"]) == "left"

    def test_right_more_visible(self):
        rows = []
        for name in ["left_shoulder", "left_hip"]:
            rows.append({"landmark_name": name, "img_visibility": 0.2})
        for name in ["right_shoulder", "right_hip"]:
            rows.append({"landmark_name": name, "img_visibility": 0.95})
        df = pd.DataFrame(rows)
        assert pick_visible_side(df, ["left_shoulder", "left_hip"],
                                     ["right_shoulder", "right_hip"]) == "right"
