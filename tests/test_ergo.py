"""Tests for the ergo bridge (landmarks -> REBA scores)."""

import numpy as np
import pandas as pd
import pytest

from ergocheck.ergo import extract_angles_for_frame, score_all_frames, score_frame


def _make_frame(
    landmarks: dict[str, tuple[float, float]],
    frame_idx: int = 0,
    primary_side: str = "right",
) -> pd.DataFrame:
    """Build a single-frame landmark DataFrame from {name: (x, y)} pairs."""
    rows = []
    for name, (x, y) in landmarks.items():
        vis = 0.95 if name.startswith(primary_side) else 0.5
        rows.append({
            "frame_idx": frame_idx,
            "landmark_name": name,
            "img_x": x,
            "img_y": y,
            "img_visibility": vis,
        })
    return pd.DataFrame(rows)


def _upright_landmarks(side: str = "right") -> dict[str, tuple[float, float]]:
    """Roughly upright standing pose (image coords, y-down)."""
    if side == "right":
        return {
            "right_ear": (305, 50),
            "nose": (300, 60),
            "right_shoulder": (300, 100),
            "right_elbow": (300, 160),
            "right_wrist": (300, 220),
            "right_index": (300, 240),
            "right_hip": (300, 250),
            "right_knee": (300, 380),
            "right_ankle": (300, 500),
            "left_shoulder": (280, 100),
            "left_hip": (280, 250),
            "left_knee": (280, 380),
            "left_elbow": (280, 160),
        }
    return {
        "left_ear": (295, 50),
        "nose": (300, 60),
        "left_shoulder": (300, 100),
        "left_elbow": (300, 160),
        "left_wrist": (300, 220),
        "left_index": (300, 240),
        "left_hip": (300, 250),
        "left_knee": (300, 380),
        "left_ankle": (300, 500),
        "right_shoulder": (320, 100),
        "right_hip": (320, 250),
        "right_knee": (320, 380),
        "right_elbow": (320, 160),
    }


def _bent_forward_landmarks() -> dict[str, tuple[float, float]]:
    """Bent forward ~45 deg, arm reaching down (image coords, y-down)."""
    return {
        "right_ear": (250, 110),
        "nose": (240, 115),
        "right_shoulder": (250, 150),
        "right_elbow": (220, 220),
        "right_wrist": (200, 280),
        "right_index": (195, 300),
        "right_hip": (300, 250),
        "right_knee": (300, 380),
        "right_ankle": (300, 500),
        "left_shoulder": (230, 150),
        "left_hip": (280, 250),
        "left_knee": (280, 380),
        "left_elbow": (230, 220),
    }


class TestExtractAngles:
    def test_upright_returns_angles(self):
        frame = _make_frame(_upright_landmarks())
        angles = extract_angles_for_frame(frame, "right")
        assert angles is not None
        assert all(k in angles for k in ("trunk_deg", "neck_deg", "knee_deg",
                                          "upper_arm_deg", "lower_arm_deg", "wrist_deg"))

    def test_upright_trunk_near_zero(self):
        frame = _make_frame(_upright_landmarks())
        angles = extract_angles_for_frame(frame, "right")
        assert abs(angles["trunk_deg"]) < 15

    def test_bent_forward_trunk_elevated(self):
        frame = _make_frame(_bent_forward_landmarks())
        angles = extract_angles_for_frame(frame, "right")
        assert angles["trunk_deg"] > 15

    def test_missing_key_landmark_returns_none(self):
        lm = _upright_landmarks()
        del lm["right_hip"]
        frame = _make_frame(lm)
        assert extract_angles_for_frame(frame, "right") is None

    def test_missing_optional_landmark_ok(self):
        lm = _upright_landmarks()
        del lm["right_ear"]
        del lm["right_ankle"]
        del lm["right_index"]
        frame = _make_frame(lm)
        angles = extract_angles_for_frame(frame, "right")
        assert angles is not None

    def test_nan_coords_returns_none(self):
        lm = _upright_landmarks()
        lm["right_shoulder"] = (float("nan"), float("nan"))
        frame = _make_frame(lm)
        assert extract_angles_for_frame(frame, "right") is None


class TestScoreFrame:
    def test_upright_low_score(self):
        frame = _make_frame(_upright_landmarks())
        result = score_frame(frame, "right")
        assert result is not None
        assert result.final <= 4

    def test_bent_forward_higher_score(self):
        frame = _make_frame(_bent_forward_landmarks())
        result = score_frame(frame, "right")
        assert result is not None
        assert result.final > 1

    def test_missing_landmarks_returns_none(self):
        lm = _upright_landmarks()
        del lm["right_hip"]
        frame = _make_frame(lm)
        assert score_frame(frame, "right") is None

    def test_with_load(self):
        frame = _make_frame(_bent_forward_landmarks())
        no_load = score_frame(frame, "right")
        with_load = score_frame(frame, "right", load_kg=15)
        assert with_load.final >= no_load.final


class TestScoreAllFrames:
    def test_multi_frame(self):
        frames = []
        for i in range(5):
            lm = _upright_landmarks()
            frames.append(_make_frame(lm, frame_idx=i))
        df = pd.concat(frames, ignore_index=True)
        result = score_all_frames(df, angles="2d")
        assert len(result) == 5
        assert "reba_final" in result.columns
        assert "risk_level" in result.columns

    def test_mixed_visibility(self):
        frames = []
        for i in range(3):
            frames.append(_make_frame(_upright_landmarks(), frame_idx=i))
        # Frame 3: missing hip on both sides -> can't score, gets interpolated
        lm = _upright_landmarks()
        del lm["right_hip"]
        del lm["left_hip"]
        frames.append(_make_frame(lm, frame_idx=3))
        frames.append(_make_frame(_upright_landmarks(), frame_idx=4))
        df = pd.concat(frames, ignore_index=True)
        result = score_all_frames(df, angles="2d")
        assert len(result) == 5  # frame 3 interpolated from nearest
        assert bool(result[result["frame_idx"] == 3]["interpolated"].iloc[0]) is True

    def test_empty_df(self):
        df = pd.DataFrame(columns=["frame_idx", "landmark_name", "img_x", "img_y", "img_visibility"])
        result = score_all_frames(df, angles="2d")
        assert len(result) == 0

    def test_uses_visible_side(self):
        frames = []
        for i in range(3):
            lm = _upright_landmarks("left")
            frames.append(_make_frame(lm, frame_idx=i, primary_side="left"))
        df = pd.concat(frames, ignore_index=True)
        result = score_all_frames(df, angles="2d")
        assert len(result) == 3


def test_count_scored_frames():
    import pandas as pd

    from ergocheck.ergo import count_scored_frames

    assert count_scored_frames(pd.DataFrame()) == 0
    assert count_scored_frames(pd.DataFrame({"frame_idx": [0, 1, 2]})) == 3
    df = pd.DataFrame({"frame_idx": [0, 1, 2, 3], "interpolated": [False, True, False, True]})
    assert count_scored_frames(df) == 2


class TestGapFill:
    def _scores(self):
        return pd.DataFrame({"frame_idx": [0, 1, 5, 6], "reba_final": [3, 3, 9, 4], "angle_trunk_deg": [1.0, 2.0, 3.0, 4.0]})

    def test_nearest_is_default_behaviour(self):
        from ergocheck.ergo3d import fill_gaps

        out = fill_gaps(self._scores(), range(8), "nearest").set_index("frame_idx")
        assert out.loc[2, "reba_final"] == 3 and out.loc[4, "reba_final"] == 9 and out.loc[7, "reba_final"] == 4
        assert out.loc[[2, 3, 4, 7], "interpolated"].all() and not out.loc[[0, 1, 5, 6], "interpolated"].any()

    def test_worse_takes_the_higher_bracketing_score(self):
        from ergocheck.ergo3d import fill_gaps

        out = fill_gaps(self._scores(), range(8), "worse").set_index("frame_idx")
        assert list(out.loc[[2, 3, 4], "reba_final"]) == [9, 9, 9]
        assert out.loc[3, "angle_trunk_deg"] == 3.0  # the whole row comes from the same frame
        assert out.loc[7, "reba_final"] == 4  # edge gap: only one neighbour

    def test_no_gaps_untouched(self):
        from ergocheck.ergo3d import fill_gaps

        s = self._scores()
        assert fill_gaps(s, [0, 1, 5, 6], "worse").equals(s)

    def test_bad_option(self):
        from ergocheck.ergo3d import score_all_frames_3d

        with pytest.raises(ValueError):
            score_all_frames_3d(pd.DataFrame(), gap_fill="max")
