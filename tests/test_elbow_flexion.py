"""Elbow flexion convention (angle method 5).

REBA scores the lower arm 1 for 60-100 deg of elbow FLEXION (0 = straight arm), else 2, and legs +1 / +2 for
knee flexion 30-60 / over 60. The CLI measures the joint's interior angle (180 = straight); the lower-arm
columns hold 180 - interior and that is what is scored. Synthetic geometry at the band edges, 2D and 3D paths.
"""

import numpy as np
import pandas as pd
import pytest

from ergocheck import reba
from ergocheck.ergo import ANGLE_PATHS, angle_method_for, extract_angles_for_frame, score_all_frames
from tests.test_angles3d import landmarks_df, pose

# (flexion, REBA lower-arm score): one degree either side of each cut-point
BAND_EDGES = [(0, 2), (30, 2), (59, 2), (61, 1), (80, 1), (99, 1), (101, 2), (120, 2), (150, 2)]
# (knee flexion, REBA legs score with both feet down)
KNEE_EDGES = [(0, 1), (29, 1), (31, 2), (59, 2), (61, 3), (90, 3)]


def _frame(pts):
    rows = [{"frame_idx": 0, "landmark_name": n, "img_x": x, "img_y": y, "img_visibility": 0.95} for n, (x, y) in pts.items()]
    return pd.DataFrame(rows)


def _arm(flexion):
    """Side-view right arm hanging from the shoulder, forearm bent forward by `flexion` degrees (square frame)."""
    s = np.array([0.5, 0.3])
    el = s + np.array([0.0, 0.15])
    f = np.radians(flexion)
    wr = el + 0.15 * np.array([np.sin(f), np.cos(f)])
    return _frame({"right_shoulder": s, "right_hip": s + np.array([0.0, 0.4]), "right_elbow": el, "right_wrist": wr})


def _leg(flexion):
    """Right leg with the lower leg folded back by `flexion` degrees at the knee."""
    s = np.array([0.5, 0.2])
    hip = s + np.array([0.0, 0.3])
    knee = hip + np.array([0.0, 0.25])
    f = np.radians(flexion)
    ank = knee + 0.25 * np.array([-np.sin(f), np.cos(f)])
    return _frame({"right_shoulder": s, "right_hip": hip, "right_knee": knee, "right_ankle": ank})


@pytest.mark.parametrize("flexion,score", BAND_EDGES)
def test_2d_elbow_is_flexion_and_scored_on_it(flexion, score):
    a = extract_angles_for_frame(_arm(flexion), "right")
    assert a["lower_arm_deg"] == pytest.approx(flexion, abs=0.01)
    assert reba.score_lower_arm(a["lower_arm_deg"]) == score


def test_2d_straight_arm_is_zero_flexion_and_missing_wrist_is_the_neutral_default():
    assert extract_angles_for_frame(_arm(0), "right")["lower_arm_deg"] == pytest.approx(0, abs=0.01)
    df = _arm(30)
    df = df[df["landmark_name"] != "right_wrist"]
    assert extract_angles_for_frame(df, "right")["lower_arm_deg"] == 80.0  # inside the 60-100 band


def test_inherited_bug_is_gone():
    # flexion 70 (interior 110) used to score 2, flexion 120 (interior 60) used to score 1
    assert reba.score_lower_arm(extract_angles_for_frame(_arm(70), "right")["lower_arm_deg"]) == 1
    assert reba.score_lower_arm(extract_angles_for_frame(_arm(120), "right")["lower_arm_deg"]) == 2


@pytest.mark.parametrize("flexion,score", [(40, 2), (65, 1), (95, 1), (110, 2)])
def test_2d_path_scores_flexion(flexion, score):
    s = score_all_frames(_arm(flexion), angles="2d")
    assert s["lower_arm_score"].iloc[0] == score
    assert s["angle_lower_arm_deg"].iloc[0] == pytest.approx(flexion, abs=0.05)


@pytest.mark.parametrize("flexion,score", [(40, 2), (59, 2), (62, 1), (80, 1), (98, 1), (101, 2), (130, 2)])
def test_3d_path_scores_flexion(flexion, score):
    interior = 180.0 - flexion
    s = score_all_frames(landmarks_df([pose(elbow_l=interior, elbow_r=interior)] * 2, 90), angles="3d")
    for col in ("angle_lower_arm_deg", "angle_left_lower_arm_deg", "angle_right_lower_arm_deg"):
        assert s[col].iloc[0] == pytest.approx(flexion, abs=0.1)
    assert (s["lower_arm_score"] == score).all()


@pytest.mark.parametrize("flexion,score", KNEE_EDGES)
def test_2d_knee_is_flexion(flexion, score):
    # knee was already 180 - interior in the 2D path; this pins it
    a = extract_angles_for_frame(_leg(flexion), "right")
    assert a["knee_deg"] == pytest.approx(flexion, abs=0.05)
    assert reba.score_legs(True, a["knee_deg"]) == score


@pytest.mark.parametrize("flexion,score", [(0, 1), (20, 1), (45, 2), (75, 3)])
def test_3d_knee_is_flexion(flexion, score):
    s = score_all_frames(landmarks_df([pose(knee_l=flexion, knee_r=flexion)] * 2, 90), angles="3d")
    assert s["angle_knee_deg"].iloc[0] == pytest.approx(flexion, abs=0.1)
    assert s["legs_score"].iloc[0] == score


def test_every_angle_path_reports_the_current_method():
    for path in ANGLE_PATHS:
        assert angle_method_for(path) == 6  # 6: the fit paths no longer pass off the neck as measured (J7)
