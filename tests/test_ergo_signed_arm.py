"""Upper arm is a signed angle relative to the trunk line (flexion +, extension -).

Facing comes from the 2D view (trunk lean when bent, else the nose in front of the ears and shoulders), so the sign convention holds
for people facing left or right and on any aspect ratio.
"""

import numpy as np
import pandas as pd
import pytest

from ergocheck.ergo import extract_angles_for_frame

SIZES = [(1920, 1080), (1080, 1920), (1000, 1000)]


def _frame(w, h, pts_px):
    rows = [
        {"frame_idx": 0, "landmark_name": n, "img_x": x / w, "img_y": y / h, "img_visibility": 0.95}
        for n, (x, y) in pts_px.items()
    ]
    return pd.DataFrame(rows)


def _pose(w, h, f, trunk=0.0, arm=0.0, head=0.0):
    """Side view facing f (+1 right, -1 left), drawn in pixels.

    trunk = forward lean from vertical, arm = angle from the trunk-down line (+ forward),
    head = forward tilt of the head from the trunk-up line. All in degrees.
    """
    hip = np.array([0.5 * w, 0.7 * h])
    t = np.radians(trunk)
    up = np.array([f * np.sin(t), -np.cos(t)])        # hip -> shoulder, leaning towards the facing side
    shoulder = hip + 300 * up
    a = np.arctan2(-up[0], -up[1]) + np.radians(arm) * f   # trunk-down direction rotated forward by arm
    elbow = shoulder + 180 * np.array([np.sin(a), np.cos(a)])
    hd = np.arctan2(up[0], -up[1]) + np.radians(head) * f  # trunk-up direction rotated forward by head
    ear = shoulder + 80 * np.array([np.sin(hd), -np.cos(hd)])
    nose = ear + np.array([f * 25.0, 15.0])
    return _frame(w, h, {
        "right_shoulder": tuple(shoulder), "right_hip": tuple(hip), "right_elbow": tuple(elbow),
        "right_ear": tuple(ear), "nose": tuple(nose),
    })


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("f", [1, -1])
def test_bent_trunk_hanging_arm_is_flexion_equal_to_trunk(w, h, f):
    # trunk 60 deg forward, arm hangs straight down: relative to the trunk the arm is 60 deg flexed
    a = extract_angles_for_frame(_pose(w, h, f, trunk=60, arm=60), "right", aspect=w / h)
    assert a["trunk_deg"] == pytest.approx(60, abs=0.01)
    assert a["upper_arm_deg"] == pytest.approx(60, abs=0.01)


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("f", [1, -1])
def test_arm_raised_forward_and_back(w, h, f):
    fwd = extract_angles_for_frame(_pose(w, h, f, arm=90), "right", aspect=w / h)
    assert fwd["upper_arm_deg"] == pytest.approx(90, abs=0.01)
    back = extract_angles_for_frame(_pose(w, h, f, arm=-30), "right", aspect=w / h)
    assert back["upper_arm_deg"] == pytest.approx(-30, abs=0.01)


@pytest.mark.parametrize("f", [1, -1])
def test_arm_in_line_with_bent_trunk_is_zero(f):
    a = extract_angles_for_frame(_pose(1280, 720, f, trunk=45, arm=0), "right", aspect=1280 / 720)
    assert a["upper_arm_deg"] == pytest.approx(0, abs=0.01)


def test_frontal_view_ambiguous_facing_uses_magnitude():
    # nose straight above the shoulder: facing unknown, arm raised 90 to the side reads +90 (not -90)
    w, h = 1280, 720
    df = _frame(w, h, {"right_shoulder": (640, 200), "right_hip": (640, 500), "nose": (640, 120),
                       "right_elbow": (460, 200)})
    assert extract_angles_for_frame(df, "right", aspect=w / h)["upper_arm_deg"] == pytest.approx(90, abs=0.01)


@pytest.mark.parametrize("f", [1, -1])
def test_bent_trunk_facing_comes_from_lean_not_nose(f):
    # oblique views can put the nose on the wrong side of a bent-over worker; the lean decides
    df = _pose(1280, 720, f, trunk=50, arm=50)
    df.loc[df.landmark_name == "nose", "img_x"] -= f * 0.1
    a = extract_angles_for_frame(df, "right", aspect=1280 / 720)
    assert a["upper_arm_deg"] == pytest.approx(50, abs=0.01)
