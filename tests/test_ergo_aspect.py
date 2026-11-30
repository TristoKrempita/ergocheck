"""Aspect correction: angles must match pixel geometry on 16:9, 9:16 and 1:1 frames.

Landmarks are normalised by width and height separately, so without scaling x by
width/height a true 45 deg limb on a 9:16 frame reads ~61 deg.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ergocheck.ergo import extract_angles_for_frame, score_all_frames
from ergocheck.ingest import VideoMeta


def _frame(w, h, pts_px, frame_idx=0):
    rows = [
        {"frame_idx": frame_idx, "landmark_name": n, "img_x": x / w, "img_y": y / h, "img_visibility": 0.95}
        for n, (x, y) in pts_px.items()
    ]
    return pd.DataFrame(rows)


SIZES = [(1920, 1080), (1080, 1920), (1000, 1000)]


@pytest.mark.parametrize("w,h", SIZES)
def test_trunk_flexion_matches_pixels(w, h):
    for deg in (0, 20, 45, 60):
        r = np.radians(deg)
        hip = (0.5 * w, 0.6 * h)
        shoulder = (hip[0] + 300 * np.sin(r), hip[1] - 300 * np.cos(r))
        df = _frame(w, h, {"right_shoulder": shoulder, "right_hip": hip})
        a = extract_angles_for_frame(df, "right", aspect=w / h)
        assert a["trunk_deg"] == pytest.approx(deg, abs=0.01)


@pytest.mark.parametrize("w,h", SIZES)
def test_45_degree_upper_arm(w, h):
    s = (0.5 * w, 0.3 * h)
    df = _frame(w, h, {
        "right_shoulder": s, "right_hip": (s[0], s[1] + 400),
        "right_elbow": (s[0] + 100, s[1] + 100),
    })
    a = extract_angles_for_frame(df, "right", aspect=w / h)
    assert a["trunk_deg"] == pytest.approx(0, abs=0.01)
    assert a["upper_arm_deg"] == pytest.approx(45, abs=0.01)


@pytest.mark.parametrize("w,h", SIZES)
def test_right_angle_elbow_and_knee(w, h):
    s = (0.4 * w, 0.3 * h)
    df = _frame(w, h, {
        "right_shoulder": s, "right_hip": (s[0], s[1] + 300),
        "right_elbow": (s[0], s[1] + 100), "right_wrist": (s[0] + 100, s[1] + 100),
        "right_knee": (s[0] + 150, s[1] + 300), "right_ankle": (s[0] + 150, s[1] + 450),
    })
    a = extract_angles_for_frame(df, "right", aspect=w / h)
    assert a["lower_arm_deg"] == pytest.approx(90, abs=0.01)
    assert a["knee_deg"] == pytest.approx(90, abs=0.01)


def test_uncorrected_portrait_angle_is_distorted():
    """Documents the old behaviour: no aspect -> a true 45 deg limb on 9:16 reads ~61 deg."""
    w, h = 1080, 1920
    s = (0.5 * w, 0.3 * h)
    df = _frame(w, h, {
        "right_shoulder": s, "right_hip": (s[0], s[1] + 400), "right_elbow": (s[0] + 100, s[1] + 100),
    })
    assert extract_angles_for_frame(df, "right")["upper_arm_deg"] == pytest.approx(60.6, abs=0.5)
    assert extract_angles_for_frame(df, "right", aspect=w / h)["upper_arm_deg"] == pytest.approx(45, abs=0.01)


def test_score_all_frames_uses_aspect():
    w, h = 1080, 1920
    s = (0.5 * w, 0.3 * h)
    df = _frame(w, h, {
        "right_shoulder": s, "right_hip": (s[0], s[1] + 400), "right_elbow": (s[0] + 100, s[1] + 100),
    })
    out = score_all_frames(df, aspect=w / h, angles="2d")
    assert out["angle_upper_arm_deg"].iloc[0] == pytest.approx(45, abs=0.01)


def test_video_meta_aspect_respects_rotation():
    kw = dict(path=Path("x.mp4"), fps=30.0, nb_frames=1, duration_s=0.03, codec="h264", needs_reencode=False)
    assert VideoMeta(width=1920, height=1080, rotation=0, **kw).aspect == pytest.approx(16 / 9)
    assert VideoMeta(width=1920, height=1080, rotation=90, **kw).aspect == pytest.approx(9 / 16)
