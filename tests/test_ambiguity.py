"""J7: depth-ambiguity flags, the honest neck, and the suspicious.json merge."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ergocheck import ambiguity as AM
from ergocheck import ergo3d
from ergocheck.fit3d import _body_frame_points
from ergocheck.ergo import ANGLE_METHOD_VERSION, score_all_frames
from tests.test_angles3d import landmarks_df, pose

L_HIP, R_HIP, L_SH, R_SH, L_EL, L_WR = 23, 24, 11, 12, 13, 15


def fake_fit(elbow_offset, trunk_vec=(0.0, -0.5, 0.0), pitch=0.0):
    """One-frame fit in the camera frame (x right, y down, z away), person 3 m away, hips level, shoulders above."""
    g = np.full((1, 36, 3), np.nan)
    hips = np.array([0.0, 0.0, 3.0])
    sh = hips + np.array(trunk_vec)
    g[0, L_HIP], g[0, R_HIP] = hips + [0.1, 0, 0], hips - [0.1, 0, 0]
    g[0, L_SH], g[0, R_SH] = sh + [0.2, 0, 0], sh - [0.2, 0, 0]
    g[0, 33], g[0, 34] = hips, sh
    el = g[0, L_SH] + np.asarray(elbow_offset, float)
    g[0, L_EL] = el
    g[0, L_WR] = el + np.array([0.0, 0.25, 0.0])
    for k in (17, 19, 21):
        g[0, k] = g[0, L_WR]
    g[0, 14], g[0, 16] = g[0, R_SH] + [0, 0.25, 0], g[0, R_SH] + [0, 0.5, 0]
    for k in (18, 20, 22):
        g[0, k] = g[0, 16]
    return SimpleNamespace(g_points=g, cam_pitch_deg=pitch, focal=1.0, skeleton=SimpleNamespace(lengths={"trunk": 0.5}))


def test_mirrored_arm_flips_a_depth_only_arm_and_keeps_an_image_plane_arm():
    toward = fake_fit([0.0, 0.25, -0.17])  # elbow in front of the shoulder (towards the camera), hanging forward
    alt = AM.mirrored_upper_arm(toward, np.array([0]))
    assert alt["left"][0] < -20  # the mirror image reads as behind the trunk
    sideways = fake_fit([0.25, 0.15, 0.0])  # arm in the image plane: its mirror is itself
    alt2 = AM.mirrored_upper_arm(sideways, np.array([0]))
    pts = _body_frame_points(sideways.g_points)[:, :33]
    base = AM.A.anatomical_angles(pts, np.where(np.isfinite(pts).all(-1), 1.0, 0.0))["angles"]
    assert alt2["left"][0] == pytest.approx(base["left_upper_arm_signed"][0], abs=1e-6)


def _ang(signed, trunk=0.0):
    z = np.zeros(1)
    return {"left_upper_arm_signed": np.array([signed]), "right_upper_arm_signed": z.copy(), "trunk_flexion": np.array([trunk])}


def _img():
    return np.zeros((1, 33, 3))


def test_frontal_arm_behind_the_trunk_is_read_as_in_front_and_flagged():
    fit = fake_fit([0.0, 0.25, -0.17])
    amb = AM.analyze(fit, np.array([0]), np.array([10.0]), _ang(-40.0), _img(), 1.0)
    assert amb.vetoed["left"][0] and amb.arm["left"][0]
    assert amb.upper_arm["left"][0] == pytest.approx(40.0)


def test_side_view_keeps_the_sign_and_is_not_flagged():
    fit = fake_fit([0.0, 0.25, -0.17])
    amb = AM.analyze(fit, np.array([0]), np.array([80.0]), _ang(-40.0), _img(), 1.0)
    assert not amb.vetoed["left"][0] and not amb.arm["left"][0]
    assert amb.upper_arm["left"][0] == pytest.approx(-40.0)


def test_frontal_arm_with_a_big_mirror_gap_is_flagged_and_an_image_plane_arm_is_not():
    toward = fake_fit([0.0, 0.25, -0.17])
    assert AM.analyze(toward, np.array([0]), np.array([10.0]), _ang(40.0), _img(), 1.0).arm["left"][0]
    plane = fake_fit([0.25, 0.15, 0.0])
    assert not AM.analyze(plane, np.array([0]), np.array([10.0]), _ang(60.0), _img(), 1.0).arm["left"][0]


def _img_for(fit):
    img = np.zeros((1, 33, 3))
    g = fit.g_points[0]
    for k in (L_SH, R_SH, L_HIP, R_HIP):
        img[0, k, :2] = g[k, :2] * fit.focal / g[k, 2]
    return img


def test_trunk_foreshortening_flags_a_bend_toward_the_camera_the_fit_missed():
    upright = fake_fit([0.0, 0.25, 0.0])
    cue = AM.trunk_cue_lean(upright, _img_for(upright), np.array([0]), 1.0)
    assert cue[0] == pytest.approx(0.0, abs=1.0)
    assert not AM.analyze(upright, np.array([0]), np.array([10.0]), _ang(0.0, trunk=0.0), _img_for(upright), 1.0).trunk[0]
    # torso bent 60 deg towards the camera: its image length is halved, so the cue reads 60 while the fit says 10
    bent = fake_fit([0.0, 0.25, 0.0], trunk_vec=(0.0, -0.25, -0.433))
    cue = AM.trunk_cue_lean(bent, _img_for(bent), np.array([0]), 1.0)
    assert cue[0] == pytest.approx(60.0, abs=5.0)
    assert AM.analyze(bent, np.array([0]), np.array([10.0]), _ang(0.0, trunk=10.0), _img_for(bent), 1.0).trunk[0]
    # a side view never raises the trunk flag (a bend across the image plane does not foreshorten)
    assert not AM.analyze(bent, np.array([0]), np.array([80.0]), _ang(0.0, trunk=10.0), _img_for(bent), 1.0).trunk[0]


def test_merge_into_suspicious_adds_bits_events_and_the_neck_note():
    sus = {"version": 1, "frames": [[5, 80, 1]], "events": [], "summary": {"warn_events": 0, "info_events": 0, "warn_frames": 0}}
    sc = pd.DataFrame({"frame_idx": [4, 5, 6, 9], "ambiguity_flags": [AM.FLAG_NECK, AM.FLAG_NECK | AM.FLAG_ARM,
                                                                        AM.FLAG_NECK | AM.FLAG_ARM, AM.FLAG_NECK]})
    out = AM.merge_into_suspicious(sus, sc, 25.0)
    assert out["frames"] == [[5, 80, 1 | AM.FLAG_ARM], [6, 0, AM.FLAG_ARM]]  # existing bits kept, neck bit not per frame
    ev = out["events"]
    assert len(ev) == 1 and ev[0]["kind"] == "depth_ambiguous_arm" and (ev[0]["start_frame"], ev[0]["end_frame"]) == (5, 6)
    assert out["measurement"]["neck"] == "not_measured" and out["summary"]["neck_measured"] is False
    assert out["summary"]["ambiguous_arm_frames"] == 2


def test_merge_is_a_noop_without_the_column():
    sus = {"frames": [], "events": [], "summary": {}}
    assert AM.merge_into_suspicious(sus, pd.DataFrame({"frame_idx": [1]}), 25.0) == {"frames": [], "events": [], "summary": {}}


def _clip():
    return landmarks_df([pose(flex=20 + 2 * i, arm_l=(30 + i, 0)) for i in range(30)], 70)


def test_fit_path_scores_the_neck_as_not_measured_and_says_so():
    s = score_all_frames(_clip(), aspect=1.0, angles="hybrid_fit")
    assert ANGLE_METHOD_VERSION == 6
    assert (s["angles_not_measured"].str.split(",").apply(lambda x: "neck" in x)).all()
    assert (s["angle_neck_deg"] == ergo3d.FIT_NECK_NEUTRAL_DEG).all()
    assert ((s["ambiguity_flags"] & AM.FLAG_NECK) > 0).all()
    assert not s["adj_neck_twisted"].any() and not s["adj_neck_side_bent"].any()


def test_neck_can_be_switched_back_to_measured(monkeypatch):
    monkeypatch.setattr(ergo3d, "FIT_NECK_MEASURED", True)
    s = score_all_frames(_clip(), aspect=1.0, angles="hybrid_fit")
    assert ((s["ambiguity_flags"] & AM.FLAG_NECK) == 0).all()


def test_other_angle_paths_do_not_get_the_new_column_or_neck_change():
    s = score_all_frames(_clip(), aspect=1.0, angles="hybrid")
    assert "ambiguity_flags" not in s.columns or (s["ambiguity_flags"] == 0).all()
    assert not s["angles_not_measured"].str.contains("neck").all()
