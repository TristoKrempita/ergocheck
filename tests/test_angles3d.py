"""3D anatomical angles: synthetic bodies with known angles, seen from several camera views.

The body frame is x = subject's left, y = up, z = forward (right-handed). `pose()` builds a 33-point body
with chosen joint angles; `to_mediapipe()` places it in front of a camera at a given view angle and writes
it in MediaPipe's world convention (x image-right, y down, z away from the camera), so the whole chain
MediaPipe world -> body frame -> angles is exercised.
"""

import numpy as np
import pandas as pd
import pytest

from ergocheck import angles3d as A
from ergocheck.ergo import score_all_frames

L, R = 1.0, -1.0


def rot(axis, deg):
    """Rodrigues rotation matrix about a unit axis (right-hand rule)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def pose(flex=0.0, bend=0.0, twist=0.0, neck=0.0, neck_bend=0.0, neck_twist=0.0, tilt=0.0,
         arm_l=(0, 0), arm_r=(0, 0), elbow_l=90.0, elbow_r=90.0, knee_l=0.0, knee_r=0.0):
    """33 x 3 body-frame points. flex/bend: trunk (+forward / +right); twist: shoulders vs hips (+left);
    neck: head pitch (+down), neck_bend (+right), neck_twist (+left); tilt: left shoulder higher (+);
    arm_*: (elevation, azimuth) with azimuth 0 = forward, 90 = sideways (away from the body)."""
    p = np.full((33, 3), np.nan)
    p[A.L_HIP], p[A.R_HIP] = [0.1, 0, 0], [-0.1, 0, 0]
    t = np.array([-np.sin(np.radians(bend)), np.cos(np.radians(bend)) * np.cos(np.radians(flex)),
                  np.cos(np.radians(bend)) * np.sin(np.radians(flex))])
    x0 = np.array([1.0, 0, 0])
    x0 = x0 - (x0 @ t) * t
    x0 /= np.linalg.norm(x0)
    xt = rot(t, twist) @ x0
    zt = np.cross(xt, t)
    sh_c = 0.5 * t
    half = 0.2 * (np.cos(np.radians(tilt)) * xt + np.sin(np.radians(tilt)) * t)
    p[A.L_SH], p[A.R_SH] = sh_c + half, sh_c - half
    # head
    ear_c = sh_c + 0.2 * t
    zh = np.cos(np.radians(neck)) * zt - np.sin(np.radians(neck)) * t
    Rn = rot(t, neck_twist)
    zh, xh = Rn @ zh, Rn @ xt
    e = np.cos(np.radians(neck_bend)) * xh + np.sin(np.radians(neck_bend)) * t
    p[A.L_EAR], p[A.R_EAR] = ear_c + 0.075 * e, ear_c - 0.075 * e
    p[A.NOSE] = ear_c + 0.1 * zh
    # arms
    for sgn, arm, elb, ids in ((L, arm_l, elbow_l, (A.L_SH, A.L_EL, A.L_WR, A.L_INDEX, A.L_PINKY)),
                               (R, arm_r, elbow_r, (A.R_SH, A.R_EL, A.R_WR, A.R_INDEX, A.R_PINKY))):
        sh, el, wr, ix, pk = ids
        elev, az = np.radians(arm[0]), np.radians(arm[1])
        lat = sgn * xt
        a = -t * np.cos(elev) + np.sin(elev) * (np.cos(az) * zt + np.sin(az) * lat)
        p[el] = p[sh] + 0.3 * a
        u = -a
        q = zt - (zt @ a) * a
        if np.linalg.norm(q) < 1e-6:
            q = lat - (lat @ a) * a
        q /= np.linalg.norm(q)
        d = np.cos(np.radians(elb)) * u + np.sin(np.radians(elb)) * q
        p[wr] = p[el] + 0.25 * d
        p[ix], p[pk] = p[wr] + 0.09 * d + 0.01 * lat, p[wr] + 0.07 * d - 0.01 * lat
    # legs
    for hip, kn, an, k in ((A.L_HIP, A.L_KNEE, A.L_ANK, knee_l), (A.R_HIP, A.R_KNEE, A.R_ANK, knee_r)):
        p[kn] = p[hip] + [0, -0.4, 0]
        p[an] = p[kn] + 0.4 * np.array([0, -np.cos(np.radians(k)), -np.sin(np.radians(k))])
    return p


def to_mediapipe(p, nu=0.0):
    """Body-frame points -> MediaPipe world (x right, y down, z away), subject turned nu deg from facing the
    camera (nu = 0 frontal, 90 = side, 180 = back view)."""
    c = (rot([0, 1, 0], nu) @ p.T).T  # camera frame x right, y up, z towards the camera
    return c * np.array([1.0, -1.0, -1.0])


def angles_of(p, nu):
    pts, conf, view = A.landmarks_to_body(to_mediapipe(p, nu), np.ones(33))
    return A.anatomical_angles(pts, conf, view), view


VIEWS = [0, 20, 45, 70, 90, 110, 180, -60]


@pytest.mark.parametrize("nu", VIEWS)
def test_axis_convention_round_trip(nu):
    p = pose(flex=30, twist=15, neck=10, arm_l=(60, 20), arm_r=(30, 90), knee_l=20)
    pts, conf, view = A.landmarks_to_body(to_mediapipe(p, nu), np.ones(33))
    ok = np.isfinite(p).all(1)
    assert np.allclose(pts[ok], p[ok], atol=1e-6)
    assert view == pytest.approx(abs(((nu + 90) % 180) - 90), abs=1e-6) or view == pytest.approx(min(abs(nu) % 180, 180 - abs(nu) % 180))


def test_body_frame_is_right_handed_with_forward_towards_the_nose():
    p = pose()
    pts, _, _ = A.landmarks_to_body(to_mediapipe(p, 37.0), np.ones(33))
    assert np.cross(pts[A.L_HIP] - pts[A.R_HIP], [0, 1, 0]) @ [0, 0, 1] > 0  # left x up = forward
    assert pts[A.NOSE][2] > 0 and pts[A.L_SH][1] > pts[A.L_HIP][1]


@pytest.mark.parametrize("nu", VIEWS)
@pytest.mark.parametrize("flex,bend,twist", [(0, 0, 0), (45, 0, 0), (-15, 0, 0), (80, 0, 0), (30, 15, 0), (30, -20, 0),
                                              (0, 0, 35), (30, 0, -40), (60, 10, 25)])
def test_trunk_angles_are_view_independent(nu, flex, bend, twist):
    a, _ = angles_of(pose(flex=flex, bend=bend, twist=twist), nu)
    assert a["angles"]["trunk_flexion"] == pytest.approx(flex, abs=0.01)
    assert a["angles"]["trunk_side_bend"] == pytest.approx(bend, abs=0.01)
    assert a["angles"]["trunk_twist"] == pytest.approx(twist, abs=0.01)


@pytest.mark.parametrize("nu", [0, 60, 90])
def test_neck_angles(nu):
    a = angles_of(pose(flex=20, neck=35, neck_bend=-12, neck_twist=25), nu)[0]["angles"]
    assert a["neck_flexion"] == pytest.approx(35, abs=0.01)
    assert a["neck_side_bend"] == pytest.approx(-12, abs=0.01)
    assert a["neck_twist"] == pytest.approx(25, abs=0.01)


@pytest.mark.parametrize("nu", [0, 45, 90, 150])
def test_upper_arm_flexion_abduction_both_sides(nu):
    # left arm 90 deg forward, right arm 90 deg out to the side
    a = angles_of(pose(flex=30, arm_l=(90, 0), arm_r=(90, 90)), nu)[0]["angles"]
    assert a["left_upper_arm_elev"] == pytest.approx(90, abs=0.01)
    assert a["left_upper_arm_flexion"] == pytest.approx(90, abs=0.01)
    assert a["left_upper_arm_abduction"] == pytest.approx(0, abs=0.01)
    assert a["right_upper_arm_elev"] == pytest.approx(90, abs=0.01)
    assert a["right_upper_arm_flexion"] == pytest.approx(0, abs=0.01)
    assert a["right_upper_arm_abduction"] == pytest.approx(90, abs=0.01)


def test_upper_arm_is_relative_to_the_trunk_not_to_vertical():
    # trunk bent 60 deg with the arm hanging from it (elevation 0): the arm is NOT raised
    a = angles_of(pose(flex=60, arm_l=(0, 0), arm_r=(60, 0)), 90)[0]["angles"]
    assert a["left_upper_arm_elev"] == pytest.approx(0, abs=0.01)
    assert a["right_upper_arm_elev"] == pytest.approx(60, abs=0.01)
    assert a["right_upper_arm_signed"] == pytest.approx(60, abs=0.01)


def test_arm_behind_the_trunk_is_signed_negative_and_lateral_raise_positive():
    a = angles_of(pose(arm_l=(40, 180), arm_r=(40, 90)), 45)[0]["angles"]
    assert a["left_upper_arm_signed"] == pytest.approx(-40, abs=0.01)
    assert a["left_upper_arm_flexion"] == pytest.approx(-40, abs=0.01)
    assert a["right_upper_arm_signed"] == pytest.approx(40, abs=0.01)


@pytest.mark.parametrize("nu", [0, 90])
def test_shoulder_raise_elbow_knee(nu):
    a = angles_of(pose(tilt=12, elbow_l=70, elbow_r=150, knee_l=40, knee_r=5), nu)[0]["angles"]
    assert a["left_shoulder_raise"] == pytest.approx(12, abs=0.01)
    assert a["right_shoulder_raise"] == pytest.approx(-12, abs=0.01)
    assert a["left_elbow"] == pytest.approx(110, abs=0.01)  # flexion = 180 - interior (70)
    assert a["right_elbow"] == pytest.approx(30, abs=0.01)
    assert a["left_knee"] == pytest.approx(40, abs=0.01)
    assert a["right_knee"] == pytest.approx(5, abs=0.01)


def test_straight_wrist_reads_zero_and_is_never_confident():
    r = angles_of(pose(), 90)[0]
    assert r["angles"]["left_wrist"] == pytest.approx(0, abs=0.5) or r["angles"]["left_wrist"] < 20
    assert r["conf"]["left_wrist"] <= A.WRIST_CONF_CAP


def test_view_factors_sagittal_needs_side_twist_needs_side_lateral_needs_front():
    p = pose(flex=40, bend=10, twist=20)
    front, side = angles_of(p, 0)[0]["conf"], angles_of(p, 90)[0]["conf"]
    assert side["trunk_flexion"] > 0.95 and front["trunk_flexion"] < 0.5
    assert front["trunk_side_bend"] > 0.95 and side["trunk_side_bend"] < 0.5
    assert side["trunk_twist"] > 0.95 and front["trunk_twist"] < 0.2
    # the angle values themselves do not depend on the view; only the confidence does
    assert angles_of(p, 0)[0]["angles"]["trunk_flexion"] == pytest.approx(angles_of(p, 90)[0]["angles"]["trunk_flexion"])
    # elbow is a joint angle: view independent
    assert front["left_elbow"] == pytest.approx(side["left_elbow"])


def test_unknown_view_and_missing_joints_give_low_confidence_and_nan():
    p = pose(flex=20)
    p[A.L_ANK] = np.nan
    pts, conf, _ = A.landmarks_to_body(to_mediapipe(p, 60), np.ones(33))
    r = A.anatomical_angles(pts, conf)  # no view given
    assert np.isnan(r["angles"]["left_knee"]) and r["conf"]["left_knee"] == 0
    assert 0.5 < r["conf"]["trunk_flexion"] <= 0.6
    low = np.ones(33)
    low[A.L_ELBOW if hasattr(A, "L_ELBOW") else A.L_EL] = 0.0
    pts2, conf2, v2 = A.landmarks_to_body(to_mediapipe(p, 60), low)  # elbow below the visibility floor
    assert np.isnan(pts2[A.L_EL]).all()


def test_batch_and_single_frame_shapes():
    P = np.stack([pose(flex=f) for f in (0, 30, 60)])
    r = A.anatomical_angles(P, np.ones((3, 33)), 90.0)
    assert r["angles"]["trunk_flexion"] == pytest.approx([0, 30, 60], abs=0.01)
    s = A.anatomical_angles(P[1], np.ones(33), 90.0)
    assert isinstance(s["angles"]["trunk_flexion"], float) and s["angles"]["trunk_flexion"] == pytest.approx(30, abs=0.01)


def test_view_from_2d_agrees_with_the_world_heading():
    p = pose(flex=10)
    for nu in (0, 40, 70, 90):
        c = (rot([0, 1, 0], nu) @ p.T).T
        pts, conf, view3 = A.landmarks_to_body(c * np.array([1.0, -1.0, -1.0]), np.ones(33))
        img = np.stack([0.5 + c[:, 0], 0.5 - c[:, 1]], axis=-1)[None]  # orthographic, square
        v2 = A.view_from_2d(img, pts[None], 1.0)[0]
        assert v2 == pytest.approx(view3, abs=1.0)


# ---------------------------------------------------------------------------
# REBA on top: both sides, worse side, 3D adjustments
# ---------------------------------------------------------------------------
def landmarks_df(poses, nu):
    """Long landmark frame (landmarks.parquet schema) for a list of body poses seen at view nu."""
    rows = []
    for fi, p in enumerate(poses):
        w = to_mediapipe(p, nu)
        c = w * np.array([1.0, -1.0, -1.0])
        for lid in range(33):
            ok = np.isfinite(w[lid]).all()
            rows.append({
                "frame_idx": fi, "timestamp_s": fi / 25, "landmark_id": lid, "landmark_name": A_NAMES[lid],
                "img_x": 0.5 + c[lid, 0] / 2 if ok else np.nan, "img_y": 0.5 - c[lid, 1] / 2 if ok else np.nan,
                "img_z": 0.0, "img_visibility": 0.99 if ok else 0.0,
                "world_x": w[lid, 0], "world_y": w[lid, 1], "world_z": w[lid, 2], "world_visibility": 0.99 if ok else 0.0,
            })
    return pd.DataFrame(rows)


def _names():
    from ergocheck.pose import LANDMARK_NAMES
    return LANDMARK_NAMES


A_NAMES = _names()


def test_worse_side_is_scored_whichever_arm_is_loaded():
    base = dict(flex=10, elbow_l=90, elbow_r=90)
    for loaded, other in (("right", "left"), ("left", "right")):
        kw = dict(base, **{f"arm_{loaded[0]}": (110, 0)})
        s = score_all_frames(landmarks_df([pose(**kw)] * 3, 30), angles="3d")
        assert (s["side_used"] == loaded).all()
        assert (s[f"{loaded}_reba_final"] > s[f"{other}_reba_final"]).all()
        assert (s["reba_final"] == s[f"{loaded}_reba_final"]).all()


def test_backward_compatible_columns_and_new_columns():
    s = score_all_frames(landmarks_df([pose(flex=50, twist=10)] * 2, 90), angles="3d")
    for col in ("frame_idx", "reba_final", "risk_level", "risk_label", "neck_score", "trunk_score", "legs_score",
                "upper_arm_score", "lower_arm_score", "wrist_score", "table_a", "table_b", "score_a", "score_b",
                "side_used", "angle_trunk_deg", "angle_neck_deg", "angle_knee_deg", "angle_upper_arm_deg",
                "angle_lower_arm_deg", "angle_wrist_deg", "angles_not_measured", "angles_held"):
        assert col in s.columns, col
    for col in ("view_deg", "angle_trunk_twist_deg", "angle_left_upper_arm_deg", "angle_right_upper_arm_deg",
                "adj_trunk_twisted", "conf_trunk", "conf_trunk_twist", "left_reba_final", "right_reba_final"):
        assert col in s.columns, col
    assert not s.drop(columns=["angles_not_measured", "angles_held", "angles_low_conf"]).isna().any().any()
    assert s["angle_trunk_deg"].iloc[0] == pytest.approx(50, abs=0.1)
    assert s["trunk_score"].iloc[0] == 3  # 20-60 deg flexion


def test_trunk_twist_adds_a_point_only_when_the_view_can_see_it():
    p = pose(flex=10, twist=45)
    side = score_all_frames(landmarks_df([p] * 2, 90), angles="3d")
    front = score_all_frames(landmarks_df([p] * 2, 0), angles="3d")
    assert side["adj_trunk_twisted"].iloc[0] == 1 and side["trunk_score"].iloc[0] == 3  # 2 for flexion 10 + 1
    assert front["adj_trunk_twisted"].iloc[0] == 0 and front["trunk_score"].iloc[0] == 2  # not measurable: no guess


def test_side_bend_shoulder_raise_and_abduction_adjustments():
    s = score_all_frames(landmarks_df([pose(flex=5, bend=30, tilt=35, arm_l=(70, 90))] * 2, 0), angles="3d")
    r = s.iloc[0]
    assert r["adj_trunk_side_bent"] == 1
    assert r["adj_upper_arm_abducted"] == 1 and r["side_used"] == "left"
    assert r["adj_shoulder_raised"] == 1
    assert r["upper_arm_score"] == 3 + 1 + 1  # 45-90 deg, + abducted + raised
    # the same arm carried in front, trunk upright, no adjustments
    r2 = score_all_frames(landmarks_df([pose(arm_l=(70, 0))] * 2, 0), angles="3d").iloc[0]
    assert r2["adj_upper_arm_abducted"] == 0 and r2["adj_shoulder_raised"] == 0 and r2["upper_arm_score"] == 3


def test_neutral_standing_pose_scores_low_from_any_view():
    for nu in (0, 45, 90, 135):
        s = score_all_frames(landmarks_df([pose()] * 2, nu), angles="3d")
        assert s["reba_final"].max() <= 3


def test_hybrid_and_default_run_and_2d_path_is_unchanged():
    df = landmarks_df([pose(flex=30), pose(flex=40)], 60)
    for mode in ("hybrid", "3d", "2d"):
        s = score_all_frames(df, angles=mode)
        assert len(s) == 2 and {"reba_final", "side_used"} <= set(s.columns)
    assert "view_deg" not in score_all_frames(df, angles="2d").columns
    assert score_all_frames(df).shape == score_all_frames(df, angles="hybrid").shape
    with pytest.raises(ValueError):
        score_all_frames(df, angles="4d")


def test_inverted_skeleton_is_not_scored():
    s = score_all_frames(landmarks_df([pose(flex=170)] * 3, 90), angles="3d")
    assert s.empty


def pitched(p, nu, pitch):
    """As to_mediapipe, with the camera looking down by `pitch` deg (the world axes follow the camera)."""
    c = (rot([0, 1, 0], nu) @ p.T).T
    c = (rot([1, 0, 0], pitch) @ c.T).T
    return c * np.array([1.0, -1.0, -1.0])


def test_camera_pitch_is_removed_by_the_gravity_estimate():
    standing = [pose(flex=0, arm_l=(10 * (i % 3), 0)) for i in range(40)]  # straight legs
    bent = [pose(flex=40 + i % 5) for i in range(40)]
    world = np.stack([pitched(p, 70.0, 25.0) for p in standing + bent])
    vis = np.ones(world.shape[:2])
    g = A.estimate_gravity(world, vis)
    assert g is not None and np.degrees(np.arccos(g[1])) == pytest.approx(25.0, abs=0.5)
    # without it the pitched camera makes an upright trunk lean and the shoulders tilt; with it both are right
    raw = A.anatomical_angles(*A.landmarks_to_body(world, vis)[:2], 70.0)["angles"]
    fixed = A.anatomical_angles(*A.landmarks_to_body(world, vis, gravity=g)[:2], 70.0)["angles"]
    assert abs(raw["trunk_flexion"][0]) > 5
    assert fixed["trunk_flexion"][:40] == pytest.approx(0, abs=0.01)
    assert fixed["trunk_flexion"][40:] == pytest.approx([40 + i % 5 for i in range(40)], abs=0.01)


def test_gravity_is_not_guessed_when_legs_are_bent_or_few():
    squat = np.stack([to_mediapipe(pose(knee_l=70, knee_r=70), 60.0)] * 60)
    assert A.estimate_gravity(squat, np.ones(squat.shape[:2])) is None
    few = np.stack([to_mediapipe(pose(), 60.0)] * 5)
    assert A.estimate_gravity(few, np.ones(few.shape[:2])) is None


def test_view_is_measured_against_the_horizontal_camera_axis():
    p = pose()
    world = np.stack([pitched(p, 90.0, 25.0)] * 40)
    g = A.estimate_gravity(world, np.ones(world.shape[:2]))
    _, _, view = A.landmarks_to_body(world, np.ones(world.shape[:2]), gravity=g)
    assert view[0] == pytest.approx(90.0, abs=0.5)


def test_fit3d_paths_run_and_agree_with_the_world_path_on_a_clean_sequence():
    poses = [pose(flex=20 + 2 * i, arm_l=(30 + i, 0)) for i in range(30)]
    df = landmarks_df(poses, 70)
    base = score_all_frames(df, angles="3d")
    for mode in ("fit3d", "hybrid_fit"):
        s = score_all_frames(df, aspect=1.0, angles=mode)
        assert len(s) == len(base) and "view_deg" in s.columns
        assert abs(s["angle_trunk_deg"] - base["angle_trunk_deg"]).median() < 8
