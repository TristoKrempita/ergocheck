"""Ground-truth geometry (Xsens definitions, synthetic skeleton, hand labels) and the end-to-end
synthetic benchmark: known 3D poses must give known angles, and a side view must read right."""

import numpy as np
import pytest

from ergocheck.bench import evaluate as E
from ergocheck.bench import handlabel, runner, suite, synthetic, xsens_gt


def test_interior_angle_right_angle():
    a, b, c = np.array([[1.0, 0, 0]]), np.array([[0.0, 0, 0]]), np.array([[0.0, 1, 0]])
    assert xsens_gt.interior_angle(a, b, c)[0] == pytest.approx(90.0)


@pytest.mark.parametrize("flex", [0, 20, 45, 80])
def test_trunk_flexion_recovered_from_skeleton(flex):
    pos = synthetic.skeleton(synthetic.Pose(trunk_flex=flex))
    g = synthetic.gt_from_skeleton(pos, 0.0)
    assert g["trunk_flexion"] == pytest.approx(flex, abs=1e-6)
    assert g["trunk_side_bend"] == pytest.approx(0.0, abs=1e-6)
    assert g["trunk_twist"] == pytest.approx(0.0, abs=1e-6)


def test_side_bend_and_twist_signs():
    g = synthetic.gt_from_skeleton(synthetic.skeleton(synthetic.Pose(trunk_side=15)), 0.0)
    assert g["trunk_side_bend"] == pytest.approx(15, abs=1e-6)  # positive = to the right
    g = synthetic.gt_from_skeleton(synthetic.skeleton(synthetic.Pose(trunk_twist=30)), 0.0)
    assert abs(g["trunk_twist"]) == pytest.approx(30, abs=1e-6)


def test_arm_and_leg_angles_recovered():
    p = synthetic.Pose(arm_elev=60, arm_az=0, elbow_bend=90, knee_flex=40, neck_flex=25)
    g = synthetic.gt_from_skeleton(synthetic.skeleton(p), 0.0)
    assert g["right_upper_arm"] == pytest.approx(60, abs=1e-6)
    assert g["right_upper_arm_flexion"] == pytest.approx(60, abs=1e-6)
    assert g["right_upper_arm_abduction"] == pytest.approx(0, abs=1e-6)
    assert g["right_lower_arm"] == pytest.approx(90, abs=1e-6)  # flexion = the bend (180 - interior)
    assert g["left_knee"] == pytest.approx(40, abs=1e-6)
    assert g["neck"] == pytest.approx(25, abs=1e-6)
    g = synthetic.gt_from_skeleton(synthetic.skeleton(synthetic.Pose(arm_elev=70, arm_az=90)), 0.0)
    assert g["left_upper_arm_abduction"] == pytest.approx(70, abs=1e-6)  # away from body, both sides
    assert g["right_upper_arm_abduction"] == pytest.approx(70, abs=1e-6)


def test_projection_is_pixel_proportional():
    """Side view: image trunk angle equals the 3D flexion (scale-free check of the camera model)."""
    from ergocheck.geometry import segment_angle_vs_vertical

    pos = synthetic.skeleton(synthetic.Pose(trunk_flex=40))
    pr = synthetic.project(pos, 90.0)
    sh = np.array(pr["RightUpperArm"][:2])
    hip = np.array(pr["RightUpperLeg"][:2])
    assert float(segment_angle_vs_vertical(sh, hip)) == pytest.approx(40, abs=2.0)


def test_xsens_gt_from_positions_matches_synthetic():
    pos = synthetic.skeleton(synthetic.Pose(trunk_flex=30, knee_flex=20))
    p3 = {k: np.asarray(v)[None] for k, v in pos.items() if k in xsens_gt.SEGMENTS}
    out = xsens_gt.ergonomic_angles(p3)
    assert out["trunk_flexion"][0] == pytest.approx(30, abs=1e-6)
    assert out["right_knee"][0] == pytest.approx(20, abs=1e-6)


def test_handlabel_angles_match_ergo_formula():
    # vertical trunk, arm pointing straight forward, forearm up: elbow 90 deg
    pts = {"shoulder": (0.5, 0.3), "hip": (0.5, 0.6), "elbow": (0.6, 0.3), "wrist": (0.6, 0.2)}
    a = handlabel.angles_from_points(pts, aspect=1.0)
    assert a["trunk"] == pytest.approx(0.0, abs=0.01)
    assert a["upper_arm"] == pytest.approx(90.0, abs=0.01)
    assert a["lower_arm"] == pytest.approx(90.0, abs=0.01)
    assert "knee" not in a and "neck" not in a


def test_handlabel_aspect_scaling():
    # normalised x counts 16/9 x more than y on a 16:9 frame
    a = handlabel.angles_from_points({"shoulder": (0.5, 0.3), "hip": (0.5, 0.6), "elbow": (0.5 + 0.1 / (16 / 9), 0.3)},
                                     aspect=16 / 9)
    assert a["upper_arm"] == pytest.approx(90.0, abs=0.01)


def test_synthetic_pipeline_side_view_is_accurate():
    """End to end: exact side-view landmarks -> scored trunk/knee within a degree of GT."""
    for sc in ("trunk_flex", "knee"):
        clip = synthetic.make_clip(sc, 90.0)
        run = runner.run_clip(clip, "savgol")
        pairs = E.build_pairs(run)
        t = E.joint_table(pairs)
        j = clip.joints[0]
        assert t[j]["coverage"] == pytest.approx(1.0)
        assert t[j]["mae"] < 1.5, (sc, t[j])


def test_synthetic_frontal_view_exposes_projection_error():
    """The benchmark must be able to fail: a frontal view cannot see forward trunk flexion."""
    clip = synthetic.make_clip("trunk_flex", 0.0)
    pairs = E.build_pairs(runner.run_clip(clip, "savgol"))
    assert E.joint_table(pairs)["trunk"]["mae"] > 15


def test_results_are_deterministic():
    a = suite.run_suite(["synthetic"], "quick", ["savgol"], name="a")
    b = suite.run_suite(["synthetic"], "quick", ["savgol"], name="a")
    for r in (a, b):
        r["meta"].pop("wall_s")
    assert suite.clean_nan(a) == suite.clean_nan(b)


def test_markdown_report_renders_and_compare_runs(tmp_path):
    from ergocheck.bench import report

    res = suite.run_suite(["synthetic"], "quick", ["savgol", "plausibility"], name="t")
    md = report.render_report(res)
    assert "Per-joint angle error" in md and "Trunk flexion" in md
    suite.write_results(res, tmp_path / "t")
    back = suite.load_results(tmp_path / "t")
    cmp_md = report.render_compare(back, back)
    assert "delta MAE" in cmp_md
    assert (tmp_path / "t" / "results.json").exists() and (tmp_path / "t" / "report.md").exists()


def test_glitch_clip_has_glitches_in_raw_landmarks():
    from ergocheck.bench import metrics as M

    clip = synthetic.make_clip("lift", 90.0, glitch=True)
    side = "left"
    assert M.glitch_metrics(clip.landmarks, side, 30.0)["glitch_frames"] > 0
    assert M.glitch_metrics(synthetic.make_clip("lift", 90.0).landmarks, side, 30.0)["glitch_frames"] == 0


def test_pipelines_do_not_mutate_raw_landmarks():
    clip = synthetic.make_clip("lift", 90.0, glitch=True)
    before = clip.landmarks.copy()
    for pl in ("savgol", "plausibility"):
        run = runner.run_clip(clip, pl)
        assert run.landmarks.equals(before), pl
        assert E.glitch_table(run)["raw_glitch_frames"] > 0
