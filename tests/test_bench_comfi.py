"""COMFI (second dataset, J0c): GT adapter on synthetic joint centres, ids/paths, suite plumbing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ergocheck.bench import comfi, suite


def _csv_frames(n=5, trunk_deg=0.0, elbow_bend=0.0):
    """Joint-centre and marker CSV frames (mm, z up) of a person standing at the origin facing +y.

    trunk_deg tilts the shoulder line forward about the hip line; elbow_bend bends the elbows (degrees).
    """
    right = np.array([1.0, 0.0, 0.0])
    fwd = np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    a = np.radians(trunk_deg)
    trunk_axis = np.cos(a) * up + np.sin(a) * fwd
    hip_c = np.array([0.0, 0.0, 950.0])
    sh_c = hip_c + 500.0 * trunk_axis
    pts = {
        "Right_Hip": hip_c + 90 * right, "Left_Hip": hip_c - 90 * right,
        "Right_Shoulder": sh_c + 180 * right, "Left_Shoulder": sh_c - 180 * right,
        "Neck": sh_c + 40 * trunk_axis,
    }
    down = -trunk_axis
    for s, sgn in (("Right", 1), ("Left", -1)):
        sh = pts[f"{s}_Shoulder"]
        el = sh + 300 * down
        b = np.radians(elbow_bend)
        wr = el + 250 * (np.cos(b) * down + np.sin(b) * fwd)
        pts[f"{s}_Elbow"], pts[f"{s}_Wrist"] = el, wr
        pts[f"{s}_Knee"] = pts[f"{s}_Hip"] - np.array([0, 0, 450.0])
        pts[f"{s}_Ankle"] = pts[f"{s}_Knee"] - np.array([0, 0, 450.0])
    jc = pd.DataFrame({f"{k}_{ax}[mm]": np.full(n, v[i]) for k, v in pts.items() for i, ax in enumerate("XYZ")})
    mk_pts = {m: sh_c + 40 * trunk_axis + np.array([0, 0, 150.0]) + off for m, off in
              zip(comfi.HEAD_MARKERS, [[0, 80, 0], [0, -80, 0], [-80, 0, 0], [80, 0, 0]])}
    mk_pts["C7"] = sh_c + 40 * trunk_axis
    for s in "LR":
        w = pts[("Left" if s == "L" else "Right") + "_Wrist"]
        # hand continues the forearm direction -> zero wrist bend
        el = pts[("Left" if s == "L" else "Right") + "_Elbow"]
        d = (w - el) / np.linalg.norm(w - el)
        mk_pts[f"{s}HM2"] = w + 80 * d + 10 * right
        mk_pts[f"{s}HM5"] = w + 80 * d - 10 * right
    mk = pd.DataFrame({f"{k}_{ax}[mm]": np.full(n, v[i]) for k, v in mk_pts.items() for i, ax in enumerate("XYZ")})
    return jc, mk


def test_trim_gt_units_and_time():
    jc, mk = _csv_frames(n=8)
    gt = comfi.trim_gt(jc, mk)
    assert len(gt) == 8
    assert gt["t"].iloc[1] == pytest.approx(1 / comfi.FPS)
    # mm -> m
    assert gt["pos_RightUpperLeg_z"].iloc[0] == pytest.approx(0.95, abs=1e-3)
    assert {"pos_Head_x", "pos_C7_z", "pos_LeftHandMC_y", "pos_RightHandMC_y"} <= set(gt.columns)


def test_trim_gt_rejects_length_mismatch():
    jc, mk = _csv_frames(n=5)
    with pytest.raises(ValueError):
        comfi.trim_gt(jc, mk.iloc[:4])


def test_upright_person_reads_zero():
    t = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames()))
    for col in ("trunk", "trunk_flexion", "right_upper_arm", "left_upper_arm", "right_lower_arm", "right_knee"):
        assert t[col].abs().max() < 1.0, col


@pytest.mark.parametrize("lean", [20.0, 45.0, 90.0])
def test_trunk_flexion_is_forward_positive(lean):
    t = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames(trunk_deg=lean)))
    assert t["trunk_flexion"].iloc[0] == pytest.approx(lean, abs=0.5)
    # a backward lean is negative flexion but the pipeline-comparable `trunk` is unsigned
    t2 = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames(trunk_deg=-lean)))
    assert t2["trunk_flexion"].iloc[0] == pytest.approx(-lean, abs=0.5)
    assert t2["trunk"].iloc[0] == pytest.approx(lean, abs=0.5)


def test_elbow_flexion_and_hanging_arm():
    t = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames(elbow_bend=60.0)))
    assert t["right_lower_arm"].iloc[0] == pytest.approx(60.0, abs=0.5)
    assert t["right_upper_arm"].iloc[0] == pytest.approx(0.0, abs=0.5)  # still hanging at the side
    assert t["right_wrist"].iloc[0] == pytest.approx(0.0, abs=2.0)  # hand continues the forearm


def test_knee_flexion():
    jc, mk = _csv_frames()
    # move the right ankle forward so the shank is bent 90 deg against the thigh
    jc["Right_Ankle_Y[mm]"] = jc["Right_Knee_Y[mm]"] + 450.0
    jc["Right_Ankle_Z[mm]"] = jc["Right_Knee_Z[mm]"]
    t = comfi.gt_frame_table(comfi.trim_gt(jc, mk))
    assert t["right_knee"].iloc[0] == pytest.approx(90.0, abs=0.5)
    assert t["left_knee"].iloc[0] == pytest.approx(0.0, abs=0.5)


def test_neck_forward_head_is_positive():
    jc, mk = _csv_frames()
    for m in comfi.HEAD_MARKERS:  # push the head forward of the C7 -> trunk axis
        mk[f"{m}_Y[mm]"] += 100.0
        mk[f"{m}_Z[mm]"] -= 60.0
    t = comfi.gt_frame_table(comfi.trim_gt(jc, mk))
    assert t["neck"].iloc[0] > 20.0
    assert t["neck_flexion"].iloc[0] == t["neck"].iloc[0]


def test_heading_follows_facing_direction():
    t = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames()))
    assert t["heading_deg"].iloc[0] == pytest.approx(90.0, abs=0.5)  # facing +y


def test_gt_table_matches_andy_schema():
    from ergocheck.bench.clip import JOINTS, SIDED
    t = comfi.gt_frame_table(comfi.trim_gt(*_csv_frames()))
    for j in JOINTS:
        if j in SIDED:
            assert f"left_{j}" in t.columns and f"right_{j}" in t.columns
        else:
            assert j in t.columns
    for col in ("trunk_twist", "trunk_side_bend_isb", "left_upper_arm_abduction_isb", "heading_deg", "sh_c_z"):
        assert col in t.columns


def test_ids_paths_and_subset():
    root = Path("/d")
    assert comfi.clip_id("1118", "Lifting", "cam0") == "1118_Lifting.cam0"
    assert comfi.video_path(root, "1118", "Lifting", "cam4").name == "1118_Lifting.cam4.mp4"
    assert comfi.gt_path(root, "1118", "Lifting").name == "1118_Lifting.gt.parquet"
    assert comfi.cam_index("cam4") == 4
    assert len(comfi.SUBSETS["ext2"]) == len(comfi.EXT2_PARTICIPANTS) * len(comfi.EXT2_TASKS)
    assert all(p in comfi.VIDEO_ZIP for p in comfi.EXT2_PARTICIPANTS)


def test_ext2_suite_selection():
    assert suite.resolve_subset("ext2", "quick") == "ext2"
    assert suite.clip_suite("ext2") == "ext2"
    assert suite.clip_suite("heldout") == "heldout"
    assert suite.clip_suite("full") == "tuning"
    assert "comfi" in suite.EXTERNAL_DATASETS and "comfi" not in suite.DATASETS


def test_load_clip_slices_gt_by_frame(tmp_path, monkeypatch):
    """GT row i of the aligned mocap belongs to video frame i; a window starts at row start_s * 40."""
    cv2 = pytest.importorskip("cv2")
    root = tmp_path
    (root / "raw").mkdir()
    (root / "processed").mkdir()
    n = 120
    jc, mk = _csv_frames(n=n)
    jc["Right_Elbow_Y[mm]"] = np.arange(n, dtype=float)  # marks the row index in the elbow position
    comfi.trim_gt(jc, mk).to_parquet(comfi.gt_path(root, "9", "Lifting"), index=False)
    vp = comfi.video_path(root, "9", "Lifting", "cam0")
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), comfi.FPS, (64, 48))
    for _ in range(n):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    clip = comfi.load_clip("9", "Lifting", "cam0", root)
    assert len(clip.gt) == n and clip.dataset == "comfi" and clip.fps == pytest.approx(comfi.FPS)
    # shifting the offset by one second moves 40 rows; outside the mocap range is NaN
    shifted = comfi.load_clip("9", "Lifting", "cam0", root, offset_s=1.0)
    assert np.isnan(shifted.gt["trunk"].iloc[-1])
    assert np.isfinite(shifted.gt["trunk"].iloc[0])
