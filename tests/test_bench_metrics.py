"""Benchmark metric functions: known-answer tests."""

import numpy as np
import pandas as pd
import pytest

from ergocheck.bench import metrics as M


def test_angle_stats_constant_bias():
    gt = np.linspace(0, 90, 100)
    s = M.angle_stats(gt + 4.0, gt)
    assert s["n"] == 100
    assert s["mae"] == pytest.approx(4.0)
    assert s["rmse"] == pytest.approx(4.0)
    assert s["bias"] == pytest.approx(4.0)
    assert s["sd"] == pytest.approx(0.0, abs=1e-9)
    assert s["loa_lo"] == pytest.approx(4.0) and s["loa_hi"] == pytest.approx(4.0)
    assert s["w5"] == 1.0 and s["w10"] == 1.0
    assert s["r"] == pytest.approx(1.0)


def test_angle_stats_within_thresholds_and_sign():
    gt = np.zeros(4)
    pred = np.array([-3.0, 7.0, -12.0, 20.0])
    s = M.angle_stats(pred, gt)
    assert s["bias"] == pytest.approx(3.0)  # pred - gt
    assert s["w5"] == 0.25 and s["w10"] == 0.5 and s["w15"] == 0.75
    assert s["mae"] == pytest.approx(10.5)
    assert s["rmse"] == pytest.approx(np.sqrt((9 + 49 + 144 + 400) / 4))


def test_bland_altman_limits():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 80, 5000)
    pred = gt + rng.normal(2.0, 5.0, 5000)
    s = M.angle_stats(pred, gt)
    assert s["bias"] == pytest.approx(2.0, abs=0.3)
    assert s["loa_hi"] - s["loa_lo"] == pytest.approx(2 * 1.96 * 5.0, rel=0.05)


def test_coverage_counts_missing_pred():
    gt = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([10.0, np.nan, 30.0, np.nan])
    s = M.angle_stats(pred, gt)
    assert s["n"] == 2 and s["coverage"] == 0.5
    # GT missing frames do not count against coverage
    s2 = M.angle_stats(pred, np.array([10.0, np.nan, 30.0, 40.0]))
    assert s2["coverage"] == pytest.approx(2 / 3)


def test_empty_is_nan_not_crash():
    s = M.angle_stats([np.nan], [1.0])
    assert s["n"] == 0 and np.isnan(s["mae"])
    assert np.isnan(M.peak_error([], [])["peak_q_err"])


def test_peak_error_uses_percentile_and_max():
    gt = np.concatenate([np.zeros(98), [50.0, 60.0]])
    pred = gt - 10.0
    e = M.peak_error(pred, gt)
    assert e["peak_max_err"] == pytest.approx(-10.0)
    assert e["peak_q_err"] < 0


def test_time_above_threshold():
    gt = np.array([10, 25, 30, 5.0])
    pred = np.array([10, 15, 30, 5.0])
    t = M.time_above_error(pred, gt, M.JOINT_FLAG["trunk"])  # > 20 deg
    assert t["frac_gt"] == 0.5 and t["frac_pred"] == 0.25
    assert t["frac_err"] == pytest.approx(-0.25)
    assert t["band_agree"] == 0.75


def test_lower_arm_flag_is_outside_60_100():
    f = M.JOINT_FLAG["lower_arm"]
    assert list(f(np.array([50.0, 60.0, 100.0, 101.0]))) == [True, False, False, True]


def test_weighted_kappa_perfect_and_chance():
    a = np.array([1, 2, 3, 4, 5, 1, 2, 3])
    assert M.weighted_kappa(a, a, labels=[1, 2, 3, 4, 5]) == pytest.approx(1.0)
    # known linear-weighted kappa for a small table
    x = [1, 1, 2, 2, 3, 3]
    y = [1, 2, 2, 3, 3, 3]
    k = M.weighted_kappa(x, y, labels=[1, 2, 3], weights="linear")
    assert 0.5 < k < 1.0
    # systematic disagreement gives negative kappa
    assert M.weighted_kappa([1, 2, 1, 2], [2, 1, 2, 1], labels=[1, 2]) < 0


def test_weighted_kappa_matches_manual():
    # 2 raters, 3 classes, hand computed
    a = [0, 0, 1, 1, 2, 2, 2, 0]
    b = [0, 1, 1, 2, 2, 2, 1, 0]
    n = len(a)
    obs = np.zeros((3, 3))
    for x, y in zip(a, b):
        obs[x, y] += 1
    obs /= n
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.abs(np.subtract.outer(np.arange(3), np.arange(3))) / 2
    want = 1 - (w * obs).sum() / (w * exp).sum()
    assert M.weighted_kappa(a, b, labels=[0, 1, 2]) == pytest.approx(want)


def test_reba_level_bands():
    lv = M.reba_level([1, 2, 3, 4, 7, 8, 10, 11, 12])
    assert list(lv) == [1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_reba_agreement():
    gt = np.array([3, 4, 8, 11.0])
    pred = np.array([3, 5, 8, 9.0])
    r = M.reba_agreement(pred, gt, M.reba_level(pred), M.reba_level(gt))
    assert r["score_exact"] == 0.5 and r["score_within1"] == 0.75
    assert r["score_bias"] == pytest.approx(-0.25)
    assert 0 < r["kappa_lin"] <= 1


def test_stratified_by_bins():
    df = pd.DataFrame({"pred": [1.0, 2.0, 10.0, 12.0], "gt": [1.0, 1.0, 0.0, 0.0], "view": [10, 20, 70, 80]})
    s = M.stratified(df, "view", bins=[0, 45, 90], labels=["lo", "hi"])
    assert s["lo"]["mae"] == pytest.approx(0.5) and s["hi"]["mae"] == pytest.approx(11.0)


def _lm(world_elbow):
    """Minimal landmark table: side 'left', world coords per frame for 6 landmarks."""
    rows = []
    n = len(world_elbow)
    base = {"shoulder": (0, -0.4, 0), "elbow": None, "wrist": (0, 0.0, 0), "hip": (0, 0, 0),
            "knee": (0, 0.45, 0), "ankle": (0, 0.9, 0)}
    for f in range(n):
        for part, xyz in base.items():
            xyz = world_elbow[f] if part == "elbow" else xyz
            rows.append({"frame_idx": f, "landmark_name": f"left_{part}",
                         "world_x": xyz[0], "world_y": xyz[1], "world_z": xyz[2]})
    return pd.DataFrame(rows)


def test_glitch_metrics_detects_spike_and_ignores_smooth():
    smooth = [(0.0, -0.2, 0.0)] * 60
    g0 = M.glitch_metrics(_lm(smooth), "left", 30.0)
    assert g0["glitch_frames"] == 0
    spiky = list(smooth)
    spiky[30] = (0.9, -0.9, 0.0)  # teleports 1 m in one frame (30 m/s)
    g1 = M.glitch_metrics(_lm(spiky), "left", 30.0)
    assert g1["glitch_frames"] >= 2 and g1["events"] >= 1


def test_jitter_metrics():
    flat = np.full(50, 30.0)
    assert M.jitter_metrics(flat, 30)["jerk"] == pytest.approx(0.0)
    jumpy = flat.copy()
    jumpy[25] = 90.0
    j = M.jitter_metrics(jumpy, 30)
    assert j["jerk"] > 0 and j["jump_rate"] == pytest.approx(2 / 49)
