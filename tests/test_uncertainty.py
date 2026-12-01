"""J4a: per-joint uncertainty and the REBA range."""

import json

import numpy as np
import pandas as pd

from ergocheck import reba as R
from ergocheck import uncertainty as U

ANG = {"trunk": 30.0, "neck": 21.0, "upper_arm": 50.0, "lower_arm": 80.0, "wrist": 5.0, "knee": 10.0}


def _scores(n=6, view=60.0, flags=0, conf=0.9, **over):
    rows = []
    for i in range(n):
        a = {**ANG, **over}
        r = R.compute_reba(neck_deg=a["neck"], trunk_deg=a["trunk"], knee_deg=a["knee"], upper_arm_deg=a["upper_arm"],
                           lower_arm_deg=a["lower_arm"], wrist_deg=a["wrist"])
        row = {"frame_idx": i, "reba_final": r.final, "view_deg": view, "ambiguity_flags": flags,
               **{f"angle_{j}_deg": v for j, v in a.items()}, **{f"conf_{j}": conf for j in U.JOINTS},
               **{k: 0 for k in ("adj_trunk_twisted", "adj_trunk_side_bent", "adj_neck_twisted", "adj_neck_side_bent",
                                 "adj_shoulder_raised", "adj_upper_arm_abducted")},
               "angles_held": "", "angles_not_measured": ""}
        rows.append(row)
    return pd.DataFrame(rows)


def test_reba_tables_monotone_in_component_scores():
    # the min/max-by-component shortcut relies on this
    for t in (R.TABLE_A, R.TABLE_B):
        for ax in range(t.ndim):
            assert (np.diff(t, axis=ax) >= 0).all()
    assert (np.diff(R.TABLE_C, axis=0) >= 0).all() and (np.diff(R.TABLE_C, axis=1) >= 0).all()


def test_sigma_monotone_in_every_cue():
    p = U.DEFAULT_PARAMS["joints"]["trunk"]
    base = {"view": np.zeros(1), "unconf": np.zeros(1), "flag": np.zeros(1), "jitter": np.zeros(1), "held": np.zeros(1)}
    s0 = U.sigma_from_features(base, p)[0]
    for k in base:
        f = {**base, k: np.ones(1)}
        assert U.sigma_from_features(f, p)[0] >= s0


def test_frontal_view_and_flags_widen_sigma():
    side, front = _scores(view=85.0), _scores(view=5.0)
    flagged = _scores(view=85.0, flags=32)
    ss, sf, sfl = U.sigmas(side), U.sigmas(front), U.sigmas(flagged)
    assert (sf["trunk"] > ss["trunk"]).all()
    assert (sfl["upper_arm"] > ss["upper_arm"]).all()
    assert (sfl["trunk"] == ss["trunk"]).all()  # arm flag does not widen the trunk


def test_range_contains_score_and_widens_with_z():
    sc = _scores()
    sig = U.sigmas(sc)
    lo1, hi1 = U.reba_range(sc, sig, 1.0)
    lo2, hi2 = U.reba_range(sc, sig, 2.0)
    own = sc["reba_final"].to_numpy()
    assert (lo1 <= own).all() and (own <= hi1).all()
    assert (lo2 <= lo1).all() and (hi2 >= hi1).all()


def test_zero_width_is_the_point_score_and_cut_points_are_respected():
    sc = _scores()
    tiny = {j: np.full(len(sc), 1e-6) for j in U.JOINTS}
    lo, hi = U.reba_range(sc, tiny)
    assert (lo == sc["reba_final"]).all() and (hi == sc["reba_final"]).all()
    # trunk 19 deg (score 2) with sigma 2: the upper end crosses the 20 deg cut-point (score 3)
    sc = _scores(trunk=19.0)
    sig = {j: np.full(len(sc), 1e-6) for j in U.JOINTS}
    sig["trunk"] = np.full(len(sc), 2.0)
    lo, hi = U.reba_range(sc, sig)
    base = sc["reba_final"].iloc[0]
    assert (lo == base).all()
    assert (hi == R.compute_reba(neck_deg=21, trunk_deg=21, knee_deg=10, upper_arm_deg=50, lower_arm_deg=80, wrist_deg=5).final).all()
    # 17 deg with sigma 2 does not reach the cut-point
    sc = _scores(trunk=17.0)
    sig["trunk"] = np.full(len(sc), 2.0)
    lo, hi = U.reba_range(sc, sig)
    assert (hi == lo).all()


def test_level_of_matches_risk_level():
    for f in range(1, 16):
        r = R.RebaScores(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, f)
        assert int(U.level_of(np.array([f]))[0]) == int(r.risk_level)


def test_build_schema_and_compact_json():
    sc = _scores(n=5)
    doc = U.build(sc, fps=30.0, frames_total=5)
    n = 5
    assert doc["version"] == 1 and doc["joints"] == list(U.JOINTS)
    for j in U.JOINTS:
        assert len(doc["sigma"][j]) == n and j in doc["k95"]
    for k in ("frame_idx", "reba_min", "reba_max", "reba_min95", "reba_max95", "level_stable", "level_stable95"):
        assert len(doc[k]) == n
    assert all(a <= b for a, b in zip(doc["reba_min"], doc["reba_max"]))
    assert all(a <= b for a, b in zip(doc["reba_min95"], doc["reba_min"]))
    assert 0.0 <= doc["summary"]["level_unstable_frac"] <= doc["summary"]["level_unstable95_frac"] <= 1.0
    json.dumps(doc)


def test_interpolated_frames_are_wider_and_not_counted():
    sc = _scores(n=4)
    sc["interpolated"] = [False, False, False, True]
    s = U.sigmas(sc, U.DEFAULT_PARAMS)
    assert s["trunk"][3] > s["trunk"][0]
    assert U.build(sc, 30.0, 4)["summary"]["frames_measured"] == 3


def test_applicable_needs_3d_columns():
    assert U.applicable(_scores())
    assert not U.applicable(_scores().drop(columns=["view_deg"]))
    assert not U.applicable(pd.DataFrame())


def test_reba_vec_matches_compute_reba():
    rng = np.random.default_rng(1)
    n = 400
    v = {"neck": rng.uniform(-30, 60, n), "trunk": rng.uniform(0, 110, n), "knee": rng.uniform(0, 90, n),
         "ua": rng.uniform(-60, 140, n), "la": rng.uniform(0, 160, n), "wr": rng.uniform(-50, 50, n)}
    adj = {k: rng.integers(0, 2, n) for k in ("trunk_twisted", "trunk_side_bent", "neck_twisted", "neck_side_bent",
                                               "shoulder_raised", "upper_arm_abducted")}
    adj["upper_arm_abducted"] = adj["upper_arm_abducted"].astype(bool)
    for load, grip in ((0.0, "good"), (12.0, "poor")):
        got = U.reba_vec(v["neck"], v["trunk"], v["knee"], v["ua"], v["la"], v["wr"], adj, load, grip)
        for i in range(n):
            exp = R.compute_reba(
                neck_deg=v["neck"][i], trunk_deg=v["trunk"][i], knee_deg=v["knee"][i], upper_arm_deg=v["ua"][i],
                lower_arm_deg=v["la"][i], wrist_deg=v["wr"][i], neck_twisted=bool(adj["neck_twisted"][i]),
                neck_side_bent=bool(adj["neck_side_bent"][i]), trunk_twisted=bool(adj["trunk_twisted"][i]),
                trunk_side_bent=bool(adj["trunk_side_bent"][i]),
                upper_arm_abducted=bool(adj["upper_arm_abducted"][i]) and abs(v["ua"][i]) > 20,
                shoulder_raised=bool(adj["shoulder_raised"][i]), load_kg=load, grip=grip).final
            assert got[i] == exp


def test_distribution_is_deterministic_and_consistent():
    sc = _scores(n=5)
    sig = U.sigmas(sc)
    a, b = U.reba_distribution(sc, sig), U.reba_distribution(sc, sig)
    assert (a["p16"] == b["p16"]).all()
    assert (a["p2_5"] <= a["p16"]).all() and (a["p16"] <= a["p84"]).all() and (a["p84"] <= a["p97_5"]).all()
    assert ((a["level_prob"] >= 0) & (a["level_prob"] <= 1)).all()
    tiny = {j: np.full(5, 1e-6) for j in U.JOINTS}
    assert (U.reba_distribution(sc, tiny)["level_prob"] == 1.0).all()
