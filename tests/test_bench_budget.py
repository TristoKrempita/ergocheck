"""REBA error budget (bench/budget.py): substitution arithmetic on a hand-made table."""

import numpy as np
import pandas as pd

from ergocheck import reba as R
from ergocheck.bench import budget as B


def _kw(**over):
    base = {"neck_deg": 10.0, "trunk_deg": 10.0, "knee_deg": 0.0, "upper_arm_deg": 10.0, "lower_arm_deg": 80.0,
            "wrist_deg": 5.0, "trunk_twisted": False, "trunk_side_bent": False, "upper_arm_abducted": False,
            "shoulder_raised": False, "neck_twisted": False, "neck_side_bent": False}
    base.update(over)
    return {s: dict(base) for s in B.SIDES}


def _df(pairs):
    return pd.DataFrame({"clip": "c", "frame": range(len(pairs)), "eng": [e for e, _ in pairs],
                         "gt": [g for _, g in pairs], "reba_final": [B._worse(e) for e, _ in pairs],
                         "side_used": "left", "view": 45.0})


def test_substituting_the_only_wrong_component_restores_agreement():
    pairs = [(_kw(trunk_deg=10.0 + 30 * (i % 2)), _kw(trunk_deg=45.0 if i % 2 else 10.0)) for i in range(40)]
    pairs += [(_kw(trunk_deg=30.0 + (i % 3) * 20), _kw(trunk_deg=10.0 + 20 * (i % 4))) for i in range(40)]
    out = B.budget(_df(pairs))
    assert out["check_engine_final_matches"] == 1.0
    assert out["all angles"]["score_exact"] == 1.0
    assert out["trunk"]["score_exact"] == 1.0
    assert out["only trunk"]["score_exact"] == out["baseline"]["score_exact"]
    assert out["neck"]["score_exact"] == out["baseline"]["score_exact"]  # neck was not the problem


def test_upright_tolerance_changes_both_sides_and_restores():
    strict = R.score_trunk(3.0)
    with B.upright_tolerance(5.0):
        assert R.score_trunk(3.0) == 1
        assert R.score_trunk(6.0) == 2
        assert R.score_trunk(25.0) == 3
    assert R.score_trunk(3.0) == strict == 2


def test_gt_side_inputs_adjustments():
    g = pd.Series({"neck": 5.0, "trunk": 30.0, "trunk_twist": 25.0, "trunk_side_bend_isb": 5.0,
                   "left_upper_arm": 60.0, "left_knee": -3.0, "left_lower_arm": 90.0, "left_wrist": 4.0,
                   "left_upper_arm_abduction_isb": 40.0})
    k = B.gt_side_inputs(g, "left")
    assert k["trunk_twisted"] and not k["trunk_side_bent"] and k["upper_arm_abducted"]
    assert k["knee_deg"] == 0.0 and not k["shoulder_raised"]
