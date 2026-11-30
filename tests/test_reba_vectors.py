"""The CLI's REBA scorer against the platform's shared vectors (Go internal/reba and web/src/lib/reba.ts).

tests/fixtures/reba_vectors.json is a copy of the platform's testdata/reba_vectors.json. Boundary rule: a value
exactly ON a cut-point takes the higher score (trunk keeps a +-1 deg upright window). Refresh the copy when the
platform's file changes so the engines cannot drift apart.
"""

import json
from pathlib import Path

import pytest

from ergocheck.reba import compute_reba

CASES = json.loads((Path(__file__).parent / "fixtures" / "reba_vectors.json").read_text(encoding="utf-8"))["cases"]


def _run(i):
    a, act = i["adjustments"], i["activity"]
    return compute_reba(
        neck_deg=i["neck_deg"], trunk_deg=i["trunk_deg"], knee_deg=i["knee_deg"],
        upper_arm_deg=i["upper_arm_deg"], lower_arm_deg=i["lower_arm_deg"], wrist_deg=i["wrist_deg"],
        neck_twisted=a["neck_twist"], neck_side_bent=a["neck_side_bend"],
        trunk_twisted=a["trunk_twist"], trunk_side_bent=a["trunk_side_bend"],
        bilateral=not a["leg_unilateral"], upper_arm_abducted=a["arm_abducted"],
        shoulder_raised=a["shoulder_raised"], arm_supported=a["arm_supported"],
        wrist_deviated=a["wrist_twist_or_deviation"],
        load_kg=i["load_kg"], load_shock=i["shock"], grip=i["coupling"],
        static_posture=act["static_1min"], repetitive=act["repeated_4pm"], rapid_change=act["rapid_change"],
    )


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_vector(case):
    r = _run(case["input"])
    got = {"table_a": r.table_a, "table_b": r.table_b, "score_a": r.score_a, "score_b": r.score_b,
           "table_c": r.table_c, "activity_score": r.activity, "final": r.final}
    for k, v in case["expect"].items():
        if k == "scores":
            for part, want in v.items():
                assert getattr(r, part) == want, f"{part}: {getattr(r, part)} != {want}"
        elif k in got:
            assert got[k] == v, f"{k}: {got[k]} != {v}"


def test_lower_arm_cut_points_take_the_higher_score():
    from ergocheck.reba import score_lower_arm

    assert [score_lower_arm(x) for x in (59.99, 60, 60.01, 99.99, 100, 100.01)] == [2, 2, 1, 1, 2, 2]
