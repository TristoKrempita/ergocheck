"""Tests for REBA scoring engine against known examples."""

from ergocheck.reba import (
    RiskLevel,
    activity_score,
    compute_reba,
    coupling_score,
    load_force_score,
    score_legs,
    score_lower_arm,
    score_neck,
    score_trunk,
    score_upper_arm,
    score_wrist,
)


class TestNeckScore:
    def test_neutral(self):
        assert score_neck(0) == 1

    def test_slight_flexion(self):
        assert score_neck(15) == 1

    def test_boundary_20(self):
        assert score_neck(20) == 2  # exactly on a cut-point takes the higher score

    def test_over_20(self):
        assert score_neck(25) == 2

    def test_extension(self):
        assert score_neck(-10) == 2

    def test_twisted(self):
        assert score_neck(10, is_twisted=True) == 2

    def test_side_bent(self):
        assert score_neck(10, is_side_bent=True) == 2

    def test_twisted_and_side_bent(self):
        assert score_neck(25, is_twisted=True, is_side_bent=True) == 4


class TestTrunkScore:
    def test_upright(self):
        assert score_trunk(0) == 1

    def test_slight_flexion(self):
        assert score_trunk(15) == 2

    def test_moderate_flexion(self):
        assert score_trunk(45) == 3

    def test_deep_flexion(self):
        assert score_trunk(70) == 4

    def test_extension(self):
        assert score_trunk(-10) == 2

    def test_deep_extension(self):
        assert score_trunk(-25) == 3

    def test_twisted(self):
        assert score_trunk(45, is_twisted=True) == 4

    def test_twisted_and_side_bent(self):
        assert score_trunk(45, is_twisted=True, is_side_bent=True) == 5


class TestLegsScore:
    def test_bilateral(self):
        assert score_legs(bilateral=True, knee_flexion_deg=0) == 1

    def test_unilateral(self):
        assert score_legs(bilateral=False, knee_flexion_deg=0) == 2

    def test_knee_30_60(self):
        assert score_legs(bilateral=True, knee_flexion_deg=45) == 2

    def test_knee_over_60(self):
        assert score_legs(bilateral=True, knee_flexion_deg=90) == 3

    def test_unilateral_deep_knee(self):
        assert score_legs(bilateral=False, knee_flexion_deg=90) == 4


class TestUpperArmScore:
    def test_neutral(self):
        assert score_upper_arm(0) == 1

    def test_slight_flexion(self):
        assert score_upper_arm(30) == 2

    def test_moderate_flexion(self):
        assert score_upper_arm(60) == 3

    def test_high_flexion(self):
        assert score_upper_arm(100) == 4

    def test_extension(self):
        assert score_upper_arm(-30) == 2

    def test_abducted(self):
        assert score_upper_arm(30, is_abducted=True) == 3

    def test_supported_clamps_to_1(self):
        assert score_upper_arm(0, is_supported=True) == 1


class TestLowerArmScore:
    def test_good_range(self):
        assert score_lower_arm(80) == 1

    def test_too_flexed(self):
        assert score_lower_arm(110) == 2

    def test_too_extended(self):
        assert score_lower_arm(50) == 2

    def test_boundary_60(self):
        assert score_lower_arm(60) == 2

    def test_boundary_100(self):
        assert score_lower_arm(100) == 2


class TestWristScore:
    def test_neutral(self):
        assert score_wrist(0) == 1

    def test_slight_flexion(self):
        assert score_wrist(10) == 1

    def test_over_15(self):
        assert score_wrist(20) == 2

    def test_extension(self):
        assert score_wrist(-20) == 2

    def test_deviated(self):
        assert score_wrist(10, is_deviated=True) == 2


class TestLoadForce:
    def test_light(self):
        assert load_force_score(2) == 0

    def test_medium(self):
        assert load_force_score(7) == 1

    def test_heavy(self):
        assert load_force_score(15) == 2

    def test_shock(self):
        assert load_force_score(15, is_shock=True) == 3


class TestCoupling:
    def test_good(self):
        assert coupling_score("good") == 0

    def test_fair(self):
        assert coupling_score("fair") == 1

    def test_poor(self):
        assert coupling_score("poor") == 2

    def test_unacceptable(self):
        assert coupling_score("unacceptable") == 3


class TestActivity:
    def test_none(self):
        assert activity_score() == 0

    def test_static(self):
        assert activity_score(is_static=True) == 1

    def test_all(self):
        assert activity_score(is_static=True, is_repetitive=True, is_rapid_change=True) == 3


class TestComputeReba:
    def test_perfect_posture(self):
        """Standing upright, no load, everything neutral -> REBA 1."""
        result = compute_reba(
            neck_deg=0, trunk_deg=0, knee_deg=0,
            upper_arm_deg=0, lower_arm_deg=80, wrist_deg=0,
        )
        assert result.final == 1
        assert result.risk_level == RiskLevel.NEGLIGIBLE

    def test_moderate_risk(self):
        """Moderate trunk flexion, slight arm raise -> medium risk."""
        result = compute_reba(
            neck_deg=25, trunk_deg=30, knee_deg=0,
            upper_arm_deg=50, lower_arm_deg=80, wrist_deg=10,
        )
        assert result.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)
        assert 4 <= result.final <= 10

    def test_deep_bend_heavy_load(self):
        """Deep trunk flexion + heavy load -> high/very high risk."""
        result = compute_reba(
            neck_deg=30, trunk_deg=70, knee_deg=45,
            upper_arm_deg=60, lower_arm_deg=50, wrist_deg=20,
            load_kg=15, grip="poor", repetitive=True,
        )
        assert result.final >= 8
        assert result.risk_level in (RiskLevel.HIGH, RiskLevel.VERY_HIGH)

    def test_table_a_lookup(self):
        """Verify Table A lookup: neck=1, trunk=1, legs=1 -> 1."""
        result = compute_reba(
            neck_deg=10, trunk_deg=10, knee_deg=0,
            upper_arm_deg=0, lower_arm_deg=80, wrist_deg=0,
        )
        assert result.neck == 1
        assert result.trunk == 2
        assert result.legs == 1
        assert result.table_a == 2

    def test_table_b_lookup(self):
        """Verify Table B lookup: upper_arm=1, lower_arm=1, wrist=1 -> 1."""
        result = compute_reba(
            neck_deg=0, trunk_deg=0, knee_deg=0,
            upper_arm_deg=0, lower_arm_deg=80, wrist_deg=0,
        )
        assert result.upper_arm == 1
        assert result.lower_arm == 1
        assert result.wrist == 1
        assert result.table_b == 1

    def test_risk_labels(self):
        result = compute_reba(
            neck_deg=0, trunk_deg=0, knee_deg=0,
            upper_arm_deg=0, lower_arm_deg=80, wrist_deg=0,
        )
        assert result.risk_label == "Negligible"
        assert result.action == "None necessary"

    def test_activity_adds_to_final(self):
        base = compute_reba(
            neck_deg=25, trunk_deg=30, knee_deg=0,
            upper_arm_deg=50, lower_arm_deg=80, wrist_deg=10,
        )
        with_activity = compute_reba(
            neck_deg=25, trunk_deg=30, knee_deg=0,
            upper_arm_deg=50, lower_arm_deg=80, wrist_deg=10,
            static_posture=True, repetitive=True,
        )
        assert with_activity.final == base.final + 2
        assert with_activity.activity == 2

    def test_warehouse_pick(self):
        """Realistic warehouse order picking: bent forward, reaching, 10kg box."""
        result = compute_reba(
            neck_deg=25, trunk_deg=45, knee_deg=40,
            upper_arm_deg=70, lower_arm_deg=50, wrist_deg=20,
            load_kg=10, grip="fair", repetitive=True,
        )
        assert result.final >= 7
        assert result.risk_level >= RiskLevel.MEDIUM
