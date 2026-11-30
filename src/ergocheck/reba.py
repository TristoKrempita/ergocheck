"""REBA (Rapid Entire Body Assessment) scoring engine.

Implements the full REBA methodology from Hignett & McAtamney (2000).
Computes per-frame REBA scores from joint angles derived from pose landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class RiskLevel(IntEnum):
    NEGLIGIBLE = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    VERY_HIGH = 5


@dataclass
class RebaScores:
    """Breakdown of a single REBA assessment."""

    neck: int
    trunk: int
    legs: int
    upper_arm: int
    lower_arm: int
    wrist: int
    table_a: int
    table_b: int
    score_a: int
    score_b: int
    table_c: int
    activity: int
    final: int

    @property
    def risk_level(self) -> RiskLevel:
        if self.final <= 1:
            return RiskLevel.NEGLIGIBLE
        if self.final <= 3:
            return RiskLevel.LOW
        if self.final <= 7:
            return RiskLevel.MEDIUM
        if self.final <= 10:
            return RiskLevel.HIGH
        return RiskLevel.VERY_HIGH

    @property
    def risk_label(self) -> str:
        return self.risk_level.name.replace("_", " ").title()

    @property
    def action(self) -> str:
        actions = {
            RiskLevel.NEGLIGIBLE: "None necessary",
            RiskLevel.LOW: "Change may be needed",
            RiskLevel.MEDIUM: "Further investigate, change soon",
            RiskLevel.HIGH: "Investigate and implement change",
            RiskLevel.VERY_HIGH: "Implement change immediately",
        }
        return actions[self.risk_level]


# --- Lookup Tables (from Hignett & McAtamney 2000) ---

TABLE_A = np.array([
    # Neck=1: Trunk 1-5, Legs 1-4
    [[1, 2, 3, 4],
     [2, 3, 4, 5],
     [2, 4, 5, 6],
     [3, 5, 6, 7],
     [4, 6, 7, 8]],
    # Neck=2
    [[1, 2, 3, 4],
     [3, 4, 5, 6],
     [4, 5, 6, 7],
     [5, 6, 7, 8],
     [6, 7, 8, 9]],
    # Neck=3
    [[3, 3, 5, 6],
     [4, 5, 6, 7],
     [5, 6, 7, 8],
     [6, 7, 8, 9],
     [7, 8, 9, 9]],
], dtype=np.int8)

TABLE_B = np.array([
    # Upper Arm=1: Lower Arm 1-2, Wrist 1-3
    [[1, 2, 2], [1, 2, 3]],
    # Upper Arm=2
    [[1, 2, 3], [2, 3, 4]],
    # Upper Arm=3
    [[3, 4, 5], [4, 5, 5]],
    # Upper Arm=4
    [[4, 5, 5], [5, 6, 7]],
    # Upper Arm=5
    [[6, 7, 8], [7, 8, 8]],
    # Upper Arm=6
    [[7, 8, 8], [8, 9, 9]],
], dtype=np.int8)

TABLE_C = np.array([
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
], dtype=np.int8)


# --- Segment scoring functions ---

def score_neck(flexion_deg: float, is_twisted: bool = False, is_side_bent: bool = False) -> int:
    # A value exactly on a cut-point takes the higher score (same rule as the platform's Go/TS engines)
    score = 2 if flexion_deg < 0 or flexion_deg >= 20 else 1
    if is_twisted:
        score += 1
    if is_side_bent:
        score += 1
    return score


def score_trunk(flexion_deg: float, is_twisted: bool = False, is_side_bent: bool = False) -> int:
    # Exactly on a cut-point takes the higher score; +-1 deg of upright is score 1
    if abs(flexion_deg) < 1:
        score = 1
    elif flexion_deg <= -20 or 20 <= flexion_deg < 60:
        score = 3
    elif flexion_deg >= 60:
        score = 4
    else:
        score = 2
    if is_twisted:
        score += 1
    if is_side_bent:
        score += 1
    return score


def score_legs(bilateral: bool = True, knee_flexion_deg: float = 0) -> int:
    score = 1 if bilateral else 2
    if 30 <= knee_flexion_deg < 60:
        score += 1
    elif knee_flexion_deg >= 60:
        score += 2
    return score


def score_upper_arm(
    flexion_deg: float,
    is_abducted: bool = False,
    is_shoulder_raised: bool = False,
    is_supported: bool = False,
) -> int:
    if flexion_deg >= 90:
        score = 4
    elif flexion_deg >= 45:
        score = 3
    elif flexion_deg >= 20 or flexion_deg <= -20:
        score = 2
    else:
        score = 1
    if is_shoulder_raised:
        score += 1
    if is_abducted:
        score += 1
    if is_supported:
        score -= 1
    return max(1, score)


def score_lower_arm(flexion_deg: float) -> int:
    # Elbow flexion strictly between the cut-points scores 1; exactly 60 or 100 takes the higher score
    if 60 < flexion_deg < 100:
        return 1
    return 2


def score_wrist(flexion_deg: float, is_deviated: bool = False) -> int:
    if abs(flexion_deg) < 15:
        score = 1
    else:
        score = 2
    if is_deviated:
        score += 1
    return score


def load_force_score(load_kg: float, is_shock: bool = False) -> int:
    if load_kg < 5:
        score = 0
    elif load_kg <= 10:
        score = 1
    else:
        score = 2
    if is_shock:
        score += 1
    return score


def coupling_score(quality: str = "good") -> int:
    return {"good": 0, "fair": 1, "poor": 2, "unacceptable": 3}.get(quality.lower(), 0)


def activity_score(is_static: bool = False, is_repetitive: bool = False, is_rapid_change: bool = False) -> int:
    return int(is_static) + int(is_repetitive) + int(is_rapid_change)


def compute_reba(
    neck_deg: float,
    trunk_deg: float,
    knee_deg: float,
    upper_arm_deg: float,
    lower_arm_deg: float,
    wrist_deg: float,
    *,
    neck_twisted: bool = False,
    neck_side_bent: bool = False,
    trunk_twisted: bool = False,
    trunk_side_bent: bool = False,
    bilateral: bool = True,
    upper_arm_abducted: bool = False,
    shoulder_raised: bool = False,
    arm_supported: bool = False,
    wrist_deviated: bool = False,
    load_kg: float = 0.0,
    load_shock: bool = False,
    grip: str = "good",
    static_posture: bool = False,
    repetitive: bool = False,
    rapid_change: bool = False,
) -> RebaScores:
    """Compute a full REBA score from joint angles and modifiers."""

    neck = score_neck(neck_deg, neck_twisted, neck_side_bent)
    trunk = score_trunk(trunk_deg, trunk_twisted, trunk_side_bent)
    legs = score_legs(bilateral, knee_deg)
    upper_arm = score_upper_arm(upper_arm_deg, upper_arm_abducted, shoulder_raised, arm_supported)
    lower_arm = score_lower_arm(lower_arm_deg)
    wrist = score_wrist(wrist_deg, wrist_deviated)

    # Clamp to table bounds
    neck_idx = min(neck, 3) - 1
    trunk_idx = min(trunk, 5) - 1
    legs_idx = min(legs, 4) - 1
    ua_idx = min(upper_arm, 6) - 1
    la_idx = min(lower_arm, 2) - 1
    wrist_idx = min(wrist, 3) - 1

    table_a = int(TABLE_A[neck_idx, trunk_idx, legs_idx])
    table_b = int(TABLE_B[ua_idx, la_idx, wrist_idx])

    score_a = table_a + load_force_score(load_kg, load_shock)
    score_b = table_b + coupling_score(grip)

    a_idx = min(score_a, 12) - 1
    b_idx = min(score_b, 12) - 1
    table_c = int(TABLE_C[a_idx, b_idx])

    act = activity_score(static_posture, repetitive, rapid_change)
    final = table_c + act

    return RebaScores(
        neck=neck,
        trunk=trunk,
        legs=legs,
        upper_arm=upper_arm,
        lower_arm=lower_arm,
        wrist=wrist,
        table_a=table_a,
        table_b=table_b,
        score_a=score_a,
        score_b=score_b,
        table_c=table_c,
        activity=act,
        final=final,
    )
