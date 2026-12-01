"""Per-frame, per-joint angle uncertainty and the REBA range it implies (J4a).

Everything here is computed from the per-frame score table (`reba_scores.csv` columns) the 3D path already
writes, so it adds no new pass over the video and changes no existing output:

    sigma_j = s_j * (1 + a_j*view + b_j*(1-conf_j) + c_j*flag_j + d_j*jitter_j + e_j*held_j)

per joint j (trunk, neck, upper_arm, lower_arm, wrist, knee), in degrees, 1-sigma, where

  view    1 - view_deg/90: 1 for a frontal camera (flexion is hidden), 0 for a side view
  conf    the angle confidence (landmark visibility x fit residual x view factor, already in `conf_*`)
  flag    the J7 depth-ambiguity flag of the angle (arm bit 32 for upper arm / elbow / wrist, trunk bit 128)
  jitter  |angle - 9-frame running median| / 10 deg (temporal noise), capped at 3
  held    the frame is interpolated, or the angle was held / not measured (`angles_held`, `angles_not_measured`)

The coefficients are non-negative (so the mapping is monotone in every cue) and were fitted on the TUNING
suite only (`python -m ergocheck.bench.uncertainty fit`), then rescaled so that 68.3% of the tuning |error|
falls within one sigma; `k95` is the multiplier that gives 95% coverage on tuning. They live in
`uncertainty_calibration.json` next to this module. Validation on the held-out suites is in
research_notes/j4-uncertainty.md; the intervals do NOT reach their nominal coverage everywhere (see there).

The REBA range takes the interval [angle - z*sigma, angle + z*sigma] of every joint (z = 1 for the 68% range,
`k95_j` for the 95% range) and returns the lowest and highest REBA the interval allows, using the real REBA
cut-points (a score only changes where an angle crosses one) and the frame's own adjustments, load and grip.
REBA is monotone in every component score, so the extremes are reached by taking each component at its own
lowest / highest score within its interval. Only the scored side is ranged; the other side is not.

`uncertainty.json` (version 1, columnar; a list entry per frame of the run, in frame order):

    {"version": 1, "fps": 30.0, "frames_total": 703,
     "method": {"name": "j4a-v1", "calibration": "...", "sigma": "1-sigma deg", "intervals": {...}},
     "joints": ["trunk", ...],
     "frame_idx": [...],
     "sigma": {"trunk": [...], ...},          # deg, 1 decimal
     "k95": {"trunk": 2.1, ...},              # 95% interval = +-k95*sigma
     "reba_min": [...], "reba_max": [...],    # range over the 68% (1 sigma) intervals
     "reba_min95": [...], "reba_max95": [...],
     "level_stable": [...], "level_stable95": [...],   # 1 if the action level (risk band) cannot change
     "reba_p16": [...], "reba_p84": [...],    # central 68% of the REBA score if angle errors were independent N(0, sigma)
     "level_prob": [...],                     # P(action level == the reported one) under the same draw
     "summary": {"frames": n, "level_unstable_frac": ..., "level_unstable95_frac": ...,
                 "level_prob_mean": ..., "level_prob_below_0_8_frac": ...,
                 "mean_sigma": {"trunk": ...}, "mean_range_width": ...}}

`reba_min` / `reba_max` are a worst-case box (every joint at the end of its interval at once) and so are wide;
`reba_p16` / `reba_p84` / `level_prob` are the likelier spread. Rows of interpolated frames are present (sigma is
widened) but are excluded from the summary fractions.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck import ambiguity as AM
from ergocheck import reba as R
from ergocheck.reba import compute_reba

JOINTS = ("trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee")
COEF_KEYS = ("s", "a", "b", "c", "d", "e")
CAL_PATH = Path(__file__).with_name("uncertainty_calibration.json")
# Used when no calibration file exists (fresh checkout before `fit`): conservative round numbers, not a fit
DEFAULT_PARAMS = {
    "joints": {j: {"s": 8.0, "a": 0.5, "b": 0.5, "c": 0.5, "d": 0.2, "e": 0.5, "k95": 2.0} for j in JOINTS},
    "name": "default-uncalibrated",
}
JITTER_WINDOW = 9
JITTER_CAP = 3.0
SIGMA_MIN = 1.0  # deg: no angle is known better than this
SIGMA_MAX = 60.0
_ARM_FLAG_JOINTS = ("upper_arm", "lower_arm", "wrist")
_GRID_STEP = 0.5
_GRID = np.arange(-180.0, 180.0 + _GRID_STEP, _GRID_STEP)


def level_of(final: np.ndarray) -> np.ndarray:
    """Risk level 1..5 of REBA final score(s): <=1, 2-3, 4-7, 8-10, >=11 (same bands as RebaScores.risk_level)."""
    f = np.asarray(final, int)
    return np.where(f <= 1, 1, np.where(f <= 3, 2, np.where(f <= 7, 3, np.where(f <= 10, 4, 5))))


@lru_cache(maxsize=1)
def load_params() -> dict:
    if CAL_PATH.exists():
        return json.loads(CAL_PATH.read_text())
    return DEFAULT_PARAMS


# ---------------------------------------------------------------------------
# Features (one value per scored-table row)
# ---------------------------------------------------------------------------
def joint_features(scores: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per joint the five cues, each shape (n_rows,), from the per-frame score table (rows in frame order)."""
    n = len(scores)
    col = lambda name, default=0.0: (  # noqa: E731
        pd.to_numeric(scores[name], errors="coerce").fillna(default).to_numpy(float) if name in scores else np.full(n, default))
    view = col("view_deg", 45.0)
    fv = 1.0 - np.clip(view, 0.0, 90.0) / 90.0
    flags = col("ambiguity_flags").astype(int)
    interp = (scores["interpolated"].astype(bool).to_numpy() if "interpolated" in scores else np.zeros(n, bool))
    held = scores["angles_held"].fillna("") if "angles_held" in scores else pd.Series("", index=scores.index)
    notm = scores["angles_not_measured"].fillna("") if "angles_not_measured" in scores else pd.Series("", index=scores.index)
    out = {}
    for j in JOINTS:
        ang = col(f"angle_{j}_deg")
        med = pd.Series(ang).rolling(JITTER_WINDOW, center=True, min_periods=1).median().to_numpy()
        fj = np.clip(np.abs(ang - med) / 10.0, 0.0, JITTER_CAP)
        conf = np.clip(col(f"conf_{j}", 0.0), 0.0, 1.0)
        if j == "trunk":
            ff = ((flags & AM.FLAG_TRUNK) > 0).astype(float)
        elif j in _ARM_FLAG_JOINTS:
            ff = ((flags & AM.FLAG_ARM) > 0).astype(float)
        else:
            ff = np.zeros(n)
        key = j
        fh = (interp | held.str.split(",").apply(lambda x, k=key: k in x).to_numpy()).astype(float)
        if j != "neck":  # the neck is always "not measured" on the fit path: that is its base sigma, not a cue
            fh = np.maximum(fh, notm.str.split(",").apply(lambda x, k=key: k in x).to_numpy().astype(float))
        out[j] = {"view": fv, "unconf": 1.0 - conf, "flag": ff, "jitter": fj, "held": fh}
    return out


def sigma_from_features(feat: dict[str, np.ndarray], coef: dict) -> np.ndarray:
    s = coef["s"] * (1.0 + coef["a"] * feat["view"] + coef["b"] * feat["unconf"] + coef["c"] * feat["flag"]
                     + coef["d"] * feat["jitter"] + coef["e"] * feat["held"])
    return np.clip(s, SIGMA_MIN, SIGMA_MAX)


def sigmas(scores: pd.DataFrame, params: dict | None = None) -> dict[str, np.ndarray]:
    """1-sigma angle uncertainty (deg) per joint per row of the score table."""
    p = (params or load_params())["joints"]
    feats = joint_features(scores)
    return {j: sigma_from_features(feats[j], p[j]) for j in JOINTS}


# ---------------------------------------------------------------------------
# REBA range
# ---------------------------------------------------------------------------
def _base_table(fn) -> np.ndarray:
    return np.array([fn(float(a)) for a in _GRID], dtype=int)


_BASE = {
    "trunk": _base_table(lambda a: R.score_trunk(a)),
    "neck": _base_table(lambda a: R.score_neck(a)),
    "upper_arm": _base_table(lambda a: R.score_upper_arm(a)),
    "lower_arm": _base_table(lambda a: R.score_lower_arm(a)),
    "wrist": _base_table(lambda a: R.score_wrist(a)),
    "knee": _base_table(lambda a: R.score_legs(True, a)),
}
_BASE_FN = {
    "trunk": lambda a: R.score_trunk(a),
    "neck": lambda a: R.score_neck(a),
    "upper_arm": lambda a: R.score_upper_arm(a),
    "lower_arm": lambda a: R.score_lower_arm(a),
    "wrist": lambda a: R.score_wrist(a),
    "knee": lambda a: R.score_legs(True, a),
}


def _extreme_angles(j: str, lo: float, hi: float) -> tuple[float, float]:
    """An angle in [lo, hi] with the lowest and one with the highest base component score (cut-points respected:
    candidates are the interval ends and every grid point strictly inside)."""
    i0 = int(np.searchsorted(_GRID, lo, side="right"))
    i1 = int(np.searchsorted(_GRID, hi, side="left"))
    cand = np.concatenate(([lo], _GRID[i0:i1], [hi]))
    sc = np.concatenate(([_BASE_FN[j](lo)], _BASE[j][i0:i1], [_BASE_FN[j](hi)]))
    return float(cand[int(np.argmin(sc))]), float(cand[int(np.argmax(sc))])


def reba_range(scores: pd.DataFrame, sig: dict[str, np.ndarray], z: dict[str, float] | float = 1.0,
               load_kg: float = 0.0, grip: str = "good") -> tuple[np.ndarray, np.ndarray]:
    """Lowest / highest REBA final per row over the joint intervals angle +- z*sigma (scored side, the row's own
    adjustments, load and grip). Always contains the row's own reba_final."""
    n = len(scores)
    lo_out, hi_out = np.zeros(n, int), np.zeros(n, int)
    zz = {j: (z[j] if isinstance(z, dict) else float(z)) for j in JOINTS}
    ang = {j: pd.to_numeric(scores[f"angle_{j}_deg"], errors="coerce").to_numpy(float) for j in JOINTS}
    adj = {k: (scores[k].fillna(0).astype(int).to_numpy() if k in scores else np.zeros(n, int))
           for k in ("adj_trunk_twisted", "adj_trunk_side_bent", "adj_neck_twisted", "adj_neck_side_bent",
                     "adj_shoulder_raised", "adj_upper_arm_abducted")}
    own = scores["reba_final"].to_numpy(int)
    for i in range(n):
        lo_a, hi_a = {}, {}
        for j in JOINTS:
            a = ang[j][i]
            if not np.isfinite(a):
                lo_a[j] = hi_a[j] = 0.0
                continue
            w = zz[j] * sig[j][i]
            lo, hi = a - w, a + w
            if j in ("trunk", "knee"):  # stored as magnitude / flexion >= 0
                lo, hi = max(lo, 0.0), max(hi, 0.0)
            lo, hi = float(np.clip(lo, -179.0, 179.0)), float(np.clip(hi, -179.0, 179.0))
            lo_a[j], hi_a[j] = _extreme_angles(j, lo, hi)
        common = dict(
            neck_twisted=bool(adj["adj_neck_twisted"][i]), neck_side_bent=bool(adj["adj_neck_side_bent"][i]),
            trunk_twisted=bool(adj["adj_trunk_twisted"][i]), trunk_side_bent=bool(adj["adj_trunk_side_bent"][i]),
            shoulder_raised=bool(adj["adj_shoulder_raised"][i]), load_kg=load_kg, grip=grip)
        abd = bool(adj["adj_upper_arm_abducted"][i])
        r = []
        for pick in (0, 1):  # 0: lowest score of each component, 1: highest
            vals = {j: (lo_a if pick == 0 else hi_a)[j] for j in JOINTS}
            r.append(compute_reba(neck_deg=vals["neck"], trunk_deg=vals["trunk"], knee_deg=vals["knee"],
                                  upper_arm_deg=vals["upper_arm"], lower_arm_deg=vals["lower_arm"],
                                  wrist_deg=vals["wrist"],
                                  # abduction only counts with the arm raised past 20 deg (ergo3d)
                                  upper_arm_abducted=abd and abs(vals["upper_arm"]) > 20, **common).final)
        lo_out[i], hi_out[i] = min(r[0], own[i]), max(r[1], own[i])
    return lo_out, hi_out



# ---------------------------------------------------------------------------
# Monte Carlo REBA distribution (joint errors drawn independently, N(0, sigma))
# ---------------------------------------------------------------------------
def _rb(name: str) -> np.ndarray:
    return {"A": R.TABLE_A, "B": R.TABLE_B, "C": R.TABLE_C}[name].astype(int)


def reba_vec(neck, trunk, knee, ua, la, wr, adj: dict, load_kg: float = 0.0, grip: str = "good") -> np.ndarray:
    """compute_reba(...).final for arrays of angles (broadcast against the 0/1 adjustment arrays in `adj`);
    the scoring rules are those of reba.py (tested against it)."""
    tw, sb = adj["trunk_twisted"], adj["trunk_side_bent"]
    ntw, nsb = adj["neck_twisted"], adj["neck_side_bent"]
    s_neck = np.where((neck < 0) | (neck >= 20), 2, 1) + ntw + nsb
    s_trunk = np.where(np.abs(trunk) < 1, 1, np.where((trunk <= -20) | ((trunk >= 20) & (trunk < 60)), 3,
                                                       np.where(trunk >= 60, 4, 2))) + tw + sb
    s_legs = 1 + ((knee >= 30) & (knee < 60)) + 2 * (knee >= 60)
    base_ua = np.where(ua >= 90, 4, np.where(ua >= 45, 3, np.where((ua >= 20) | (ua <= -20), 2, 1)))
    s_ua = np.maximum(1, base_ua + adj["shoulder_raised"] + (adj["upper_arm_abducted"] & (np.abs(ua) > 20)))
    s_la = np.where((la > 60) & (la < 100), 1, 2)
    s_wr = np.where(np.abs(wr) < 15, 1, 2)
    ta = _rb("A")[np.minimum(s_neck, 3) - 1, np.minimum(s_trunk, 5) - 1, np.minimum(s_legs, 4) - 1]
    tb = _rb("B")[np.minimum(s_ua, 6) - 1, np.minimum(s_la, 2) - 1, np.minimum(s_wr, 3) - 1]
    sa = ta + R.load_force_score(load_kg)
    sbb = tb + R.coupling_score(grip)
    return _rb("C")[np.minimum(sa, 12) - 1, np.minimum(sbb, 12) - 1]


def _adjustments(scores: pd.DataFrame) -> dict:
    n = len(scores)
    g = lambda k: (scores[k].fillna(0).astype(int).to_numpy() if k in scores else np.zeros(n, int))  # noqa: E731
    return {"trunk_twisted": g("adj_trunk_twisted"), "trunk_side_bent": g("adj_trunk_side_bent"),
            "neck_twisted": g("adj_neck_twisted"), "neck_side_bent": g("adj_neck_side_bent"),
            "shoulder_raised": g("adj_shoulder_raised"), "upper_arm_abducted": g("adj_upper_arm_abducted").astype(bool)}


def reba_distribution(scores: pd.DataFrame, sig: dict[str, np.ndarray], load_kg: float = 0.0, grip: str = "good",
                      draws: int = 200, seed: int = 0) -> dict[str, np.ndarray]:
    """REBA under independent angle errors ~ N(0, sigma_j): 2.5 / 16 / 84 / 97.5 percentiles of the final score and
    the probability that the action level equals the one of the reported score. Independence and Gaussian tails are
    assumptions (errors are heavier tailed and correlated across joints); research_notes/j4-uncertainty.md checks
    the result against the ground truth."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    adj = {k: v[:, None] for k, v in _adjustments(scores).items()}
    cols = {}
    for j in JOINTS:
        a = pd.to_numeric(scores[f"angle_{j}_deg"], errors="coerce").fillna(0.0).to_numpy(float)[:, None]
        w = sig[j][:, None]
        z = rng.standard_normal((n, draws))
        v = a + w * z
        if j in ("trunk", "knee"):
            v = np.maximum(v, 0.0)
        cols[j] = np.clip(v, -179.0, 179.0)
    fin = reba_vec(cols["neck"], cols["trunk"], cols["knee"], cols["upper_arm"], cols["lower_arm"], cols["wrist"],
                   adj, load_kg, grip)
    own = scores["reba_final"].to_numpy(int)
    lvl = level_of(fin)
    return {
        "p2_5": np.percentile(fin, 2.5, axis=1), "p16": np.percentile(fin, 16, axis=1),
        "p84": np.percentile(fin, 84, axis=1), "p97_5": np.percentile(fin, 97.5, axis=1),
        "level_prob": (lvl == level_of(own)[:, None]).mean(axis=1),
    }

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def build(scores: pd.DataFrame, fps: float, frames_total: int, load_kg: float = 0.0, grip: str = "good",
          params: dict | None = None) -> dict:
    """The uncertainty.json document for one run (see the module docstring)."""
    p = params or load_params()
    sig = sigmas(scores, p)
    k95 = {j: float(p["joints"][j]["k95"]) for j in JOINTS}
    lo, hi = reba_range(scores, sig, 1.0, load_kg, grip)
    lo95, hi95 = reba_range(scores, sig, k95, load_kg, grip)
    st = (level_of(lo) == level_of(hi))
    st95 = (level_of(lo95) == level_of(hi95))
    mc = reba_distribution(scores, sig, load_kg, grip)
    interp = scores["interpolated"].astype(bool).to_numpy() if "interpolated" in scores else np.zeros(len(scores), bool)
    real = ~interp
    n_real = int(real.sum()) or 1
    return {
        "version": 1, "fps": float(fps), "frames_total": int(frames_total),
        "method": {
            "name": "j4a-v1", "calibration": p.get("name", "unknown"),
            "sigma": "1-sigma, degrees; 68% interval = angle +- sigma, 95% interval = angle +- k95*sigma",
            "reba_range": "min/max REBA over the per-joint intervals (cut-points respected), scored side only",
        },
        "joints": list(JOINTS),
        "frame_idx": [int(f) for f in scores["frame_idx"]],
        "sigma": {j: [round(float(v), 1) for v in sig[j]] for j in JOINTS},
        "k95": {j: round(k95[j], 2) for j in JOINTS},
        "reba_min": lo.tolist(), "reba_max": hi.tolist(),
        "reba_min95": lo95.tolist(), "reba_max95": hi95.tolist(),
        "level_stable": st.astype(int).tolist(), "level_stable95": st95.astype(int).tolist(),
        "reba_p16": [round(float(v)) for v in mc["p16"]], "reba_p84": [round(float(v)) for v in mc["p84"]],
        "level_prob": [round(float(v), 2) for v in mc["level_prob"]],
        "summary": {
            "frames": int(len(scores)), "frames_measured": int(real.sum()),
            "level_unstable_frac": round(float((~st & real).sum() / n_real), 4),
            "level_unstable95_frac": round(float((~st95 & real).sum() / n_real), 4),
            "mean_sigma": {j: round(float(sig[j][real].mean()) if real.any() else 0.0, 1) for j in JOINTS},
            "level_prob_mean": round(float(mc["level_prob"][real].mean()) if real.any() else 0.0, 3),
            "level_prob_below_0_8_frac": round(float((mc["level_prob"][real] < 0.8).sum() / n_real), 4),
            "mean_range_width": round(float((hi - lo)[real].mean()) if real.any() else 0.0, 2),
            "mean_range_width95": round(float((hi95 - lo95)[real].mean()) if real.any() else 0.0, 2),
        },
    }


def applicable(scores: pd.DataFrame) -> bool:
    """The uncertainty model needs the 3D-path columns (view, confidences, per-joint angles)."""
    need = {"view_deg", "conf_trunk", "ambiguity_flags", "adj_trunk_twisted", "reba_final"}
    return len(scores) > 0 and need <= set(scores.columns)


def write_json(doc: dict, path: Path) -> None:
    path.write_text(json.dumps(doc, separators=(",", ":")))
