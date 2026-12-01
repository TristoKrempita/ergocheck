"""Lifter-seeded retry (seeded_retry.py): prediction, verification, predicted fill, flags."""

import numpy as np
import pandas as pd
import pytest

from ergocheck import retry as R
from ergocheck import seeded_retry as SR
from tests.test_retry import ASPECT, skeleton

FPS = 10.0


def sequence(n=60, bad=(25, 26, 27)):
    img = np.stack([skeleton(cx=0.3 + 0.004 * t) for t in range(n)])
    world = np.zeros_like(img)
    world[..., 3] = 0.9
    ts = np.arange(n) / FPS
    badm = np.zeros(n, bool)
    badm[list(bad)] = True
    img[badm] = np.nan
    return img, world, ts, badm


def fake_lift(incl_by_frame):
    """Replace the lifter: inclination per frame from a dict (default 10 deg), constant sigma 10."""
    def lift(img, aspect):
        T = len(img)
        incl = np.array([incl_by_frame.get(t, 10.0) for t in range(T)], float)
        incl[~np.isfinite(img[:, 11, 0])] = np.nan
        return incl, np.full(T, 10.0)
    return lift


def cand(rot, t, shift=0.0):
    c = skeleton(cx=0.3 + 0.004 * t + shift)
    return rot, c, np.zeros_like(c)


def test_trunk_inclination_upright_and_bent():
    w = np.zeros((2, 33, 3))
    w[:, 11] = w[:, 12] = (0, -0.5, 0)  # shoulders above the hips (y down)
    w[1, 11] = w[1, 12] = (0.5, 0.0, 0)  # horizontal
    incl, sig = SR.trunk_inclination(w, np.ones((2, 33)))
    assert incl == pytest.approx([0, 90], abs=1e-6)
    assert sig == pytest.approx([15, 15])


def test_bracket_limits_to_max_gap():
    ts = np.arange(100) / 10.0
    gi = np.array([0, 1, 2, 80, 81])
    assert SR._bracket(gi, ts, 45) == (None, None)
    assert SR._bracket(gi, ts, 10) == (2, None)
    assert SR._bracket(gi, ts, 70) == (None, 80)


def test_consistent_candidate_verified_and_inconsistent_rejected(monkeypatch):
    img, world, ts, bad = sequence()
    monkeypatch.setattr(SR, "_lift", fake_lift({}))
    cands = {26: [cand(0, 26)]}
    chosen, st = SR.select(img, world, ts, bad, cands, ASPECT, torso_med=0.15)
    assert 26 in chosen and st.verified == 1 and st.rejected == 0
    # a candidate whose trunk is 90 deg while both edges say 10 deg is not consistent with the prediction
    monkeypatch.setattr(SR, "_lift", fake_lift({26: 90.0}))
    chosen, st = SR.select(img, world, ts, bad, cands, ASPECT, torso_med=0.15)
    assert not chosen and st.rejected == 1


def test_hip_far_from_prediction_is_rejected(monkeypatch):
    img, world, ts, bad = sequence()
    monkeypatch.setattr(SR, "_lift", fake_lift({}))
    chosen, st = SR.select(img, world, ts, bad, {26: [cand(0, 26, shift=0.4)]}, ASPECT, torso_med=0.15)
    assert not chosen and st.rejected == 1


def test_most_consistent_rotation_wins(monkeypatch):
    img, world, ts, bad = sequence()
    monkeypatch.setattr(SR, "_lift", lambda im, a: (np.where(np.isfinite(im[:, 11, 0]), 10.0, np.nan), np.full(len(im), 10.0)))
    cs = [cand(0, 26, shift=0.05), cand(180, 26, shift=0.0), cand(90, 26, shift=0.1)]
    chosen, _ = SR.select(img, world, ts, bad, cs and {26: cs}, ASPECT, torso_med=0.15)
    assert chosen[26][2] == 180


def test_no_good_frame_nearby_means_no_verification(monkeypatch):
    img, world, ts, bad = sequence(n=100, bad=range(10, 100))
    monkeypatch.setattr(SR, "_lift", fake_lift({}))
    chosen, st = SR.select(img, world, ts, bad, {80: [cand(0, 80)]}, ASPECT, torso_med=0.15)
    assert not chosen and st.no_prediction == 1


def test_predicted_fill_interpolates_short_bracketed_gaps_only():
    img, world, ts, bad = sequence(n=80, bad=(20, 21, 22, 60, 61))
    filled = np.zeros(80, bool)
    filled[61] = True
    rows, oi, ow = SR.predicted_fill(img, world, ts, bad, filled)
    assert rows == [20, 21, 22, 60]  # 61 already filled; gap 59..62 still bracketed by good frames
    mid = oi[1]
    assert mid[11, 0] == pytest.approx(0.5 * (img[19, 11, 0] + img[23, 11, 0]), abs=1e-3)
    assert (mid[:, 3] <= SR.PRED_VIS).all()
    # a gap longer than PRED_MAX_GAP_S gets nothing
    img2, world2, ts2, bad2 = sequence(n=80, bad=range(20, 50))
    assert SR.predicted_fill(img2, world2, ts2, bad2, np.zeros(80, bool))[0] == []


def test_mark_predicted_relabels_scores_and_is_noop_without_the_column():
    lm = pd.DataFrame({"frame_idx": [0, 0, 1, 1, 2, 2], "predicted": [False, False, True, True, False, False]})
    sc = pd.DataFrame({"frame_idx": [0, 1, 2], "interpolated": [False, False, False], "reba_final": [3, 4, 5]})
    out = SR.mark_predicted(sc, lm)
    assert out["predicted"].tolist() == [False, True, False]
    assert out["interpolated"].tolist() == [False, True, False]
    plain = SR.mark_predicted(sc, lm.drop(columns="predicted"))
    assert plain.equals(sc)


def test_flags_exist_on_the_cli():
    import inspect

    from ergocheck.cli import ergo

    p = inspect.signature(ergo).parameters
    assert p["pose_retry_seeded"].default is False and p["pose_predict"].default is False
