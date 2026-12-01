"""J10: deep-bend handling (trunk continuity, flag plumbing)."""

from __future__ import annotations

import numpy as np

from ergocheck import ergo3d
from ergocheck import fit3d as F
from tests.test_fit3d import ASPECT, CFG, _data, _params, _skeleton


def test_trunk_continuity_keeps_ramps_and_rejects_jumps():
    ramp = np.array([20, 40, 60, 80, 95, 105, 115, 120, 110, 90, 60, 30], float)
    assert F.trunk_continuity(ramp, np.ones(12, bool), 100.0, 130.0, 25.0, 12).all()  # a bend ramping past 100 deg is a posture
    jump = np.array([20, 25, 30, 170, 172, 175, 120, 40], float)
    ok = F.trunk_continuity(jump, np.ones(8, bool), 100.0, 130.0, 25.0, 12)
    assert list(ok) == [True, True, True, False, False, False, False, True]  # an inversion flips in one step
    assert not F.trunk_continuity(np.array([90, 110, 125, 140.0]), np.ones(4, bool), 100.0, 130.0, 25.0, 12)[3]  # hard cap
    assert not F.trunk_continuity(np.array([90.0, np.nan]), np.ones(2, bool), 100.0, 130.0, 25.0, 12)[1]


def test_deep_bends_off_by_default_and_upright_fit_unchanged():
    assert F.FitConfig().deep_bends is False and ergo3d.TRUNK_MAX_DEEP_DEG > ergo3d.TRUNK_MAX_DEG
    sk = _skeleton()
    img, world, wv, _ = _data(_params(6, flex=np.full(6, 0.2)), sk)
    off = F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    on = F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25, cfg=F.FitConfig(cam_pitch_deg=0.0, deep_bends=True))
    assert off.deep_bends is False and on.deep_bends is True
    np.testing.assert_allclose(off.raw_params, on.raw_params, atol=1e-6)
