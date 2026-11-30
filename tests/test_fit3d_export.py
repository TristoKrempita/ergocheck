"""fit3d.npz writer: format and projection of the fitted body."""

from __future__ import annotations

import numpy as np

from ergocheck import fit3d as F
from ergocheck import fit3d_export as X
from tests.test_fit3d import ASPECT, CFG, _data, _params, _skeleton


def _fit(T=14, drop=()):
    sk = _skeleton()
    img, world, wv, _ = _data(_params(T), sk, pix_noise=0.002, world_noise=0.01)
    for t in drop:
        img[t, :, 2] = 0.0
        wv[t] = 0.0
    return img, F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)


def test_projection_lands_on_the_landmarks():
    img, fit = _fit()
    ex = X.fit_export_arrays(fit, ASPECT, 25.0)
    err = np.abs(ex["proj2d"] - img[:, ex["ids"], :2])
    assert ex["fitted"].all()
    assert np.nanmedian(err) < 0.01  # fraction of the image
    assert np.nanmax(err[:, [3, 4, 9, 10]]) < 0.03  # shoulders and hips


def test_format_and_unfitted_frames(tmp_path):
    _, fit = _fit(T=14, drop=(5,))
    ex = X.fit_export_arrays(fit, ASPECT, 25.0)
    T, J = 14, len(X.EXPORT_IDS)
    assert ex["pos3d"].shape == (T, J, 3) and ex["pos3d"].dtype == np.float32
    assert ex["proj2d"].shape == (T, J, 2) and ex["conf"].shape == (T, J)
    assert list(ex["names"][:2]) == ["nose", "left_ear"]
    assert ex["frame_idx"].tolist() == list(range(T))
    f = ex["fitted"]
    assert not f[5]  # no detection on that frame
    assert not np.isfinite(ex["pos3d"][~f]).any() and not np.isfinite(ex["proj2d"][~f]).any()
    assert np.isfinite(ex["pos3d"][f]).all() and np.isfinite(ex["proj2d"][f]).all()
    p = X.save_fit_export(fit, tmp_path / "fit3d.npz", ASPECT, 25.0)
    z = np.load(p, allow_pickle=False)
    assert int(z["version"]) == X.VERSION and float(z["aspect"]) == np.float32(ASPECT)
    assert z["pos3d"].shape == (T, J, 3)


def test_bone_lengths_constant_in_the_export():
    _, fit = _fit()
    ex = X.fit_export_arrays(fit, ASPECT)
    ids = list(ex["ids"])
    p = ex["pos3d"]
    for a, b in ((F.L_SH, F.L_EL), (F.L_EL, F.L_WR), (F.L_HIP, F.L_KNEE)):
        d = np.linalg.norm(p[:, ids.index(a)] - p[:, ids.index(b)], axis=1)
        assert d.std() / d.mean() < 0.01
