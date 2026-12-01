"""Tests for the 3D kinematic body fitter on synthetic sequences with a known skeleton + camera."""

from __future__ import annotations

import numpy as np
import pytest

from ergocheck import fit3d as F

ASPECT = 16 / 9
FOCAL = FOCAL_REL = 0.60 * np.sqrt(1 + ASPECT ** 2)
CFG = F.FitConfig(cam_pitch_deg=0.0)


def _skeleton():
    sk = F.Skeleton()
    sk.lengths = {k: v * 1.08 for k, v in sk.lengths.items()}  # a taller person than the prior
    sk.scale = 1.08
    return sk


def _params(T, flex=None, yaw=0.5, elbow=0.6, shoulder=0.4):
    P = np.zeros((T, F.N_P))
    P[:, F.P_T] = [0.1, 0.1, 4.0]
    P[:, F.P_YAW] = yaw
    flex = np.linspace(0.05, 1.0, T) if flex is None else flex
    P[:, F.P_TRUNK.start] = flex
    P[:, F.P_NECK.start] = 0.2
    for side in "LR":
        o = F.P_ARM[side]
        P[:, o] = shoulder * np.sin(np.linspace(0, 3, T))  # swing the arms
        P[:, o + 3] = elbow
        o = F.P_LEG[side]
        P[:, o + 3] = 0.15
    return P


def _data(P, sk, pix_noise=0.0, world_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pts, _ = F.forward_kinematics(P, sk)
    pts = pts[:, :33]
    uv = F.project(pts, FOCAL, ASPECT)
    uv = uv + rng.normal(0, pix_noise, uv.shape)
    T = len(P)
    img = np.concatenate([uv, np.ones((T, 33, 1))], axis=-1)
    hip = 0.5 * (pts[:, F.L_HIP] + pts[:, F.R_HIP])
    world = pts - hip[:, None] + rng.normal(0, world_noise, pts.shape)
    return img, world, np.ones((T, 33)), pts


def _true_body(P, sk):
    pts, _ = F.forward_kinematics(P, sk)
    return F._body_frame_points(pts)[:, :33]


def test_contract_shape_and_axes():
    sk = _skeleton()
    P = _params(12)
    img, world, wv, _ = _data(P, sk)
    pts, conf = F.fit_sequence((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    assert pts.shape == (12, 33, 3) and conf.shape == (12, 33)
    assert np.all((conf >= 0) & (conf <= 1))
    # y up: shoulders above hips; x to the subject's left; z forward: nose in front of the ears
    assert np.all(pts[:, F.L_SH, 1] > pts[:, F.L_HIP, 1] + 0.2)
    assert np.all(pts[:, F.L_SH, 0] > pts[:, F.R_SH, 0])
    assert np.all(pts[:, F.L_HIP, 0] > pts[:, F.R_HIP, 0])
    assert np.all(pts[:, F.NOSE, 2] > 0.5 * (pts[:, F.L_EAR, 2] + pts[:, F.R_EAR, 2]))
    # origin at the mid-hip
    mid = 0.5 * (pts[:, F.L_HIP] + pts[:, F.R_HIP])
    assert np.allclose(mid, 0, atol=1e-6)
    # forward lean: the shoulders move forward of the hips as the trunk flexes
    assert pts[-1, F.L_SH, 2] > pts[0, F.L_SH, 2] + 0.15


def test_recovers_bone_lengths_and_angles_with_noise():
    sk = _skeleton()
    T = 40
    P = _params(T)
    img, world, wv, _ = _data(P, sk, pix_noise=0.002, world_noise=0.015, seed=1)
    res = F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    for k in ("upper_arm", "forearm", "thigh", "shank", "trunk"):
        assert res.skeleton[k] == pytest.approx(sk[k], rel=0.06), k
    truth = F.angles_from_points(F.body_to_zup(_true_body(P, sk)))
    got = F.angles_from_points(F.body_to_zup(res.points3d))
    for name in ("trunk_flexion", "left_lower_arm", "right_lower_arm", "left_upper_arm"):
        err = np.nanmean(np.abs(got[name] - truth[name]))
        assert err < 6.0, (name, err)
    # bone lengths are constant by construction
    d = np.linalg.norm(res.points3d[:, F.L_SH] - res.points3d[:, F.L_EL], axis=-1)
    assert np.nanstd(d) < 1e-6


def test_dropped_joints_are_nan_never_invented():
    sk = _skeleton()
    P = _params(20)
    img, world, wv, _ = _data(P, sk, pix_noise=0.001, world_noise=0.01)
    img[5:12, [F.L_KNEE, F.L_ANK, F.L_HEEL, F.L_FOOT], 2] = 0.0  # left lower leg lost
    wv[5:12, [F.L_KNEE, F.L_ANK, F.L_HEEL, F.L_FOOT]] = 0.0
    pts, conf = F.fit_sequence((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    assert np.all(np.isnan(pts[5:12, F.L_ANK])) and np.all(conf[5:12, F.L_ANK] == 0)
    assert np.all(np.isfinite(pts[5:12, F.L_SH]))  # the rest is still reported
    assert np.all(np.isfinite(pts[:5, F.L_ANK]))


def test_too_few_joints_gives_unknown_frame():
    sk = _skeleton()
    P = _params(10)
    img, world, wv, _ = _data(P, sk)
    img[4, :, 2] = 0.0
    img[4, [F.L_SH], 2] = 1.0
    pts, conf = F.fit_sequence((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    assert np.all(np.isnan(pts[4])) and np.all(conf[4] == 0)
    assert np.all(np.isfinite(pts[3, F.L_SH])) and np.all(np.isfinite(pts[5, F.L_SH]))


def test_two_frame_outlier_is_rejected():
    sk = _skeleton()
    T = 40
    P = _params(T)
    img, world, wv, true = _data(P, sk, pix_noise=0.001, world_noise=0.01, seed=2)
    img[20:22, F.L_WR, 0] += 0.25  # detector throws the wrist across the image for 2 frames
    world[20:22, F.L_WR] += [0.3, -0.2, 0.2]
    res = F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    body = _true_body(P, sk)
    err = np.linalg.norm(res.points3d[:, F.L_WR] - body[:, F.L_WR], axis=-1)
    assert np.nanmax(err[19:23]) < 0.12  # the raw outlier is 0.5 m off
    assert np.nanmean(err) < 0.06


def test_joint_limits_enforced():
    sk = _skeleton()
    T = 12
    P = _params(T, elbow=0.4)
    # data consistent with a hyperextended elbow and a hyperextended knee
    Pe = P.copy()
    Pe[:, F.P_ARM["L"] + 3] = -0.7
    Pe[:, F.P_LEG["R"] + 3] = -0.5
    Pe[:, F.P_ARM["L"]] = 0.0
    img, world, wv, _ = _data(Pe, sk)
    res = F.fit_sequence_full((img, world, wv), aspect=ASPECT, fps=25,
                              cfg=F.FitConfig(cam_pitch_deg=0.0, smooth=False))
    assert np.all(res.raw_params[:, F.P_ARM["L"] + 3] >= -1e-9)
    assert np.all(res.raw_params[:, F.P_LEG["R"] + 3] >= -1e-9)
    ok = np.isfinite(res.raw_params).all(axis=1)
    assert np.all(res.raw_params[ok] >= F.LOWER - 1e-9) and np.all(res.raw_params[ok] <= F.UPPER + 1e-9)
    ang = F.angles_from_points(F.body_to_zup(res.points3d))
    assert np.nanmin(ang["right_knee"]) > -1.0  # no hyperextension in the output either
    assert np.nanmin(ang["left_lower_arm"]) > 0.0 and np.nanmax(ang["left_lower_arm"]) <= 180.0


def test_upside_down_trunk_is_unknown():
    sk = _skeleton()
    P = _params(8, flex=np.full(8, 0.1))
    img, world, wv, _ = _data(P, sk)
    # detector inversion: hips above shoulders in both the image and the world landmarks
    for arr in (img, world):
        for a, b in ((F.L_SH, F.L_HIP), (F.R_SH, F.R_HIP)):
            arr[:, [a, b]] = arr[:, [b, a]]
    pts, conf = F.fit_sequence((img, world, wv), aspect=ASPECT, fps=25, cfg=CFG)
    # never an upside-down trunk: either unknown, or at worst the plausible compromise
    core = pts[:, [F.L_SH, F.R_SH, F.L_HIP, F.R_HIP]]
    known = np.isfinite(core).all(axis=(1, 2))
    sh_y = pts[:, [F.L_SH, F.R_SH], 1].mean(axis=1)
    assert np.all(sh_y[known] > 0.0)  # hips are the origin; shoulders are above it


def test_rts_smoother_reduces_noise_and_bridges_gaps():
    rng = np.random.default_rng(0)
    t = np.arange(200)
    truth = np.sin(t / 15.0)[:, None]
    y = truth + rng.normal(0, 0.1, truth.shape)
    valid = np.ones(200, bool)
    valid[80:85] = False
    out = F.rts_smooth(y, valid, np.array([0.1]), np.array([5.0]), 1 / 25)
    assert np.abs(out - truth).mean() < np.abs(y - truth).mean() * 0.7
    assert np.abs(out[80:85] - truth[80:85]).max() < 0.15


def test_euler_roundtrip():
    for yaw, roll, pitch in [(0.4, -0.3, 0.9), (-2.0, 0.5, -0.4), (3.0, 0.0, 0.3)]:
        M = F._ry(np.array(yaw)) @ F._rz(np.array(roll)) @ F._rx(np.array(pitch))
        assert np.allclose(F._euler_from_matrix(M), (yaw, roll, pitch))


def test_skeleton_falls_back_to_priors():
    sk = F.estimate_skeleton(np.full((5, 33, 3), np.nan), np.zeros((5, 33)))
    assert sk["upper_arm"] == pytest.approx(F._FRAC["upper_arm"] * F.STATURE)
    assert sk.scale == 1.0


def test_long_table_roundtrip():
    pts = np.random.default_rng(0).normal(size=(3, 33, 3))
    conf = np.ones((3, 33))
    df = F.to_long_table(pts, conf)
    assert len(df) == 99 and set(df.columns) >= {"frame_idx", "landmark_id", "x", "y", "z", "conf"}


def test_pinned_real_clip_frames():
    """Regression pin on 36 real frames (warehouse lift): the fitted parameters, smoothed parameters and
    body-frame points must stay what the original (finite-difference, per-limb) implementation produced.
    Expected values come from that implementation; the tolerance only allows float rounding and solver
    noise (about 1e-6 rad was observed), far below the 0.05 deg an angle may move."""
    from pathlib import Path

    d = np.load(Path(__file__).parent / "fixtures" / "fit3d_pin.npz")
    data = tuple(d[k].astype(float) for k in ("img", "world", "wvis"))
    r = F.fit_sequence_full(data, aspect=float(d["aspect"]), fps=float(d["fps"]))
    rows = d["rows"]
    assert r.fitted.all()
    assert r.cam_pitch_deg == pytest.approx(float(d["pitch_deg"]), abs=1e-6)
    np.testing.assert_allclose(list(r.skeleton.lengths.values()), d["lengths"], atol=1e-9)
    tol = np.radians(0.01)
    np.testing.assert_allclose(r.raw_params[rows], d["raw"], atol=tol)
    np.testing.assert_allclose(r.params[rows], d["params"], atol=tol)
    np.testing.assert_allclose(r.points3d[rows], d["points3d"], atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(r.conf[rows], d["conf"], atol=1e-3)


def test_fk_and_jacobian_batch_consistent():
    """The fused residual + finite-difference Jacobian equals evaluating the residuals one row at a time."""
    sk = _skeleton()
    P = _params(1)[0]
    img, world, wv, _ = _data(_params(1), sk, pix_noise=0.001)
    uv, w, wdir, wd = F._frame_obs(img[0], world[0], wv[0], ASPECT)
    obs = F.FrameObs(uv=uv, w_img=w, wdir=wdir, w_dir=wd, prev=P * 0.9, Rcam=np.eye(3))
    prob = F._Problem(obs, sk, FOCAL)
    r0 = F.residuals(P, obs, sk, FOCAL)[0]
    np.testing.assert_allclose(prob.fun(P), r0, atol=1e-12)
    J = prob.jac(P)
    for i in (0, 5, 8, 15, 30, 37):
        x = P.copy()
        x[i] += 1e-6
        np.testing.assert_allclose(J[:, i], (F.residuals(x, obs, sk, FOCAL)[0] - r0) / 1e-6, atol=1e-6)
