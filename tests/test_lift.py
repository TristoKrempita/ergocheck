"""Tests for the non-ML parts of the learned lifter (J6): mocap FK, cameras, projection, noise, features, numpy runtime."""

import numpy as np
import pytest

from ergocheck.lift import mocap as M
from ergocheck.lift import synth
from ergocheck.lift.features import N_FEAT, build_features
from ergocheck.lift.infer import Lifter, _conv

ASF = """:units
  length 0.45
:root
  order TX TY TZ RX RY RZ
:bonedata
  begin
    id 1
    name up
    direction 0 1 0
    length 10
    axis 0 0 0 XYZ
    dof rx ry rz
  end
  begin
    id 2
    name side
    direction 1 0 0
    length 5
    axis 0 0 0 XYZ
    dof rx ry rz
  end
:hierarchy
  begin
    root up
    up side
  end
"""


def _amc(rz_up=0.0):
    return f"#\n:FULLY-SPECIFIED\n:DEGREES\n1\nroot 0 0 0 0 0 0\nup 0 0 {rz_up}\nside 0 0 0\n"


def test_euler_batched_is_rotation():
    R = M.euler_xyz(np.array([0.3, 1.0]), np.array([-0.4, 0.2]), np.array([2.0, 0.0]))
    assert R.shape == (2, 3, 3)
    for r in R:
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(r), 1.0)
    # z rotation of 90 deg takes x to y
    assert np.allclose(M.euler_xyz(0, 0, np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_fk_chain_length_and_rotation():
    bones = M.parse_asf(ASF)
    fk = M.forward_kinematics(bones, M.parse_amc(_amc(0.0)))
    u = 10 * M.CMU_UNIT_M
    assert np.allclose(fk["up"][0], [0, u, 0])
    assert np.allclose(fk["side"][0], [5 * M.CMU_UNIT_M, u, 0])
    # rotating the first bone by +90 deg about z swings it from +y to -x, and the child follows it
    fk = M.forward_kinematics(bones, M.parse_amc(_amc(90.0)))
    assert np.allclose(fk["up"][0], [-u, 0, 0], atol=1e-9)
    assert np.allclose(fk["side"][0], [-u, 5 * M.CMU_UNIT_M, 0], atol=1e-9)


def test_resample_endpoints_and_length():
    j = np.zeros((121, M.NJ, 3))
    j[:, 0, 0] = np.linspace(0, 1, 121)
    r = M.resample(j, 120.0, 25.0)
    assert abs(len(r) - 25) <= 1
    assert np.isclose(r[0, 0, 0], 0.0) and np.all(np.diff(r[:, 0, 0]) > 0)


def _standing(T=60):
    j = np.zeros((T, M.NJ, 3))
    pos = {"l_hip": (0.1, 0.9, 0), "r_hip": (-0.1, 0.9, 0), "l_shoulder": (0.2, 1.4, 0), "r_shoulder": (-0.2, 1.4, 0),
           "l_elbow": (0.25, 1.15, 0.1), "r_elbow": (-0.25, 1.15, 0.1), "l_wrist": (0.25, 0.95, 0.25),
           "r_wrist": (-0.25, 0.95, 0.25), "l_knee": (0.1, 0.5, 0), "r_knee": (-0.1, 0.5, 0), "l_ankle": (0.1, 0.1, 0),
           "r_ankle": (-0.1, 0.1, 0), "nose": (0, 1.6, 0.1), "l_ear": (0.07, 1.62, 0), "r_ear": (-0.07, 1.62, 0)}
    for n, p in pos.items():
        j[:, M.J[n]] = p
    return j


def test_mirror_is_involution_and_swaps_sides():
    j = _standing(5)
    m = synth.mirror(j)
    assert np.allclose(synth.mirror(m), j)
    assert np.allclose(m[:, M.J["l_wrist"]], [-(-0.25), 0.95, 0.25])  # old right wrist, mirrored


def test_projection_and_camera_geometry():
    cam = synth.Camera(yaw=np.array([0.0]), pitch=np.array([0.0]), roll=np.array([0.0]), dist=np.array([4.0]),
                       height=np.array([1.0]), lateral=np.array([0.0]), vfov=np.array([60.0]), aspect=np.array([16 / 9]))
    j = _standing(3)[None]
    grav, pit = synth.to_camera(j, cam)
    assert np.allclose(grav, pit)  # no pitch/roll
    hip_c = 0.5 * (grav[0, 0, M.J["l_hip"]] + grav[0, 0, M.J["r_hip"]])
    assert np.isclose(hip_c[2], 4.0) and np.isclose(hip_c[0], 0.0)
    # y is down: the shoulders (0.5 m above the hips) are above them in the image
    assert grav[0, 0, M.J["l_shoulder"], 1] < hip_c[1]
    # yaw 0: the subject faces +z (away from the camera): its left (+x_world) is the image right? no, the
    # camera looks at its back, so the subject's left is on the image left (x_cam = -x_world)
    assert grav[0, 0, M.J["l_hip"], 0] < grav[0, 0, M.J["r_hip"], 0]
    uv = synth.project(pit, cam)
    f = 0.5 / np.tan(np.deg2rad(30))
    assert np.isclose(uv[0, 0, M.J["l_hip"], 0], f * grav[0, 0, M.J["l_hip"], 0] / grav[0, 0, M.J["l_hip"], 2])
    # a pitched camera moves the same points but leaves the gravity-aligned target untouched
    cam.pitch = np.array([20.0])
    grav2, pit2 = synth.to_camera(j, cam)
    assert np.allclose(grav, grav2) and not np.allclose(pit, pit2)
    assert np.allclose(np.linalg.norm(pit2, axis=-1), np.linalg.norm(pit, axis=-1))  # pure rotation


def test_yaw_rotates_about_vertical():
    cam = synth.sample_cameras(np.random.default_rng(0), 2)
    cam.yaw = np.array([0.0, 90.0])
    cam.pitch[:] = 0
    cam.roll[:] = 0
    cam.height[:] = 1.5
    cam.dist[:] = 4.0
    cam.lateral[:] = 0
    j = np.repeat(_standing(2)[None], 2, 0)
    grav, _ = synth.to_camera(j, cam)
    # heights (y) are identical, hip-line direction in the ground plane turned by 90 deg
    assert np.allclose(grav[0, 0, :, 1], grav[1, 0, :, 1])
    h0 = grav[0, 0, M.J["l_hip"]] - grav[0, 0, M.J["r_hip"]]
    h1 = grav[1, 0, M.J["l_hip"]] - grav[1, 0, M.J["r_hip"]]
    assert abs(abs(h0[0]) - 0.2) < 1e-9 and abs(h1[0]) < 1e-9 and abs(abs(h1[2]) - 0.2) < 1e-9


def test_noise_model_statistics():
    rng = np.random.default_rng(1)
    B, T = 64, 120
    cam = synth.sample_cameras(rng, B)
    j = np.repeat(_standing(T)[None], B, 0)
    _, pit = synth.to_camera(j, cam)
    uv = synth.project(pit, cam)
    torso2d = np.full(B, 0.25)
    nuv, vis = synth.NoiseModel().apply(uv, torso2d, rng)
    assert nuv.shape == uv.shape and vis.shape == (B, T, M.NJ)
    assert np.isfinite(nuv).all() and vis.min() >= 0 and vis.max() <= 1
    err = np.linalg.norm(nuv - uv, axis=-1)
    assert 0.0 < np.median(err) < 0.05  # sub-torso jitter in the typical case
    low = (vis < 0.5).mean()
    assert 0.02 < low < 0.7  # dropouts happen, but not everywhere


def test_batch_from_synthetic_mocap():
    j = _standing(200)
    ms = synth.MocapSet(j.astype(np.float32), np.array([0]), np.array([200]), np.array([1]))
    b = synth.make_batch(ms, np.random.default_rng(2), 4, 60)
    assert b["uv"].shape == (4, 60, M.NJ, 2) and b["target"].shape == (4, 60, M.NJ, 3)
    # target is root-relative: the mid-hip is the origin, in torso units (torso here 0.5 m)
    hip = 0.5 * (b["target"][:, :, M.J["l_hip"]] + b["target"][:, :, M.J["r_hip"]])
    assert np.allclose(hip, 0, atol=1e-5)
    sh = 0.5 * (b["target"][:, :, M.J["l_shoulder"]] + b["target"][:, :, M.J["r_shoulder"]])
    assert np.allclose(np.linalg.norm(sh, axis=-1), 1.0, atol=1e-3)


def test_features_handle_missing_and_are_root_relative():
    T = 40
    rng = np.random.default_rng(3)
    uv = rng.normal(0, 0.1, (1, T, M.NJ, 2)) + np.array([0.1, 0.0])
    for n, (x, y) in {"l_hip": (0.05, 0.1), "r_hip": (-0.05, 0.1), "l_shoulder": (0.07, -0.1), "r_shoulder": (-0.07, -0.1)}.items():
        uv[0, :, M.J[n]] = (x + 0.1, y)
    vis = np.ones((1, T, M.NJ))
    uv[0, 10:15, M.J["l_wrist"]] = np.nan
    vis[0, 10:15, M.J["l_wrist"]] = 0.0
    f, s = build_features(uv, vis)
    assert f.shape == (1, T, N_FEAT) and np.isfinite(f).all()
    assert np.allclose(s[0], 0.2, atol=1e-6)  # torso length 0.2 in image heights
    hip = 0.5 * (f[0, :, 3 * M.J["l_hip"]] + f[0, :, 3 * M.J["r_hip"]])
    assert np.allclose(hip, 0, atol=1e-6)  # root-relative
    assert np.all(f[0, 10:15, 3 * M.J["l_wrist"]:3 * M.J["l_wrist"] + 3] == 0)
    # no hips visible at all -> still finite
    vis2 = vis.copy()
    vis2[0, :, M.J["l_hip"]] = 0
    vis2[0, :, M.J["r_hip"]] = 0
    f2, _ = build_features(uv, vis2)
    assert np.isfinite(f2).all()


def test_numpy_conv_matches_naive_and_runtime_shapes():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 5)).astype(np.float32)
    w = rng.normal(size=(7, 5, 3)).astype(np.float32)
    b = rng.normal(size=7).astype(np.float32)
    y = _conv(x, w, b, d=3)
    assert y.shape == (30 - 6, 7)
    t = 4
    ref = b + sum(w[:, :, i] @ x[t + 3 * i] for i in range(3))
    assert np.allclose(y[t], ref, atol=1e-5)

    C, dil = 16, [3, 9, 27]
    weights = {"expand_w": rng.normal(size=(C, N_FEAT, 3)).astype(np.float32) * 0.1,
               "expand_b": np.zeros(C, np.float32), "dilations": np.array(dil),
               "head_w": rng.normal(size=(M.NJ * 3, C, 1)).astype(np.float32) * 0.1, "head_b": np.zeros(M.NJ * 3, np.float32)}
    for i in range(3):
        weights[f"b{i}_w1"] = rng.normal(size=(C, C, 3)).astype(np.float32) * 0.1
        weights[f"b{i}_b1"] = np.zeros(C, np.float32)
        weights[f"b{i}_w2"] = rng.normal(size=(C, C, 1)).astype(np.float32) * 0.1
        weights[f"b{i}_b2"] = np.zeros(C, np.float32)
    lf = Lifter(weights)
    T = 150
    uv = rng.normal(0, 0.1, (T, M.NJ, 2))
    out = lf.predict(uv, np.ones((T, M.NJ)), chunk=64)  # chunked == unchunked
    assert out.shape == (T, M.NJ, 3) and np.isfinite(out).all()
    assert np.allclose(out, lf.predict(uv, np.ones((T, M.NJ)), chunk=1000), atol=1e-4)


def test_angle_paths_registered():
    from ergocheck.ergo import ANGLE_PATHS, DEFAULT_ANGLES

    assert "lifter" in ANGLE_PATHS and "lifter_fit" in ANGLE_PATHS
    assert DEFAULT_ANGLES == "hybrid_fit"  # default behaviour unchanged


@pytest.mark.parametrize("path", ["lifter", "lifter_fit"])
def test_lifter_path_needs_weights_message(path, monkeypatch, tmp_path):
    import pandas as pd

    from ergocheck import ergo
    from ergocheck.lift import infer

    monkeypatch.setattr(infer, "DEFAULT_WEIGHTS", tmp_path / "missing.npz")
    rows = [{"frame_idx": f, "landmark_id": i, "landmark_name": str(i), "img_x": 0.5, "img_y": 0.5,
             "img_visibility": 1.0, "world_x": 0.0, "world_y": 0.0, "world_z": 0.0, "timestamp_s": f / 25}
            for f in range(3) for i in range(33)]
    with pytest.raises(FileNotFoundError, match="lifter weights"):
        ergo.score_all_frames(pd.DataFrame(rows), aspect=1.0, angles=path)
