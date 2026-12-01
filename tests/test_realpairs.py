"""Tests for the real-pair builder of lifter v3 (camera fit, offset refinement, pair assembly)."""

import numpy as np

from ergocheck.lift import realpairs as RP
from ergocheck.lift.mocap import J, NJ

STAND = {"nose": (0, 1.65, 0.08), "l_ear": (0.075, 1.68, 0), "r_ear": (-0.075, 1.68, 0), "l_shoulder": (0.2, 1.45, 0),
         "r_shoulder": (-0.2, 1.45, 0), "l_elbow": (0.22, 1.18, 0), "r_elbow": (-0.22, 1.18, 0),
         "l_wrist": (0.24, 0.92, 0.05), "r_wrist": (-0.24, 0.92, 0.05), "l_hip": (0.1, 0.95, 0), "r_hip": (-0.1, 0.95, 0),
         "l_knee": (0.1, 0.5, 0.03), "r_knee": (-0.1, 0.5, 0.03), "l_ankle": (0.1, 0.08, 0), "r_ankle": (-0.1, 0.08, 0)}


def _motion(T=300, fps=25.0, seed=0):
    """A person that walks around, turns, bends and swings the arms (mocap world frame, metres)."""
    rng = np.random.default_rng(seed)
    base = np.array([STAND[n] for n in sorted(J, key=J.get)], float)
    t = np.arange(T) / fps
    out = np.repeat(base[None], T, 0)
    for side, sgn in (("l", 1), ("r", -1)):
        for jn in ("elbow", "wrist"):
            k = J[f"{side}_{jn}"]
            out[:, k, 2] += 0.35 * np.sin(2 * np.pi * (0.4 + 0.1 * sgn) * t + rng.uniform(0, 3)) * (1 if jn == "wrist" else 0.5)
            out[:, k, 1] += 0.15 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 3))
    ang = 1.2 * np.sin(2 * np.pi * 0.05 * t)  # slow turning
    c, s = np.cos(ang), np.sin(ang)
    R = np.stack([np.stack([c, 0 * c, s], -1), np.stack([0 * c, 1 + 0 * c, 0 * c], -1), np.stack([-s, 0 * c, c], -1)], -2)
    out = np.einsum("tij,tnj->tni", R, out)
    out[:, :, 0] += 0.5 * np.sin(2 * np.pi * 0.07 * t)[:, None]
    return out, t


def _camera(yaw=0.7, pitch=0.12, roll=0.01):
    fh = np.array([np.sin(yaw), 0, np.cos(yaw)])
    return RP.CameraFit(yaw, pitch, roll, np.array([0.0, 1.4, 0.0]) - 3.4 * fh, 1.05)


def test_axes_orthonormal_and_forward():
    A = RP._axes(0.7, 0.2, 0.05)
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(A), 1.0)  # right, down, forward is right-handed
    A0 = RP._axes(0.0, 0.0, 0.0)  # looking along world +z: the image right is the world -x (x is the subject's left)
    assert np.allclose(A0, [[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
    assert A[2][1] < 0  # pitched down: the optical axis points below the horizon


def test_project_is_perspective():
    cam = RP.CameraFit(0.0, 0.0, 0.0, np.array([0.0, 1.0, -3.0]), 1.0)
    uv = RP.project(cam, np.array([[-0.5, 1.0, 0.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(uv[0], [0.5 / 3.0, 0.0])   # world -x = image right
    assert uv[1, 1] > 0                               # below the optical axis = image y positive (down)


def test_to_grav_is_gravity_aligned_and_hip_centred():
    cam = _camera(0.7, 0.3, 0.1)
    w, _ = _motion(30)
    g = RP.to_grav(w, cam)
    hip = 0.5 * (g[:, J["l_hip"]] + g[:, J["r_hip"]])
    assert np.allclose(hip, 0, atol=1e-9)
    # lengths are preserved and "up" in the world is exactly -y of the target frame
    assert np.allclose(np.linalg.norm(g[:, J["l_shoulder"]] - g[:, J["r_shoulder"]], axis=-1),
                       np.linalg.norm(w[:, J["l_shoulder"]] - w[:, J["r_shoulder"]], axis=-1))
    assert np.allclose(g[:, J["nose"], 1], -(w[:, J["nose"], 1] - 0.5 * (w[:, J["l_hip"], 1] + w[:, J["r_hip"], 1])))
    # pitch and roll do not change the target, only the 2D
    assert np.allclose(g, RP.to_grav(w, _camera(0.7, 0.0, 0.0)))


def test_fit_camera_recovers_view():
    w, _ = _motion(300)
    cam = _camera(2.4, 0.15, 0.02)  # camera looks at the person from the other side
    rng = np.random.default_rng(1)
    uv = RP.project(cam, w) + rng.normal(0, 0.004, (len(w), NJ, 2))
    vis = np.ones((len(w), NJ))
    bad = rng.random((len(w), NJ)) < 0.08  # detector glitches
    uv[bad] += rng.normal(0, 0.2, (bad.sum(), 2))
    fit = RP.fit_camera(w, uv, vis)
    assert fit is not None
    dyaw = np.angle(np.exp(1j * (fit.yaw - cam.yaw)))
    assert abs(dyaw) < np.deg2rad(4)
    assert fit.median_err < 0.05
    # the target frames agree
    assert np.allclose(RP.to_grav(w, fit), RP.to_grav(w, cam), atol=0.06)


def test_fit_camera_needs_data():
    w, _ = _motion(60)
    assert RP.fit_camera(w, np.full((60, NJ, 2), np.nan), np.zeros((60, NJ))) is None


def test_refine_offset_finds_shift():
    w, t = _motion(400)
    fps = 25.0
    cam = _camera(0.4, 0.1, 0.0)
    xs_t = np.arange(0, 40, 1 / 60)  # 60 Hz Xsens
    big = np.stack([np.interp(xs_t, t, w[:, k, d]) for k in range(NJ) for d in range(3)], -1).reshape(len(xs_t), NJ, 3)
    true_off = 1.2
    vid_t = np.arange(300) / fps
    wv, _ = RP.interp_world(big, xs_t, vid_t + true_off)
    uv = RP.project(cam, wv)
    vis = np.ones((300, NJ))
    best, e_best, e_in = RP.refine_offset(cam, big, xs_t, vid_t, uv, vis, offset=0.8)
    assert abs(best - true_off) <= 0.05
    assert e_best < e_in


def test_sync_ok_rule():
    assert RP.sync_ok({"r": 0.7, "r2": 0.6})
    assert not RP.sync_ok({"r": 0.7, "r2": 0.68})
    assert not RP.sync_ok({"r": 0.5, "r2": 0.1})
    assert not RP.sync_ok({"r": float("nan"), "r2": float("nan")})


def test_build_pair_masks_and_shapes():
    w, t = _motion(100)
    cam = _camera()
    frames = np.arange(5, 80)
    uv = RP.project(cam, w[frames])
    vis = np.ones((len(frames), NJ))
    xs_t = np.arange(0, 4, 1 / 60)
    big = np.repeat(w[:1], len(xs_t), 0)
    p = RP.build_pair(frames, uv, vis, 25.0, 100, big, xs_t, offset=1.0, cam=cam)
    assert p["uv"].shape == (100, NJ, 2) and p["target"].shape == (100, NJ, 3)
    assert np.isnan(p["uv"][:5]).all() and p["vis"][:5].sum() == 0 and p["vis"][5:80].min() == 1
    assert p["valid"][:60].all() and not p["valid"][80:].any()  # video t 3.0 s -> Xsens 4.0 s is past the end (3.98 s)


def _write_pair(d, name, ok=True, err=0.1, n=400, seed=0):
    import json

    w, _ = _motion(n, seed=seed)
    cam = _camera()
    valid = np.ones(n, bool)
    valid[:20] = False
    np.savez(d / f"{name}.npz", uv=RP.project(cam, w).astype(np.float32), vis=np.ones((n, NJ), np.float32),
             target=RP.to_grav(w, cam).astype(np.float32), valid=valid)
    (d / f"{name}.json").write_text(json.dumps({"status": "ok", "sync_ok_reproj": ok, "median_err": err}))


def test_load_realset_filters(tmp_path):
    _write_pair(tmp_path, "Participant_1_Setup_A_Seq_1_Trial_1.camera1")
    _write_pair(tmp_path, "Participant_1_Setup_A_Seq_1_Trial_2.camera1", ok=False)
    _write_pair(tmp_path, "Participant_2_Setup_A_Seq_1_Trial_1.camera1", err=0.5)
    assert len(RP.load_realset(tmp_path, require_sync=False)) == 3
    kept = RP.load_realset(tmp_path, max_err=0.3)
    assert [n.split(".")[0] for n in kept.names] == ["Participant_1_Setup_A_Seq_1_Trial_1"]
    assert kept.lo[0] == 20 and kept.hi[0] == 400
    assert len(RP.load_realset(tmp_path, participants={"2"}, require_sync=False)) == 1
    assert len(RP.load_realset(tmp_path, exclude=("1",), require_sync=False)) == 1


def test_sample_real_windows_normalised_and_mirrored(tmp_path):
    from ergocheck.lift.synth import FLIP

    _write_pair(tmp_path, "Participant_1_Setup_A_Seq_1_Trial_1.camera1")
    rs = RP.load_realset(tmp_path)
    uv, vis, tgt = RP.sample_real_windows(rs, np.random.default_rng(3), 8, 120, mirror_p=0.0)
    assert uv.shape == (8, 120, NJ, 2) and tgt.shape == (8, 120, NJ, 3)
    hip = 0.5 * (tgt[:, :, J["l_hip"]] + tgt[:, :, J["r_hip"]])
    assert np.allclose(hip, 0, atol=1e-5)
    sh = 0.5 * (tgt[:, :, J["l_shoulder"]] + tgt[:, :, J["r_shoulder"]])
    assert np.allclose(np.linalg.norm(sh, axis=-1).mean(1), 1.0, atol=1e-4)
    uv2, vis2, tgt2 = RP.sample_real_windows(rs, np.random.default_rng(3), 8, 120, mirror_p=1.0)
    # same windows (same draws for the picks), mirrored: left <-> right swapped, image x and camera x negated
    assert np.allclose(uv2[..., 0], -uv[:, :, FLIP, 0], atol=1e-6)
    assert np.allclose(tgt2[..., 0], -tgt[:, :, FLIP, 0], atol=1e-5)
    assert np.allclose(tgt2[..., 1:], tgt[:, :, FLIP, 1:], atol=1e-5)


def test_sample_real_windows_aug_moves_image_only(tmp_path):
    _write_pair(tmp_path, "Participant_1_Setup_A_Seq_1_Trial_1.camera1")
    rs = RP.load_realset(tmp_path)
    uv, _, tgt = RP.sample_real_windows(rs, np.random.default_rng(5), 6, 100, mirror_p=0.0)
    uv2, _, tgt2 = RP.sample_real_windows(rs, np.random.default_rng(5), 6, 100, mirror_p=0.0, aug=True)
    assert np.allclose(tgt, tgt2)           # the target is untouched
    assert not np.allclose(uv, uv2)         # the 2D is zoomed / shifted
    assert np.isfinite(uv2).all()


def test_noise_model_from_real_stats(tmp_path):
    import json

    from ergocheck.lift import synth

    st = synth.load_stats()
    st["p_low"] = [0.35] * NJ          # a third of every joint is unseen, in long runs
    st["run_low"] = [120.0] * NJ
    st["jitter_sd"] = [0.004] * NJ
    p = tmp_path / "noise.json"
    p.write_text(json.dumps(st))
    nm = synth.NoiseModel.from_real(p)
    assert nm.p_core_base == 0.35 and nm.core_run == 100.0 and nm.run_cap == 100.0
    w, _ = _motion(180)
    uv = RP.project(_camera(), w)[None].astype(np.float32)
    rng = np.random.default_rng(0)
    _, vis_real = nm.apply(uv, np.array([0.2]), rng)
    _, vis_old = synth.NoiseModel().apply(uv, np.array([0.2]), np.random.default_rng(0))
    assert vis_real.shape == (1, 180, NJ)
    # the default model is untouched by the new parameters
    assert synth.NoiseModel().p_core_base == 0.06 and synth.NoiseModel().run_cap == 40.0
    big = np.random.default_rng(1)
    miss_real = np.mean([(nm.apply(uv, np.array([0.2]), big)[1] < 0.5).mean() for _ in range(30)])
    miss_old = np.mean([(synth.NoiseModel().apply(uv, np.array([0.2]), big)[1] < 0.5).mean() for _ in range(30)])
    assert miss_real > miss_old


def test_longest_run():
    assert RP.longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == (4, 7)
    assert RP.longest_run(np.zeros(5, bool)) == (0, 0)
    assert RP.longest_run(np.ones(5, bool)) == (0, 5)


def test_scan_quality_rule():
    c = np.arange(-5, 5, 0.1)
    sharp = 0.2 + np.abs(c - 1.0)
    q = RP.scan_quality(c, sharp)
    assert q["ok"] and abs(q["offset"] - 1.0) < 0.06
    flat = np.full_like(c, 0.3)
    flat[50] = 0.29
    assert not RP.scan_quality(c, flat)["ok"]
    assert not RP.scan_quality(c, sharp + 0.5)["ok"]  # best error too large
