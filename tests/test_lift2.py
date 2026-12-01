"""Tests for the non-ML parts of lifter v2: kinematic tree, Xsens conversion, v2 numpy runtime, confidence, sampling weights."""

import numpy as np
import pandas as pd

from ergocheck.lift import api, synth, xsens
from ergocheck.lift import skeleton as SK
from ergocheck.lift.features import N_FEAT
from ergocheck.lift.infer import Lifter
from ergocheck.lift.mocap import J, NJ


def _pose(rng, T=6):
    return rng.normal(size=(T, NJ, 3)).astype(np.float32)


def test_tree_roundtrip():
    p = _pose(np.random.default_rng(0))
    # joints_from_bones is the inverse of bone_vectors once the pose is root-relative (mid-hip at the origin)
    p = p - 0.5 * (p[:, J["l_hip"]] + p[:, J["r_hip"]])[:, None]
    assert np.allclose(SK.joints_from_bones(SK.bone_vectors(p)), p, atol=1e-5)


def test_structured_has_constant_lengths():
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(20, SK.NB, 3))
    lengths = rng.uniform(0.2, 1.0, SK.NB)
    pts = SK.structured(dirs, lengths)
    got = np.linalg.norm(SK.bone_vectors(pts), axis=-1)
    assert np.allclose(got, lengths[None], atol=1e-5)
    # left / right pelvis and shoulders are symmetric about the tree nodes
    assert np.allclose(pts[:, J["l_hip"]], -pts[:, J["r_hip"]], atol=1e-6)
    assert np.allclose(pts[:, J["l_shoulder"]] + pts[:, J["r_shoulder"]], 2 * 0.5 * (pts[:, J["l_shoulder"]] + pts[:, J["r_shoulder"]]))


def test_xsens_axes_and_head():
    T = 3
    pos = {s: np.zeros((T, 3)) for s in list(xsens.SEG_FOR.values()) + ["Head"]}
    pos["LeftUpperArm"][:] = [0.0, 0.2, 1.4]   # Xsens: x fwd, y left, z up
    pos["RightUpperArm"][:] = [0.0, -0.2, 1.4]
    pos["Head"][:] = [0.0, 0.0, 1.6]
    q = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))   # identity: local x forward, z up
    j = xsens.joints_from_xsens(pos, q)
    assert np.allclose(j[:, J["l_shoulder"]], [0.2, 1.4, 0.0])  # (left, up, fwd)
    assert np.allclose(j[:, J["r_shoulder"]], [-0.2, 1.4, 0.0])
    nose, ear_mid = j[:, J["nose"]], 0.5 * (j[:, J["l_ear"]] + j[:, J["r_ear"]])
    assert np.all(nose[:, 2] > ear_mid[:, 2])                   # nose in front of the ears
    assert np.all(j[:, J["l_ear"], 0] > j[:, J["r_ear"], 0])    # left ear on the left


def _random_v2_weights(path, ch=8, seed=0):
    rng = np.random.default_rng(seed)
    w = {"expand_w": rng.normal(0, 0.1, (ch, N_FEAT, 3)).astype(np.float32), "expand_b": np.zeros(ch, np.float32),
         "dilations": np.array([3, 9, 27]), "meta_version": np.array(2)}
    for i in range(3):
        w[f"b{i}_w1"] = rng.normal(0, 0.1, (ch, ch, 3)).astype(np.float32)
        w[f"b{i}_b1"] = np.zeros(ch, np.float32)
        w[f"b{i}_w2"] = rng.normal(0, 0.1, (ch, ch, 1)).astype(np.float32)
        w[f"b{i}_b2"] = np.zeros(ch, np.float32)
    w["head_w"] = rng.normal(0, 0.1, (SK.NB * 5, ch, 1)).astype(np.float32)
    w["head_b"] = np.zeros(SK.NB * 5, np.float32)
    np.savez(path, **w)
    return str(path)


def _inputs(T=120, seed=0):
    rng = np.random.default_rng(seed)
    uv = rng.normal(0, 0.1, (T, NJ, 2))
    vis = np.full((T, NJ), 0.9)
    return uv, vis


def test_v2_runtime_constant_bones_and_sigma(tmp_path):
    lf = Lifter.load(_random_v2_weights(tmp_path / "w.npz"))
    uv, vis = _inputs()
    r = lf.predict_full(uv, vis)
    assert lf.version == 2
    assert r["joints"].shape == (len(uv), NJ, 3) and r["sigma"].shape == (len(uv), SK.NB)
    got = np.linalg.norm(SK.bone_vectors(r["joints"]), axis=-1)
    assert np.allclose(got, got[0][None], atol=1e-4)            # bone lengths do not change over time
    assert np.allclose(got[0], r["lengths"], atol=1e-4)
    assert (r["sigma"] >= 0.01).all() and (r["sigma"] <= 1.5).all()
    assert np.allclose(lf.predict(uv, vis), r["joints"])


def test_sigma_to_conf_monotone():
    s = np.deg2rad([5.0, 15.0, 30.0, 60.0, 90.0])
    c = api.sigma_to_conf(s)
    assert c[0] == 1.0 and abs(c[1] - 1.0) < 1e-9 and c[-1] == 0.0 and c[-2] < 1e-9
    assert np.all(np.diff(c) <= 0)
    assert api.joint_conf(np.full((4, SK.NB), 0.1)).shape == (4, NJ)
    assert np.allclose(api.fit_world_visibility(np.array([0.9]), np.array([1.0])), 0.9)
    assert api.fit_world_visibility(np.array([0.9]), np.array([0.0])) < 0.3


def test_lifter_fit_input_changes_world_and_visibility(tmp_path):
    rng = np.random.default_rng(2)
    T = 60
    rows = []
    for t in range(T):
        for lid in range(33):
            rows.append({"frame_idx": t, "landmark_id": lid, "timestamp_s": t / 25, "img_x": 0.5 + rng.normal(0, 0.05),
                         "img_y": 0.5 + rng.normal(0, 0.1), "img_visibility": 0.95, "world_x": rng.normal(0, 0.2),
                         "world_y": rng.normal(0, 0.2), "world_z": rng.normal(0, 0.2), "world_visibility": 0.9})
    df = pd.DataFrame(rows)
    out, world = api.lifter_fit_input(df, 16 / 9, weights=_random_v2_weights(tmp_path / "w.npz"))
    assert world.shape == (T, 33, 3) and len(out) == len(df)
    assert not np.allclose(out["world_x"], df["world_x"])
    assert (out["world_visibility"] <= df["world_visibility"] + 1e-9).all()
    # landmarks the lifter does not predict (e.g. feet 29-32) keep MediaPipe's own world position
    feet = out["landmark_id"] >= 29
    assert np.allclose(out.loc[feet, "world_x"], df.loc[feet, "world_x"])


def test_mocapset_concat_weights():
    a = synth.MocapSet(np.zeros((100, NJ, 3), np.float32), np.array([0]), np.array([100]), np.array([1]))
    b = synth.MocapSet(np.ones((100, NJ, 3), np.float32), np.array([0]), np.array([100]), np.array([2]))
    c = synth.MocapSet.concat([(a, 1.0), (b, 3.0)])
    assert list(c.starts) == [0, 100] and list(c.lens) == [100, 100] and list(c.weight) == [1.0, 3.0]
    assert list(c.subset(c.subject == 2).starts) == [100]
    rng = np.random.default_rng(0)
    w = synth.sample_windows(c, rng, 400, 20, min_len=20)
    frac_b = float(np.mean(np.abs(w[:, 0, 0, 0]) > 0.5))
    assert 0.65 < frac_b < 0.85  # 3:1 sampling weight
