"""Rotation-augmented pose retry (retry.py): geometry, bad-frame detection and the plausibility gates."""

import cv2
import numpy as np
import pandas as pd
import pytest

from ergocheck import retry as R

ASPECT = 16 / 9


def skeleton(cx=0.5, cy=0.5, h=0.4, vis=0.9):
    """A standing 33-landmark (x, y, z, vis) skeleton, image coords (y down), person height h."""
    img = np.zeros((33, 4))
    img[:, 3] = vis

    def put(i, dx, dy):
        img[i, 0] = cx + dx * h / ASPECT
        img[i, 1] = cy + dy * h

    put(0, 0, -0.45)
    for i in (7, 8, 1, 2, 3, 4, 5, 6, 9, 10):
        put(i, 0.02 if i % 2 else -0.02, -0.45)
    put(11, 0.10, -0.32), put(12, -0.10, -0.32)
    put(13, 0.12, -0.12), put(14, -0.12, -0.12)
    put(15, 0.12, 0.05), put(16, -0.12, 0.05)
    for i in (17, 19, 21):
        put(i, 0.12, 0.08)
    for i in (18, 20, 22):
        put(i, -0.12, 0.08)
    put(23, 0.07, 0.0), put(24, -0.07, 0.0)
    put(25, 0.07, 0.22), put(26, -0.07, 0.22)
    put(27, 0.07, 0.44), put(28, -0.07, 0.44)
    for i in (29, 31):
        put(i, 0.07, 0.47)
    for i in (30, 32):
        put(i, -0.07, 0.47)
    return img


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_unrotate_roundtrip(rot):
    im = np.zeros((60, 100, 3), np.uint8)
    im = cv2.resize(im, (100, 100))
    im[20:23, 70:73] = 255  # marker at normalised (0.71, 0.21)
    rim = im if rot == 0 else cv2.rotate(im, R._cv_rot(rot))
    ys, xs = np.nonzero(rim[..., 0])
    x, y = (xs.mean() + 0.5) / 100, (ys.mean() + 0.5) / 100
    ox, oy = R._unrotate_xy(np.array([x]), np.array([y]), rot)
    assert ox[0] == pytest.approx(0.715, abs=0.02) and oy[0] == pytest.approx(0.215, abs=0.02)


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_unrotate_vec_inverts_the_image_rotation(rot):
    # a vector pointing right (1, 0) in the original, seen in the rotated image, must come back as (1, 0)
    fwd = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[rot]  # image y down, 90 = clockwise
    a, b = R._unrotate_vec(np.array([float(fwd[0])]), np.array([float(fwd[1])]), rot)
    assert (a[0], b[0]) == pytest.approx((1, 0))


def test_trunk_angle_upright_bent_inverted():
    up = skeleton()
    inv = up.copy()
    inv[[11, 12], 1], inv[[23, 24], 1] = up[[23, 24], 1], up[[11, 12], 1]  # shoulders below the hips
    t = R.trunk_angle(np.stack([up, inv]), ASPECT)
    assert t[0] < 5 and t[1] > 170


def test_find_bad_flags_missing_and_inverted():
    T = 40
    img = np.stack([skeleton() for _ in range(T)])
    img[5:8] = np.nan
    img[20:30, 11:13, 1] = img[20:30, 23:25, 1] + 0.1  # shoulders below the hips for 10 frames
    ts = np.arange(T) / 25.0
    missing, inv = R.find_bad(img, ts, ASPECT)
    assert missing[5:8].all() and not missing[:5].any()
    assert inv[20:30].all() and not inv[:20].any()


def test_gate_accepts_full_skeleton_and_rejects_torso_only():
    img = skeleton(h=0.3)
    ratio = R.bone_lengths(img[None], 1.0)[0]
    cand = img.copy()
    box = (300, 250, 700, 850)
    ok = R.gate(cand, box, (0, 0, 1000), 1000, 1000, 0.1, 1.0, ratio)
    assert ok is not None
    torso_only = cand.copy()
    torso_only[[0] + list(range(13, 23)) + list(range(25, 33)), 3] = 0.0
    torso_only[[13, 14, 15, 16], 3] = 0.0
    assert R.gate(torso_only, box, (0, 0, 1000), 1000, 1000, 0.1, 1.0, ratio) is None


def test_gate_rejects_upside_down_and_wrong_bone_lengths():
    img = skeleton(h=0.3)
    ratio = R.bone_lengths(img[None], 1.0)[0]
    box = (300, 250, 700, 850)
    inv = img.copy()
    inv[[11, 12], 1], inv[[23, 24], 1] = img[[23, 24], 1], img[[11, 12], 1]
    assert R.gate(inv, box, (0, 0, 1000), 1000, 1000, 0.1, 1.0, ratio) is None
    big = img.copy()
    big[[13, 15], 1] += 0.6  # absurdly long forearm / upper arm
    assert R.gate(big, box, (0, 0, 1000), 1000, 1000, 0.1, 1.0, ratio) is None


def test_expected_boxes_use_median_full_skeleton_size():
    T = 30
    img = np.stack([skeleton(cx=0.4 + 0.002 * t, h=0.4) for t in range(T)])
    ts = np.arange(T) / 25.0
    bad = np.zeros(T, bool)
    bad[10:14] = True
    img[10:14] = np.nan
    boxes = R.expected_boxes(img, ts, bad, 1280, 720)
    assert set(boxes) == {10, 11, 12, 13}
    x0, y0, x1, y1 = boxes[12]
    assert (y1 - y0) == pytest.approx(0.9 * 0.4 * 720, rel=0.15)  # a full-height box, not a shrunken one
    assert x0 < 0.43 * 1280 < x1


def test_arrays_roundtrip_through_long_table():
    from ergocheck.pose import LANDMARK_NAMES

    rows = []
    for f in range(3):
        for i in range(33):
            rows.append({"frame_idx": f, "timestamp_s": f / 25, "landmark_id": i, "landmark_name": LANDMARK_NAMES[i],
                         "img_x": 0.1 * f, "img_y": 0.01 * i, "img_z": 0.0, "img_visibility": 0.9,
                         "world_x": 0.0, "world_y": 0.0, "world_z": 0.0, "world_visibility": 0.9})
    frames, ts, img, world = R.arrays_from_df(pd.DataFrame(rows).sample(frac=1.0, random_state=1))
    assert frames.tolist() == [0, 1, 2] and img.shape == (3, 33, 4)
    assert img[2, 5, 0] == pytest.approx(0.2) and img[1, 5, 1] == pytest.approx(0.05)
    img[0, 0, 0] = 5.0  # writable

