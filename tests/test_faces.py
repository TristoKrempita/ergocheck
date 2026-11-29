"""Tests for per-person head boxes and pixelation."""

import numpy as np

from ergocheck.faces import head_box, pixelate_boxes, read_faces, write_faces


def _person(cx=0.5, cy=0.3, vis=0.9):
    img = np.full((33, 4), np.nan)
    img[:, 3] = 0.0
    img[0] = [cx, cy, 0, vis]
    img[2] = [cx - 0.02, cy - 0.02, 0, vis]
    img[5] = [cx + 0.02, cy - 0.02, 0, vis]
    img[7] = [cx - 0.05, cy, 0, vis]
    img[8] = [cx + 0.05, cy, 0, vis]
    return img


def test_head_box_contains_head_and_is_normalised():
    b = head_box(_person(), aspect=16 / 9)
    assert b[0] < 0.45 and b[2] > 0.55 and b[1] < 0.28 and b[3] > 0.3
    assert all(0.0 <= v <= 1.0 for v in b)
    assert all(round(v, 4) == v for v in b)


def test_head_box_none_when_invisible():
    assert head_box(_person(vis=0.1), aspect=1.0) is None


def test_roundtrip(tmp_path):
    frames = [[[0.1, 0.1, 0.2, 0.2]], [], [[0.1, 0.1, 0.2, 0.2], [0.6, 0.1, 0.7, 0.2]]]
    write_faces(frames, 30.0, tmp_path / "faces.json")
    assert read_faces(tmp_path / "faces.json") == frames


def test_pixelate_changes_only_boxes():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    orig = frame.copy()
    pixelate_boxes(frame, [[0.1, 0.1, 0.3, 0.5], [0.6, 0.1, 0.8, 0.5]])
    assert not np.array_equal(frame[10:50, 20:60], orig[10:50, 20:60])
    assert not np.array_equal(frame[10:50, 120:160], orig[10:50, 120:160])
    assert np.array_equal(frame[60:, :], orig[60:, :])
