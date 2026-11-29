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


from ergocheck.faces import (
    FaceDetector, combine_faces, predicted_head, track_head_boxes, union_boxes,
)


def test_predicted_head_is_top_of_body_and_widened():
    b = predicted_head([0.4, 0.2, 0.6, 0.9], aspect=1.0)
    assert b[1] < 0.2 and abs(b[3] - (0.2 + 0.22 * 0.7)) < 1e-3
    assert b[0] < 0.45 and b[2] > 0.55  # centred on the body, wider than 0.4*height... of head


def test_gap_head_follows_body():
    s = {10: ([0.1, 0.1, 0.2, 0.2], [0.05, 0.1, 0.25, 0.9]),
         20: ([0.7, 0.1, 0.8, 0.2], [0.65, 0.1, 0.85, 0.9])}
    out = track_head_boxes(s, 30, aspect=1.0)
    mid = out[15]
    cx = max((b[0] + b[2]) / 2 for b in mid), min((b[0] + b[2]) / 2 for b in mid)
    assert all(0.4 < c < 0.5 for c in cx)  # halfway between 0.15 and 0.75, not stuck at 0.15
    assert 10 not in out and 20 not in out


def test_hold_beyond_track_ends_is_capped():
    s = {10: ([0.1, 0.1, 0.2, 0.2], [0.05, 0.1, 0.25, 0.9])}
    out = track_head_boxes(s, 100, aspect=1.0, hold=3)
    assert set(out) == {7, 8, 9, 11, 12, 13}


def test_union_drops_contained_boxes_and_keeps_sources():
    big = [0.1, 0.1, 0.3, 0.3]
    boxes, names = union_boxes(("pose", [big]), ("face", [[0.15, 0.15, 0.25, 0.25], [0.6, 0.6, 0.7, 0.7]]))
    assert boxes == [big, [0.6, 0.6, 0.7, 0.7]] and names == ["pose", "face"]


def test_combine_keeps_face_when_pose_has_none():
    pose = [[], [[0.1, 0.1, 0.2, 0.2]]]
    face = [[[0.5, 0.5, 0.6, 0.6]], []]
    frames, sources = combine_faces(pose, face, {1: [[0.4, 0.4, 0.5, 0.5]]})
    assert frames[0] == [[0.5, 0.5, 0.6, 0.6]] and sources[0] == ["face"]
    assert sources[1] == ["pose", "pred"]


def test_write_faces_sources_backwards_compatible(tmp_path):
    write_faces([[[0.1, 0.1, 0.2, 0.2]]], 25.0, tmp_path / "f.json", [["face"]])
    assert read_faces(tmp_path / "f.json") == [[[0.1, 0.1, 0.2, 0.2]]]


def test_face_detector_missing_model_fails(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        FaceDetector(tmp_path / "nope.onnx")


from ergocheck.faces import filter_faces


def test_filter_drops_huge_face_box_but_keeps_head_sized():
    huge, head = [0.0, 0.1, 0.5, 1.0], [0.4, 0.1, 0.45, 0.2]
    kept, dropped = filter_faces([huge, head], [])
    assert kept == [head] and dropped == 1


def test_filter_keeps_huge_box_when_pose_head_overlaps():
    closeup = [0.3, 0.1, 0.7, 0.8]
    assert filter_faces([closeup], [[0.4, 0.2, 0.6, 0.5]]) == ([closeup], 0)


def test_predicted_head_capped_by_typical_size():
    body = [0.1, 0.1, 0.5, 0.95]  # tall hybrid body box
    uncapped = predicted_head(body, 1.0)
    capped = predicted_head(body, 1.0, typical=(0.05, 0.09))
    assert capped[3] - capped[1] <= 1.5 * 0.09 + 1e-3 and capped[2] - capped[0] <= 1.5 * 0.05 + 1e-3
    assert capped[1] == uncapped[1] and capped[3] < uncapped[3]  # still anchored at the body top


def test_gap_prediction_uses_track_typical_head():
    s = {10: ([0.1, 0.1, 0.15, 0.2], [0.0, 0.1, 0.4, 0.95]), 20: ([0.1, 0.1, 0.15, 0.2], [0.0, 0.1, 0.4, 0.95])}
    for b in track_head_boxes(s, 30, 1.0)[15]:
        assert b[3] - b[1] <= 0.16 and b[2] - b[0] <= 0.1
