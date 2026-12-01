"""Tests for the RTMPose backend helpers: geometry, SimCC decode, YOLOX decode, keypoint mapping.

No GPU, onnxruntime or model files needed.
"""

import numpy as np

from ergocheck import rtm
from ergocheck.pose import LANDMARK_NAMES, RTM_DETECTORS
from ergocheck.tracking import Detection


def test_halpe_names_map_to_matching_mediapipe_names():
    for mp_id, h_id in rtm.MP_FROM_HALPE.items():
        mp_name, h_name = LANDMARK_NAMES[mp_id], rtm.HALPE26[h_id]
        if mp_name == "left_foot_index":
            assert h_name == "left_big_toe"
        elif mp_name == "right_foot_index":
            assert h_name == "right_big_toe"
        else:
            assert mp_name == h_name
    assert len(rtm.HALPE26) == 26
    assert sorted(set(rtm.MP_FROM_HALPE) | set(rtm.MP_MISSING)) == list(range(33))


def test_missing_landmarks_are_hands_and_face_corners():
    names = {LANDMARK_NAMES[i] for i in rtm.MP_MISSING}
    assert {"left_pinky", "right_index", "left_thumb", "mouth_left", "left_eye_inner"} <= names
    assert "left_shoulder" not in names and "left_heel" not in names


def test_bbox_center_scale_keeps_aspect_and_pads():
    c, s = rtm.bbox_to_center_scale((100, 200, 200, 600))  # 100 x 400 -> wider crop at 3:4
    assert np.allclose(c, [150, 400])
    assert np.isclose(s[0] / s[1], 192 / 256)
    assert np.isclose(s[1], 400 * 1.25)
    c, s = rtm.bbox_to_center_scale((0, 0, 400, 100))  # wide box: height grows
    assert np.isclose(s[0] / s[1], 192 / 256) and np.isclose(s[0], 400 * 1.25)


def test_crop_matrix_and_back_projection_roundtrip():
    c, s = rtm.bbox_to_center_scale((300, 100, 500, 500))
    M = rtm.crop_matrix(c, s)
    pts = np.array([[300.0, 100.0], [500.0, 500.0], [c[0], c[1]]])
    crop_xy = pts @ M[:, :2].T + M[:, 2]
    assert np.allclose(crop_xy[2], [96, 128])  # centre lands in the middle of the crop
    assert np.allclose(rtm.crop_to_frame(crop_xy, c, s), pts)


def test_decode_simcc_argmax_and_score():
    K = 3
    sx = np.zeros((K, 384))
    sy = np.zeros((K, 512))
    for k, (x, y, sc) in enumerate([(40, 100, 0.9), (200, 300, 0.5), (10, 20, 0.2)]):
        sx[k, x] = sc
        sy[k, y] = sc + 0.1
    xy, score = rtm.decode_simcc(sx, sy)
    assert np.allclose(xy, [[20, 50], [100, 150], [5, 10]])
    assert np.allclose(score, [0.9, 0.5, 0.2])  # min of the two maxima


def test_halpe26_to_mp33_mapping_and_visibility():
    xy = np.tile(np.array([[100.0, 50.0]]), (26, 1))
    xy[5] = [640, 360]  # left shoulder
    xy[20] = [10, 20]  # left big toe -> left_foot_index
    score = np.full(26, 0.4)
    score[5] = 2.0
    out = rtm.halpe26_to_mp33(xy, score, 1280, 720)
    assert out.shape == (33, 4)
    assert np.allclose(out[11, :2], [0.5, 0.5]) and out[11, 3] == 1.0  # clipped
    assert np.allclose(out[31, :2], [10 / 1280, 20 / 720])
    assert np.isclose(out[12, 3], 0.4 / rtm.SCORE_FULL)
    for i in rtm.MP_MISSING:
        assert np.isnan(out[i, 0]) and out[i, 3] == 0.0


def test_mapped_person_feeds_the_tracker_detection():
    xy = np.column_stack([np.linspace(400, 600, 26), np.linspace(100, 600, 26)])
    out = rtm.halpe26_to_mp33(xy, np.full(26, 0.7), 1280, 720)
    det = Detection(kp=np.nan_to_num(out[:, [0, 1, 3]]), payload=(out, out), aspect=1280 / 720)
    assert np.isfinite(det.box).all() and det.scale > 0


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 100, 200], [5, 5, 105, 205], [300, 0, 400, 200]], float)
    keep = rtm.nms(boxes, np.array([0.6, 0.9, 0.5]))
    assert keep == [1, 2]


def test_yolox_raw_head_decode_and_letterbox_scaling():
    n = 640 // 8
    out = np.zeros((8400, 85))
    out[:, 2:4] = -5.0  # tiny boxes everywhere, score 0
    cell = 10 * n + 20  # grid (x=20, y=10) at stride 8 -> centre (164, 84)
    out[cell, :2] = 0.5
    out[cell, 2:4] = [np.log(20), np.log(40)]  # w = 160, h = 320 px
    out[cell, 4], out[cell, 5] = 0.9, 0.95
    boxes, scores = rtm.yolox_person_boxes(out, ratio=0.5)
    assert len(boxes) == 1 and np.isclose(scores[0], 0.855)
    cx, cy = (20.5) * 8, (10.5) * 8
    assert np.allclose(boxes[0], np.array([cx - 80, cy - 160, cx + 80, cy + 160]) / 0.5)


def test_yolox_no_person_returns_empty():
    boxes, scores = rtm.yolox_person_boxes(np.zeros((8400, 85)), ratio=1.0)
    assert boxes.shape == (0, 4) and scores.shape == (0,)


def test_end2end_person_boxes_filters_and_rescales():
    dets = np.array([[10, 20, 110, 220, 0.9], [0, 0, 5, 5, 0.1], [50, 60, 150, 260, 0.6]])
    boxes, scores = rtm.end2end_person_boxes(dets, ratio=0.5, score_min=0.3)
    assert np.allclose(scores, [0.9, 0.6])
    assert np.allclose(boxes[0], [20, 40, 220, 440])


def test_detector_names_registered():
    assert set(RTM_DETECTORS) == {"rtmpose", "rtmpose-2d"}


def test_dedupe_contained_merges_two_boxes_of_one_bent_person():
    boxes = np.array([[415, 75, 587, 664], [417, 232, 575, 639], [900, 100, 1000, 400]], float)
    scores = np.array([0.5, 0.6, 0.4])
    assert rtm.dedupe_contained(boxes, scores) == [1, 2]
    # two people side by side are kept
    side = np.array([[0, 0, 100, 300], [90, 0, 190, 300]], float)
    assert rtm.dedupe_contained(side, np.array([0.9, 0.8])) == [0, 1]
