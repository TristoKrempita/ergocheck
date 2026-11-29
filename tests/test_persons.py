"""Tests for top-down person crops (synthetic geometry, no MediaPipe models)."""

import numpy as np

from ergocheck.persons import dedupe_boxes, map_landmarks_to_frame, pad_box, pick_pose_for_box
from ergocheck.tracking import build_tracks
from tests.test_tracking import FPS, hybrid, person


def test_pad_box_pads_and_clamps_to_frame():
    # 100x200 box in a 1000x500 frame: +15% each side in x, +10% in y
    assert pad_box((400, 100, 500, 300), 1000, 500) == (385, 80, 515, 320)
    # clamped at the frame edges
    x0, y0, x1, y1 = pad_box((0, 0, 100, 200), 1000, 500)
    assert (x0, y0) == (0, 0) and x1 == 115 and y1 == 220
    x0, y0, x1, y1 = pad_box((950, 450, 1000, 500), 1000, 500)
    assert x1 == 1000 and y1 == 500 and x1 - x0 >= 50 and y1 - y0 >= 50


def test_pad_box_enforces_minimum_size():
    x0, y0, x1, y1 = pad_box((500, 250, 510, 260), 1000, 500)
    assert x1 - x0 >= 64 and y1 - y0 >= 64


def test_map_landmarks_to_frame_roundtrip():
    W, H = 1280, 720
    crop = (320, 90, 640, 630)  # 320 x 540 px crop
    frame_pts = np.array([[400.0, 100.0], [600.0, 600.0], [320.0, 90.0], [640.0, 630.0]])
    lm = np.zeros((4, 4))
    lm[:, 0] = (frame_pts[:, 0] - crop[0]) / (crop[2] - crop[0])  # crop-normalised
    lm[:, 1] = (frame_pts[:, 1] - crop[1]) / (crop[3] - crop[1])
    lm[:, 2] = 0.1
    lm[:, 3] = 0.8
    out = map_landmarks_to_frame(lm, crop, W, H)
    assert np.allclose(out[:, 0], frame_pts[:, 0] / W)
    assert np.allclose(out[:, 1], frame_pts[:, 1] / H)
    assert np.allclose(out[:, 2], 0.1 * 320 / W)  # z scales with x
    assert np.allclose(out[:, 3], 0.8)  # visibility untouched
    assert lm[0, 0] != out[0, 0]  # input not modified


def test_dedupe_boxes_keeps_best_of_duplicates_but_not_neighbours():
    boxes = [(0, 0, 100, 200), (5, 5, 105, 205), (300, 0, 400, 200)]
    kept = dedupe_boxes(boxes, [0.5, 0.9, 0.6])
    assert (5, 5, 105, 205) in kept and (0, 0, 100, 200) not in kept
    assert (300, 0, 400, 200) in kept


def test_pick_pose_for_box_prefers_person_in_box():
    a = np.zeros((33, 4))
    a[:, :2] = (0.25, 0.5)
    a[:, 3] = 0.9
    b = a.copy()
    b[:, :2] = (0.8, 0.5)  # the neighbour who is partly inside the padded crop
    assert pick_pose_for_box([b, a], (0.1, 0.1, 0.4, 0.9)) is a
    assert pick_pose_for_box([], (0, 0, 1, 1)) is None


def test_overlapping_people_get_separate_tracks_and_gap_is_stitched():
    # lifter (x=0.3) walks past a presenter (x=0.5); with per-person skeletons both are
    # tracked; the lifter is missed for 10 frames (> max_gap) and the fragments rejoin
    n = 70
    ts = [i / FPS for i in range(n)]
    dets = []
    for f in range(n):
        frame = [person(0.5, 0.5, h=0.5)]
        if not 25 <= f < 35:
            frame.append(person(0.3 + 0.002 * f, 0.55, h=0.5))
        dets.append(frame)
    tracks = build_tracks(dets, ts)
    assert len(tracks) == 2
    lifter = next(t for t in tracks if t.dets[0].center[0] < 0.4)
    assert lifter.first_frame == 0 and lifter.last_frame == n - 1
    assert len(lifter.frames) == n - 10


def test_hybrid_frames_do_not_create_a_second_track():
    # presenter head + lifter legs merged into one skeleton for 15 frames: the hybrid is
    # attributed to one track (upper body), never starts a new person
    n = 60
    ts = [i / FPS for i in range(n)]
    dets = []
    for f in range(n):
        if 20 <= f < 35:
            dets.append([hybrid(0.5, 0.3)])
        else:
            dets.append([person(0.5, 0.5), person(0.3, 0.5)])
    tracks = build_tracks(dets, ts)
    assert len(tracks) == 2
