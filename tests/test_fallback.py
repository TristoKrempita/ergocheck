"""Detector fallback (fallback.py): keypoint mapping, crop / uncrop, interpolated boxes and the never-replace rule."""

import numpy as np
import pandas as pd
import pytest

from ergocheck import fallback as F
from ergocheck import retry as R
from ergocheck import rtm
from tests.test_retry import ASPECT, skeleton

W, H = 1280, 720


def test_keypoint_mapping_onto_landmark_schema():
    xy = np.tile(np.array([[640.0, 360.0]]), (26, 1))
    xy[5] = (100, 200)  # left shoulder
    xy[13] = (300, 400)  # left knee
    score = np.full(26, 0.8)
    score[13] = 0.4
    lm = rtm.halpe26_to_mp33(xy, score, W, H)
    assert lm[11, :2] == pytest.approx([100 / W, 200 / H]) and lm[11, 3] == pytest.approx(1.0)
    assert lm[25, :2] == pytest.approx([300 / W, 400 / H]) and lm[25, 3] == pytest.approx(0.5)
    assert np.isnan(lm[19, 0]) and lm[19, 3] == 0.0  # no hand counterpart


def test_crop_and_uncrop_roundtrip():
    box = (400.0, 100.0, 700.0, 650.0)
    center, scale = rtm.bbox_to_center_scale(box)
    m = rtm.crop_matrix(center, scale)
    pts = np.array([[450.0, 150.0], [650.0, 600.0], [550.0, 380.0]])
    crop_xy = pts @ m[:, :2].T + m[:, 2]
    assert np.all(crop_xy >= 0) and np.all(crop_xy[:, 0] <= rtm.POSE_INPUT_W) and np.all(crop_xy[:, 1] <= rtm.POSE_INPUT_H)
    back = rtm.crop_to_frame(crop_xy, center, scale)
    assert back == pytest.approx(pts, abs=1e-6)


def test_uncrop_decodes_simcc_to_frame_coordinates():
    center, scale = np.array([640.0, 360.0]), np.array([300.0, 400.0])
    sx = np.zeros((26, 384))
    sy = np.zeros((26, 512))
    sx[:, 192] = 1.0  # crop x = 96 (centre of 192)
    sy[:, 256] = 1.0  # crop y = 128 (centre of 256)
    lm = F.uncrop(sx, sy, center, scale, W, H)
    assert lm[11, :2] == pytest.approx([640 / W, 360 / H])
    assert lm[11, 3] == pytest.approx(1.0)


def table(frames_img, fps=30.0):
    rows = []
    for t, img in enumerate(frames_img):
        for i in range(33):
            rows.append({"frame_idx": t, "timestamp_s": t / fps, "landmark_id": i, "landmark_name": str(i),
                         "img_x": img[i, 0], "img_y": img[i, 1], "img_z": 0.0, "img_visibility": img[i, 3],
                         "world_x": 0.1, "world_y": 0.2, "world_z": 0.3, "world_visibility": img[i, 3]})
    return pd.DataFrame(rows)


def test_interpolated_boxes_follow_the_gap():
    good_a, good_b = skeleton(cx=0.3), skeleton(cx=0.7)
    gap = np.full((33, 4), np.nan)
    gap[:, 3] = 0
    seq = [good_a] * 3 + [gap] * 4 + [good_b] * 3
    img = np.stack(seq)
    ts = np.arange(len(seq)) / 30.0
    bad = np.zeros(len(seq), bool)
    bad[3:7] = True
    boxes = F.interpolated_boxes(img, ts, bad, W, H)
    assert sorted(boxes) == [3, 4, 5, 6]
    cx = [(boxes[t][0] + boxes[t][2]) / 2 / W for t in (3, 4, 5, 6)]
    assert all(a < b for a, b in zip(cx, cx[1:]))
    assert 0.3 < cx[0] < cx[-1] < 0.7


def test_boxes_skipped_without_a_nearby_good_frame():
    img = np.stack([skeleton()] + [np.full((33, 4), np.nan)] * 5)
    ts = np.array([0.0, 4.0, 4.1, 4.2, 4.3, 4.4])
    bad = np.arange(6) > 0
    assert F.interpolated_boxes(img, ts, bad, W, H) == {}


def test_accept_applies_gates_and_lowers_visibility():
    cand = skeleton(vis=0.9)
    box = (0, 0, W, H)
    out = F.accept(cand, box, W, H, torso_med=0.0, aspect=ASPECT, bone_med=None)
    assert out is not None
    assert out[11:29, 3] == pytest.approx(0.9 * F.FALLBACK_VIS_SCALE)
    flipped = cand.copy()
    flipped[:, 1] = 1.0 - flipped[:, 1]  # upside-down skeleton is rejected
    assert F.accept(flipped, box, W, H, 0.0, ASPECT, None) is None
    weak = skeleton(vis=0.2)
    assert F.accept(weak, box, W, H, 0.0, ASPECT, None) is None


class _Sess:
    """Stand-in for the RTMPose session returning a fixed upright skeleton in crop space."""

    class _In:
        name = "input"

    def get_inputs(self):
        return [self._In()]

    def run(self, _o, feed):
        n = feed["input"].shape[0]
        sx = np.zeros((n, 26, 384))
        sy = np.zeros((n, 26, 512))
        # every keypoint on the crop centre except a vertical spine, enough for gates off (no gates tested here)
        sx[:, :, 192] = 1.0
        sy[:, :, 256] = 1.0
        return sx, sy


def test_never_replaces_frames_blazepose_scored(monkeypatch):
    good = skeleton()
    gap = np.full((33, 4), np.nan)
    gap[:, 3] = 0
    seq = [good] * 5 + [gap] * 3 + [good] * 5
    df = table(seq)

    class Meta:
        aspect, width, height = ASPECT, W, H

    frame = np.zeros((H, W, 3), np.uint8)
    monkeypatch.setattr("ergocheck.ingest.iter_frames", lambda p, m: iter([(frame, 0.0)] * len(seq)))
    # candidates always pass the gates -> the missing frames are filled, scored ones must stay byte-identical
    monkeypatch.setattr(F, "accept", lambda cand, *a, **k: np.where(np.isnan(cand), 0.5, cand) * 0 + 0.5)
    out, st = F.augment_landmarks(df, None, Meta(), session=_Sess())
    assert st.bad == 3 and st.recovered == 3 and st.frames == [5, 6, 7]
    ref = df.sort_values(["frame_idx", "landmark_id"]).reset_index(drop=True)
    scored = ~ref["frame_idx"].isin([5, 6, 7])
    cols = [c for c in ref.columns]
    pd.testing.assert_frame_equal(out.loc[scored, cols], ref.loc[scored, cols])
    assert (out.loc[scored, F.PROVENANCE_COL] == 0).all()
    assert (out.loc[~scored, F.PROVENANCE_COL] == 1).all()
    assert (out.loc[~scored, "world_visibility"] == 0).all()


def test_no_bad_frames_changes_nothing(monkeypatch):
    df = table([skeleton()] * 6)

    class Meta:
        aspect, width, height = ASPECT, W, H

    out, st = F.augment_landmarks(df, None, Meta(), session=_Sess())
    assert st.bad == 0 and st.recovered == 0
    assert (out[F.PROVENANCE_COL] == 0).all()
    assert R.arrays_from_df(out)[2] == pytest.approx(R.arrays_from_df(df)[2], nan_ok=True)
