"""Held-out suite plumbing: trial lists, camera-aware ids/paths, suite selection, sync keys."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ergocheck.bench import andy, suite, view


def test_heldout_trials_are_new_participants_only():
    held = {andy.trial_participant(t) for t in andy.SUBSETS["heldout"]}
    tuned = {andy.trial_participant(t) for t in andy.SUBSETS["quick"] + andy.SUBSETS["full"]}
    assert len(held) >= 3
    assert not held & tuned
    assert len(andy.SUBSETS["heldout"]) >= 6


def test_heldout_has_two_viewpoints_and_setups():
    assert andy.SUBSET_CAMERAS["heldout"] == ("camera1", "camera2")
    assert andy.SUBSET_CAMERAS["quick"] == ("camera1",)
    setups = {t.split("_")[3] for t in andy.SUBSETS["heldout"]}
    assert setups == {"A", "B"}


def test_clip_id_and_video_path_keep_camera1_keys():
    t = "Participant_1_Setup_A_Seq_1_Trial_1"
    assert andy.clip_id(t) == t
    assert andy.clip_id(t, "camera2") == f"{t}.camera2"
    root = Path("/d")
    assert andy.video_path(root, t).name == f"{t}.camera1.mp4"
    assert andy.video_path(root, t, "camera2").name == f"{t}.camera2.mp4"


def test_resolve_subset():
    assert suite.resolve_subset("tuning", "full") == "full"
    assert suite.resolve_subset("heldout", "quick") == "heldout"
    with pytest.raises(ValueError):
        suite.resolve_subset("bogus", "quick")
    assert suite.clip_suite("heldout") == "heldout" and suite.clip_suite("quick") == "tuning"


def test_windows_cover_every_heldout_trial_once():
    w = suite.ANDY_WINDOWS["heldout"]
    assert [t for t, _, _ in w] == andy.SUBSETS["heldout"]
    tuned = {t for k in ("quick", "full") for t, _, _ in suite.ANDY_WINDOWS[k]}
    assert not tuned & {t for t, _, _ in w}


def test_val_suite_is_the_training_side_participant_only():
    parts = {andy.trial_participant(t) for t in andy.SUBSETS["val"]}
    assert parts == {"8524"}
    bench = {andy.trial_participant(t) for k in ("quick", "full", "heldout") for t in andy.SUBSETS[k]}
    assert not parts & bench
    assert suite.resolve_subset("val", "quick") == "val" and suite.clip_suite("val") == "val"
    assert [t for t, _, _ in suite.ANDY_WINDOWS["val"]] == andy.SUBSETS["val"]
    assert andy.SUBSET_CAMERAS["val"] == ("camera1", "camera2")


def test_camera_filter():
    assert suite._andy_cameras("heldout", "camera2") == ("camera2",)
    assert suite._andy_cameras("heldout") == ("camera1", "camera2")
    assert suite._andy_cameras("quick", "camera2") == ()


def test_estimate_offset_recovers_known_shift():
    fps, n = 30.0, 900
    tv = np.arange(n) / fps
    rng = np.random.default_rng(0)
    sig = np.convolve(rng.normal(size=4000), np.ones(60) / 60, mode="same")  # smooth, 100 Hz
    xs_t = np.arange(len(sig)) / 100.0
    off = 7.3
    z_video = np.interp(tv + off, xs_t, sig)
    y = -z_video * 0.5 + 0.8  # image y is flipped: shoulder-centre height = -(yl+yr)/2
    rows = [pd.DataFrame({"frame_idx": np.arange(n), "landmark_name": nm, "img_x": np.full(n, 0.5),
                          "img_y": y, "img_visibility": np.ones(n)}) for nm in ("left_shoulder", "right_shoulder")]
    est = view.estimate_offset(pd.concat(rows), fps, xs_t, sig, search=(-10, 20))
    assert est["offset"] == pytest.approx(off, abs=0.1)
    assert est["r"] > 0.95
