"""Tests for the temporal plausibility layer (synthetic skeletons, 30 fps, 360x640)."""

import json

import numpy as np
import pandas as pd

from ergocheck.ergo import hold_short_gaps, score_all_frames
from ergocheck.plausibility import NAMES, apply_plausibility, suspicious_frames_json

ASPECT = 360 / 640
FPS = 30.0

# base standing pose, image coords (x, y) and world coords (metres, hip-relative, y down)
IMG = {11: (.55, .30), 12: (.45, .30), 23: (.53, .55), 24: (.47, .55), 13: (.57, .42), 14: (.43, .42),
       15: (.58, .52), 16: (.42, .52), 25: (.53, .72), 26: (.47, .72), 27: (.53, .90), 28: (.47, .90), 0: (.50, .22)}
WORLD = {11: (.18, -.5, 0), 12: (-.18, -.5, 0), 23: (.1, 0, 0), 24: (-.1, 0, 0), 13: (.2, -.25, 0), 14: (-.2, -.25, 0),
         15: (.22, -.02, 0), 16: (-.22, -.02, 0), 25: (.1, .4, 0), 26: (-.1, .4, 0), 27: (.1, .8, 0), 28: (-.1, .8, 0),
         0: (0, -.75, 0)}

HAND = {17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16}


def make_clip(T=120, wrist=None, vis=0.9):
    """Standing person. wrist: optional fn(t) -> (x, y, world_x, world_y) or None, overriding landmark 15."""
    rows = []
    rng = np.random.default_rng(0)
    for t in range(T):
        sway = 0.004 * np.sin(t / 15)
        for lid in range(33):
            src = HAND.get(lid, lid)   # hand points follow their wrist
            base = IMG.get(src, (0.5 + 0.01 * (lid % 5), 0.3 + 0.01 * (lid % 7)))
            wx, wy, wz = WORLD.get(src, (0, -.5, 0))
            x, y = base[0] + sway, base[1]
            if lid == 15 and wrist is not None:
                ov = wrist(t)
                if ov is not None:
                    x, y, wx, wy = ov
            x += rng.normal(0, .001)
            y += rng.normal(0, .001)
            rows.append({"frame_idx": t, "timestamp_s": t / FPS, "landmark_id": lid, "landmark_name": NAMES[lid],
                         "img_x": x, "img_y": y, "img_z": 0.0, "img_visibility": vis,
                         "world_x": wx, "world_y": wy, "world_z": wz, "world_visibility": vis})
    return pd.DataFrame(rows)


def spike(frames, to=(.50, .28, .26, -.6)):
    return lambda t: to if t in frames else None


def col(df, lid, c="img_y"):
    return df[df.landmark_id == lid].sort_values("frame_idx")[c].to_numpy()


def test_two_frame_spike_removed():
    df = make_clip(wrist=spike({50, 51}))
    assert col(df, 15)[50] < 0.3                      # the spike is in the input
    res = apply_plausibility(df, ASPECT)
    y = col(res.df, 15)
    assert abs(y[50] - 0.52) < 0.03 and abs(y[51] - 0.52) < 0.03
    assert any(e["part"] == "left_arm" and e["start_frame"] <= 50 and e["end_frame"] >= 51 for e in res.events)


def test_nine_frame_background_attachment_removed():
    # elbow low-visibility while the wrist sits on a wall sign for 9 frames
    df = make_clip(wrist=spike(set(range(60, 69))))
    df.loc[(df.landmark_id == 13) & df.frame_idx.between(60, 68), "img_visibility"] = 0.2
    res = apply_plausibility(df, ASPECT)
    y = col(res.df, 15)
    assert np.all((np.abs(y[60:69] - 0.52) < 0.04) | np.isnan(y[60:69]))
    assert np.all(y[:55] > 0.45)


def test_lr_swap_flagged_not_corrected():
    df = make_clip()
    for t in range(60, 80):
        for a, b in ((11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)):
            for c in ("img_x", "img_y", "world_x", "world_y"):
                ia = (df.frame_idx == t) & (df.landmark_id == a)
                ib = (df.frame_idx == t) & (df.landmark_id == b)
                va, vb = df.loc[ia, c].iloc[0], df.loc[ib, c].iloc[0]
                df.loc[ia, c], df.loc[ib, c] = vb, va
    res = apply_plausibility(df, ASPECT)
    sw = [e for e in res.events if e["kind"] == "lr_swap"]
    assert sw and all(not e["corrected"] and e["severity"] == "warn" for e in sw)
    # data not relabelled: left shoulder at frame 65 is still on the left of the image (x < 0.5)
    assert col(res.df, 11, "img_x")[65] < 0.5


def test_overhead_reach_not_removed():
    # wrist rises slowly overhead over 40 frames and stays, arm foreshortened in 3D
    def reach(t):
        k = min(max((t - 30) / 40, 0), 1)
        return (.58, .52 - .42 * k, .22, -.02 - .5 * k) if t >= 30 else None
    df = make_clip(wrist=reach)
    res = apply_plausibility(df, ASPECT)
    y = col(res.df, 15)
    assert y[100] < 0.15 and y[70] < 0.15       # still overhead
    assert not [e for e in res.events if e["severity"] == "warn"]


def test_gap_bridged_and_long_gap_left_missing():
    df = make_clip(T=120)
    df.loc[(df.landmark_id == 15) & df.frame_idx.between(40, 43), "img_visibility"] = 0.1
    df.loc[(df.landmark_id == 15) & df.frame_idx.between(70, 90), "img_visibility"] = 0.1
    res = apply_plausibility(df, ASPECT)
    y = col(res.df, 15)
    assert np.all(np.isfinite(y[40:44])) and np.all(np.abs(y[40:44] - 0.52) < 0.03)
    assert np.isnan(y[75])
    conf = col(res.df, 15, "conf")
    assert conf[41] < 0.5 and conf[75] == 0


def test_clean_clip_unchanged():
    df = make_clip()
    res = apply_plausibility(df, ASPECT)
    assert not res.events
    assert np.nanmax(np.abs(col(res.df, 15) - col(df, 15))) < 0.01


def test_suspicious_json_schema():
    res = apply_plausibility(make_clip(wrist=spike({50, 51})), ASPECT)
    j = json.loads(json.dumps(suspicious_frames_json(res, FPS, 120)))
    assert j["version"] == 1 and j["frames_total"] == 120
    assert j["frame_cols"] == ["frame_idx", "confidence", "flags"]
    assert all(len(f) == 3 for f in j["frames"])
    ev = j["events"][0]
    for k in ("start_frame", "end_frame", "t_start", "t_end", "part", "kind", "severity", "corrected", "landmarks", "reason"):
        assert k in ev
    assert j["summary"]["warn_events"] >= 1


def test_regression_fixture_counts():
    """Small fixed fixture: event spans must not drift unnoticed."""
    res = apply_plausibility(make_clip(wrist=spike({50, 51, 100})), ASPECT)
    warn = [e for e in res.events if e["severity"] == "warn"]
    assert sorted((e["start_frame"], e["end_frame"]) for e in warn) == [(50, 51), (100, 100)]


# --- scoring: short losses are held, long ones are marked not measured ---

def test_hold_short_gaps_interpolates_and_marks():
    vals = np.array([10., 0, 0, 40] + [0.] * 12 + [5.])
    meas = np.array([True, False, False, True] + [False] * 12 + [True])
    out, st = hold_short_gaps(vals, meas, np.array(["right"] * 17), np.arange(17))
    assert list(out[:4]) == [10, 20, 30, 40] and st[1] == "held"
    assert st[8] == "not_measured" and out[8] == 0          # 12-frame gap stays neutral and flagged


def test_score_all_frames_flags_not_measured_columns():
    df = make_clip(T=60)
    drop = list(range(20, 24)) + list(range(40, 60))
    df.loc[df.landmark_id.isin([13, 14, 15, 16]) & df.frame_idx.isin(drop), ["img_x", "img_y"]] = np.nan
    s = score_all_frames(df, angles="2d")
    assert {"side_used", "angles_not_measured", "angles_held"} <= set(s.columns)
    s = s.fillna({"angles_not_measured": "", "angles_held": ""})
    assert "upper_arm" in s.loc[s.frame_idx == 21, "angles_held"].iloc[0]
    assert s.loc[s.frame_idx == 21, "angles_not_measured"].iloc[0] == ""
    assert "upper_arm" in s.loc[s.frame_idx == 50, "angles_not_measured"].iloc[0]
    assert s.loc[s.frame_idx == 5, "angles_not_measured"].iloc[0] == ""


def flip_torso(df, frames, shoulder_y=.70, hip_y=.45, dx=0.0):
    """Put the shoulders below the hips on `frames` (an upside-down skeleton); dx leans them sideways."""
    for t in frames:
        for lid, y in ((11, shoulder_y), (12, shoulder_y), (23, hip_y), (24, hip_y)):
            m = (df.frame_idx == t) & (df.landmark_id == lid)
            df.loc[m, "img_y"] = y
            if lid in (11, 12):
                df.loc[m, "img_x"] += dx
    return df


def test_inverted_skeleton_dropped_and_flagged():
    df = flip_torso(make_clip(T=150), range(40, 100))
    res = apply_plausibility(df, ASPECT)
    ev = [e for e in res.events if e["kind"] == "inverted"]
    assert len(ev) == 1 and ev[0]["severity"] == "warn"
    assert ev[0]["start_frame"] == 40 and ev[0]["end_frame"] == 99
    sh = col(res.df, 11)
    assert np.all(np.isnan(sh[40:100]))          # not scored
    assert np.all(np.isfinite(sh[:36])) and np.all(np.isfinite(sh[104:]))
    sj = suspicious_frames_json(res, FPS, 150)
    assert sj["summary"]["warn_events"] >= 1
    assert any(f[2] & 16 for f in sj["frames"])


def test_deep_forward_bend_is_kept():
    # a stoop: trunk about 125 deg from upright for 2 s, with a 150 deg moment (shoulders below the hips)
    df = make_clip(T=150)
    flip_torso(df, range(50, 100), shoulder_y=.648, hip_y=.55, dx=.249)
    flip_torso(df, range(70, 80), shoulder_y=.654, hip_y=.55, dx=.107)
    res = apply_plausibility(df, ASPECT)
    assert not [e for e in res.events if e["kind"] == "inverted"]
    assert np.all(np.isfinite(col(res.df, 11)[60:90]))


def test_short_inverted_blip_is_bridged():
    df = flip_torso(make_clip(T=120), range(60, 63))
    res = apply_plausibility(df, ASPECT)
    assert any(e["kind"] == "inverted" for e in res.events)
    assert np.all(np.isfinite(col(res.df, 11)[55:70]))   # short run bridged by the smoother
