"""Tests for multi-person tracking and subject selection (synthetic tracks)."""

import numpy as np
import pytest

from ergocheck.tracking import (
    Detection,
    build_tracks,
    detect_cuts,
    is_plausible,
    distinct_people,
    nms_detections,
    same_person,
    select_subject,
)

FPS = 10.0


def person(cx, cy, h=0.5, swing=0.0, phase=0.0):
    """Standing person: 33 keypoints around (cx, cy); arms swing vertically."""
    kp = np.zeros((33, 3))
    kp[:, 0] = cx
    kp[:, 1] = cy
    kp[:, 2] = 0.95
    w = 0.08 * h
    kp[11] = (cx - w, cy - 0.30 * h, 0.95)   # shoulders
    kp[12] = (cx + w, cy - 0.30 * h, 0.95)
    kp[23] = (cx - w, cy + 0.05 * h, 0.95)   # hips
    kp[24] = (cx + w, cy + 0.05 * h, 0.95)
    kp[25] = (cx - w, cy + 0.30 * h, 0.95)   # knees
    kp[26] = (cx + w, cy + 0.30 * h, 0.95)
    for i, side in ((13, -1), (14, 1)):       # elbows
        kp[i] = (cx + side * 2 * w, cy - 0.1 * h + swing * np.sin(phase), 0.95)
    for i, side in ((15, -1), (16, 1)):       # wrists
        kp[i] = (cx + side * 2 * w, cy + 0.05 * h + swing * np.sin(phase), 0.95)
    kp[0] = (cx, cy - 0.45 * h, 0.95)         # head
    kp[27] = (cx - w, cy + 0.5 * h, 0.95)     # ankles
    kp[28] = (cx + w, cy + 0.5 * h, 0.95)
    return Detection(kp=kp)


def run(scenario, n, fps=FPS):
    """scenario(f) -> list of Detection. Returns (tracks, timestamps)."""
    ts = [i / fps for i in range(n)]
    dets = [scenario(f) for f in range(n)]
    return build_tracks(dets, ts), ts


def test_static_bystander_vs_moving_worker_auto_picks_mover():
    def scen(f):
        # bystander is slightly larger (closer to camera) but static
        return [
            person(0.25, 0.5, h=0.6),
            person(0.7, 0.5 + 0.08 * np.sin(f * 0.5), h=0.5, swing=0.06, phase=f * 0.8),
        ]
    tracks, ts = run(scen, 60)
    assert len(tracks) == 2
    sel = select_subject(tracks, 60, ts, "auto")
    assert sel.method == "auto"
    mover = next(t for t in tracks if np.mean([d.center[0] for d in t.dets]) > 0.5)
    assert sel.chosen_id == mover.id
    largest = select_subject(tracks, 60, ts, "largest")
    assert largest.chosen_id != mover.id


def test_detection_order_does_not_matter():
    def scen(f):
        a, b = person(0.25, 0.5), person(0.7, 0.5, swing=0.05, phase=f)
        return [a, b] if f % 2 else [b, a]
    tracks, _ = run(scen, 40)
    assert len(tracks) == 2
    assert all(len(t.frames) == 40 for t in tracks)


def test_crossing_paths_keep_identity():
    n = 80

    def scen(f):
        u = f / (n - 1)
        # A moves left->right, B right->left, same row, passing in the middle
        return [person(0.2 + 0.6 * u, 0.5), person(0.8 - 0.6 * u, 0.5, h=0.45)]
    tracks, _ = run(scen, n)
    assert len(tracks) == 2
    for t in tracks:
        xs = np.array([d.center[0] for d in t.dets])
        # a consistent identity moves monotonically (no swap at the crossing)
        dx = np.diff(xs)
        assert (dx > 0).all() or (dx < 0).all()


def test_gap_tolerated_but_long_gap_splits():
    def scen_short(f):
        return [] if 20 <= f < 24 else [person(0.5, 0.5, swing=0.05, phase=f)]  # 0.4 s gap
    tracks, _ = run(scen_short, 50)
    assert len(tracks) == 1 and len(tracks[0].frames) == 46

    def scen_long(f):
        return [] if 20 <= f < 30 else [person(0.5, 0.5, swing=0.05, phase=f)]  # 1.0 s gap
    ts = [i / FPS for i in range(60)]
    dets = [scen_long(f) for f in range(60)]
    assert len(build_tracks(dets, ts, stitch=False)) == 2  # tracker alone splits
    assert len(build_tracks(dets, ts)) == 1  # fragments of one person are stitched

    def scen_huge(f):
        return [] if 20 <= f < 130 else [person(0.5, 0.5, swing=0.05, phase=f)]  # 11 s gap
    tracks, _ = run(scen_huge, 160)
    assert len(tracks) == 2


def test_short_tracks_dropped_and_new_track_started():
    def scen(f):
        dets = [person(0.3, 0.5, swing=0.05, phase=f)]
        if 10 <= f < 13:  # 0.3 s flicker: spurious detection elsewhere
            dets.append(person(0.8, 0.5))
        return dets
    tracks, _ = run(scen, 40)
    assert len(tracks) == 1 and len(tracks[0].frames) == 40


def test_tiny_far_away_mover_ignored_by_auto():
    def scen(f):
        return [
            person(0.3, 0.5, h=0.6, swing=0.02, phase=f * 0.8),
            person(0.8, 0.4, h=0.1, swing=0.02, phase=f * 0.8),
        ]
    tracks, ts = run(scen, 50)
    sel = select_subject(tracks, 50, ts, "auto")
    big = max(tracks, key=lambda t: t.mean_area)
    assert sel.chosen_id == big.id


def test_select_by_id_and_unknown_id():
    tracks, ts = run(lambda f: [person(0.3, 0.5), person(0.7, 0.5)], 30)
    assert select_subject(tracks, 30, ts, "1").chosen_id == 1
    assert select_subject(tracks, 30, ts, 0).method == "id"
    with pytest.raises(ValueError):
        select_subject(tracks, 30, ts, "7")


def test_point_selection_first_frame_and_time():
    n = 60

    def scen(f):
        dets = []
        if f < 30:
            dets.append(person(0.25, 0.5))
        dets.append(person(0.75, 0.5))
        if f >= 30:
            dets.append(person(0.25, 0.5))
        return dets
    # person at 0.25 is absent for frames 30.. -> separate tracks after 1 s gap? no: 3 s run
    tracks, ts = run(scen, n)
    left = [t for t in tracks if t.dets[0].center[0] < 0.5]
    assert len(left) == 1  # same position, continuous
    sel = select_subject(tracks, n, ts, point=(0.26, 0.5))
    assert sel.method == "point" and sel.chosen_id == left[0].id
    right = next(t for t in tracks if t.dets[0].center[0] > 0.5)
    sel = select_subject(tracks, n, ts, point=(0.74, 0.55), point_time=4.0)
    assert sel.chosen_id == right.id
    # point near nobody: nearest track wins
    sel = select_subject(tracks, n, ts, point=(0.6, 0.5))
    assert sel.chosen_id == right.id


def test_point_at_time_picks_person_present_then():
    def scen(f):
        dets = [person(0.7, 0.5)]
        if f >= 40:
            dets.append(person(0.3, 0.5))
        return dets
    tracks, ts = run(scen, 80)
    late = next(t for t in tracks if t.first_frame >= 40)
    sel = select_subject(tracks, 80, ts, point=(0.3, 0.5), point_time=6.0)
    assert sel.chosen_id == late.id
    # without time: first visible frame of each track, left person's box contains it
    sel = select_subject(tracks, 80, ts, point=(0.3, 0.5))
    assert sel.chosen_id == late.id


def test_subjects_json_schema():
    tracks, ts = run(lambda f: [person(0.3, 0.5, swing=0.04, phase=f)], 50)
    sel = select_subject(tracks, 50, ts)
    d = sel.to_dict(ts)
    assert d["version"] == 1 and d["chosen_id"] == 0 and d["method"] == "auto"
    t = d["tracks"][0]
    assert {"id", "first_frame", "last_frame", "coverage", "motion_score",
            "mean_area", "boxes"} <= set(t)
    # sampled about every 0.5 s (5 frames at 10 fps) plus the last frame
    frames = [b[0] for b in t["boxes"]]
    assert frames[0] == 0 and frames[-1] == 49 and len(frames) <= 12
    assert all(len(b) == 5 and 0 <= min(b[1:]) and max(b[1:]) <= 1 for b in t["boxes"])


def test_no_detections():
    tracks, ts = run(lambda f: [], 10)
    sel = select_subject(tracks, 10, ts)
    assert sel.chosen_id is None and sel.to_dict(ts)["tracks"] == []


def test_cli_subject_option_parsing():
    import typer

    from ergocheck.cli import _parse_subject

    assert _parse_subject("auto", None, None) == ("auto", None)
    assert _parse_subject("2", "0.4,0.6", 3.0) == ("2", (0.4, 0.6))
    for bad in [("auto", "0.4", None), ("auto", "1.5,0.2", None),
                ("auto", None, 2.0), ("nobody", None, None)]:
        with pytest.raises(typer.BadParameter):
            _parse_subject(*bad)


def hybrid(upper_cx, lower_cx, cy=0.5, h=0.5):
    """Head and shoulders of one person on the legs of another far away."""
    a, b = person(upper_cx, cy, h), person(lower_cx, cy, h)
    kp = b.kp.copy()
    kp[[0, 11, 12]] = a.kp[[0, 11, 12]]
    return Detection(kp=kp)


def test_nms_drops_duplicate_detections():
    a = person(0.5, 0.5)
    dup = person(0.505, 0.5)
    dup.kp[:, 2] = 0.6  # less visible duplicate
    other = person(0.2, 0.5)
    kept = nms_detections([dup, a, other])
    assert len(kept) == 2 and a in kept and dup not in kept


def test_implausible_anatomy_rejected():
    assert is_plausible(person(0.5, 0.5))
    bad = person(0.5, 0.5)
    bad.kp[27:29, 0] += 0.4  # feet from someone else, far to the side
    bad = Detection(kp=bad.kp)
    assert not is_plausible(bad)
    tiny_legs = person(0.5, 0.5)
    tiny_legs.kp[[25, 26, 27, 28], 1] = tiny_legs.kp[[23, 24, 23, 24], 1] + 0.005
    assert not is_plausible(Detection(kp=tiny_legs.kp))


def test_hybrid_pose_is_split_not_scored_as_motion():
    """Presenter (upper body only, behind a table) gets legs from a walker for a while."""
    def upper_only(cx, f):
        d = person(cx, 0.5, h=0.4, swing=0.01, phase=f)
        d.kp[[25, 26, 27, 28], 2] = 0.0  # legs hidden behind the table
        return Detection(kp=d.kp)

    def scen(f):
        if 20 <= f < 40:
            return [hybrid(0.7, 0.58 - 0.002 * (f - 20), h=0.4)]  # her head + walker's legs
        return [upper_only(0.7, f)]
    tracks, ts = run(scen, 60)
    assert len(tracks) == 1 and len(tracks[0].frames) == 60
    # the stitched frames are upper-body only: no lower body motion enters the score
    assert all(d.upper_only for d in tracks[0].dets[20:40])
    sel = select_subject(tracks, 60, ts)
    assert sel.chosen.motion_score < 0.3


def test_stitching_fragments_after_scale_jump_and_cut():
    # one person, a hard glitch splits the track; a zoom cut changes scale
    n = 60
    cuts = {30}

    def scen(f):
        h = 0.5 if f < 30 else 0.9
        return [person(0.5, 0.5, h=h, swing=0.03, phase=f)]
    ts = [i / FPS for i in range(n)]
    dets = [scen(f) for f in range(n)]
    assert len(build_tracks(dets, ts, cuts=cuts, stitch=False)) == 2
    tracks = build_tracks(dets, ts, cuts=cuts)
    assert len(tracks) == 1 and len(tracks[0].frames) == n
    # a hard (different scene) cut is never bridged
    tracks = build_tracks(dets, ts, cuts=cuts, hard_cuts=cuts)
    assert len(tracks) == 2


def test_stitch_does_not_merge_simultaneous_people():
    tracks, _ = run(lambda f: [person(0.3, 0.5), person(0.7, 0.5)], 40)
    assert len(tracks) == 2


def test_motion_ignores_sway_and_prefers_full_body():
    def scen(f):
        sway = person(0.3 + 0.004 * np.sin(f), 0.5, swing=0.01, phase=f)  # jitter only
        walker = person(0.7, 0.5 + 0.05 * np.sin(f * 0.3), h=0.5, swing=0.05, phase=f * 0.6)
        return [sway, walker]
    tracks, ts = run(scen, 80)
    sel = select_subject(tracks, 80, ts)
    walker_t = max(tracks, key=lambda t: np.mean([d.center[0] for d in t.dets]))
    assert sel.chosen_id == walker_t.id


def test_detect_cuts():
    a = np.full((90, 160, 3), 255, np.uint8)
    b = np.zeros((90, 160, 3), np.uint8)
    cuts, hard = detect_cuts([a, a, a, b, b])
    assert cuts == {3} and hard == {3}
    c = a.copy()
    c[:, :40] = 0  # reframing inside one scene: big pixel change, similar colours
    cuts, hard = detect_cuts([a, a, c, c])
    assert cuts == {2}


def test_cut_detector_matches_detect_cuts():
    from ergocheck.tracking import CutDetector

    a = np.zeros((72, 128, 3), np.uint8)
    b = np.full((72, 128, 3), 255, np.uint8)
    frames = [a, a, b, b, a]
    det = CutDetector()
    for f in frames:
        det.update(f)
    assert (det.cuts, det.hard) == detect_cuts(iter(frames))
    assert det.cuts == {2, 4}


def test_long_gap_bridged_only_when_alone():
    # worker hidden behind a shelf for 4 s and back at the same spot: one person
    def alone(f):
        return [] if 30 <= f < 70 else [person(0.5, 0.5, swing=0.05, phase=f)]
    ts = [i / FPS for i in range(110)]
    dets = [alone(f) for f in range(110)]
    assert len(build_tracks(dets, ts, stitch=False)) == 2
    assert len(build_tracks(dets, ts)) == 1

    # somebody else walks through the gap: do not guess
    def crowded(f):
        out = alone(f)
        if 35 <= f < 65:
            out.append(person(0.8, 0.5, swing=0.05, phase=f))
        return out
    dets = [crowded(f) for f in range(110)]
    assert len(build_tracks(dets, ts)) == 3


def test_ghost_skeleton_is_the_same_person():
    real = person(0.5, 0.5, h=0.5)
    ghost = person(0.51, 0.5, h=0.3)  # smaller duplicate on the same spot
    assert same_person(real, ghost)
    assert len(distinct_people([real, ghost])) == 1
    # a neighbour two torso widths away is a different person
    assert len(distinct_people([real, person(0.75, 0.5, h=0.5)])) == 2
    # a tiny fragment or a low-visibility ghost is not a second person
    assert len(distinct_people([real, person(0.8, 0.5, h=0.1)])) == 1
    faint = person(0.8, 0.5, h=0.5)
    faint.kp[:, 2] = 0.3
    assert len(distinct_people([real, Detection(kp=faint.kp)])) == 1
