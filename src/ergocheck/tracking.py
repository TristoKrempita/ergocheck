"""Multi-person tracking and subject selection.

Pure numpy/scipy (no MediaPipe import) so it can be tested on synthetic data.
Keypoints are normalised image coordinates (x, y in 0-1) plus visibility;
distances are computed in an isotropic space (x scaled by the frame aspect ratio).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

# BlazePose indices used for scoring
L_SHOULDER, R_SHOULDER = 11, 12
MOTION_POINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26]  # shoulders, elbows, wrists, hips, knees
L_HIP, R_HIP = 23, 24
VIS_MIN = 0.3
UPPER_MOTION = [11, 12, 13, 14, 15, 16]
STITCH_MAX_GAP_S = 2.0
STITCH_LONG_GAP_S = 8.0  # longer gaps are bridged only when nobody else is around meanwhile
SAME_PERSON_DIST = 0.6  # centres closer than this x torso length are the same person
DISTINCT_MIN_SCALE = 0.4  # a second person must be at least this fraction of the largest one
DISTINCT_MIN_VIS = 0.5
HARD_CUT_OVERLAP = 0.6  # colour histogram overlap below this across a cut = new scene
CUT_THRESHOLD = 8.0  # mean abs grey difference (0-255) between thumbnails of adjacent frames
BOX_SAMPLE_S = 0.5

_INVALID = 1e6


NOSE = 0
UPPER_IDS = list(range(0, 23))  # head, shoulders, elbows, wrists, hands
LOWER_IDS = [25, 26, 27, 28]  # knees, ankles (hip estimates are unreliable behind tables)


@dataclass(eq=False)
class Detection:
    """One person detected in one frame. kp is (33, 3): x, y, visibility.

    Derived (normalised image coords, clipped to the frame):
      box        visible body box (upper body only when knees/ankles are not visible)
      torso_box  shoulders (+ hips when the lower body is visible), padded; used for tracking
      scale      torso length (or an upper-body estimate); normalises distances and motion
    """

    kp: np.ndarray
    payload: Any = None
    aspect: float = 1.0
    box: np.ndarray = field(init=False)
    torso_box: np.ndarray = field(init=False)
    upper_only: bool = field(init=False)
    scale: float = field(init=False)
    center: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        kp = self.kp = np.asarray(self.kp, dtype=float)
        ax = np.array([self.aspect, 1.0])
        self.upper_only = bool(kp[LOWER_IDS, 2].max() < VIS_MIN)

        ids = UPPER_IDS if self.upper_only else list(range(33))
        pts = kp[ids]
        pts = pts[pts[:, 2] >= VIS_MIN, :2]
        if len(pts) < 3:
            pts = kp[:, :2]
        self.box = self._clip(pts.min(axis=0), pts.max(axis=0))

        sh = kp[[L_SHOULDER, R_SHOULDER]]
        sh_mid = sh[:, :2].mean(axis=0)
        if self.upper_only:
            head = kp[NOSE, :2]
            self.scale = max(1.75 * float(np.linalg.norm((head - sh_mid) * ax)), 1e-3)
            core = np.vstack([sh[:, :2], head[None]])
        else:
            hp_mid = kp[[L_HIP, R_HIP], :2].mean(axis=0)
            self.scale = max(float(np.linalg.norm((sh_mid - hp_mid) * ax)), 1e-3)
            core = np.vstack([sh[:, :2], kp[[L_HIP, R_HIP], :2]])
        pad = 0.3 * self.scale
        lo, hi = core.min(axis=0) - pad / ax, core.max(axis=0) + pad / ax
        self.torso_box = self._clip(lo, hi)
        self.center = core.mean(axis=0)

    @staticmethod
    def _clip(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo, hi = np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)
        return np.array([lo[0], lo[1], hi[0], hi[1]])

    @property
    def area(self) -> float:
        return float(max(self.box[2] - self.box[0], 0) * max(self.box[3] - self.box[1], 0))

    @property
    def visibility(self) -> float:
        return float(self.kp[MOTION_POINTS, 2].mean())


def is_plausible(det: Detection) -> bool:
    """Reject skeletons stitched from different people (inconsistent anatomy)."""
    kp, ax = det.kp, np.array([det.aspect, 1.0])
    sh_mid = kp[[L_SHOULDER, R_SHOULDER], :2].mean(axis=0)
    sh_w = float(np.linalg.norm((kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2]) * ax))
    if kp[NOSE, 2] >= VIS_MIN:
        head = float(np.linalg.norm((kp[NOSE, :2] - sh_mid) * ax))
        # head far from the shoulders (a head from one person on another's shoulders)
        if head > 1.3 * det.scale and not det.upper_only:
            return False
        if det.upper_only and head > 1.5 * max(sh_w, 1e-3) + 0.1:
            return False
    if det.upper_only:
        return True
    T = det.scale
    hp_mid = kp[[L_HIP, R_HIP], :2].mean(axis=0)
    # hips narrower/wider than shoulders by a huge factor
    hp_w = float(np.linalg.norm((kp[L_HIP, :2] - kp[R_HIP, :2]) * ax))
    if hp_w > 2.5 * T or sh_w > 2.5 * T:
        return False
    for hip, knee, ank in ((L_HIP, 25, 27), (R_HIP, 26, 28)):
        if kp[knee, 2] >= VIS_MIN:
            thigh = float(np.linalg.norm((kp[hip, :2] - kp[knee, :2]) * ax))
            if not 0.25 * T <= thigh <= 2.5 * T:
                return False
            if kp[ank, 2] >= VIS_MIN:
                shin = float(np.linalg.norm((kp[knee, :2] - kp[ank, :2]) * ax))
                if not 0.25 * T <= shin <= 3.0 * T:
                    return False
    vis_ank = kp[[27, 28], 2] >= VIS_MIN
    if vis_ank.any():
        ank_mid = kp[[27, 28], :2][vis_ank].mean(axis=0)
        # feet horizontally far from the hips (lower body of someone else)
        if abs(ank_mid[0] - hp_mid[0]) * det.aspect > 1.8 * T:
            return False
        if float(np.linalg.norm((ank_mid - hp_mid) * ax)) > 4.0 * T:
            return False
    return True


def same_person(a: Detection, b: Detection) -> bool:
    """Two detections in one frame that are the same person (duplicate/ghost skeleton).

    MediaPipe multi-pose often returns a second skeleton on top of the real one (different
    scale, same centre, or a fragment inside the other's box). Real neighbours stand apart.
    """
    ax = np.array([a.aspect, 1.0])
    dist = float(np.linalg.norm((a.center - b.center) * ax))
    if dist < SAME_PERSON_DIST * max(a.scale, b.scale):
        return True
    iw = min(a.torso_box[2], b.torso_box[2]) - max(a.torso_box[0], b.torso_box[0])
    ih = min(a.torso_box[3], b.torso_box[3]) - max(a.torso_box[1], b.torso_box[1])
    if iw <= 0 or ih <= 0:
        return False
    small = min(
        (a.torso_box[2] - a.torso_box[0]) * (a.torso_box[3] - a.torso_box[1]),
        (b.torso_box[2] - b.torso_box[0]) * (b.torso_box[3] - b.torso_box[1]),
    )
    return small > 0 and iw * ih / small >= 0.6


def distinct_people(dets: list[Detection]) -> list[Detection]:
    """The detections of one frame that are really different, reasonably visible people.

    Drops implausible (stitched) skeletons, low-visibility ghosts, duplicates of the same
    person and fragments much smaller than the largest person.
    """
    cand = [d for d in dets if is_plausible(d) and d.visibility >= DISTINCT_MIN_VIS]
    if not cand:
        return []
    top = max(d.scale for d in cand)
    cand = [d for d in cand if d.scale >= DISTINCT_MIN_SCALE * top]
    kept: list[Detection] = []
    for d in sorted(cand, key=lambda d: -d.visibility):
        if not any(same_person(d, k) for k in kept):
            kept.append(d)
    return kept


def split_hybrid(det: Detection, track: Track, ax: np.ndarray) -> Detection | None:
    """Detect a skeleton stitched from two people and keep only the part matching `track`.

    MediaPipe sometimes returns the head and shoulders of one person joined to the legs
    of another. If the head/shoulders coincide with the track's last pose but the hips
    are far from where that track's hips were (further than a person can move in one
    frame), the lower body belongs to someone else: return an upper-body-only copy.
    """
    if det.upper_only:
        return None
    last = track.dets[-1]
    ref = float(np.median([d.scale for d in track.dets[-5:]]))
    up = [NOSE, L_SHOULDER, R_SHOULDER]
    if det.kp[up, 2].min() < VIS_MIN or last.kp[up, 2].min() < VIS_MIN:
        return None
    upper_d = float(np.linalg.norm((det.kp[up, :2] - last.kp[up, :2]) * ax, axis=1).mean())
    hips_d = float(np.linalg.norm(
        (det.kp[[L_HIP, R_HIP], :2].mean(axis=0) - last.kp[[L_HIP, R_HIP], :2].mean(axis=0)) * ax
    ))
    if upper_d > 0.35 * ref or hips_d < 0.6 * ref:
        return None
    kp = det.kp.copy()
    # carry the track's previous hip offset (hips are a guess here anyway) so the next
    # frame is compared against a sensible reference, and mark the lower body invisible
    off = last.kp[[L_HIP, R_HIP], :2] - last.kp[[L_SHOULDER, R_SHOULDER], :2].mean(axis=0)
    kp[[L_HIP, R_HIP], :2] = det.kp[[L_SHOULDER, R_SHOULDER], :2].mean(axis=0) + off
    kp[[L_HIP, R_HIP] + LOWER_IDS, 2] = 0.0
    return Detection(kp=kp, payload=det.payload, aspect=det.aspect)


def nms_detections(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    """Per-frame: drop duplicates whose torso boxes overlap, keeping the more visible one."""
    order = sorted(dets, key=lambda d: -d.visibility)
    kept: list[Detection] = []
    for d in order:
        if all(box_iou(d.torso_box, k.torso_box) <= iou_thr for k in kept):
            kept.append(d)
    return kept


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)
    dets: list[Detection] = field(default_factory=list)
    # scores (filled by score_tracks)
    coverage: float = 0.0
    motion_score: float = 0.0
    mean_area: float = 0.0
    mean_visibility: float = 0.0
    full_body: float = 0.0  # fraction of frames with the lower body visible

    @property
    def first_frame(self) -> int:
        return self.frames[0]

    @property
    def last_frame(self) -> int:
        return self.frames[-1]

    def det_at(self, frame: int) -> Detection | None:
        try:
            return self.dets[self.frames.index(frame)]
        except ValueError:
            return None


def _velocity(track: Track, ts: np.ndarray) -> np.ndarray:
    """Mean centre velocity (isotropic units / s) over the last few detections."""
    n = min(len(track.frames), 5)
    if n < 2:
        return np.zeros(2)
    dt = ts[track.frames[-1]] - ts[track.frames[-n]]
    if dt <= 0:
        return np.zeros(2)
    return (track.dets[-1].center - track.dets[-n].center) / dt


def build_tracks(
    detections: list[list[Detection]],
    timestamps: list[float] | np.ndarray,
    aspect: float = 1.0,
    max_gap_s: float = 0.5,
    min_len_s: float = 0.5,
    stitch: bool = True,
    cuts: set[int] | None = None,
    hard_cuts: set[int] | None = None,
) -> list[Track]:
    """Link per-frame detections into tracks.

    Per frame, implausible (stitched) skeletons are dropped and duplicates removed by NMS.
    Matching is Hungarian on a cost mixing (1 - torso-box IoU) and centroid distance
    to a constant-velocity prediction. Tracks survive gaps up to max_gap_s; afterwards
    fragments are stitched (see stitch_tracks). Tracks do not continue across `cuts`
    (frame indices that start a new shot). Tracks shorter than min_len_s are
    dropped (kept only if nothing else survives). Tracks are renumbered 0.. in order
    of first appearance.
    """
    ts = np.asarray(timestamps, dtype=float)
    cuts = cuts or set()
    tracks: list[Track] = []
    active: list[Track] = []
    next_id = 0
    ax = np.array([aspect, 1.0])

    for f, raw in enumerate(detections):
        active = [t for t in active if ts[f] - ts[t.last_frame] <= max_gap_s]
        if f in cuts:  # new shot: nobody is tracked across the cut (stitching may rejoin)
            active = []
        dets = []
        for d in raw:
            if not is_plausible(d):
                continue
            for t in active:
                clean = split_hybrid(d, t, ax)
                if clean is not None:
                    d = clean
                    break
            dets.append(d)
        dets = nms_detections(dets)
        assigned: set[int] = set()
        if dets and active:
            cost = np.full((len(active), len(dets)), _INVALID)
            for i, t in enumerate(active):
                last = t.dets[-1]
                dt = ts[f] - ts[t.last_frame]
                shift = _velocity(t, ts) * dt
                pbox = last.torso_box + np.array([shift[0], shift[1], shift[0], shift[1]])
                pcen = last.center + shift
                ref_scale = float(np.median([d.scale for d in t.dets[-5:]]))
                gate = 1.5 * ref_scale + 0.2 * dt
                for j, d in enumerate(dets):
                    # a skeleton whose size jumps is a different person or a stitched pose
                    if not 0.67 <= d.scale / ref_scale <= 1.5:
                        continue
                    iou = box_iou(pbox, d.torso_box)
                    dist = float(np.linalg.norm((pcen - d.center) * ax))
                    if iou >= 0.05 or dist <= gate:
                        cost[i, j] = 0.6 * (1.0 - iou) + 0.4 * min(dist / gate, 1.5)
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < _INVALID / 2:
                    active[i].frames.append(f)
                    active[i].dets.append(dets[j])
                    assigned.add(j)
        for j, d in enumerate(dets):
            if j not in assigned:
                t = Track(id=next_id, frames=[f], dets=[d])
                next_id += 1
                tracks.append(t)
                active.append(t)

    if stitch:
        tracks = stitch_tracks(tracks, ts, aspect, sorted(cuts), sorted(hard_cuts or ()))

    def span(t: Track) -> float:
        return float(ts[t.last_frame] - ts[t.first_frame])

    kept = [t for t in tracks if span(t) >= min_len_s]
    if not kept:
        kept = tracks
    kept.sort(key=lambda t: t.first_frame)
    for new_id, t in enumerate(kept):
        t.id = new_id
    return kept


def _link_cost(
    a: Track, b: Track, ts: np.ndarray, ax: np.ndarray, cuts: list[int], hard: list[int]
) -> float | None:
    """Cost of continuing track a (earlier) with track b, or None if not linkable."""
    gap = ts[b.first_frame] - ts[a.last_frame]
    if gap < 0 or b.first_frame <= a.last_frame or gap > STITCH_LONG_GAP_S:
        return None
    da, db = a.dets[-1], b.dets[0]
    j = bisect_right(hard, a.last_frame)
    if j < len(hard) and hard[j] <= b.first_frame:
        return None  # different scene
    big = max(da.scale, db.scale)
    dist = float(np.linalg.norm((da.center - db.center) * ax))
    i = bisect_right(cuts, a.last_frame)
    across_cut = i < len(cuts) and cuts[i] <= b.first_frame
    if gap > STITCH_MAX_GAP_S:  # long gap (occlusion): stricter, and see stitch_tracks
        ok = not across_cut and dist <= 1.0 * big and 0.67 <= db.scale / da.scale <= 1.5
    elif across_cut:  # same camera position but possibly zoomed
        ok = dist <= 1.2 * big and 0.2 <= db.scale / da.scale <= 5.0
    else:
        ok = dist <= 1.5 * big and 0.6 <= db.scale / da.scale <= 1.67
    return dist / big + gap if ok else None


def stitch_tracks(
    tracks: list[Track],
    ts: np.ndarray,
    aspect: float = 1.0,
    cuts: list[int] | None = None,
    hard_cuts: list[int] | None = None,
) -> list[Track]:
    """Join track fragments of one person.

    Two non-overlapping tracks are linked when the earlier one ends within 2 s of the
    next one starting at a similar position and scale (scale may change across a shot
    cut, e.g. a zoom). Gaps up to 8 s (a worker hidden behind a shelf) are bridged when
    the position and size match closely and no other track exists during the gap.
    Greedy by lowest cost.
    """
    ax = np.array([aspect, 1.0])
    cuts = sorted(cuts or [])
    hard = sorted(hard_cuts or [])
    tracks = sorted(tracks, key=lambda t: t.first_frame)
    while True:
        best, best_cost = None, None
        for i, a in enumerate(tracks):
            for j, b in enumerate(tracks):
                if i == j:
                    continue
                c = _link_cost(a, b, ts, ax, cuts, hard)
                if c is None:
                    continue
                if ts[b.first_frame] - ts[a.last_frame] > STITCH_MAX_GAP_S and any(
                    k is not a and k is not b
                    and k.first_frame <= b.first_frame and k.last_frame >= a.last_frame
                    for k in tracks
                ):
                    continue  # someone else is present during a long gap: not the same person
                # must not overlap in time with any frame of the merged pair
                if set(a.frames) & set(b.frames):
                    continue
                if best_cost is None or c < best_cost:
                    best, best_cost = (i, j), c
        if best is None:
            return tracks
        i, j = best
        a, b = tracks[i], tracks[j]
        a.frames += b.frames
        a.dets += b.dets
        tracks = [t for k, t in enumerate(tracks) if k != j]


# motion weights: trunk and legs count fully, arms little (gesturing is not a work task)
MOTION_WEIGHTS = {11: 1.0, 12: 1.0, 23: 1.0, 24: 1.0, 25: 1.0, 26: 1.0,
                  13: 0.25, 14: 0.25, 15: 0.25, 16: 0.25}


def score_tracks(
    tracks: list[Track],
    n_frames: int,
    timestamps: list[float] | np.ndarray,
    aspect: float = 1.0,
    max_gap_s: float = 0.5,
    window_s: float = 0.5,
    floor: float = 0.1,
    clip: float = 0.5,
) -> None:
    """Fill coverage, mean_area, mean_visibility and motion_score on each track.

    The weighted mean displacement of visible keypoints (shoulders, hips, knees fully,
    elbows and wrists lightly; hips/knees ignored for upper-body-only people) is measured
    over ~window_s windows and normalised by torso length. Sway and jitter below `floor`
    torso lengths per window do not count, and each window is clipped at `clip`
    (tracking glitches are not movement).
    motion_score = sum over windows * coverage * mean visibility * (0.5 + 0.5 * full-body share)
    """
    ts = np.asarray(timestamps, dtype=float)
    ax = np.array([aspect, 1.0])
    ids = list(MOTION_WEIGHTS)
    w_all = np.array([MOTION_WEIGHTS[i] for i in ids])
    for t in tracks:
        t.coverage = len(t.frames) / max(n_frames, 1)
        t.mean_area = float(np.mean([d.area for d in t.dets]))
        t.mean_visibility = float(np.mean([d.visibility for d in t.dets]))
        t.full_body = float(np.mean([not d.upper_only for d in t.dets]))
        total, k0 = 0.0, 0
        for k in range(1, len(t.dets)):
            if ts[t.frames[k]] - ts[t.frames[k - 1]] > max_gap_s:
                k0 = k
                continue
            if ts[t.frames[k]] - ts[t.frames[k0]] < window_s:
                continue
            a, b = t.dets[k0], t.dets[k]
            k0 = k
            ok = (a.kp[ids, 2] >= VIS_MIN) & (b.kp[ids, 2] >= VIS_MIN)
            if a.upper_only or b.upper_only:
                ok &= np.isin(ids, UPPER_MOTION)
            if not ok.any():
                continue
            d = np.linalg.norm((b.kp[ids, :2] - a.kp[ids, :2]) * ax, axis=1) / max(a.scale, b.scale)
            val = min(float((d[ok] * w_all[ok]).sum() / w_all[ok].sum()), clip)
            total += max(val - floor, 0.0)
        # REBA needs the legs: people seen only from the waist up (behind a table) count less
        t.motion_score = float(
            total * t.coverage * t.mean_visibility * (0.5 + 0.5 * t.full_body)
        )


def _dist_to_box(p: np.ndarray, box: np.ndarray, ax: np.ndarray) -> float:
    dx = max(box[0] - p[0], 0.0, p[0] - box[2])
    dy = max(box[1] - p[1], 0.0, p[1] - box[3])
    return float(np.hypot(dx * ax[0], dy * ax[1]))


@dataclass
class SubjectSelection:
    chosen_id: int | None
    method: str
    reason: str
    tracks: list[Track]
    num_frames: int = 0

    @property
    def chosen(self) -> Track | None:
        for t in self.tracks:
            if t.id == self.chosen_id:
                return t
        return None

    def note(self) -> str:
        """One-line description for logs and the report."""
        if self.chosen_id is None:
            return "Subject: none (no people detected)"
        return (
            f"Subject: person {self.chosen_id} of {len(self.tracks)} "
            f"({self.method}: {self.reason})"
        )

    def to_dict(self, timestamps: list[float] | np.ndarray) -> dict:
        ts = np.asarray(timestamps, dtype=float)
        out_tracks = []
        for t in self.tracks:
            boxes = []
            last_t = -1e9
            for k, (f, d) in enumerate(zip(t.frames, t.dets)):
                is_last = k == len(t.frames) - 1
                if ts[f] - last_t >= BOX_SAMPLE_S or (is_last and f != boxes[-1][0]):
                    boxes.append([f] + [round(float(v), 4) for v in d.box])
                    last_t = ts[f]
            out_tracks.append({
                "id": t.id,
                "first_frame": t.first_frame,
                "last_frame": t.last_frame,
                "coverage": round(t.coverage, 4),
                "motion_score": round(t.motion_score, 4),
                "mean_area": round(t.mean_area, 4),
                "boxes": boxes,
            })
        return {
            "version": 1,
            "chosen_id": self.chosen_id,
            "method": self.method,
            "reason": self.reason,
            "tracks": out_tracks,
        }


def select_subject(
    tracks: list[Track],
    n_frames: int,
    timestamps: list[float] | np.ndarray,
    subject: str | int = "auto",
    point: tuple[float, float] | None = None,
    point_time: float | None = None,
    aspect: float = 1.0,
    min_area_frac: float = 0.25,
    max_gap_s: float = 0.5,
) -> SubjectSelection:
    """Pick the subject track. Scores are computed on the tracks in place."""
    ts = np.asarray(timestamps, dtype=float)
    ax = np.array([aspect, 1.0])
    score_tracks(tracks, n_frames, ts, aspect, max_gap_s)
    if not tracks:
        return SubjectSelection(None, "none", "no people detected", [], n_frames)

    if point is not None:
        p = np.asarray(point, dtype=float)
        best, best_key = None, None
        for t in tracks:
            if point_time is None:
                k = 0
            else:
                k = int(np.argmin(np.abs(ts[t.frames] - point_time)))
                if abs(ts[t.frames[k]] - point_time) > max_gap_s:
                    continue  # not visible around that time
            d = t.dets[k]
            key = (_dist_to_box(p, d.box, ax), float(np.linalg.norm((p - d.center) * ax)))
            if best_key is None or key < best_key:
                best, best_key = t, key
        if best is None:  # nobody near that time: fall back to nearest in time
            for t in tracks:
                k = int(np.argmin(np.abs(ts[t.frames] - point_time)))
                d = t.dets[k]
                key = (abs(ts[t.frames[k]] - point_time), _dist_to_box(p, d.box, ax))
                if best_key is None or key < best_key:
                    best, best_key = t, key
        when = f"t={point_time:.2f}s" if point_time is not None else "first visible frame"
        inside = best_key[0] == 0.0
        reason = (
            f"point ({p[0]:.2f},{p[1]:.2f}) at {when} "
            f"{'inside' if inside else 'nearest to'} person {best.id}"
        )
        return SubjectSelection(best.id, "point", reason, tracks, n_frames)

    if isinstance(subject, int) or (isinstance(subject, str) and subject.isdigit()):
        tid = int(subject)
        if not any(t.id == tid for t in tracks):
            raise ValueError(
                f"subject id {tid} not found; tracks: {[t.id for t in tracks]}"
            )
        return SubjectSelection(tid, "id", f"user selected track {tid}", tracks, n_frames)

    if subject == "largest":
        best = max(tracks, key=lambda t: t.mean_area)
        return SubjectSelection(
            best.id, "largest", f"largest mean box area ({best.mean_area:.3f})", tracks, n_frames
        )

    if subject != "auto":
        raise ValueError(f"unknown subject '{subject}' (auto, largest, or a track id)")

    if len(tracks) == 1:
        return SubjectSelection(tracks[0].id, "auto", "only one person tracked", tracks, n_frames)
    # size reference: tracks seen for at least 1 s (brief glitches must not set the bar)
    long_ = [t for t in tracks if ts[t.last_frame] - ts[t.first_frame] >= 1.0] or tracks
    top = max(float(np.median([d.area for d in t.dets])) for t in long_)
    cands = [
        t for t in tracks
        if float(np.median([d.area for d in t.dets])) >= min_area_frac * top
    ]
    best = max(cands, key=lambda t: t.motion_score)
    reason = f"most movement (score {best.motion_score:.2f}"
    if len(cands) < len(tracks):
        reason += f", {len(tracks) - len(cands)} tiny track(s) ignored"
    reason += ")"
    return SubjectSelection(best.id, "auto", reason, tracks, n_frames)


class CutDetector:
    """Incremental shot-cut detection: feed frames in order with update().

    A cut is a large change between adjacent thumbnails. It is "hard" (a different
    scene: nobody should be linked across it) when the colour histograms of the two
    frames barely overlap; a zoom or reframing inside one set is a soft cut.
    """

    def __init__(self, threshold: float = CUT_THRESHOLD):
        self.threshold = threshold
        self.cuts: set[int] = set()
        self.hard: set[int] = set()
        self._i = 0
        self._prev = None
        self._prev_hist = None

    def update(self, frame: np.ndarray) -> None:
        import cv2

        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = cv2.calcHist([small], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel()
        hist /= max(float(hist.sum()), 1.0)
        if self._prev is not None and float(np.abs(gray - self._prev).mean()) > self.threshold:
            self.cuts.add(self._i)
            if float(np.minimum(hist, self._prev_hist).sum()) < HARD_CUT_OVERLAP:
                self.hard.add(self._i)
        self._prev, self._prev_hist = gray, hist
        self._i += 1


def detect_cuts(
    frames_rgb: Iterable[np.ndarray], threshold: float = CUT_THRESHOLD
) -> tuple[set[int], set[int]]:
    """Frame indices that start a new shot, and the subset that is a hard cut."""
    det = CutDetector(threshold)
    for frame in frames_rgb:
        det.update(frame)
    return det.cuts, det.hard
