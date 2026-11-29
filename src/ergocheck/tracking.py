"""Multi-person tracking and subject selection.

Pure numpy/scipy (no MediaPipe import) so it can be tested on synthetic data.
Keypoints are normalised image coordinates (x, y in 0-1) plus visibility;
distances are computed in an isotropic space (x scaled by the frame aspect ratio).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

# BlazePose indices used for scoring
L_SHOULDER, R_SHOULDER = 11, 12
MOTION_POINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26]  # shoulders, elbows, wrists, hips, knees
L_HIP, R_HIP = 23, 24
VIS_MIN = 0.3
BOX_SAMPLE_S = 0.5

_INVALID = 1e6


@dataclass
class Detection:
    """One person detected in one frame. kp is (33, 3): x, y, visibility."""

    kp: np.ndarray
    payload: Any = None
    box: np.ndarray = field(init=False)  # x0, y0, x1, y1 (normalised, clipped)

    def __post_init__(self) -> None:
        self.kp = np.asarray(self.kp, dtype=float)
        pts = self.kp[self.kp[:, 2] >= VIS_MIN, :2]
        if len(pts) < 4:
            pts = self.kp[:, :2]
        lo = np.clip(pts.min(axis=0), 0.0, 1.0)
        hi = np.clip(pts.max(axis=0), 0.0, 1.0)
        self.box = np.array([lo[0], lo[1], hi[0], hi[1]])

    @property
    def area(self) -> float:
        return float(max(self.box[2] - self.box[0], 0) * max(self.box[3] - self.box[1], 0))

    @property
    def center(self) -> np.ndarray:
        """Torso centre when visible, else box centre."""
        ids = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
        k = self.kp[ids]
        k = k[k[:, 2] >= VIS_MIN]
        if len(k) >= 2:
            return k[:, :2].mean(axis=0)
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])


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


def _velocity(track: Track, ts: np.ndarray, aspect: float) -> np.ndarray:
    """Mean centre velocity (isotropic units / s) over the last few detections."""
    n = min(len(track.frames), 5)
    if n < 2:
        return np.zeros(2)
    f0, f1 = track.frames[-n], track.frames[-1]
    dt = ts[f1] - ts[f0]
    if dt <= 0:
        return np.zeros(2)
    v = (track.dets[-1].center - track.dets[-n].center) / dt
    return v


def build_tracks(
    detections: list[list[Detection]],
    timestamps: list[float] | np.ndarray,
    aspect: float = 1.0,
    max_gap_s: float = 0.5,
    min_len_s: float = 0.5,
) -> list[Track]:
    """Link per-frame detections into tracks.

    Matching is Hungarian on a cost mixing (1 - box IoU) and centroid distance
    to a constant-velocity prediction. Tracks survive gaps up to max_gap_s.
    Tracks shorter than min_len_s are dropped (kept only if nothing else survives).
    Returned tracks are renumbered 0.. in order of first appearance.
    """
    ts = np.asarray(timestamps, dtype=float)
    tracks: list[Track] = []
    active: list[Track] = []
    next_id = 0
    ax = np.array([aspect, 1.0])

    for f, dets in enumerate(detections):
        active = [t for t in active if ts[f] - ts[t.last_frame] <= max_gap_s]
        assigned: set[int] = set()
        if dets and active:
            cost = np.full((len(active), len(dets)), _INVALID)
            for i, t in enumerate(active):
                last = t.dets[-1]
                dt = ts[f] - ts[t.last_frame]
                vel = _velocity(t, ts, aspect)
                shift = vel * dt
                pbox = last.box + np.array([shift[0], shift[1], shift[0], shift[1]])
                pcen = last.center + shift
                height = max((last.box[3] - last.box[1]), 0.05)
                gate = 0.5 * height + 0.2 * dt
                for j, d in enumerate(dets):
                    iou = box_iou(pbox, d.box)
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

    def span(t: Track) -> float:
        return float(ts[t.last_frame] - ts[t.first_frame])

    kept = [t for t in tracks if span(t) >= min_len_s]
    if not kept:
        kept = tracks
    kept.sort(key=lambda t: t.first_frame)
    for new_id, t in enumerate(kept):
        t.id = new_id
    return kept


def _torso_length(track: Track, ax: np.ndarray) -> float:
    vals = []
    for d in track.dets:
        k = d.kp
        if min(k[L_SHOULDER, 2], k[R_SHOULDER, 2], k[L_HIP, 2], k[R_HIP, 2]) >= VIS_MIN:
            sh = k[[L_SHOULDER, R_SHOULDER], :2].mean(axis=0)
            hp = k[[L_HIP, R_HIP], :2].mean(axis=0)
            vals.append(float(np.linalg.norm((sh - hp) * ax)))
    if vals:
        return max(float(np.median(vals)), 1e-3)
    heights = [d.box[3] - d.box[1] for d in track.dets]
    return max(0.35 * float(np.median(heights)), 1e-3)


def score_tracks(
    tracks: list[Track],
    n_frames: int,
    timestamps: list[float] | np.ndarray,
    aspect: float = 1.0,
    max_gap_s: float = 0.5,
    deadband: float = 0.005,
) -> None:
    """Fill coverage, mean_area, mean_visibility and motion_score on each track.

    motion_score = (sum of per-frame keypoint displacement / torso length)
                   * coverage * mean visibility
    """
    ts = np.asarray(timestamps, dtype=float)
    ax = np.array([aspect, 1.0])
    for t in tracks:
        t.coverage = len(t.frames) / max(n_frames, 1)
        t.mean_area = float(np.mean([d.area for d in t.dets]))
        t.mean_visibility = float(np.mean([d.kp[MOTION_POINTS, 2].mean() for d in t.dets]))
        torso = _torso_length(t, ax)
        total = 0.0
        for k in range(1, len(t.dets)):
            if ts[t.frames[k]] - ts[t.frames[k - 1]] > max_gap_s:
                continue
            a, b = t.dets[k - 1].kp[MOTION_POINTS], t.dets[k].kp[MOTION_POINTS]
            ok = (a[:, 2] >= VIS_MIN) & (b[:, 2] >= VIS_MIN)
            if not ok.any():
                continue
            disp = np.linalg.norm((b[ok, :2] - a[ok, :2]) * ax, axis=1).mean() / torso
            if disp > deadband:
                total += disp
        t.motion_score = float(total * t.coverage * t.mean_visibility)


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
    top = max(float(np.median([d.area for d in t.dets])) for t in tracks)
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
