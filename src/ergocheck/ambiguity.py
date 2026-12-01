"""Depth-ambiguity cues for the kinematic fit (J7): where a fitted angle is not really measured.

A single camera sees an arm only through its image-plane projection. Mirroring the arm's depth about the
image plane gives a second 3D arm that projects to the very same pixels, so when the camera looks at the
person head on (a "frontal" view) the sign of the arm's depth, and with it the upper-arm elevation sign,
rests on MediaPipe's weak world-depth estimate alone. This module computes, per frame and side, the angle the
*mirrored* arm would give. If the two differ a lot the fitted number is not observable from this camera and the
frame is flagged, so the reviewer checks it instead of trusting it. In frontal views an upper arm fitted
"behind the trunk" is also read as "in front" (the benchmark never has one; the mirror case is a sign flip).

Flag bits of `reba_scores.csv` column `ambiguity_flags` (OR-ed into the `suspicious.json` frame flags, whose bits
0-4 are written by plausibility.py: 1 corrected, 2 L/R swap, 4 weak tracking, 8 uncorrected speed, 16 inverted):
  32  upper arm depth-ambiguous (frontal view and the depth-mirrored arm differs a lot, or the sign was vetoed)
  64  neck not measured (the fitted neck is not trustworthy in any view, see ergo3d.FIT_NECK_MEASURED)
  128 trunk depth-ambiguous (frontal view and the torso's image foreshortening disagrees with the fitted lean)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ergocheck import angles3d as A

FLAG_ARM = 32
FLAG_NECK = 64
FLAG_TRUNK = 128

# thresholds: derived on the tuning suite only (research_notes/j7-ambiguity.md); the held-out suite was only measured
ARM_VIEW_MAX = 50.0  # deg: views closer to frontal than this leave the arm's depth sign unobservable
ARM_GAP_MIN = 60.0  # deg: the depth-mirrored upper arm differs from the fitted one by at least this much
SIGN_VETO_DEG = 15.0  # an upper arm "behind the trunk" by more than this in a frontal view is read as in front
TRUNK_VIEW_MAX = 45.0  # deg: the torso foreshortening cue is only informative near frontal views
TRUNK_CUE_GAP = 20.0  # deg: foreshortening-implied lean differs from the fitted lean by at least this much
CONF_CAP = 0.3  # confidence cap of an angle flagged depth-ambiguous (below ergo3d's ADJ_MIN_CONF)

_HAND = {"left": (A.L_EL, A.L_WR, 17, 19, 21), "right": (A.R_EL, A.R_WR, 18, 20, 22)}  # elbow, wrist, hand points


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def mirrored_upper_arm(fit, frames):
    """Signed upper-arm elevation of the depth-mirrored arm, {"left"/"right": (T,)}.

    The upper arm is mirrored about the camera's image plane (its camera-frame depth component negated, so the
    projection is unchanged) and the forearm and hand follow rigidly. Uses the fit's gravity-aligned
    camera-axes points and its camera pitch."""
    from ergocheck.fit3d import _body_frame_points

    g = fit.g_points[frames]
    rcam = _rx(np.radians(fit.cam_pitch_deg))
    cam = g @ rcam.T
    out = {}
    for side, sh in (("left", A.L_SH), ("right", A.R_SH)):
        ids = _HAND[side]
        u = cam[:, ids[0]] - cam[:, sh]
        delta = np.zeros_like(u)
        delta[:, 2] = -2.0 * u[:, 2]
        delta = delta @ rcam  # back into the gravity-aligned frame
        gm = g.copy()
        for k in ids:
            gm[:, k] = gm[:, k] + delta
        pts = _body_frame_points(gm)[:, :33]
        ang = A.anatomical_angles(pts, np.where(np.isfinite(pts).all(-1), 1.0, 0.0))["angles"]
        out[side] = ang[f"{side}_upper_arm_signed"]
    return out


@dataclass
class Ambiguity:
    """Per-frame depth-ambiguity verdicts of a fit (arrays (T,), indexed like the scored `frames`)."""

    arm: dict  # side -> bool: upper arm depth ambiguous (mirror gap and / or sign vetoed)
    vetoed: dict  # side -> bool: the upper-arm sign was flipped to "in front"
    trunk: np.ndarray  # bool: trunk flexion depth ambiguous (foreshortening disagrees with the fit)
    upper_arm: dict  # side -> signed upper-arm elevation after the veto


def trunk_cue_lean(fit, img, frames, aspect):
    """Trunk lean (deg from vertical, unsigned) implied by the torso's image foreshortening alone.

    The observed projected torso length (shoulder centre to hip centre, image-height units) times the fitted depth
    over the focal length is its metric image-plane length; against the fitted torso length it is the cosine of the
    angle out of the image plane, divided by the same ratio for an upright torso under the fitted camera pitch.
    Informative near frontal views only (a bend across the image plane does not foreshorten)."""
    from ergocheck.fit3d import V_HIPC, V_SHC

    sc2 = 0.5 * (img[frames, A.L_SH, :2] + img[frames, A.R_SH, :2])
    hc2 = 0.5 * (img[frames, A.L_HIP, :2] + img[frames, A.R_HIP, :2])
    d = sc2 - hc2
    d[:, 0] *= aspect
    l2 = np.linalg.norm(d, axis=-1)
    rcam = _rx(np.radians(fit.cam_pitch_deg))
    pc = fit.g_points[frames] @ rcam.T
    z = 0.5 * (pc[:, V_HIPC, 2] + pc[:, V_SHC, 2])
    up_z = (rcam @ np.array([0.0, -1.0, 0.0]))[2]
    r_up = np.sqrt(max(1.0 - up_z ** 2, 1e-6))
    ratio = l2 * z / (fit.focal * fit.skeleton.lengths["trunk"]) / r_up
    return np.degrees(np.arccos(np.clip(ratio, 0.0, 1.0)))


def analyze(fit, frames, view, ang, img, aspect):
    """Depth-ambiguity verdicts for a fit. `frames` are the scored frame ids, `view` (T,) the camera view per
    frame (0 frontal .. 90 side), `ang` the fitted anatomical angles (angles3d.anatomical_angles()["angles"]),
    `img` (T_all, 33, 3) the observed image landmarks (fit3d.landmarks_to_arrays), `aspect` frame width / height."""
    frames = np.asarray(frames)
    view = np.asarray(view, dtype=np.float64)
    alt = mirrored_upper_arm(fit, frames)
    with np.errstate(invalid="ignore"):
        frontal = view <= ARM_VIEW_MAX
    arm, vetoed, ua = {}, {}, {}
    for side in ("left", "right"):
        fit_ua = ang[f"{side}_upper_arm_signed"]
        with np.errstate(invalid="ignore"):
            veto = frontal & (fit_ua < -SIGN_VETO_DEG)
            ua[side] = np.where(veto, np.abs(fit_ua), fit_ua)
            arm[side] = veto | (frontal & (np.abs(fit_ua - alt[side]) > ARM_GAP_MIN))
        vetoed[side] = veto
    cue = trunk_cue_lean(fit, img, frames, aspect)
    with np.errstate(invalid="ignore"):
        trunk = (view <= TRUNK_VIEW_MAX) & (np.abs(cue - np.abs(ang["trunk_flexion"])) > TRUNK_CUE_GAP)
    return Ambiguity(arm=arm, vetoed=vetoed, trunk=np.nan_to_num(trunk, nan=0).astype(bool), upper_arm=ua)


KIND_TEXT = {
    FLAG_ARM: ("depth_ambiguous_arm", "Arm direction is uncertain from this camera angle; check the upper-arm score."),
    FLAG_TRUNK: ("depth_ambiguous_trunk", "Trunk bend toward or away from the camera is uncertain; check the trunk score."),
}


def merge_into_suspicious(suspicious: dict, scores, fps: float) -> dict:
    """OR the ambiguity bits of `scores` (reba_scores.csv frame table) into a suspicious.json dict (in place).

    Per-frame bits 32 and 128 are added to `frames` (sparse list, [frame_idx, confidence, flags]) and runs of them
    become `events` (severity "info", kind depth_ambiguous_arm / depth_ambiguous_trunk). The neck is flagged for the
    whole clip: `measurement.neck = "not_measured"` and `summary.neck_measured = false` (a per-frame bit 64 on every
    frame would bury the list); the per-frame bit 64 stays in `reba_scores.csv`."""
    if "ambiguity_flags" not in scores.columns:
        return suspicious
    s = scores[~scores["interpolated"].astype(bool)] if "interpolated" in scores.columns else scores
    fl = {int(f): int(b) for f, b in zip(s["frame_idx"], s["ambiguity_flags"]) if int(b) & (FLAG_ARM | FLAG_TRUNK)}
    rows = {int(r[0]): r for r in suspicious["frames"]}
    for f, b in fl.items():
        bits = b & (FLAG_ARM | FLAG_TRUNK)
        if f in rows:
            rows[f][2] = int(rows[f][2]) | bits
        else:
            rows[f] = [f, 0, bits]
    suspicious["frames"] = [rows[k] for k in sorted(rows)]
    events = list(suspicious["events"])
    for bit, (kind, text) in KIND_TEXT.items():
        runs = []
        for f in sorted(f for f, b in fl.items() if b & bit):
            if runs and f - runs[-1][1] <= 2:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        for a, b in runs:
            events.append({"start_frame": a, "end_frame": b, "t_start": round(a / fps, 3), "t_end": round(b / fps, 3),
                           "part": "upper_arm" if bit == FLAG_ARM else "trunk", "kind": kind, "severity": "info",
                           "corrected": False, "landmarks": [], "reason": text})
    events.sort(key=lambda e: e["start_frame"])
    suspicious["events"] = events
    neck_nm = bool((s["ambiguity_flags"].astype(int) & FLAG_NECK).any())
    suspicious["measurement"] = {"neck": "not_measured" if neck_nm else "measured",
                                 "flag_bits": {"32": "depth-ambiguous arm", "64": "neck not measured", "128": "depth-ambiguous trunk"}}
    suspicious["summary"]["info_events"] = sum(1 for e in events if e["severity"] == "info")
    suspicious["summary"]["neck_measured"] = not neck_nm
    suspicious["summary"]["ambiguous_arm_frames"] = sum(1 for b in fl.values() if b & FLAG_ARM)
    suspicious["summary"]["ambiguous_trunk_frames"] = sum(1 for b in fl.values() if b & FLAG_TRUNK)
    return suspicious
