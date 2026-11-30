"""Render annotated skeleton overlay video."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck.faces import pixelate_boxes
from ergocheck.geometry import joint_angle
from ergocheck.ingest import VideoMeta, iter_frames
from ergocheck.segment import Rep

logger = logging.getLogger(__name__)

# MediaPipe Pose connections (pairs of landmark indices)
POSE_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),    # left eye
    (0, 4), (4, 5), (5, 6), (6, 8),    # right eye
    (9, 10),                             # mouth
    (11, 12),                            # shoulders
    (11, 13), (13, 15),                  # left arm
    (12, 14), (14, 16),                  # right arm
    (15, 17), (15, 19), (15, 21),        # left hand
    (16, 18), (16, 20), (16, 22),        # right hand
    (11, 23), (12, 24),                  # torso
    (23, 24),                            # hips
    (23, 25), (25, 27),                  # left leg
    (24, 26), (26, 28),                  # right leg
    (27, 29), (29, 31), (27, 31),        # left foot
    (28, 30), (30, 32), (28, 32),        # right foot
]

# Colour scheme (BGR for OpenCV)
JOINT_COLOR = (0, 255, 128)      # green
BONE_COLOR = (255, 200, 50)      # cyan-ish
LOW_VIS_COLOR = (100, 100, 100)  # grey for low-visibility
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)
VIS_THRESHOLD = 0.5

# Landmark name -> index lookup
_LANDMARK_INDICES = {
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_shoulder": 11, "right_shoulder": 12,
}


def draw_skeleton_on_frame(
    frame_bgr: np.ndarray,
    landmarks_for_frame: pd.DataFrame,
) -> np.ndarray:
    """Draw skeleton overlay on a single frame (mutates in place, returns it)."""
    h, w = frame_bgr.shape[:2]

    # Build lookup: landmark_id -> (px, py, visibility)
    pts: dict[int, tuple[int, int, float]] = {}
    for _, row in landmarks_for_frame.iterrows():
        lm_id = int(row["landmark_id"])
        vis = float(row["img_visibility"])
        if np.isnan(row["img_x"]):
            continue
        px = int(row["img_x"] * w)
        py = int(row["img_y"] * h)
        pts[lm_id] = (px, py, vis)

    # Draw bones
    for a, b in POSE_CONNECTIONS:
        if a not in pts or b not in pts:
            continue
        ax, ay, a_vis = pts[a]
        bx, by, b_vis = pts[b]
        color = BONE_COLOR if min(a_vis, b_vis) >= VIS_THRESHOLD else LOW_VIS_COLOR
        cv2.line(frame_bgr, (ax, ay), (bx, by), color, 2, cv2.LINE_AA)

    # Draw joints
    for lm_id, (px, py, vis) in pts.items():
        color = JOINT_COLOR if vis >= VIS_THRESHOLD else LOW_VIS_COLOR
        radius = 4 if lm_id >= 11 else 2
        cv2.circle(frame_bgr, (px, py), radius, color, -1, cv2.LINE_AA)

    return frame_bgr


def _draw_hud(
    frame_bgr: np.ndarray,
    frame_idx: int,
    reps: list[Rep],
    landmarks_for_frame: pd.DataFrame,
    side: str,
) -> None:
    """Draw HUD overlay: rep counter and live joint angles."""
    h, w = frame_bgr.shape[:2]

    # Determine current rep
    current_rep = 0
    phase = ""
    for rep in reps:
        if frame_idx >= rep.start_idx:
            current_rep = rep.rep_number
            if frame_idx <= rep.bottom_idx:
                phase = "ECC"
            elif frame_idx <= rep.end_idx:
                phase = "CON"
            else:
                phase = ""

    # Rep counter - top left
    rep_text = f"Rep {current_rep}/{len(reps)}"
    if phase:
        rep_text += f" [{phase}]"
    _draw_text_with_bg(frame_bgr, rep_text, (10, 30), scale=0.8)

    # Live joint angles - compute knee and hip angle for visible side
    hip_id = _LANDMARK_INDICES[f"{side}_hip"]
    knee_id = _LANDMARK_INDICES[f"{side}_knee"]
    ankle_id = _LANDMARK_INDICES[f"{side}_ankle"]
    shoulder_id = _LANDMARK_INDICES[f"{side}_shoulder"]

    def _get_img_pt(lm_id: int) -> np.ndarray | None:
        row = landmarks_for_frame[landmarks_for_frame["landmark_id"] == lm_id]
        if row.empty or np.isnan(row.iloc[0]["img_x"]):
            return None
        r = row.iloc[0]
        # x scaled by the aspect so angles are measured in pixel-proportional space
        return np.array([r["img_x"] * w / h, r["img_y"]])

    hip_pt = _get_img_pt(hip_id)
    knee_pt = _get_img_pt(knee_id)
    ankle_pt = _get_img_pt(ankle_id)
    shoulder_pt = _get_img_pt(shoulder_id)

    y_offset = 60
    if hip_pt is not None and knee_pt is not None and ankle_pt is not None:
        knee_angle = float(joint_angle(hip_pt, knee_pt, ankle_pt))
        _draw_text_with_bg(frame_bgr, f"Knee: {knee_angle:.0f}deg", (10, y_offset), scale=0.6)
        y_offset += 25

    if shoulder_pt is not None and hip_pt is not None and knee_pt is not None:
        hip_angle = float(joint_angle(shoulder_pt, hip_pt, knee_pt))
        _draw_text_with_bg(frame_bgr, f"Hip: {hip_angle:.0f}deg", (10, y_offset), scale=0.6)


def _draw_text_with_bg(
    frame: np.ndarray, text: str, pos: tuple[int, int], scale: float = 0.7
) -> None:
    """Draw text with a dark background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 2, y - th - 4), (x + tw + 4, y + baseline + 2), TEXT_BG, -1)
    cv2.putText(frame, text, (x, y), font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)


def _write_video_ffmpeg(
    make_frames: Callable[[], Iterator[np.ndarray]], size: tuple[int, int],
    output_path: Path, fps: float,
) -> Path:
    """Stream BGR frames to MP4 via an ffmpeg pipe. Tries NVENC then libx264.

    make_frames is called once per encoder attempt and returns a fresh frame iterator,
    so nothing is buffered; size is (width, height).
    """
    w, h = size
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for encoder in ["h264_nvenc", "libx264"]:
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
            "-r", str(fps), "-i", "-",
            "-c:v", encoder, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        if encoder == "libx264":
            cmd.extend(["-preset", "ultrafast", "-crf", "20"])
        else:
            cmd.extend(["-preset", "fast"])
        cmd.append(str(output_path))

        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            for frame in make_frames():
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            _, stderr = proc.communicate()
            if proc.returncode == 0:
                logger.info(
                    "Video -> %s (encoder=%s, %.1f MB)",
                    output_path, encoder, output_path.stat().st_size / 1e6,
                )
                return output_path
            elif encoder == "h264_nvenc":
                logger.info("NVENC failed, falling back to libx264")
                continue
            else:
                raise RuntimeError(f"ffmpeg failed: {stderr.decode()}")
        except FileNotFoundError:
            raise FileNotFoundError("ffmpeg not found. Install: winget install Gyan.FFmpeg")

    return output_path


RISK_COLORS_BGR = {
    "NEGLIGIBLE": (0, 180, 0),
    "LOW": (0, 200, 100),
    "MEDIUM": (0, 160, 255),
    "HIGH": (0, 70, 220),
    "VERY_HIGH": (180, 0, 180),
}


def _risk_skeleton_color(risk_level: str) -> tuple[int, int, int]:
    return RISK_COLORS_BGR.get(risk_level, BONE_COLOR)


def _draw_ergo_hud(
    frame_bgr: np.ndarray,
    reba_score: int,
    risk_level: str,
    risk_label: str,
    segments: dict[str, int],
    frame_num: int,
    total_frames: int,
) -> None:
    """Draw REBA score HUD on a frame."""
    color = _risk_skeleton_color(risk_level)

    # Main score - top left
    _draw_text_with_bg(frame_bgr, f"REBA: {reba_score}", (10, 30), scale=0.9)

    # Risk badge
    h, w = frame_bgr.shape[:2]
    badge_text = risk_label
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(badge_text, font, 0.7, 1)
    bx, by = 10, 60
    cv2.rectangle(frame_bgr, (bx - 2, by - th - 4), (bx + tw + 6, by + baseline + 2), color, -1)
    cv2.putText(frame_bgr, badge_text, (bx, by), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # Segment scores - left side
    y = 90
    for name, score in segments.items():
        _draw_text_with_bg(frame_bgr, f"{name}: {score}", (10, y), scale=0.5)
        y += 20

    # Progress bar - bottom
    bar_y = h - 10
    bar_w = int(w * frame_num / max(total_frames, 1))
    cv2.rectangle(frame_bgr, (0, bar_y - 3), (bar_w, bar_y), color, -1)


def _draw_angles_panel(frame_bgr: np.ndarray, row) -> None:
    """Right-hand panel with the 3D path's angles: trunk / neck, then both sides (worse side marked *).
    A value with confidence below 0.5 is shown in grey with a trailing ?."""
    if "view_deg" not in row.index:
        return
    h, w = frame_bgr.shape[:2]
    low = set(str(row.get("angles_low_conf", "") or "").split(","))
    used = row.get("side_used")

    def num(key, name=None, signed=False):
        v = row.get(key)
        if v is None or not np.isfinite(float(v)):
            return "-", True
        txt = f"{float(v):+.0f}" if signed else f"{float(v):.0f}"
        bad = name in low
        return txt + ("?" if bad else ""), bad

    lines = []
    view = row.get("view_deg")
    lines.append((f"view {float(view):.0f} deg" if np.isfinite(float(view)) else "view ?", False))
    t, b1 = num("angle_trunk_flexion_deg", "trunk", True)
    sb, b2 = num("angle_trunk_side_bend_deg", None, True)
    tw, b3 = num("angle_trunk_twist_deg", None, True)
    lines.append((f"trunk {t} side {sb} twist {tw}", b1))
    n, b4 = num("angle_neck_deg", "neck", True)
    lines.append((f"neck {n}", b4))
    for sd in ("left", "right"):
        ua, b5 = num(f"angle_{sd}_upper_arm_deg", "upper_arm", True)
        ab, _ = num(f"angle_{sd}_upper_arm_abduction_deg", None, True)
        sr, _ = num(f"angle_{sd}_shoulder_raise_deg", None, True)
        el, _ = num(f"angle_{sd}_lower_arm_deg", "lower_arm")
        kn, _ = num(f"angle_{sd}_knee_deg", "knee")
        mark = "*" if sd == used else " "
        lines.append((f"{mark}{sd[0].upper()} arm {ua} abd {ab} sh {sr} elb {el} knee {kn}", b5))
    y = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    for txt, grey in lines:
        (tw_, th_), _ = cv2.getTextSize(txt, font, 0.45, 1)
        _draw_text_with_bg(frame_bgr, txt, (max(w - tw_ - 14, 0), y), scale=0.45)
        y += 20


def draw_risk_skeleton(
    frame_bgr: np.ndarray,
    landmarks_for_frame: pd.DataFrame,
    risk_level: str,
) -> np.ndarray:
    """Draw skeleton colored by risk level."""
    h, w = frame_bgr.shape[:2]
    color = _risk_skeleton_color(risk_level)

    pts: dict[int, tuple[int, int, float]] = {}
    for _, row in landmarks_for_frame.iterrows():
        lm_id = int(row["landmark_id"])
        vis = float(row["img_visibility"])
        if np.isnan(row["img_x"]):
            continue
        px = int(row["img_x"] * w)
        py = int(row["img_y"] * h)
        pts[lm_id] = (px, py, vis)

    for a, b in POSE_CONNECTIONS:
        if a not in pts or b not in pts:
            continue
        ax, ay, a_vis = pts[a]
        bx, by, b_vis = pts[b]
        c = color if min(a_vis, b_vis) >= VIS_THRESHOLD else LOW_VIS_COLOR
        cv2.line(frame_bgr, (ax, ay), (bx, by), c, 2, cv2.LINE_AA)

    for lm_id, (px, py, vis) in pts.items():
        c = color if vis >= VIS_THRESHOLD else LOW_VIS_COLOR
        radius = 4 if lm_id >= 11 else 2
        cv2.circle(frame_bgr, (px, py), radius, c, -1, cv2.LINE_AA)

    return frame_bgr


def render_ergo_video(
    path: Path,
    meta: VideoMeta,
    landmarks_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    output_path: Path,
    fps: float,
    total: int | None = None,
    faces: list[list[list[float]]] | None = None,
) -> Path:
    """Render annotated video with risk-colored skeleton and REBA HUD.

    Re-opens the source video and streams frames, so memory is independent of length.
    """
    total = total or int(landmarks_df["frame_idx"].max()) + 1
    frame_groups = landmarks_df.groupby("frame_idx")
    score_lookup = {int(r["frame_idx"]): r for _, r in scores_df.iterrows()} if not scores_df.empty else {}

    def frames() -> Iterator[np.ndarray]:
        logger.info("Annotating %d frames with REBA overlay...", total)
        for idx, (frame_bgr, _ts) in enumerate(iter_frames(path, meta, bgr=True)):
            if faces is not None and idx < len(faces):
                pixelate_boxes(frame_bgr, faces[idx])
            score_row = score_lookup.get(idx)
            risk_level = score_row["risk_level"] if score_row is not None else "NEGLIGIBLE"

            if idx in frame_groups.groups:
                frame_lms = frame_groups.get_group(idx)
                draw_risk_skeleton(frame_bgr, frame_lms, risk_level)

            if score_row is not None:
                segments = {
                    "Trunk": int(score_row["trunk_score"]),
                    "Neck": int(score_row["neck_score"]),
                    "Legs": int(score_row["legs_score"]),
                    "U.Arm": int(score_row["upper_arm_score"]),
                    "L.Arm": int(score_row["lower_arm_score"]),
                    "Wrist": int(score_row["wrist_score"]),
                }
                _draw_ergo_hud(
                    frame_bgr,
                    reba_score=int(score_row["reba_final"]),
                    risk_level=risk_level,
                    risk_label=score_row["risk_label"],
                    segments=segments,
                    frame_num=idx,
                    total_frames=total,
                )
                _draw_angles_panel(frame_bgr, score_row)

            yield frame_bgr
            if (idx + 1) % 200 == 0:
                logger.info("Annotated %d / %d frames", idx + 1, total)

    return _write_video_ffmpeg(frames, _frame_size(path, meta), output_path, fps)


def render_annotated_video(
    path: Path,
    meta: VideoMeta,
    landmarks_df: pd.DataFrame,
    output_path: Path,
    fps: float,
    reps: list[Rep] | None = None,
    side: str = "left",
    faces: list[list[list[float]]] | None = None,
) -> Path:
    """Render all frames with skeleton overlay, rep counter, and live angles (streamed)."""
    frame_groups = landmarks_df.groupby("frame_idx")

    def frames() -> Iterator[np.ndarray]:
        for idx, (frame_bgr, _ts) in enumerate(iter_frames(path, meta, bgr=True)):
            if faces is not None and idx < len(faces):
                pixelate_boxes(frame_bgr, faces[idx])
            if idx in frame_groups.groups:
                frame_lms = frame_groups.get_group(idx)
                draw_skeleton_on_frame(frame_bgr, frame_lms)
                if reps:
                    _draw_hud(frame_bgr, idx, reps, frame_lms, side)
            yield frame_bgr
            if (idx + 1) % 200 == 0:
                logger.info("Annotated %d frames", idx + 1)

    return _write_video_ffmpeg(frames, _frame_size(path, meta), output_path, fps)


def _frame_size(path: Path, meta: VideoMeta) -> tuple[int, int]:
    """(width, height) of the upright frames, read from the first decoded frame."""
    for frame, _ts in iter_frames(path, meta, bgr=True):
        return frame.shape[1], frame.shape[0]
    raise ValueError("No frames to render")
