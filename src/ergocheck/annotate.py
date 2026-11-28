"""Render annotated skeleton overlay video."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck.geometry import joint_angle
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
        return np.array([r["img_x"], r["img_y"]])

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
    frames: list[np.ndarray], output_path: Path, fps: float
) -> Path:
    """Write frames to MP4 via ffmpeg pipe. Tries NVENC then libx264."""
    h, w = frames[0].shape[:2]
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
            for frame in frames:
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


def render_annotated_video(
    frames_rgb: list[np.ndarray],
    landmarks_df: pd.DataFrame,
    output_path: Path,
    fps: float,
    reps: list[Rep] | None = None,
    side: str = "left",
) -> Path:
    """Render all frames with skeleton overlay, rep counter, and live angles."""
    if not frames_rgb:
        raise ValueError("No frames to render")

    total = len(frames_rgb)
    frame_groups = landmarks_df.groupby("frame_idx")

    logger.info("Annotating %d frames...", total)
    annotated: list[np.ndarray] = []
    for idx, frame_rgb in enumerate(frames_rgb):
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if idx in frame_groups.groups:
            frame_lms = frame_groups.get_group(idx)
            draw_skeleton_on_frame(frame_bgr, frame_lms)
            if reps:
                _draw_hud(frame_bgr, idx, reps, frame_lms, side)

        annotated.append(frame_bgr)
        if (idx + 1) % 200 == 0:
            logger.info("Annotated %d / %d frames", idx + 1, total)

    return _write_video_ffmpeg(annotated, output_path, fps)
