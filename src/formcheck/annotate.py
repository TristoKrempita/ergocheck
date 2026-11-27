"""Render annotated skeleton overlay video."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# MediaPipe Pose connections (pairs of landmark indices)
# Matches POSE_CONNECTIONS from mediapipe.python.solutions.pose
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
VIS_THRESHOLD = 0.5


def draw_skeleton_on_frame(
    frame_bgr: np.ndarray,
    landmarks_for_frame: pd.DataFrame,
) -> np.ndarray:
    """Draw skeleton overlay on a single frame (mutates in place, returns it).

    landmarks_for_frame: subset of the landmarks DataFrame for one frame,
    must have columns: landmark_id, img_x, img_y, img_visibility.
    img_x/img_y are normalised [0,1].
    """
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
        radius = 4 if lm_id >= 11 else 2  # smaller dots for face landmarks
        cv2.circle(frame_bgr, (px, py), radius, color, -1, cv2.LINE_AA)

    return frame_bgr


def render_annotated_video(
    frames_rgb: list[np.ndarray],
    landmarks_df: pd.DataFrame,
    output_path: Path,
    fps: float,
) -> Path:
    """Render all frames with skeleton overlay to an MP4 file.

    Uses ffmpeg subprocess with pipe input for reliable codec support.
    Tries h264_nvenc first, falls back to libx264.
    """
    if not frames_rgb:
        raise ValueError("No frames to render")

    h, w = frames_rgb[0].shape[:2]
    total = len(frames_rgb)

    # Group landmarks by frame for fast lookup
    frame_groups = landmarks_df.groupby("frame_idx")

    # Prepare annotated frames
    logger.info("Annotating %d frames...", total)
    annotated_frames: list[np.ndarray] = []
    for idx, frame_rgb in enumerate(frames_rgb):
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if idx in frame_groups.groups:
            frame_lms = frame_groups.get_group(idx)
            draw_skeleton_on_frame(frame_bgr, frame_lms)

        annotated_frames.append(frame_bgr)

        if (idx + 1) % 100 == 0:
            logger.info("Annotated %d / %d frames", idx + 1, total)

    # Write via ffmpeg pipe for reliable encoding
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for encoder in ["h264_nvenc", "libx264"]:
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", encoder,
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        if encoder == "libx264":
            cmd.extend(["-preset", "ultrafast", "-crf", "20"])
        else:
            cmd.extend(["-preset", "fast"])

        cmd.append(str(output_path))

        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
            )
            for frame_bgr in annotated_frames:
                proc.stdin.write(frame_bgr.tobytes())
            proc.stdin.close()
            _, stderr = proc.communicate()
            if proc.returncode == 0:
                logger.info(
                    "Annotated video -> %s (encoder=%s, %.1f MB)",
                    output_path, encoder, output_path.stat().st_size / 1e6,
                )
                return output_path
            else:
                if encoder == "h264_nvenc":
                    logger.info("NVENC failed, falling back to libx264")
                    continue
                raise RuntimeError(f"ffmpeg failed: {stderr.decode()}")
        except FileNotFoundError:
            raise FileNotFoundError("ffmpeg not found. Install: winget install Gyan.FFmpeg")

    return output_path
