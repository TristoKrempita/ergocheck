"""Video ingestion — probe, rotation fix, codec re-encode, frame timestamps."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VideoMeta:
    """Metadata extracted from a video file."""

    path: Path
    width: int
    height: int
    fps: float
    nb_frames: int
    duration_s: float
    codec: str
    rotation: int  # degrees clockwise: 0, 90, 180, 270
    needs_reencode: bool


def _find_ffprobe() -> str:
    """Return ffprobe command, checking common Windows install paths."""
    import shutil

    if shutil.which("ffprobe"):
        return "ffprobe"
    # winget installs ffmpeg here
    candidate = Path(r"C:\ProgramData\chocolatey\bin\ffprobe.exe")
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(
        "ffprobe not found. Install ffmpeg: winget install Gyan.FFmpeg"
    )


def _find_ffmpeg() -> str:
    """Return ffmpeg command."""
    import shutil

    if shutil.which("ffmpeg"):
        return "ffmpeg"
    raise FileNotFoundError(
        "ffmpeg not found. Install ffmpeg: winget install Gyan.FFmpeg"
    )


def probe_video(path: Path) -> VideoMeta:
    """Run ffprobe and return structured metadata."""
    ffprobe = _find_ffprobe()
    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)

    # Find the video stream
    video_stream = None
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            video_stream = s
            break
    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    codec = video_stream.get("codec_name", "unknown")

    # FPS: prefer avg_frame_rate, fall back to r_frame_rate
    fps_str = video_stream.get("avg_frame_rate", video_stream.get("r_frame_rate", "30/1"))
    num, den = fps_str.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 30.0

    nb_frames = int(video_stream.get("nb_frames", 0))
    duration_s = float(info.get("format", {}).get("duration", 0))

    # Rotation: check side_data_list (modern ffprobe) and tags (older)
    rotation = 0
    for sd in video_stream.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
            break
    if rotation == 0:
        rot_tag = video_stream.get("tags", {}).get("rotate", "0")
        rotation = int(rot_tag)
    # Normalise to positive
    rotation = rotation % 360

    # Codecs that OpenCV may not handle on Windows without extra backends
    unreadable_codecs = {"hevc", "h265", "hev1", "hvc1", "av1"}
    needs_reencode = codec.lower() in unreadable_codecs

    meta = VideoMeta(
        path=path,
        width=width,
        height=height,
        fps=fps,
        nb_frames=nb_frames,
        duration_s=duration_s,
        codec=codec,
        rotation=rotation,
        needs_reencode=needs_reencode,
    )
    logger.info(
        "Video: %dx%d @ %.1f fps, %.1fs, codec=%s, rotation=%d deg, reencode=%s",
        width, height, fps, duration_s, codec, rotation, needs_reencode,
    )
    return meta


def reencode_to_h264(src: Path, dst: Path) -> Path:
    """Re-encode video to H.264 so OpenCV can read it. Uses NVENC if available."""
    ffmpeg = _find_ffmpeg()

    # Try NVENC first (fast), fall back to libx264
    for encoder in ["h264_nvenc", "libx264"]:
        cmd = [
            ffmpeg, "-y",
            "-i", str(src),
            "-c:v", encoder,
            "-preset", "fast" if encoder == "h264_nvenc" else "ultrafast",
            "-crf", "18",  # ignored by nvenc, used by libx264
            "-an",  # drop audio — not needed for analysis
            "-movflags", "+faststart",
            str(dst),
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info("Re-encoded with %s -> %s", encoder, dst)
            return dst
        except subprocess.CalledProcessError:
            if encoder == "h264_nvenc":
                logger.info("NVENC not available, falling back to libx264")
                continue
            raise
    return dst  # unreachable, but keeps the type checker happy


def prepare_video(path: Path, work_dir: Path) -> tuple[Path, VideoMeta]:
    """Probe and optionally re-encode a video. Returns (usable_path, metadata)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    meta = probe_video(path)

    if meta.needs_reencode:
        reencoded = work_dir / f"{path.stem}_h264.mp4"
        logger.info(
            "Codec %s not reliably readable by OpenCV on Windows — re-encoding to H.264...",
            meta.codec,
        )
        reencode_to_h264(path, reencoded)
        # Re-probe the new file
        meta = probe_video(reencoded)
        return reencoded, meta

    return path, meta


def read_frames(
    path: Path, meta: VideoMeta
) -> tuple[list[np.ndarray], list[float]]:
    """Read all frames and their timestamps (seconds) from a video.

    Handles rotation metadata so landmarks are computed on correctly-oriented frames.
    Returns (frames_rgb, timestamps_s).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {path}")

    frames: list[np.ndarray] = []
    timestamps: list[float] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        timestamps.append(ts)

        # Apply rotation if the video metadata says so
        if meta.rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif meta.rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif meta.rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        # Convert BGR -> RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()
    logger.info("Read %d frames (%.1f s)", len(frames), timestamps[-1] if timestamps else 0)
    return frames, timestamps
