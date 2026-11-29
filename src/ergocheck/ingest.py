"""Video ingestion — probe, rotation fix, codec re-encode, frame timestamps."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from collections.abc import Iterator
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

    @property
    def aspect(self) -> float:
        """Width / height of the upright frames (rotation metadata applied)."""
        w, h = (self.height, self.width) if self.rotation in (90, 270) else (self.width, self.height)
        return w / h if h else 1.0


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


def _orient(frame: np.ndarray, rotation: int) -> np.ndarray:
    """Apply the container's rotation metadata so frames are upright."""
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def iter_frames(
    path: Path,
    meta: VideoMeta,
    min_interval_s: float = 0.0,
    bgr: bool = False,
) -> Iterator[tuple[np.ndarray, float]]:
    """Lazily decode a video, yielding (frame, timestamp_s) one frame at a time.

    Handles rotation metadata so landmarks are computed on correctly-oriented frames.
    Frames are RGB (for MediaPipe) unless bgr=True (for drawing / encoding). With
    min_interval_s > 0 only about one frame per interval is decoded fully; the rest
    are skipped cheaply (used by the sparse multi-person pre-scan). Only one frame
    is alive at a time, so memory does not grow with video length.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {path}")
    try:
        next_t = -1.0
        while cap.grab():
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if ts < next_t:
                continue
            ret, frame = cap.retrieve()
            if not ret:
                break
            next_t = ts + min_interval_s
            frame = _orient(frame, meta.rotation)
            yield (frame if bgr else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts
    finally:
        cap.release()


def read_frames(
    path: Path, meta: VideoMeta
) -> tuple[list[np.ndarray], list[float]]:
    """Read ALL frames into memory (small clips / tests only; use iter_frames)."""
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for frame, ts in iter_frames(path, meta):
        frames.append(frame)
        timestamps.append(ts)
    return frames, timestamps
