"""Benchmark clip container: a video plus per-frame ground truth in ergonomic definitions."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Ground-truth columns the pipeline can be compared against (pipeline column: angle_<j>_deg).
# Sided joints are stored as left_<j> / right_<j> and picked per frame by the scored side.
JOINTS = ["trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee"]
SIDED = {"upper_arm", "lower_arm", "wrist", "knee"}
# GT-only angles (no pipeline counterpart yet): reported as range statistics
EXTRA_GT = ["trunk_flexion", "trunk_side_bend", "trunk_twist", "neck_flexion"]


@dataclass
class Clip:
    id: str
    dataset: str
    video: Path | None
    gt: pd.DataFrame  # one row per video frame: frame_idx, t, GT columns (NaN = no GT)
    fps: float
    width: int
    height: int
    tags: dict = field(default_factory=dict)
    gt_dims: str = "3d"  # "3d" (mocap), "2d" (hand-measured image angles), "synthetic"
    joints: list[str] = field(default_factory=lambda: list(JOINTS))  # joints with GT
    view_deg: pd.Series | None = None  # per frame: 0 = frontal, 90 = side view
    landmarks: pd.DataFrame | None = None  # synthetic clips carry landmarks (no pose pass)


def file_key(path: Path) -> str:
    """Cheap stable content key: size + hash of the first and last MB."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read())
    return h.hexdigest()[:12]


def trim_video(src: Path, dst: Path, start_s: float, dur_s: float) -> Path:
    """Cut [start, start+dur) with a re-encode (frame-accurate), no audio. Cached on disk."""
    if dst.exists():
        return dst
    from ergocheck.ingest import _find_ffmpeg

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_find_ffmpeg(), "-y", "-v", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
           "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", str(dst)]
    subprocess.run(cmd, check=True)
    return dst
