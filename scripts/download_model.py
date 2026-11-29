"""Download the MediaPipe Pose Landmarker heavy model (.task file).

Usage:
    uv run python scripts/download_model.py

Downloads to: models/pose_landmarker_heavy.task (~31 MB) and the YuNet face
detector models/face_detection_yunet_2023mar.onnx (~0.2 MB, privacy blur) and the
EfficientDet-Lite0 person detector models/efficientdet_lite0.tflite (~7 MB, top-down tracking).
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/latest/"
    "pose_landmarker_heavy.task"
)
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_heavy.task"
FACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
PERSON_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite"
)
PERSON_MODEL_PATH = MODEL_DIR / "efficientdet_lite0.tflite"


def download(url: str = MODEL_URL, path: Path = MODEL_PATH) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if path.exists():
        size_mb = path.stat().st_size / 1e6
        print(f"Model already exists: {path} ({size_mb:.1f} MB)")
        return

    print(f"Downloading -> {path}")
    print(f"  URL: {url}")

    # Download with progress
    response = urllib.request.urlopen(url)
    total = int(response.headers.get("Content-Length", 0))
    downloaded = 0
    chunk_size = 1 << 16  # 64 KB

    hasher = hashlib.sha256()
    with open(path, "wb") as f:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            hasher.update(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded / total * 100
                bar = "#" * int(pct // 2) + "." * (50 - int(pct // 2))
                mb_done = downloaded / 1e6
                mb_total = total / 1e6
                print(f"\r  [{bar}] {pct:5.1f}%  ({mb_done:.1f} / {mb_total:.1f} MB)", end="")

    print(f"\n  SHA-256: {hasher.hexdigest()}")
    print(f"  Saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        download()
        download(FACE_MODEL_URL, FACE_MODEL_PATH)
        download(PERSON_MODEL_URL, PERSON_MODEL_PATH)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
