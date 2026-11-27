"""Download the MediaPipe Pose Landmarker heavy model (.task file).

Usage:
    uv run python scripts/download_model.py

Downloads to: models/pose_landmarker_heavy.task (~31 MB)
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


def download() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        size_mb = MODEL_PATH.stat().st_size / 1e6
        print(f"Model already exists: {MODEL_PATH} ({size_mb:.1f} MB)")
        return

    print(f"Downloading Pose Landmarker (heavy) -> {MODEL_PATH}")
    print(f"  URL: {MODEL_URL}")

    # Download with progress
    response = urllib.request.urlopen(MODEL_URL)
    total = int(response.headers.get("Content-Length", 0))
    downloaded = 0
    chunk_size = 1 << 16  # 64 KB

    hasher = hashlib.sha256()
    with open(MODEL_PATH, "wb") as f:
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
    print(f"  Saved: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
