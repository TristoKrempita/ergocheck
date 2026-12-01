"""Fetch the camera videos (camera1 + camera2) of the AndyData-lab-onePerson TRAINING participants only (CC BY 4.0).

The Xsens side is `fetch_andy_train.py`; this pulls the matching mp4s with HTTP range requests (about 2.3 GB for all five
participants and both cameras). Any participant that is in a benchmark suite (tuning 909, 5124; held-out 2193, 541,
8410, 3327) is refused.

    python scripts/fetch_andy_train_video.py <out_dir> [participant ...]
"""
import sys
from pathlib import Path

from ergocheck.bench import andy

TRAIN_PARTICIPANTS = ["2274", "5319", "5521", "5535", "8524"]
BENCH_PARTICIPANTS = {"909", "5124", "2193", "541", "8410", "3327"}


def main(out: str, parts: list[str]) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = parts or TRAIN_PARTICIPANTS
    for pid in parts:
        assert pid in TRAIN_PARTICIPANTS and pid not in BENCH_PARTICIPANTS, f"{pid} is not a training participant"
    for cam in andy.CAMERAS:
        z, _ = andy._open_zip(f"videos_{cam}_mp4.zip")
        for info in z.infolist():
            p = info.filename.split("/")
            if len(p) < 3 or not info.filename.endswith(".mp4"):
                continue
            pid = p[1].split("_")[1]
            if pid not in parts:
                continue
            dst = out_dir / p[-1]
            if dst.exists() and dst.stat().st_size == info.file_size:
                continue
            dst.write_bytes(z.read(info))
            print(dst.name, info.file_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
