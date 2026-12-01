"""Fetched AndyData Xsens joints (scripts/fetch_andy_train.py, 60 Hz) -> one 25 fps npz in the MocapSet layout.

    python scripts/build_lifter_andy.py <xsens_dir> <out.npz>
"""
import sys
from pathlib import Path

import numpy as np

from ergocheck.lift import mocap


def main(src: str, out: str) -> None:
    seqs, subj, names = [], [], []
    for f in sorted(Path(src).glob("Participant_*.npz")):
        j = mocap.resample(np.load(f)["joints"].astype(np.float64), 60.0, 25.0).astype(np.float32)
        if len(j) < 30 or not np.isfinite(j).all():
            print("skip", f.name)
            continue
        seqs.append(j)
        subj.append(int(f.name.split("_")[1]))
        names.append(f.stem)
    lens = np.array([len(s) for s in seqs])
    np.savez_compressed(out, joints=np.concatenate(seqs), lens=lens, subject=np.array(subj), names=np.array(names))
    print("sequences", len(seqs), "frames", lens.sum(), "hours", lens.sum() / 25 / 3600)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
