"""Fetch the AndyData-lab-onePerson Xsens data of participants that are in NEITHER benchmark suite (CC BY 4.0) and
convert it to lifter joints (60 Hz, lifter mocap frame). Streams single files out of the remote zip (no 92 GB download).

    python scripts/fetch_andy_train.py <out_dir> [participant ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck.bench import andy, xsens_gt
from ergocheck.lift import xsens

# not tuning (909, 5124), not held-out (2193, 541, 8410, 3327)
TRAIN_PARTICIPANTS = ["2274", "5319", "5521", "5535", "8524"]


def main(out: str, parts: list[str]) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = (["timestamp"] + [f"position_{s}_{a}" for s in xsens_gt.SEGMENTS for a in "xyz"]
            + [f"orientation_Head_q{i}" for i in range(4)])
    for pid in parts or TRAIN_PARTICIPANTS:
        assert pid in TRAIN_PARTICIPANTS, f"{pid} is a benchmark participant"
        z = andy._open_inner_zip("xsens_csv.zip", f"xsens_csv/Participant_{pid}.zip")
        names = sorted(i.filename for i in z.infolist() if i.filename.endswith(".xsens.csv"))
        for n in names:
            trial = Path(n).name.replace(".xsens.csv", "")
            dst = out_dir / f"{trial}.npz"
            if dst.exists():
                continue
            with z.open(n) as f:
                df = pd.read_csv(f, skiprows=[1], usecols=cols, low_memory=False)
            df = df.iloc[::4]  # 240 -> 60 Hz
            pos = {s: df[[f"position_{s}_{a}" for a in "xyz"]].to_numpy(float) for s in xsens_gt.SEGMENTS}
            q = df[[f"orientation_Head_q{i}" for i in range(4)]].to_numpy(float)
            j = xsens.joints_from_xsens(pos, q).astype(np.float32)
            ts = df["timestamp"].to_numpy(float)
            np.savez_compressed(dst, joints=j, t=ts - ts[0], t0_epoch=ts[0])
            print(trial, j.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
