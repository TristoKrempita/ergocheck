"""Convert the CMU ASF/AMC archive (extracted from allasfamc.zip) into one compact npz of 25 fps joints.

    python scripts/build_lifter_data.py <extracted all_asfamc/subjects dir> <out.npz>
"""
import sys
from pathlib import Path

import numpy as np

from ergocheck.lift import mocap as M


def main(root: str, out: str) -> None:
    seqs, subj, names = [], [], []
    for sdir in sorted(Path(root).iterdir()):
        asf = sdir / f"{sdir.name}.asf"
        if not asf.exists():
            continue
        asf_text = asf.read_text(errors="replace")
        for amc in sorted(sdir.glob("*.amc")):
            try:
                j = M.load_motion(asf_text, amc.read_text(errors="replace"))
            except Exception as e:  # a few CMU files are irregular; skip and report
                print("skip", amc.name, repr(e))
                continue
            if len(j) < 30 or not np.isfinite(j).all():
                continue
            seqs.append(j.astype(np.float32))
            subj.append(int(sdir.name))
            names.append(amc.stem)
        print(sdir.name, len(seqs), flush=True)
    lens = np.array([len(s) for s in seqs])
    np.savez_compressed(out, joints=np.concatenate(seqs), lens=lens, subject=np.array(subj), names=np.array(names))
    print("sequences", len(seqs), "frames", lens.sum(), "hours", lens.sum() / 25 / 3600)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
