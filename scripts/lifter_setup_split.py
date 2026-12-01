"""Per capture set-up (A / B) MAE of bench runs, from the per-clip numbers in results.json (clip-mean, each clip weighted
equally; it differs a little from the pooled-frame MAE of lifter_spread.py).

    python scripts/lifter_setup_split.py --pipeline plaus_lifter_fit "<model>=<run dir>[,<run dir>...]" ...

Each `<run dir>` is one bench run (one set); all runs of a group are pooled over their clips. Use it to see whether a model
that learned from real pairs of one set-up (A or B) helps on clips of the OTHER set-up.
"""
import json
import sys
from pathlib import Path

import numpy as np

JOINTS = [("trunk", "trunk"), ("neck", "neck"), ("upper arm", "upper_arm"), ("elbow", "lower_arm")]


def clip_maes(run: Path, pipeline: str) -> dict[str, dict]:
    res = json.loads((run / "results.json").read_text())
    key = next(k for k in res["runs"] if k.endswith("/" + pipeline))
    return {f"{run.name}:{cid}": v["mae"] for cid, v in res["runs"][key]["per_clip"].items()}


def main(argv):
    pipeline = "plaus_lifter_fit"
    groups = []
    i = 0
    while i < len(argv):
        if argv[i] == "--pipeline":
            pipeline = argv[i + 1]
            i += 2
            continue
        groups.append(argv[i])
        i += 1
    print("| model | set-up | clips | " + " | ".join(n for n, _ in JOINTS) + " |")
    print("|---|---|---|" + "---|" * len(JOINTS))
    for g in groups:
        label, dirs = g.split("=", 1)
        clips = {}
        for d in dirs.split(","):
            clips.update(clip_maes(Path(d), pipeline))
        for setup in ("A", "B"):
            sel = [m for cid, m in clips.items() if f"_Setup_{setup}_" in cid]
            row = []
            for _, j in JOINTS:
                v = [m[j] for m in sel if m.get(j) is not None and np.isfinite(m[j])]
                row.append(f"{np.mean(v):.1f}" if v else "-")
            print(f"| {label} | {setup} | {len(sel)} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
