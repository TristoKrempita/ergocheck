"""Noise statistics of the lifter's REAL input: MediaPipe after the plausibility layer on the training participants'
videos (the pairs of build_lifter_real.py), in the schema of `noise_stats.json`. The analytic model was measured on RAW
landmarks of the tuning clips; the lifter is fed the cleaned ones (outliers masked, RTS smoothed), so jitter is lower and
the share of unseen joints higher than the raw statistics say. Participant 8524 (validation) is excluded.

    python scripts/lifter_noise_stats_pairs.py <pairs_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lifter_noise_stats as LNS  # noqa: E402

from ergocheck.lift import realpairs as RP  # noqa: E402


def main(pairs: str, out: str) -> None:
    rs = RP.load_realset(pairs, exclude=("8524",), max_err=0.5)
    print(len(rs), "pairs", rs.frames, "frames")
    clips = ((u[a:b].astype(float), v[a:b].astype(float)) for u, v, a, b in zip(rs.uv, rs.vis, rs.lo, rs.hi))
    stats = LNS.compute(clips)
    stats["source"] = "real pairs, plausibility-cleaned MediaPipe, training participants"
    Path(out).write_text(json.dumps(stats, indent=1))
    old = json.loads((Path(__file__).parents[1] / "src/ergocheck/lift/noise_stats.json").read_text())
    for k in ("p_low", "jitter_sd", "run_low"):
        print(k, "tuning-raw", np.round(old[k], 3).tolist())
        print(k, "real-clean", np.round(stats[k], 3).tolist())
    for k in ("swap_rate", "jump_rate_per_joint_frame"):
        print(k, old.get(k), stats[k])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
