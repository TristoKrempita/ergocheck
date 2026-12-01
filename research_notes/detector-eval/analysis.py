"""J3 analysis: per suite/camera/pose/pipeline joint stats, gross error rate, coverage, REBA, from cached poses."""
import json
import sys
import time

import numpy as np
import pandas as pd

from ergocheck.bench import evaluate as E
from ergocheck.bench import metrics as M
from ergocheck.bench import runner, suite

GROUPS = [("tuning", "full", "all"), ("heldout", "heldout", "camera1"), ("heldout", "heldout", "camera2")]
POSES = sys.argv[1].split(",")
PIPES = ["plausibility", "plaus_hybrid_fit"]
OUT = {}
for gname, subset, cam in GROUPS:
    for pose in POSES:
        clips = suite.load_clips("andy", subset, pose, lambda *a, **k: None, cam)
        for pl in PIPES:
            pairs, rebas, cov_n, cov_s = [], [], 0, 0
            t_post = 0.0
            for c in clips:
                t0 = time.time()
                run = runner.run_clip(c, pl, pose)
                t_post += time.time() - t0
                pairs.append(E.build_pairs(run))
                rp = E.reba_pairs(run)
                if len(rp):
                    rebas.append(rp)
                cv = E.coverage(run)
                cov_n += cv["frames"]
                cov_s += cv["scored"]
            pr = pd.concat(pairs, ignore_index=True)
            jt = E.joint_table(pr)
            joints = {}
            for j, g in pr.groupby("joint"):
                both = g.dropna(subset=["pred", "gt"])
                err = (both["pred"] - both["gt"]).abs()
                joints[j] = {"n": int(len(both)), "mae": jt[j]["mae"], "bias": jt[j]["bias"],
                             "coverage": jt[j].get("coverage"),
                             "gross45": float((err > 45).mean()) if len(err) else float("nan"),
                             "gross45_of_gtframes": float((err > 45).sum() / max(int(g["gt"].notna().sum()), 1))}
            rb = pd.concat(rebas, ignore_index=True)
            reba = M.reba_agreement(rb["pred"], rb["gt"], rb["pred_level"], rb["gt_level"])
            full = M.reba_agreement(rb["pred"], rb["gt_full"], rb["pred_level"], rb["gt_full_level"])
            key = f"{gname}-{cam}|{pose}|{pl}"
            OUT[key] = {"clips": len(clips), "frames": cov_n, "scored": cov_s, "scored_frac": cov_s / cov_n,
                        "joints": joints, "reba": reba, "reba_full": full, "post_s_per_frame": t_post / cov_n}
            print("done", key, flush=True)
json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
