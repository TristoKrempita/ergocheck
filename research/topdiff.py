import sys, warnings, glob, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from ergocheck.ergo import score_all_frames
run = sys.argv[1]
sc = pd.read_csv(run + "/reba_scores.csv")
cor = pd.read_parquet(run + "/corrected.parquet")
raw = pd.read_parquet(run + "/landmarks.parquet")
pr = score_all_frames(cor)
m = sc.merge(pr, on="frame_idx", suffixes=("_b", "_p"))
m["d"] = m.reba_final_p - m.reba_final_b
big = m[m.d.abs() >= 2]
print(len(big), "frames diff>=2; runs:")
fr = list(big.frame_idx)
runs, s, p = [], None, None
for f in fr:
    if s is None: s = p = f
    elif f - p <= 2: p = f
    else: runs.append((s, p)); s = p = f
if s is not None: runs.append((s, p))
print(runs[:30])
cols = ["frame_idx", "reba_final_b", "reba_final_p", "angle_upper_arm_deg_b", "angle_upper_arm_deg_p", "angle_lower_arm_deg_b", "angle_lower_arm_deg_p", "angle_trunk_deg_b", "angle_trunk_deg_p"]
print(big[cols].head(25).round(1).to_string())
ev = pd.read_json(run + "/events.json")
print(ev[ev.kind.isin(["outlier", "bone_length"])][["start_frame", "end_frame", "part", "kind"]].head(40).to_string())
