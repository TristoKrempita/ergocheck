import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from ergocheck.ergo import score_all_frames
run = sys.argv[1]
sc = pd.read_csv(run + "/reba_scores.csv")
cor = pd.read_parquet(run + "/corrected.parquet")
raw = pd.read_parquet(run + "/landmarks.parquet")
pr = score_all_frames(cor)
m = sc.merge(pr, on="frame_idx", suffixes=("_b", "_p"))
m["dt"] = (m.angle_trunk_deg_b - m.angle_trunk_deg_p).abs()
print(m.dt.describe())
big = m[m.dt > 10]
print(len(big), list(big.frame_idx[:40]))
print(big[["frame_idx", "angle_trunk_deg_b", "angle_trunk_deg_p", "side_used_b", "side_used_p"]].head(12).to_string())
f = int(big.frame_idx.iloc[0]) if len(big) else 0
for lm in (11, 12, 23, 24):
    a = raw[(raw.frame_idx == f) & (raw.landmark_id == lm)].iloc[0]
    b = cor[(cor.frame_idx == f) & (cor.landmark_id == lm)].iloc[0]
    print(f, lm, "raw %.3f %.3f v%.2f cor %.3f %.3f" % (a.img_x, a.img_y, a.img_visibility, b.img_x, b.img_y))
