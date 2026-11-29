import warnings, pandas as pd
warnings.filterwarnings("ignore")
from ergocheck.plausibility import apply_plausibility
r = "research_out/base/20261129_ergo_reba_36a6e62a/"
raw = pd.read_parquet(r + "landmarks.parquet")
res = apply_plausibility(raw, 0.5625)
f = res.flags
print(f[(f.landmark_id == 13) & (f.frame_idx.between(118, 136))].sort_values("frame_idx").to_string())
c = res.df
print(c[(c.landmark_id == 13) & (c.frame_idx.between(120, 134))][["frame_idx", "world_x", "world_y", "world_z", "img_x", "img_y", "conf", "corrected"]].to_string())
