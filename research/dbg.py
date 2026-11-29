import pandas as pd, numpy as np
r="research_out/base/20261129_ergo_reba_36a6e62a/"
raw=pd.read_parquet(r+"landmarks.parquet"); c=pd.read_parquet(r+"corrected.parquet")
for lm in (13,15,19):
  print("lm",lm)
  for f in range(319,327):
    a=raw[(raw.frame_idx==f)&(raw.landmark_id==lm)].iloc[0]; b=c[(c.frame_idx==f)&(c.landmark_id==lm)].iloc[0]
    print(f, "raw %.3f %.3f v=%.2f | cor %.3f %.3f conf=%.2f corr=%d"%(a.img_x,a.img_y,a.img_visibility,b.img_x,b.img_y,b.conf,b.corrected))
