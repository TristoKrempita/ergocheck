import pandas as pd, numpy as np
r="research_out/base/20261129_ergo_reba_36a6e62a/"
raw=pd.read_parquet(r+"landmarks.parquet"); c=pd.read_parquet(r+"corrected.parquet")
for f in range(123,134):
    row=[]
    for lm in (11,13,15):
        a=raw[(raw.frame_idx==f)&(raw.landmark_id==lm)].iloc[0]; b=c[(c.frame_idx==f)&(c.landmark_id==lm)].iloc[0]
        row.append("%d raw(%.2f,%.2f,%.2f)v%.2f cor(%.2f,%.2f,%.2f)"%(lm,a.world_x,a.world_y,a.world_z,a.img_visibility,b.world_x,b.world_y,b.world_z))
    print(f," | ".join(row[1:]))
