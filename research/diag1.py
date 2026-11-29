import sys, numpy as np, pandas as pd
from ergocheck.clean import clean_landmarks
run=sys.argv[1]
raw=pd.read_parquet(run+"/landmarks.parquet")
cl=clean_landmarks(raw)
sc=pd.read_csv(run+"/reba_scores.csv")
names=["left_shoulder","left_elbow","left_wrist","left_hip","right_shoulder","right_elbow","right_wrist","right_hip"]
def get(df,f,n,cols):
    r=df[(df.frame_idx==f)&(df.landmark_name==n)].iloc[0]; return [r[c] for c in cols]
print("side used", sc.side_used.iloc[0])
for f in range(118,132):
    print("--- frame",f)
    for n in names:
        a=get(raw,f,n,["img_x","img_y","img_visibility","world_x","world_y","world_z"])
        b=get(cl,f,n,["img_x","img_y"])
        print(f"{n:15s} raw x={a[0]:.3f} y={a[1]:.3f} vis={a[2]:.2f} world=({a[3]:.2f},{a[4]:.2f},{a[5]:.2f}) | clean x={b[0]:.3f} y={b[1]:.3f}")
    r=sc[sc.frame_idx==f].iloc[0]; print("angles upper_arm=%.1f lower=%.1f trunk=%.1f reba=%d ua_score=%d"%(r.angle_upper_arm_deg,r.angle_lower_arm_deg,r.angle_trunk_deg,r.reba_final,r.upper_arm_score))
