import numpy as np
from common import *
from ergocheck.reseed import *

ref = load_lm(TD)
fps = 25.0
kps = {f: ref[f] for f in range(len(ref)) if not np.isnan(ref[f][11, 0])}
sp = motion_speed(kps, fps, ASPECT)
fs = sorted(sp)
v = np.array([sp[f] for f in fs])
print("speed (torso/s) pctl 10/25/50/75/90:", np.percentile(v, [10, 25, 50, 75, 90]).round(2).tolist())
# 1-second means from frame 300
for s in range(300, 500, 25):
    seg = [sp[f] for f in range(s, s + 25) if f in sp]
    print(s, round(float(np.mean(seg)), 2) if seg else None, end=" | ")
print()
for thr in (0.05, 0.1, 0.15, 0.25, 0.4):
    for hold in (0.6, 1.0):
        sub = {f: sp[f] for f in fs if f >= 322 and f <= 492}
        print("thr", thr, "hold", hold, "stillness end from 322:", stillness_end(sub, fps, thr=thr, hold_s=hold))
# jitter floor: speed of a perfectly still subject = model jitter; use the original lifter's first frames? find min windows
sm = np.convolve(v, np.ones(10) / 10, mode="same")
print("min smoothed speed", sm.min().round(3), "at frame", fs[int(sm.argmin())])
