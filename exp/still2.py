import numpy as np
from scipy.signal import savgol_filter
from common import *
from ergocheck.reseed import *

ref = load_lm(TD)
fps = 25.0
fs = [f for f in range(len(ref)) if not np.isnan(ref[f][11, 0])]
arr = np.array([ref[f] for f in fs])
# smooth contiguous frames
sm = arr.copy()
sm[:, :, :2] = savgol_filter(arr[:, :, :2], 9, 2, axis=0)
for label, data in (("raw", arr), ("savgol9", sm)):
    kps = {f: data[i] for i, f in enumerate(fs)}
    sp = motion_speed(kps, fps, ASPECT)
    v = np.array([sp[f] for f in sorted(sp)])
    print(label, "pctl 5/10/25/50:", np.percentile(v, [5, 10, 25, 50]).round(2).tolist())
    for thr in (0.3, 0.4, 0.5, 0.6):
        outs = []
        for seed in (0, 322):
            sub = {f: sp[f] for f in sp if f >= seed}
            outs.append(stillness_end(sub, fps, thr=thr, hold_s=1.0))
        print("  thr", thr, "stillness end from seed 0 / 322:", outs)
