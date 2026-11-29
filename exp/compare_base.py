import numpy as np
from common import *

td, mp = load_lm(TD), load_lm(MP)
n = len(td)
print("frames", n, "td det", int((~np.isnan(td[:, 11, 0])).sum()), "mp det", int((~np.isnan(mp[:, 11, 0])).sum()))
both = [f for f in range(n) if not np.isnan(td[f, 11, 0]) and not np.isnan(mp[f, 11, 0])]
d = {f: float(np.nanmean(kp_dist(mp[f], td[f], ASPECT))) for f in both}
bad = [f for f in both if d[f] > 0.3]
print("both detected", len(both), "frames mp differs >0.3 torso:", len(bad), ranges(bad))
only_td = [f for f in range(n) if not np.isnan(td[f, 11, 0]) and np.isnan(mp[f, 11, 0])]
print("td only", ranges(only_td))
side = pick_side(td)
print("side", side)
err = angle_err(mp, td, both, side)
print("mp vs td mean angle err on differing frames", np.nanmean(err[[both.index(f) for f in bad]], axis=0).round(1) if bad else None)
for f in (300, 322, 330, 340, 353, 360):
    if f in d:
        print(f, round(d[f], 2))
