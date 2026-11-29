import numpy as np
from ergocheck.plausibility import rts_smooth
T = 40
t = np.arange(T) / 30.0
y = np.stack([0.1 + 0 * t, 0.2 * np.sin(t * 3)], axis=1)
y[10:13] = np.nan
y[20:30] = np.nan
y[35] = np.nan
var = np.full((T, 2), 2e-4)
dt = np.full(T, 1 / 30)
out, br = rts_smooth(y, var, dt, 25.0, 8, v0var=1.0)
print(np.round(out, 3).T)
print(br.sum(0))
