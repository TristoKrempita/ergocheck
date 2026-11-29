import glob
import numpy as np
from ergocheck.reseed import load_lm, angles, kp_dist, pick_side, ANGLE_KEYS

ASPECT = 1280 / 720
SEG = "C:/Users/Tristan/projects/formcheck-i4b/exp/seg.mp4"
TD = glob.glob("C:/Users/Tristan/projects/formcheck-i4b/exp/out_topdown/*/landmarks.parquet")[0]
MP = glob.glob("C:/Users/Tristan/projects/formcheck-i4b/exp/out_multipose/*/landmarks.parquet")[0]
POSE_MODEL = "C:/Users/Tristan/projects/formcheck-i4b/models/pose_landmarker_heavy.task"


def ranges(idx):
    idx = sorted(idx)
    out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def angle_err(a_lm, ref_lm, frames, side):
    """Per-frame abs error (deg) per angle key; NaN if either missing."""
    rows = []
    for f in frames:
        a = angles(a_lm[f], side) if f < len(a_lm) and not np.isnan(a_lm[f][11, 0]) else None
        r = angles(ref_lm[f], side) if not np.isnan(ref_lm[f][11, 0]) else None
        if a is None or r is None:
            rows.append([np.nan] * len(ANGLE_KEYS))
        else:
            rows.append([abs(a[k] - r[k]) for k in ANGLE_KEYS])
    return np.array(rows)
