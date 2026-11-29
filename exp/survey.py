import sys, json, numpy as np
from pathlib import Path
from ergocheck.reseed import load_lm, swap_lr, scale_of

ASPECT = 16 / 9
BONES = dict(uarm_l=(11, 13), uarm_r=(12, 14), thigh_l=(23, 25), thigh_r=(24, 26))
IDS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def survey(pq):
    lm = load_lm(pq)
    n = len(lm)
    det = ~np.isnan(lm[:, 11, 0])
    out = dict(frames=n, detected=int(det.sum()))
    tel, swp, bone, lowvis = [], [], [], []
    ref = {k: np.nanmedian(np.linalg.norm((lm[:, a, :2] - lm[:, b, :2]) * [ASPECT, 1], axis=1)) for k, (a, b) in BONES.items()}
    prev = None
    pf = -9
    for f in range(n):
        kp = lm[f]
        if np.isnan(kp[11, 0]):
            prev = None
            continue
        s = scale_of(kp, ASPECT)
        for k, (a, b) in BONES.items():
            if kp[a, 3] > 0.5 and kp[b, 3] > 0.5:
                d = np.linalg.norm((kp[a, :2] - kp[b, :2]) * [ASPECT, 1])
                if d > 1.7 * ref[k] or d < 0.35 * ref[k]:
                    bone.append(f)
                    break
        if kp[IDS, 3].mean() < 0.5:
            lowvis.append(f)
        if prev is not None and f - pf == 1:
            c0 = prev[IDS, :2].mean(0)
            c1 = kp[IDS, :2].mean(0)
            if np.linalg.norm((c1 - c0) * [ASPECT, 1]) / s > 0.5:
                tel.append(f)
            d0 = np.linalg.norm((kp[IDS, :2] - prev[IDS, :2]) * [ASPECT, 1], axis=1).sum()
            sw = swap_lr(kp)
            d1 = np.linalg.norm((sw[IDS, :2] - prev[IDS, :2]) * [ASPECT, 1], axis=1).sum()
            if d1 < 0.6 * d0 and d0 / s > 0.5:
                swp.append(f)
        prev, pf = kp, f
    out.update(teleport=len(tel), lr_swap_flips=len(swp), bone_outliers=len(set(bone)), lowvis=len(lowvis),
               bone_frames=sorted(set(bone))[:8], tel_frames=tel[:8], swp_frames=swp[:8])
    return out


for pq in sys.argv[1:]:
    print(Path(pq).parent.name[-14:], json.dumps(survey(pq)))
