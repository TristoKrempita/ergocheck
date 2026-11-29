"""L/R flip persistence on the near-frontal anatomy clip: re-run frames 250-500 with and without temporal L/R fix."""
import sys, glob, numpy as np
from pathlib import Path
from common import *
from ergocheck.reseed import *
from ergocheck.ingest import probe_video, iter_frames

VID = Path("C:/Users/Tristan/projects/formcheck/test_videos/compare/good_form_safe_lift.mp4")
PQ = glob.glob("C:/Users/Tristan/projects/formcheck/out_compare/*c13adb32/landmarks.parquet")[0]
meta = probe_video(VID)
orig = load_lm(PQ)
S, E = 250, 450
IDS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
A = meta.width / meta.height


def flips(get, frames):
    n = 0
    prev = None
    for f in frames:
        kp = get(f)
        if kp is None or np.isnan(kp[11, 0]):
            prev = None
            continue
        if prev is not None:
            d0 = np.linalg.norm((kp[IDS, :2] - prev[IDS, :2]) * [A, 1], axis=1).sum()
            sw = swap_lr(kp)
            d1 = np.linalg.norm((sw[IDS, :2] - prev[IDS, :2]) * [A, 1], axis=1).sum()
            if d1 < 0.6 * d0 and d0 / scale_of(kp, A) > 0.5:
                n += 1
        prev = kp
    return n


print("original run flips", flips(lambda f: orig[f], range(S, E)))
seedf = None
frames = []
for fi, (fr, ts) in enumerate(iter_frames(VID, meta)):
    if fi < S:
        continue
    if fi >= E:
        break
    frames.append((fr, fi))
for fix in (False, True):
    tr = CropTracker(Path(POSE_MODEL), mode="crop", lr_fix=fix)
    r = tr.run(iter(frames[1:]), orig[S], A)
    tr.close()
    sw = [f for f, v in r.info.items() if v == "swapfix"]
    print("lr_fix", fix, "flips", flips(lambda f: r.kps.get(f), range(S + 1, E)), "swapfix frames", len(sw), "lost", sum(1 for v in r.info.values() if v.startswith("lost")), "s", round(r.seconds, 1))
    import pickle
    pickle.dump(r.kps, open(f"swap_fix{int(fix)}.pkl", "wb"))
