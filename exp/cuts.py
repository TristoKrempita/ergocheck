import sys, glob, json, time, numpy as np
from pathlib import Path
from ergocheck.ingest import probe_video, iter_frames
from ergocheck.reseed import cut_frames

P = "C:/Users/Tristan/projects/formcheck/"
vids = ["C:/Users/Tristan/projects/formcheck-i4b/exp/seg.mp4", P + "test_videos/warehouse_lift.mp4"] + sorted(glob.glob(P + "test_videos/batch/*.mp4")) + sorted(glob.glob(P + "test_videos/compare/*.mp4"))
res = {}
for v in vids:
    meta = probe_video(Path(v))
    t = time.time()
    _, _, sc = cut_frames(fr for fr, _ in iter_frames(Path(v), meta))
    d = np.array([s[1] for s in sc])
    ov = np.array([s[2] for s in sc])
    cuts = [(s[0], round(s[1], 1), round(s[2], 2)) for s in sc if s[1] > 8.0]
    hard = [c for c in cuts if c[2] < 0.6]
    sec = len(sc) / meta.fps
    print(Path(v).name, f"{sec:.0f}s", "cuts", len(cuts), "hard", len(hard), "diff p50/p99/max", np.round(np.percentile(d, [50, 99]), 2).tolist(), round(d.max(), 1),
          "secs", round(time.time() - t, 1), cuts[:6], flush=True)
    res[Path(v).name] = dict(fps=meta.fps, cuts=cuts)
json.dump(res, open("cuts.json", "w"))
