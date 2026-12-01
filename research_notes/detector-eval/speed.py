"""Detector speed on one 300-frame slice (same frames for every backend). Prints JSON."""
import json
import sys
import time
from pathlib import Path

import cv2

from ergocheck.ingest import prepare_video
from ergocheck.pose import estimate_subject_poses

src, start, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
work = Path(sys.argv[4])
work.mkdir(exist_ok=True, parents=True)
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
clip = work / "slice.mp4"
w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                    (int(cap.get(3)), int(cap.get(4))))
for _ in range(n):
    ok, f = cap.read()
    if not ok:
        break
    w.write(f)
w.release()
usable, meta = prepare_video(clip, work)
out = {}
for name, kw in [("mediapipe_default", {"detector": "topdown", "num_poses": 4}),
                 ("rtmpose_2d", {"detector": "rtmpose-2d", "num_poses": 4}),
                 ("rtmpose_hybrid_world", {"detector": "rtmpose", "num_poses": 4})]:
    st = {}
    t0 = time.perf_counter()
    df, sel, ts = estimate_subject_poses(usable, meta, timings=st, **kw)
    dt = time.perf_counter() - t0
    out[name] = {"frames": len(ts), "wall_s": dt, "fps": len(ts) / dt, "stages": st}
    print(name, round(len(ts) / dt, 2), "fps", st, flush=True)
json.dump(out, open(work / "speed.json", "w"), indent=1)
