import pickle, cv2, numpy as np
from pathlib import Path
from common import *
from viz import *
from ergocheck.ingest import probe_video, iter_frames

P = pickle.load(open("prop_322.pkl", "rb"))
ref = load_lm(TD)
crop = P[("jitter", "crop+lk")]
lk = P[("jitter", "lk")]
arm = P[("arm", "crop+lk")]
idx = [323, 335, 350, 380, 415, 450]
meta = probe_video(Path(SEG))
fr = {}
for fi, (f, ts) in enumerate(iter_frames(Path(SEG), meta)):
    if fi in idx:
        fr[fi] = f.copy()
    if fi > max(idx):
        break
tiles = []
for i in idx:
    im = fr[i].copy()
    draw(im, ref[i], (255, 255, 255), side_colors=False, thick=1)
    draw(im, lk[i], (255, 0, 0), side_colors=False, thick=2)
    draw(im, crop[i], (0, 220, 0), side_colors=False, thick=2)
    label(im, f"f{i} green=reseed crop+lk, red=LK only (jittered seed), white=ref")
    tiles.append(crop_to(im, [ref[i], lk[i], crop[i]], 0.2))
cv2.imwrite("prop_view.png", cv2.cvtColor(montage(tiles, 3, 420), cv2.COLOR_RGB2BGR))
