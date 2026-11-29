import cv2, numpy as np
import sys
sys.argv = ["x"]
from viz import montage, label
import importlib
def grab(path, idxs):
    cap = cv2.VideoCapture(path); out = {}; i = 0; want = set(idxs)
    while cap.grab():
        if i in want:
            ok, fr = cap.retrieve(); out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
        if i > max(idxs): break
    return out
P = "C:/Users/Tristan/projects/formcheck/test_videos/"
sets = [("C:/Users/Tristan/projects/formcheck-i4b/exp/seg.mp4", [491, 493]),
        (P + "batch/03_moving_boxes.mp4", [377, 378]),
        (P + "batch/04_barrel_handling.mp4", [414, 415]),
        (P + "batch/05_warehouse_ergo.mp4", [16, 22])]
tiles = []
for v, idx in sets:
    g = grab(v, idx)
    for i in idx:
        im = g[i].copy(); label(im, f"{v.split('/')[-1][:12]} f{i}"); tiles.append(im)
cv2.imwrite("cut_view.png", cv2.cvtColor(montage(tiles, 4, 240), cv2.COLOR_RGB2BGR))
