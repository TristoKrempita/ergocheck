import cv2, glob, numpy as np
from common import *
from viz import *
from ergocheck.reseed import load_lm

def grab(path, idxs):
    cap = cv2.VideoCapture(path)
    out = {}
    i = 0
    want = set(idxs)
    while cap.grab():
        if i in want:
            ok, fr = cap.retrieve()
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
        if i > max(idxs):
            break
    return out

P = "C:/Users/Tristan/projects/formcheck/"
jobs = [
    ("test_videos/compare/good_form_safe_lift.mp4", glob.glob(P + "out_compare/*c13adb32/landmarks.parquet")[0], [284, 286, 287, 292, 296, 300]),
    ("test_videos/compare/bad_form_incorrect.mp4", glob.glob(P + "out_compare/*3dae2984/landmarks.parquet")[0], [526, 602, 603, 1192, 12, 1330]),
]
for vid, pq, idxs in jobs:
    lm = load_lm(pq)
    fr = grab(P + vid, idxs)
    tiles = []
    for i in idxs:
        if i not in fr:
            continue
        img = fr[i].copy()
        draw(img, lm[i], (0, 255, 0))
        label(img, f"f{i}")
        tiles.append(crop_to(img, [lm[i]], pad=0.5) if not np.isnan(lm[i][11, 0]) else img)
    name = vid.split("/")[-1][:-4]
    cv2.imwrite(f"err_{name}.png", cv2.cvtColor(montage(tiles, 3, 360), cv2.COLOR_RGB2BGR))
    print(name, "ok")
