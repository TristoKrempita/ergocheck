import pickle, glob, cv2, numpy as np
from common import *
from viz import *
from errcases import grab
from ergocheck.reseed import load_lm

PQ = glob.glob("C:/Users/Tristan/projects/formcheck/out_compare/*c13adb32/landmarks.parquet")[0]
orig = load_lm(PQ)
fx = pickle.load(open("swap_fix1.pkl", "rb"))
V = "C:/Users/Tristan/projects/formcheck/test_videos/compare/good_form_safe_lift.mp4"
idx = [286, 287, 292, 296]
fr = grab(V, idx)
tiles = []
for i in idx:
    a = fr[i].copy(); draw(a, orig[i], (0, 255, 0)); label(a, f"orig f{i}")
    b = fr[i].copy(); draw(b, fx[i], (0, 255, 0)); label(b, f"reseed+LRfix f{i}")
    tiles += [crop_to(a, [orig[i]], 0.3), crop_to(b, [fx[i]], 0.3)]
cv2.imwrite("swap_view.png", cv2.cvtColor(montage(tiles, 4, 420), cv2.COLOR_RGB2BGR))
