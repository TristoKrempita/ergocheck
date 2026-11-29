"""Raw multipose (VIDEO mode, num_poses=4) detections over frames 290-370, to see the hybrid in 322-353."""
import cv2, numpy as np, mediapipe as mp, pickle
from common import *
from viz import *
from ergocheck.ingest import probe_video, iter_frames
from ergocheck.pose import _make_options
from pathlib import Path

meta = probe_video(Path(SEG))
opts = _make_options(Path(POSE_MODEL), 4, mp.tasks.vision.RunningMode.VIDEO)
raw = {}
frames = {}
td = load_lm(TD)
with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
    for fi, (frame, ts) in enumerate(iter_frames(Path(SEG), meta)):
        if fi < 250:
            continue
        if fi > 370:
            break
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), int(ts * 1000))
        raw[fi] = [np.array([[p.x, p.y, p.z, p.visibility] for p in l]) for l in res.pose_landmarks]
        if fi in (310, 322, 330, 340, 353, 357):
            frames[fi] = frame.copy()
pickle.dump(raw, open("raw_mp.pkl", "wb"))
cols = [(0, 0, 255), (0, 200, 0), (255, 0, 255), (0, 200, 255)]
tiles = []
for fi, fr in frames.items():
    img = fr.copy()
    for i, k in enumerate(raw[fi]):
        draw(img, k, cols[i % 4], side_colors=False)
    draw(img, td[fi], (255, 255, 255), side_colors=False, thick=1)
    label(img, f"f{fi} multipose n={len(raw[fi])} (white=topdown)")
    tiles.append(img)
cv2.imwrite("raw_mp.png", cv2.cvtColor(montage(tiles, 3, 400), cv2.COLOR_RGB2BGR))
print({f: len(v) for f, v in raw.items() if f % 5 == 0})
