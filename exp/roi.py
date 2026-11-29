import numpy as np, mediapipe as mp, cv2
from pathlib import Path
from common import *
from ergocheck.ingest import probe_video, iter_frames
from ergocheck.pose import _make_options

meta = probe_video(Path(SEG))
frame = None
for fi, (fr, ts) in enumerate(iter_frames(Path(SEG), meta)):
    if fi == 330:
        frame = fr
        break
img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
vision = mp.tasks.vision
td = load_lm(TD)[330]
print("ref nose x,y", td[0, :2])
for mode in ("IMAGE", "VIDEO"):
    opts = _make_options(Path(POSE_MODEL), 2, getattr(vision.RunningMode, mode))
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        # RoI around the lifter (left part of the frame)
        from mediapipe.tasks.python.vision.core.image_processing_options import ImageProcessingOptions
        from mediapipe.tasks.python.components.containers import rect as rc
        ipo = ImageProcessingOptions(region_of_interest=rc.Rect(left=64, top=0, right=704, bottom=720))
        try:
            res = lm.detect(img, ipo) if mode == "IMAGE" else lm.detect_for_video(img, 1000, ipo)
            print(mode, "ROI accepted, poses:", len(res.pose_landmarks), [round(p[0].x, 2) for p in res.pose_landmarks])
        except Exception as e:
            print(mode, "ROI rejected:", type(e).__name__, str(e)[:200])
