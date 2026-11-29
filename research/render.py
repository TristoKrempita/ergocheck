"""Render skeleton overlays. usage: render.py video out.png f1,f2,... raw.parquet [clean.parquet]"""
import sys, cv2, numpy as np, pandas as pd

EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(0,7),(0,8),(15,19),(16,20)]
LEFT = {11,13,15,23,25,27,7,19}

def lm_arr(df, f):
    g = df[df.frame_idx == f].sort_values("landmark_id")
    return g[["img_x","img_y","img_visibility"]].to_numpy()

def draw(img, a, color_l, color_r, th=2, tag=None):
    h, w = img.shape[:2]
    pts = [(int(x*w), int(y*h)) if np.isfinite(x) else None for x, y, _ in a]
    for i, j in EDGES:
        if pts[i] and pts[j]:
            c = color_l if (i in LEFT and j in LEFT) else color_r
            cv2.line(img, pts[i], pts[j], c, th, cv2.LINE_AA)
    for i in (11,12,13,14,15,16,23,24):
        if pts[i]:
            cv2.circle(img, pts[i], 3, (255,255,255), -1)

def main():
    video, out, frames = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    raw = pd.read_parquet(sys.argv[4])
    clean = pd.read_parquet(sys.argv[5]) if len(sys.argv) > 5 else None
    crop = None
    if len(sys.argv) > 6:
        crop = [float(v) for v in sys.argv[6].split(",")]  # x0,y0,x1,y1 fractions
    cap = cv2.VideoCapture(video)
    tiles = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok: continue
        base = img.copy()
        # raw: left=red, right=orange ; clean: left=lime, right=cyan
        draw(img, lm_arr(raw, f), (0,0,255), (0,140,255), 2)
        if clean is not None:
            draw(img, lm_arr(clean, f), (0,255,0), (255,255,0), 2)
        cv2.putText(img, f"f{f}", (6,22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        if crop:
            h, w = img.shape[:2]
            img = img[int(crop[1]*h):int(crop[3]*h), int(crop[0]*w):int(crop[2]*w)]
            img = cv2.resize(img, None, fx=2, fy=2)
        tiles.append(img)
    cv2.imwrite(out, np.hstack(tiles))

main()
