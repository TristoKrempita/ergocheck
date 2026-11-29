import sys, json, math
sys.path.insert(0, r"C:\Users\Tristan\projects\ergocheck-platform\.claude\worktrees\agent-ab1ab228c475c0990\worker")
import pose_export as pe
run = sys.argv[1]
names, raw_frames = pe.pose_frames(run + "/landmarks.parquet")
_, cor_frames = pe.pose_frames(run + "/landmarks_corrected.parquet")
ids = pe.OVERLAY_IDS
k = ids.index(15)  # left wrist

def lw(frames, f):
    for r in frames:
        if r[0] == f:
            x, y = r[1 + 2 * k], r[2 + 2 * k]
            return (x / 1e4, y / 1e4) if x >= 0 else None
print("left wrist (x,y) frac: frame raw corrected")
for f in range(122, 129):
    print(f, lw(raw_frames, f), lw(cor_frames, f))
# max frame-to-frame left-wrist jump in each
def maxjump(frames):
    prev = None; best = (0, None)
    for r in frames:
        x, y = r[1 + 2 * k], r[2 + 2 * k]
        if x < 0: prev = None; continue
        if prev and r[0] - prev[0] == 1:
            d = math.hypot((x - prev[1]) / 1e4 * 0.5625, (y - prev[2]) / 1e4)
            if d > best[0]: best = (d, r[0])
        prev = (r[0], x, y)
    return best
print("max wrist step raw", maxjump(raw_frames), "corrected", maxjump(cor_frames))
print("bytes raw/corrected", len(json.dumps(raw_frames)), len(json.dumps(cor_frames)))
