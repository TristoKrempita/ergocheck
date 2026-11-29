import sys, json, glob, time, numpy as np, pandas as pd
from pathlib import Path
from common import *
from ergocheck.reseed import *
from ergocheck.reseed_flow import *
from ergocheck.ingest import probe_video, iter_frames
from ergocheck.clean import clean_landmarks
from ergocheck.ergo import score_all_frames

meta = probe_video(Path(SEG))
fps = meta.fps
ref = load_lm(TD)
orig = load_lm(MP)
td_df = pd.read_parquet(TD)
mp_df = pd.read_parquet(MP)
td_scores = pd.read_csv(glob.glob(TD.replace("landmarks.parquet", "reba_scores.csv"))[0])
mp_scores = pd.read_csv(MP.replace("landmarks.parquet", "reba_scores.csv"))
SEED = 322


def frames_from(seed):
    for fi, (fr, ts) in enumerate(iter_frames(Path(SEG), meta)):
        if fi >= seed:
            yield fr, fi


def compare_scores(scores, label, lo, hi):
    a = scores.set_index("frame_idx")
    b = td_scores.set_index("frame_idx")
    idx = [f for f in range(lo, hi + 1) if f in a.index and f in b.index]
    dif = (a.loc[idx, "reba_final"] - b.loc[idx, "reba_final"]).abs()
    ang = (a.loc[idx, ["angle_trunk_deg", "angle_neck_deg", "angle_knee_deg", "angle_upper_arm_deg", "angle_lower_arm_deg"]]
           - b.loc[idx, ["angle_trunk_deg", "angle_neck_deg", "angle_knee_deg", "angle_upper_arm_deg", "angle_lower_arm_deg"]]).abs()
    ia = a.loc[idx, "interpolated"].fillna(False).astype(bool).sum() if "interpolated" in a else 0
    print(f"  {label}: frames {lo}-{hi} n={len(idx)} interpolated_in_new={ia} reba_final abs diff mean {dif.mean():.2f} max {dif.max():.0f} exact={float((dif == 0).mean()):.2f}; angle MAE {ang.mean().round(1).tolist()}")


print("ORIGINAL (multipose) vs top-down reference scores:")
compare_scores(mp_scores, "orig", 322, 353)
compare_scores(mp_scores, "orig", 0, 624)

for name, kw in [("auto (converge+stillness+cut)", {}),
                 ("no converge (stillness+cut)", dict(converge=False)),
                 ("no converge, no stillness (cut only)", dict(converge=False, stillness=False))]:
    t = time.time()
    r = reanalyse(frames_from(SEED), ref[SEED], SEED, fps, ASPECT, Path(POSE_MODEL), orig=orig, **kw)
    wall = time.time() - t
    n = r["end_frame"] - SEED + 1
    print(f"{name}: seed {SEED} -> end {r['end_frame']} ({n} frames, {n / fps:.1f}s of video) stop={r['stop_reason']} cut_at={r['cut_at']} track_secs={r['seconds']:.1f} wall={wall:.1f} -> {r['seconds'] / (n / fps):.2f} s per video second (tracker only)")
    patch = to_patch(r, SEED, fps)
    pj = json.dumps(patch)
    print(f"  patch json {len(pj) / 1024:.0f} KB for {len(patch['frames'])} frames")
    merged = merge_patch(mp_df, patch)
    t = time.time()
    cleaned = clean_landmarks(merged, smoother="savgol")
    sc = score_all_frames(cleaned)
    print(f"  clean+score whole clip {time.time() - t:.1f}s")
    compare_scores(sc, "merged", SEED, r["end_frame"])
    compare_scores(sc, "merged", 0, 624)
    if name.startswith("auto"):
        json.dump(patch, open("patch_322.json", "w"))
