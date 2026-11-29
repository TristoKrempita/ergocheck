"""RESEARCH PROTOTYPE (I4b) command line: python -m ergocheck.reseed_cli ...

    --video V --landmarks landmarks.parquet --seed-frame N --seed-keypoints seed.json
    [--until auto|<frame>|end] [--out patch.json] [--merge-into DIR]

seed.json is the platform's review_frames.keypoints shape: {"<landmark id>": [x, y]} in 0..1. Landmarks the
user did not touch keep the old value (unedited ids are taken from the landmarks table at the seed frame).
With --merge-into DIR the patch is merged into DIR/landmarks.parquet and reba_scores.csv is rewritten
(cleaning + scoring over the whole clip); otherwise only the patch JSON is written.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck.ingest import iter_frames, probe_video
from ergocheck.reseed import load_lm
from ergocheck.reseed_flow import merge_patch, reanalyse, to_patch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--landmarks", required=True, type=Path)
    ap.add_argument("--seed-frame", required=True, type=int)
    ap.add_argument("--seed-keypoints", required=True, type=Path)
    ap.add_argument("--until", default="auto", help="auto | end | <frame index>")
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=Path("reseed_patch.json"))
    ap.add_argument("--merge-into", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_heavy.task")
    a = ap.parse_args(argv)

    t0 = time.time()
    meta = probe_video(a.video)
    aspect = meta.width / meta.height
    orig = load_lm(a.landmarks)
    seed = orig[a.seed_frame].copy()
    for k, (x, y) in json.loads(a.seed_keypoints.read_text()).items():
        seed[int(k), 0], seed[int(k), 1], seed[int(k), 3] = x, y, max(seed[int(k), 3], 0.9) if not np.isnan(seed[int(k), 3]) else 0.9
    if np.isnan(seed[:, 0]).any():  # frame had no subject: need a full 33-point seed
        seed[np.isnan(seed[:, 0])] = np.nan
    until_frame = int(a.until) if a.until.isdigit() else None
    auto = a.until == "auto"

    def frames():
        for fi, (fr, _ts) in enumerate(iter_frames(a.video, meta)):
            if fi < a.seed_frame:
                continue
            if until_frame is not None and fi > until_frame:
                return
            yield fr, fi

    r = reanalyse(frames(), seed, a.seed_frame, meta.fps, aspect, a.model, orig=orig,
                  max_s=a.max_seconds, stillness=auto, converge=auto)
    patch = to_patch(r, a.seed_frame, meta.fps)
    a.out.write_text(json.dumps(patch, separators=(",", ":")))
    print(f"patch {a.seed_frame}..{r['end_frame']} stop={r['stop_reason']} frames={len(patch['frames'])} "
          f"track_s={r['seconds']:.1f} total_s={time.time() - t0:.1f}")
    if a.merge_into:
        from ergocheck.clean import clean_landmarks
        from ergocheck.ergo import score_all_frames

        df = merge_patch(pd.read_parquet(a.merge_into / "landmarks.parquet"), patch)
        df.to_parquet(a.merge_into / "landmarks.parquet", index=False)
        scores = score_all_frames(clean_landmarks(df, smoother="savgol"))
        scores.to_csv(a.merge_into / "reba_scores.csv", index=False)
        print(f"merged into {a.merge_into}; total_s={time.time() - t0:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
