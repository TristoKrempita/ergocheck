"""J6d: why does lifter v3 lose REBA on held-out cam2? Per-frame dump + decomposition (coverage / component / bias).

    PYTHONPATH=src python scripts/lifter_cam2_diag.py <out_dir> [camera2]

Runs hybrid_fit and lifter_fit (v2, v3 seeds 1-3) over the held-out clips of one camera and writes one parquet per
(model, clip): the score table, the GT angles and component scores, and for lifter_fit the reason a frame has no
trunk angle (so it is not scored). Measurement only: nothing is tuned."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ergocheck.angles3d as A
from ergocheck.bench import runner, suite
from ergocheck.ergo import score_all_frames
from ergocheck.ergo3d import TRUNK_MAX_DEG, estimate_view
from ergocheck.lift import infer
from ergocheck.plausibility import apply_plausibility
from ergocheck.reba import compute_reba

D = Path("C:/Users/Tristan/projects/datasets")
W = {"v2": D / "lifter/lifter_v2.npz", **{f"v3s{s}": D / f"lifter3/v3ft_s{s}.npz" for s in (1, 2, 3)}}


def drop_reason(cleaned, aspect):
    """Replicates the first steps of ergo3d.score_all_frames_3d (lift_fit): why a frame has no usable trunk angle."""
    from ergocheck.fit3d import fit_sequence_full
    from ergocheck.lift.api import lifter_fit_input

    frames, world, vis, img = A.landmarks_to_arrays(cleaned)
    ldf, world = lifter_fit_input(cleaned, aspect)
    pts, conf, view3 = A.landmarks_to_body(world, vis, gravity=None)
    view = estimate_view(view3, A.view_from_2d(img, pts, aspect))
    ts = ldf.drop_duplicates("frame_idx").sort_values("frame_idx")["timestamp_s"].to_numpy(float)
    fps = float(1.0 / np.median(np.diff(ts))) if len(ts) > 1 else 25.0
    fit = fit_sequence_full(ldf, aspect=aspect, fps=fps, n_frames=int(frames.max()) + 1)
    pts, conf = fit.points3d[frames], np.nan_to_num(fit.conf[frames], nan=0.0)
    res = A.anatomical_angles(pts, conf, view)
    tf = res["angles"]["trunk_flexion"]
    reason = np.where(~np.isfinite(tf), "nan", np.where(np.abs(tf) > TRUNK_MAX_DEG, "gt_max", "ok"))
    return pd.DataFrame({"frame_idx": frames, "trunk_reason": reason, "trunk_raw": tf,
                         "lm_vis_trunk": np.nanmean(vis[:, [11, 12, 23, 24]], axis=1)})


def gt_components(g, side):
    r = compute_reba(neck_deg=g["neck"], trunk_deg=g["trunk"], knee_deg=g[f"{side}_knee"],
                     upper_arm_deg=g[f"{side}_upper_arm"], lower_arm_deg=g[f"{side}_lower_arm"],
                     wrist_deg=g[f"{side}_wrist"])
    return dict(gt_final=r.final, gt_neck_s=r.neck, gt_trunk_s=r.trunk, gt_legs_s=r.legs, gt_ua_s=r.upper_arm,
                gt_la_s=r.lower_arm, gt_wr_s=r.wrist, gt_a=r.score_a, gt_b=r.score_b)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    cam = sys.argv[2] if len(sys.argv) > 2 else "camera2"
    clips = suite.load_clips("andy", "heldout", "default", camera=cam)
    for clip in clips:
        lm, meta = runner.landmarks_for(clip, "default")
        aspect = meta.get("aspect") or clip.width / clip.height
        cleaned = apply_plausibility(lm.copy(), aspect).df
        gt = clip.gt.set_index("frame_idx")
        for model in ["hybrid_fit", *W]:
            f = out / f"{model}__{clip.id.replace('/', '_')}.parquet"
            if f.exists():
                continue
            if model != "hybrid_fit":
                infer.DEFAULT_WEIGHTS = W[model]
            sc = score_all_frames(cleaned, aspect=aspect, angles="hybrid_fit" if model == "hybrid_fit" else "lifter_fit")
            n = len(gt)
            df = pd.DataFrame({"frame_idx": np.arange(n)})
            if len(sc):
                sc = sc[~sc["frame_idx"].duplicated()]
                df = df.merge(sc, on="frame_idx", how="left")
            df["scored"] = df["reba_final"].notna() & ~df.get("interpolated", pd.Series(False, index=df.index)).fillna(False).astype(bool)
            if model != "hybrid_fit":
                df = df.merge(drop_reason(cleaned, aspect), on="frame_idx", how="left")
            rows = []
            for fi, r in df.iterrows():
                sd = r.get("side_used")
                if not r["scored"] or sd not in ("left", "right") or fi not in gt.index:
                    rows.append({}); continue
                g = gt.loc[fi]
                try:
                    d = gt_components(g, sd)
                    d.update(gt_trunk=g["trunk"], gt_neck=g["neck"], gt_ua=g[f"{sd}_upper_arm"],
                             gt_la=g[f"{sd}_lower_arm"], gt_knee=g[f"{sd}_knee"], gt_wrist=g[f"{sd}_wrist"])
                except Exception:
                    d = {}
                rows.append(d)
            df = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)
            df["clip"] = clip.id
            df.to_parquet(f)
            print(model, clip.id, int(df["scored"].sum()), "/", n, flush=True)


if __name__ == "__main__":
    main()
