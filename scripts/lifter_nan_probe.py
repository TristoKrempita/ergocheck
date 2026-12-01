"""J6d: probe the clip that loses its coverage with v3 (P3327 Seq 4, held-out camera2): is the trunk NaN from the lifter,
the fit, or the angle step? python scripts/lifter_nan_probe.py"""
import numpy as np
import ergocheck.angles3d as A
from ergocheck.bench import runner, suite
from ergocheck.ergo3d import estimate_view
from ergocheck.fit3d import fit_sequence_full
from ergocheck.lift import infer
from ergocheck.lift.api import lifter_fit_input, lift_world
from ergocheck.lift.mocap import JOINT_IDS
from ergocheck.plausibility import apply_plausibility

clip = [c for c in suite.load_clips("andy", "heldout", "default", camera="camera2") if "3327" in c.id and "Seq_4" in c.id][0]
lm, meta = runner.landmarks_for(clip, "default")
asp = meta.get("aspect") or clip.width / clip.height
cl = apply_plausibility(lm.copy(), asp).df
frames, world, vis, img = A.landmarks_to_arrays(cl)
gt = clip.gt.set_index("frame_idx")
bent = np.array([gt.loc[f, "trunk"] > 45 if f in gt.index else False for f in frames])
print("frames", len(frames), "GT trunk>45:", bent.sum())
for name, w in (("v2", "C:/Users/Tristan/projects/datasets/lifter/lifter_v2.npz"), ("v3s1", "C:/Users/Tristan/projects/datasets/lifter3/v3ft_s1.npz")):
    infer.DEFAULT_WEIGHTS = w
    ldf, lw = lifter_fit_input(cl, asp)
    ids = list(JOINT_IDS)
    nanl = ~np.isfinite(lw[:, ids, :]).all(axis=(1, 2))
    # lifter confidence
    wv = ldf[ldf.landmark_name.isin(["left_hip", "right_hip", "left_shoulder", "right_shoulder"])].groupby("frame_idx")["world_visibility"].mean() if "world_visibility" in ldf else None
    ts = ldf.drop_duplicates("frame_idx").sort_values("frame_idx")["timestamp_s"].to_numpy(float)
    fps = float(1 / np.median(np.diff(ts)))
    fit = fit_sequence_full(ldf, aspect=asp, fps=fps, n_frames=int(frames.max()) + 1)
    pts, conf = fit.points3d[frames], np.nan_to_num(fit.conf[frames], nan=0.0)
    pb, cb, v3 = A.landmarks_to_body(lw, vis, gravity=None)
    view = estimate_view(v3, A.view_from_2d(img, pb, asp))
    res = A.anatomical_angles(pts, conf, view)
    tf = res["angles"]["trunk_flexion"]
    fin = np.isfinite(pts[:, [11, 12, 23, 24]]).all(axis=(1, 2))
    print(name, "| lifter NaN frames", nanl.sum(), "| fit points NaN (torso) frames", (~fin).sum(), "| trunk NaN", (~np.isfinite(tf)).sum(),
          "| trunk NaN among GT-bent", (~np.isfinite(tf))[bent].sum(), "| fit conf torso mean (bent)", conf[bent][:, [11, 12, 23, 24]].mean().round(2))
    if wv is not None:
        print("   mean world_visibility given to fit on bent frames:", wv.reindex(frames[bent]).mean().round(3), " others:", wv.reindex(frames[~bent]).mean().round(3))
