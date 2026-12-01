"""J6d: trunk inclination (vs vertical) the lifter itself predicts on the held-out camera2 clip that v3 loses
(P3327 Seq 4), against GT trunk flexion. The kinematic fit zeroes frames above 105 deg ('upside down').
python scripts/lifter_incl_probe.py"""
import numpy as np
import ergocheck.angles3d as A
from ergocheck.bench import runner, suite
from ergocheck.lift import infer
from ergocheck.lift.api import lift_world
from ergocheck.plausibility import apply_plausibility

clips = suite.load_clips("andy", "heldout", "default", camera="camera2")
for tag in ("3327_Setup_A_Seq_4", "541_Setup_A_Seq_3", "2193_Setup_B_Seq_3"):
    clip = [c for c in clips if tag in c.id][0]
    lm, meta = runner.landmarks_for(clip, "default")
    asp = meta.get("aspect") or clip.width / clip.height
    cl = apply_plausibility(lm.copy(), asp).df
    frames, world, vis, img = A.landmarks_to_arrays(cl)
    gt = clip.gt.set_index("frame_idx")
    g = np.array([gt.loc[f, "trunk"] if f in gt.index else np.nan for f in frames])
    print(tag, "frames", len(frames), "GT trunk>45:", int((g > 45).sum()), "GT trunk>60:", int((g > 60).sum()))
    for name, w in (("v2", "C:/Users/Tristan/projects/datasets/lifter/lifter_v2.npz"), ("v3s1", "C:/Users/Tristan/projects/datasets/lifter3/v3ft_s1.npz"),
                    ("v3s2", "C:/Users/Tristan/projects/datasets/lifter3/v3ft_s2.npz")):
        infer.DEFAULT_WEIGHTS = w
        lw = lift_world(img, vis, world, asp)
        sh = 0.5 * (lw[:, 11] + lw[:, 12]); hp = 0.5 * (lw[:, 23] + lw[:, 24])
        v = sh - hp
        cosz = -v[:, 1] / np.linalg.norm(v, axis=1)
        incl = np.degrees(np.arccos(np.clip(cosz, -1, 1)))
        ok = np.isfinite(incl)
        print(f"  {name}: lifter incl on GT>45 frames: median {np.nanmedian(incl[g > 45]):.0f} p90 {np.nanpercentile(incl[g > 45], 90):.0f}, "
              f"share > 105: {np.mean(incl[g > 45] > 105) * 100:.0f}% (all frames {np.mean(incl[ok] > 105) * 100:.0f}%), "
              f"abs err vs GT trunk on GT>45: {np.nanmean(np.abs(incl[g > 45] - g[g > 45])):.0f} deg")
