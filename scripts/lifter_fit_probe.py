"""J6d: why does the kinematic fit return no torso on bent-over frames with v3 weights (held-out cam2, P3327 Seq 4)?
Compares fitted flag, fit cost, trunk inclination after the fit, and torso confidence for v2 / v3 on the same frames.
python scripts/lifter_fit_probe.py"""
import numpy as np
import ergocheck.angles3d as A
from ergocheck.bench import runner, suite
from ergocheck.fit3d import fit_sequence_full
from ergocheck.lift import infer
from ergocheck.lift.api import lifter_fit_input
from ergocheck.plausibility import apply_plausibility

import sys
CLIPS = suite.load_clips("andy", "heldout", "default", camera="camera2")
for tag in ("3327_Setup_A_Seq_4", "2193_Setup_B_Seq_3", "541_Setup_A_Seq_3"):
  clip = [c for c in CLIPS if tag in c.id][0]
  print("clip", tag)
  lm, meta = runner.landmarks_for(clip, "default")
  asp = meta.get("aspect") or clip.width / clip.height
  cl = apply_plausibility(lm.copy(), asp).df
  frames, world, vis, img = A.landmarks_to_arrays(cl)
  gt = clip.gt.set_index("frame_idx")
  g = np.array([gt.loc[f, "trunk"] if f in gt.index else np.nan for f in frames])
  bent = g > 45
  for name, w in (("v2", "C:/Users/Tristan/projects/datasets/lifter/lifter_v2.npz"), ("v3s1", "C:/Users/Tristan/projects/datasets/lifter3/v3ft_s1.npz")):
      infer.DEFAULT_WEIGHTS = w
      ldf, _ = lifter_fit_input(cl, asp)
      ts = ldf.drop_duplicates("frame_idx").sort_values("frame_idx")["timestamp_s"].to_numpy(float)
      fit = fit_sequence_full(ldf, aspect=asp, fps=float(1 / np.median(np.diff(ts))), n_frames=int(frames.max()) + 1)
      f = fit.fitted[frames]
      c = fit.cost[frames]
      torso = np.isfinite(fit.points3d[frames][:, [11, 12, 23, 24]]).all(axis=(1, 2))
      print(f"{name}: fitted {f.sum()}/{len(f)} (bent {f[bent].sum()}/{bent.sum()}), torso present {torso.sum()} (bent {torso[bent].sum()}), "
            f"pitch {fit.cam_pitch_deg:.0f} focal {fit.focal:.2f} cost median bent {np.nanmedian(c[bent]):.3g} others {np.nanmedian(c[~bent]):.3g}; params NaN on bent {int((~np.isfinite(fit.params[frames][bent]).all(axis=1)).sum())}")
      p = fit.points3d[frames]
      ok = torso & bent
      if ok.any():
          v = 0.5 * (p[ok][:, 11] + p[ok][:, 12]) - 0.5 * (p[ok][:, 23] + p[ok][:, 24])
          print("   fitted trunk incl (frames with torso, bent):", np.degrees(np.arccos(np.clip(v[:, 1] / np.linalg.norm(v, axis=1), -1, 1))).mean().round(0))
