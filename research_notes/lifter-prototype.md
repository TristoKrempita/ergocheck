# Learned 2D -> 3D lifter prototype (J6)

Question: can a small temporal network trained only on licence-clean mocap, projected through random cameras with
MediaPipe-like noise, resolve the depth ambiguity that limits `hybrid_fit` (arm forward vs back in frontal views,
neck, deep trunk bends)? Result in one line: **on par with `hybrid_fit`, not a clear win**. It removes most gross
failures and helps trunk, neck and the oblique/cam2 views, but it is worse on the elbow, and the frontal-view
upper-arm problem on camera1 is not solved. Details and caveats below. All numbers are MEASURED on the existing
bench unless marked otherwise.

## What was built

- `src/ergocheck/lift/mocap.py`: CMU ASF/AMC reader (vectorised forward kinematics) -> the 15 MediaPipe joints the
  engine's angles use (nose, ears, shoulders, elbows, wrists, hips, knees, ankles); nose/ears are synthesised from the
  head bone (heuristic geometry, not measured).
- `src/ergocheck/lift/synth.py`: random cameras (distance 1.2-5.5 m log-uniform, height 0.6-2.2 m, yaw 0-360 deg,
  pitch aimed at the body +-4 deg, vertical FOV 45-90 deg, aspect 16:9 / 9:16 / 4:3 / 3:4), perspective projection,
  left/right mirroring and speed augmentation of the mocap, and a detector noise model (below).
- `src/ergocheck/lift/features.py`, `model.py` (torch, training only), `infer.py` (numpy only, BatchNorm folded),
  `api.py` (glue). Network: VideoPose3D-style dilated temporal convolutions (dilations 3, 9, 27; receptive field 81
  frames = 3.2 s at 25 fps), 512 channels, 3.25 M parameters, non-causal, whole clip at once (edge-replicated).
  Input per frame: root-relative 2D keypoints (mid-hip origin, divided by a rolling 90th-percentile 2D torso length),
  visibility, plus root image position and log scale (a perspective cue). Output: root-relative 3D joints in
  gravity-aligned camera axes, in torso lengths. Loss: MPJPE + 0.5 x cosine loss on limb/trunk directions.
- Integration without touching `fit3d.py`: new `--angles lifter` (hybrid-style angles on the lifter's 3D; 2D knee and
  wrist and 2D neck in side views, exactly like `hybrid_fit`) and `--angles lifter_fit` (the lifter's 3D replaces
  MediaPipe's world landmarks as the direction prior of the existing kinematic fit). Default stays `hybrid_fit`.
  The ML runtime is numpy only (no torch / onnxruntime needed; `onnxruntime` is not installed in the main venv).
  Weights are looked up at `$ERGOCHECK_LIFTER` (default `C:/Users/Tristan/projects/datasets/lifter/lifter_v1b.npz`,
  the 24 000 + 8 000-step weights every number below was measured with; `lifter_v1.npz` next to it is a different,
  later 40 000-step run that was never benchmarked); a missing file raises a clear error.
- Bench: pipelines `plaus_lifter`, `plaus_lifter_fit`; one new metric key `gross45` (share of |error| > 45 deg).

## Data (licence-clean)

CMU Graphics Lab Motion Capture only (2467 sequences after dropping very short ones, 864 617 frames at 25 fps =
9.6 h, 140+ subjects, 142 MB as npz, source download 1.08 GB). Licence quotes and what else was checked/rejected:
`lifter-data-licences.md`. Five CMU subjects (7, 14, 49, 86, 143) are held out for validation only. No AndyData
trial of any participant was used for training, so tuning and held-out numbers are both out-of-sample for the
lifter. CMU is largely locomotion, sports, dance and everyday actions: lifting, reaching at a work surface and
sustained awkward working postures are under-represented (this matters, see below).

### Noise model (from MediaPipe output on the tuning clips only: participants 5124/909, 8 clips, 8 923 frames)

`scripts/lifter_noise_stats.py` -> `src/ergocheck/lift/noise_stats.json`. Measured: per-joint jitter sd
(0.007-0.017 torso lengths), per-joint low-visibility (<0.5) rate and run length (head/shoulders/hips 12% in runs
of about 4 frames, i.e. whole-person non-detections; elbows/wrists 38-56%; knees/ankles 60-72% in runs of 30-120
frames, because the work surface hides the legs), mean visibility when visible, left/right swap rate (3.3% of frames,
an upper bound: it also flags real fast motion), jump rate (2.2% per joint-frame, same caveat).
Heuristics (not measured, chosen by me): swap scale 0.5 x the measured rate, jump rate 0.4%, whole-person left/right
flips (front/back confusion) starting at 0.4% per frame for about 15 frames, slow landmark bias sd 0.025 torso, guess
error of occluded joints 0.12 torso, and 40% of sequences use a cleaner occlusion pattern. These choices were not
tuned against any benchmark number.

## Training

Streaming synthetic batches (128 x 180 frames, loss on the central 100), AdamW, one-cycle LR 1e-3. The first run
was planned for 40 000 steps but the process died at about step 24 800 (cause not investigated; the workflow
launched it from a background shell); I continued from the step-24 000 checkpoint with a re-annealed 8 000-step
schedule (peak LR 3e-4, decaying to 0), so the final weights = 32 000 steps in total, about 1.4 h of RTX 3070 time
(0.11 s/step uncontended). Synthetic validation on the 5 held-out CMU subjects: MPJPE 0.129 torso lengths (about
6 cm for a 0.5 m torso), mean 3D direction error of the upper arm 11.5 deg and of the thigh 8.2 deg
(on noisy synthetic input; this is not the bench, it only shows the model learned the synthetic task).
Reproduce:

```
# data
python scripts/build_lifter_data.py <extracted all_asfamc/subjects> datasets/cmu-mocap/lifter/cmu_25fps.npz
python scripts/lifter_noise_stats.py <bench cache> src/ergocheck/lift/noise_stats.json   # already committed
# train (ML venv with CUDA torch: C:/Users/Tristan/projects/formcheck-ml-venv, torch 2.11 + cu128)
PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/train_lifter.py --data .../cmu_25fps.npz --out datasets/lifter --steps 40000
# (what was actually run: 24 000 steps, then  --steps 8000 --lr 3e-4 --pct-start 0.02 --init <step-24000.pt>)
# bench
ERGOCHECK_LIFTER=.../lifter_v1b.npz python -m ergocheck.bench run --dataset andy --suite heldout --camera camera1 \
    --pipelines plausibility,plaus_hybrid_fit,plaus_lifter,plaus_lifter_fit --name heldout-cam1
```

Weights (12 MB) and data are not committed. Inference does not need the ML venv.

## Results (bench, MAE vs Xsens; `lifter-tables.md` has everything incl. REBA)

Same clips and frames protocol as `heldout-validation.md`; tuning = 8 clips camera1 (5124/909), held-out = 8 clips per
camera (2193, 541, 8410, 3327). Baselines reproduce the held-out validation note exactly. Weights = final
(32 000 steps); I did not select the checkpoint on any bench number (I did look at an intermediate 24 000-step
checkpoint on all three sets as a smoke test; it scored a bit differently, e.g. tuning trunk 3.4 vs 4.7, upper arm
11.1 vs 12.5, which shows the checkpoint-to-checkpoint variation of these 8-clip numbers is about 1 deg and 1-2 deg
differences below should not be over-read).

MAE (deg), `2d` = plausibility + image-plane angles:

| set | pipeline | trunk | neck | upper arm | elbow | wrist | knee |
|---|---|---|---|---|---|---|---|
| tuning cam1 | 2d | 8.0 | 24.9 | 19.1 | 21.5 | 14.6 | 13.1 |
| | hybrid_fit | 5.7 | 16.9 | 11.6 | **12.2** | 15.1 | 12.2 |
| | lifter | 4.7 | 19.5 | 12.5 | 18.3 | 15.3 | 12.2 |
| | lifter_fit | **4.3** | 17.8 | **11.1** | 18.1 | 15.2 | 12.3 |
| held-out cam1 | 2d | 14.7 | 30.2 | 23.5 | 22.6 | 19.1 | 14.9 |
| | hybrid_fit | 11.0 | 23.0 | 18.7 | **12.9** | 17.3 | 16.0 |
| | lifter | 12.8 | 21.8 | 19.2 | 18.0 | 18.0 | 16.1 |
| | lifter_fit | **10.1** | **20.9** | 18.7 | 18.3 | 18.0 | 15.9 |
| held-out cam2 | 2d | 8.8 | 20.0 | 17.5 | 20.4 | 17.1 | 9.4 |
| | hybrid_fit | 6.4 | 24.5 | 10.9 | 18.2 | 16.3 | 10.9 |
| | lifter | **5.4** | **15.1** | **10.8** | **17.8** | 16.4 | 10.7 |
| | lifter_fit | **5.4** | 16.3 | 10.9 | **17.0** | 16.2 | 10.5 |

Gross failures (|error| > 45 deg, % of paired frames), hybrid_fit -> lifter / lifter_fit:

| set | trunk | neck | upper arm | elbow |
|---|---|---|---|---|
| tuning | 0.3 -> 0.3 / 0.3 | 2.7 -> 2.3 / 1.1 | 2.9 -> 0.3 / 0.6 | 0.9 -> 2.1 / 2.3 |
| held-out cam1 | 5.6 -> 7.1 / 5.5 | 13.4 -> 12.5 / 8.6 | 8.6 -> 8.6 / 7.4 | 2.7 -> 3.7 / 4.2 |
| held-out cam2 | 0.1 -> 0.0 / 0.0 | 12.3 -> 2.9 / 5.4 | 1.3 -> 1.1 / 1.4 | 3.0 -> 1.1 / 0.9 |

Upper arm in frontal views (view 0-30 deg, MAE): tuning 10.6 (hybrid_fit) vs 12.2 / 10.0 (lifter / lifter_fit);
held-out cam1 21.8 vs 24.3 / 23.2; held-out cam2 10.5 vs 8.1 / 10.3.

REBA agreement with the engine run on GT angles (linear kappa, simple reference; bias in score points):
tuning hybrid_fit 0.39 (bias -0.08), lifter 0.44 (-0.43), lifter_fit 0.36 (-0.35); held-out cam1 0.33 (0.01),
0.35 (-0.26), 0.27 (-0.32); held-out cam2 0.38 (-0.53), 0.36 (-1.00), 0.37 (-0.80). Full reference kappa:
tuning 0.37 / 0.42 / 0.45, cam1 0.34 / 0.28 / 0.21, cam2 0.36 / 0.30 / 0.30. Mixed, and all within the noise one
expects from 8 clips: no REBA gain.

## Verdict

- It does NOT beat `hybrid_fit` overall. Over the 12 cells (trunk, neck, upper arm, elbow x 3 sets), taking the
  better of lifter / lifter_fit (which flatters it), it is better by more than 1 deg in 4: trunk on tuning, neck on
  held-out cam1 (23.0 -> 20.9) and cam2 (24.5 -> 15.1, the biggest gain, and the cell where hybrid_fit regressed
  against 2D in the held-out note), elbow on cam2 (18.2 -> 17.0); worse by more than 1 deg in 2: elbow on tuning
  (12.2 -> 18.1) and cam1 (12.9 -> 18.0); the remaining cells are within 1 deg.
  Treat this as a tie with a different error profile, not a win.
- Real gains: fewer gross failures where hybrid_fit had them (neck on cam2 12.3% -> 2.9%, upper arm on tuning
  2.9% -> 0.3%), no fit needed for the `lifter` mode (about 4x faster than `hybrid_fit` on one clip, 21 s vs 94 s,
  measured once while other jobs were running), and the neck is no longer systematically biased on cam2.
- The hard case is not solved: frontal upper arm on held-out cam1 (21.8 hybrid_fit, 24.3 / 23.2 lifter). The front/
  back ambiguity cannot be removed by a lifter that sees only 2D motion of a person whose depth cues are missing; it
  regresses towards a depth-neutral pose, which keeps the sign flips rare (so gross failures drop) but leaves
  systematic error. Likely cause (not verified): CMU contains few sustained, arms-forward working postures, so the prior
  does not know what a person at a workstation does.
- Elbow is worse because the lifter output is per-frame, unconstrained by bone length (the fit keeps bones constant),
  and the wrist is the least-visible and noisiest input (38-56% low visibility on these clips). Likely, not verified.
- Wrist rows are the 2D hybrid angle in every pipeline (same numbers up to a few tenths), the lifter has no hand points.
  Knee is also the 2D angle in hybrid mode, so knee/wrist rows say nothing about the lifter.
- Caveats: 8 clips per cell (wide intervals, see the held-out note); sync of 5 of the 16 held-out clips is doubtful;
  CMU head landmarks are synthesised, so neck numbers partly measure my head model; noise statistics come from only
  8 tuning clips of two people in one workplace.

## Next steps (ordered by expected value, none tried)

1. Add ergonomic mocap: Kuopio Full-Body Dataset (CC BY 4.0: lifts, squats, carries) and the 7 AndyData participants
   who are in neither benchmark suite (2274, 5319, 5521, 5535, 8524 are unused; CC BY 4.0) to cover work-surface
   reaching and sustained forward-arm postures. Biggest lever for the frontal-arm failure.
2. Constrain the output: predict joint angles of the fitter's skeleton (or add a bone-length-consistency loss) so the
   elbow stops being worse than hybrid_fit; try `lifter_fit` with the fit's own bone-length constraint stronger
   weighted on the lifter prior.
3. Train with the real detector in the loop: run MediaPipe/RTMPose on rendered mocap (or on AndyData tuning video
   with Xsens labels) to learn the real error structure instead of an analytic noise model.
4. Output per-joint uncertainty and pass it to the REBA state (flag "not measured" in frontal views instead of
   guessing); also report the posterior mean of the front/back ambiguity honestly.
5. Evaluate on a second held-out set (the 5 unused participants, 2 windows per trial) before any decision; with
   8 clips per cell the intervals do not support small differences.
