# Lifter v3 (J6c): detector in the loop (real MediaPipe 2D -> Xsens 3D pairs)

Question: lifter v2 trains on synthetic 2D from an analytic noise model and loses to `hybrid_fit` on the elbow and on REBA
bias (`lifter-v2.md`). Is the gap between real MediaPipe errors and that noise model the cause, and does training on REAL
pairs (the engine's own 2D input, paired with Xsens 3D in the camera frame) fix it?

Result in one line: **fine-tuning v2 on real pairs fixes the elbow (now at or better than `hybrid_fit`, 3-seed spread
0.2-1.0 deg) and takes 1.6-4.7 deg off the trunk on the three bench sets (versus `hybrid_fit`), but (1) the gain does not transfer to a capture set-up the
real pairs did not come from (measured, below), so on the benchmark it is partly set-up familiarity; (2) REBA is not
better (kappa up on tuning and held-out cam1, down on held-out cam2 from 0.47 to 0.26 with bias -1.16); (3) the noise
model is not the cause: retuning the synthetic noise to the real input statistics changes nothing.** Not a clear win on all
three sets: `--angles` default stays `hybrid_fit`; weights are not shipped.

All numbers are MEASURED with the same bench as `lifter-v2.md` / `heldout-validation.md` (`python -m ergocheck.bench`, same
clips, frames and metrics), 3 seeds, last checkpoint, no selection on held-out. `hybrid_fit` was re-run on current main
(J7 changed it: the neck is no longer measured by `hybrid_fit`, so there is no neck baseline any more, and its upper-arm
numbers moved by about 1 deg versus `lifter-v2.md`).

## Data: AndyData training participants only

- Participants 2274, 5319, 5521, 5535 (training) and 8524 (validation, never trained on). `scripts/fetch_andy_train_video.py`
  refuses any benchmark participant (tuning 909, 5124; held-out 2193, 541, 8410, 3327); `fetch_andy_train.py` keeps its guard.
  Zenodo 3254403 (CC BY 4.0), HTTP range requests: 150 videos (camera1 + camera2), 2.2 GB on disk.
- Pose: the CLI's pose pass (`default` = 4 people + tracking) on the full trial, then the plausibility layer
  (`apply_plausibility`), exactly the 2D the lifter gets in `--angles lifter_fit`. About 220 s per video on a loaded
  machine (6 parallel processes), so only trials 1-3 of every sequence were processed: **102 videos built, 96 used for
  training** (the build was stopped there; the later ones are not in any number below).
- Time sync: the bench method (`view.estimate_offset`, whole trial, -30..+40 s) gives the start point; it is then refined by
  the reprojection error of the fitted camera (below), which has a much sharper minimum than the shoulder-height
  correlation (median refinement 0.08 s on camera1, 0.04 s on camera2, max 0.36 s). Quality rule, fixed before any lifter
  result (`realpairs.scan_quality`): median reprojection error at the best offset <= 0.35 torso lengths AND the best error
  at any offset more than 1 s away at least 1.3x larger. The bench's own rule (`r >= 0.6` and `r - r2 >= 0.05`) would have
  dropped 27 of 102 pairs although the offsets it found were mostly right (the refinement moved them by < 0.4 s); with
  the reprojection rule 98 of 102 pass (4 dropped). Also dropped: camera fit median error > 0.5 torso (none after that).
  Used for training: 76 pairs / 203 000 frames / 2.25 h, validation (8524): 17 pairs / 42 600 frames. Offsets of camera2 are nearly constant per participant
  (-3.0 .. -3.6 s, and -6.1 s for 2274 and part of 8524), camera1 offsets vary per trial, as in `heldout-validation.md`.
- Camera / extrinsics (`lift/realpairs.py`): a static pinhole camera per trial (yaw, pitch, roll, position, focal length)
  fitted by robust (soft-L1) least squares from 12 azimuth starts to the 12 body joints of Xsens (world frame: x left,
  y up, z forward) against the detected 2D joints (visibility >= 0.5). The target is the Xsens skeleton hip-centred and
  rotated about the vertical by the camera yaw only, in camera axes (x right, y down, z away): the same gravity-aligned
  frame as the synthetic target (`synth.to_camera`; pitch/roll only act on the 2D). Validation by reprojection: median
  error 0.20 torso lengths on camera1 (p90 0.26), 0.16 on camera2 (p90 0.25); fitted focal lengths 1.3 (camera1) and
  1.8 (camera2) image heights, the camera yaw is stable across trials of a set-up. Camera1 of set-up B sees the four torso
  joints in only 14-52 % of the frames (desk occlusion), camera2 in 78-100 %; this is the real input, not a bug. The
  reprojection error is a floor on the target quality: the pairs are not noise-free ground truth (MediaPipe landmark
  definitions differ from Xsens segment origins by a few cm, the camera is only estimated).
- Real windows (`realpairs.sample_real_windows`): 180-frame windows, left/right mirror augmentation (image flip + label
  swap), a random zoom (0.75-1.35) and shift (+-0.12 image heights) of the whole window to hide the absolute position
  and size of the person (a shortcut to the camera set-up), targets normalised by the window torso length like the
  synthetic ones.

## Training

Preregistered recipe, chosen before looking at any bench result: v2b weights (`lifter_v2b_s{1,2,3}.pt`) fine-tuned for
6 000 steps (lr 3e-4 one-cycle, batch 128: 30 % real windows, 70 % synthetic windows as in v2), seeds 1-3 (each from the
matching v2b seed, different data stream), last checkpoint exported (`scripts/train_lifter3.py`; 0.13-0.2 s/step). Other
recipes were single-seed controls on the same init (v2b seed 1): `ctl` = the same 6 000 steps with 0 % real windows;
`v3n` = synthetic only, noise model re-measured on the real input; `v3rn` = both; `setA` / `setB` = real windows from the
two participants of one capture set-up only (A: 5521, 5535; B: 2274, 5319). A from-scratch 24 000-step run was not done
(compute); fine-tuning was cheaper and the init is the v2b seed of the same row.

Validation on real windows of participant 8524 (mean bone-direction error over all bones, deg; the real windows include
frames where the person is not detected, so the absolute numbers are high):

| model | real 8524 error | claimed sigma | upper arm | forearm | trunk |
|---|---|---|---|---|---|
| v2b (init, 3 seeds) | 30.7 / 28.2 / 32.1 | 10.9 | 33.0 | 43.5 | 12.6 |
| ctl: +6 000 synthetic steps, no real | 31.6 | 10.8 | 33.4 | 44.2 | 12.9 |
| v3n: noise model re-measured on real input | 34.0 | 12.0 | 50.5 | 49.9 | 12.9 |
| **v3ft (3 seeds)** | **17.7 / 18.4 / 18.5** | 13.7-14.4 | 18.8-19.9 | 25.0-26.3 | 8.9-9.0 |
| v3rn: noise re-measured + real | 18.5 | 14.5 | 19.8 | 26.7 | 9.1 |
| setA (real from set-up A only), tested on 8524 = set-up B | **34.7** | 12.2 | 32.9 | 50.1 | 17.6 |
| setB (real from set-up B only), tested on 8524 = set-up B | 18.2 | 13.9 | 19.7 | 26.7 | 8.1 |

The synthetic validation sets do not move (CMU 10.4 -> 10.7, AndyData 6.4 -> 6.5), so the real data costs nothing there.
v2's uncertainty head was overconfident on real input (claims 10.9 deg, actual 30.7); v3 claims 13.7 and is wrong by
17.7, better but still overconfident.

## Does the real input differ from the synthetic noise model?

`scripts/lifter_noise_real.py` (35 pairs): 2D error of the plausibility-cleaned MediaPipe against the projected Xsens
skeleton, in 2D torso lengths, versus the synthetic noise model applied to the same motion and camera. Real median error
is 0.11-0.27 torso (hips and shoulders 0.17, elbows/wrists 0.16-0.27) against 0.02-0.03 synthetic, and 3-23 % of the real
joint observations are off by more than half a torso against 0.5-1.2 % synthetic. Part of that is the landmark-definition
offset and the camera fit (above), so it is an upper bound of the detector noise, but it is an order of magnitude larger
than the analytic model. The share of unseen joints (visibility < 0.5 after the plausibility layer) is also very different:
shoulders/hips 33-37 % unseen in the real input against 12 % in the model's raw-landmark measurement, mean run length
about 125-180 frames against 4-120 (capped at 40 in the model), jitter 0.003-0.006 against 0.007-0.017 torso (the RTS
smoother removes it), swap rate 0.4 % against 3.3 %, jumps 0.3 % against 2.2 % (`scripts/lifter_noise_stats_pairs.py`
re-measures all of this in the schema of `noise_stats.json`; `NoiseModel.from_real` uses it).

Training on a synthetic model with those re-measured statistics (v3n) did NOT help: real validation error 34.0 vs 31.1 deg,
bench within noise of v2b / `ctl` on tuning (trunk 4.6, elbow 15.8) and on 8524 (upper arm 17.7 on cam1, worse than v2b 15.4).
Adding it to the real windows (v3rn) is indistinguishable from v3ft (18.5 vs 17.7-18.5; bench within the seed spread).
So the noise statistics are not what the lifter lacks; what the real pairs supply is the systematic mapping (landmark
definition offsets, MediaPipe's habits on this kind of footage), and that turns out to be set-up specific, see below.

## Bench results (`lifter_fit`, the recommended mode)

MAE in deg vs Xsens, same columns as `lifter-v2.md`: gross45 = share of frames with |error| > 45 deg, frontal = upper-arm
MAE for views 0-30 deg, REBA kappa = linear kappa vs the engine on GT angles, bias in score points. `+/-` = sample sd over
3 seeds. `hybrid_fit` = current main, one run (deterministic). v2b rows on tuning / held-out are the 3-seed numbers of
`lifter-v2.md` (re-run of seed 1 reproduced them exactly); on 8524 they were measured here (3 seeds). The neck column of
`hybrid_fit` is empty because J7 stopped measuring it (neck gross45 of the lifter is in the second table).

| set | model | trunk | neck | upper arm | elbow | UA gross45 % | frontal UA | REBA kappa | REBA bias |
|---|---|---|---|---|---|---|---|---|---|
| held-out cam1 | hybrid_fit | 11.0 | - | 17.9 | 13.0 | 7.8 | 20.9 | 0.32 | +0.36 |
| | v2b | 10.2 +/- 0.2 | 20.3 +/- 0.3 | 15.7 +/- 0.3 | 16.1 +/- 0.6 | 6.0 +/- 0.3 | 19.8 +/- 1.0 | 0.32 +/- 0.01 | -0.25 +/- 0.05 |
| | **v3ft** | **6.3 +/- 0.2** | 18.3 +/- 0.3 | **15.2 +/- 0.2** | 13.3 +/- 0.2 | 5.9 +/- 0.2 | **16.1 +/- 0.3** | **0.39 +/- 0.02** | -0.29 +/- 0.01 |
| held-out cam2 | hybrid_fit | 6.4 | - | 10.5 | 18.2 | 1.0 | 9.7 | **0.47** | **-0.30** |
| | v2b | 5.5 +/- 0.2 | 15.5 +/- 0.2 | 12.8 +/- 0.6 | 13.7 +/- 0.8 | 1.6 | 11.5 | 0.34 | -0.75 |
| | v3ft | **4.8 +/- 0.3** | 12.7 +/- 0.4 | 10.5 +/- 0.6 | **13.0 +/- 0.4** | 1.7 +/- 0.1 | 9.1 +/- 1.5 | 0.26 +/- 0.01 | -1.16 +/- 0.07 |
| tuning cam1 | hybrid_fit | 5.7 | - | 10.6 | 12.2 | 1.6 | 9.2 | 0.42 | +0.16 |
| | v2b | 4.6 +/- 0.3 | 15.4 +/- 0.5 | 10.3 +/- 0.2 | 15.1 +/- 0.1 | 0.6 | 9.5 | 0.44 | -0.40 |
| | **v3ft** | **3.6 +/- 0.4** | 15.6 +/- 0.1 | 11.0 +/- 0.4 | 11.8 +/- 0.4 | 0.1 | 11.2 +/- 0.6 | **0.52 +/- 0.02** | -0.32 +/- 0.06 |
| val 8524 cam1 | hybrid_fit | 7.7 | - | 19.2 | 28.4 | 6.3 | 10.1 | 0.17 | +0.24 |
| | v2b | 7.6 +/- 0.4 | 19.8 +/- 0.8 | 15.4 +/- 1.2 | 27.8 +/- 0.4 | 3.3 | 6.7 | 0.12 +/- 0.02 | -0.21 |
| | **v3ft** | **7.1 +/- 0.1** | 16.0 +/- 0.1 | **11.0 +/- 0.6** | **20.0 +/- 1.0** | 0.0 | 7.5 | 0.15 +/- 0.04 | -0.36 +/- 0.07 |
| val 8524 cam2 | hybrid_fit | 5.1 | - | 17.8 | 19.6 | 8.0 | 8.4 | 0.14 | -0.17 |
| | v2b | 5.4 +/- 0.2 | 15.6 +/- 0.5 | 20.1 +/- 0.8 | 14.2 +/- 0.6 | 15.1 | 12.9 | 0.09 | -0.88 |
| | **v3ft** | **4.9 +/- 0.1** | 12.1 +/- 0.1 | **14.7 +/- 0.2** | 13.8 +/- 0.2 | 10.5 | 7.2 | 0.06 | -1.07 +/- 0.04 |

8524 has 2 (camera1, Seq 6 failed the sync rule) and 3 clips of 45 s (window 30-75 s of Seq 2, 4, 6 trial 1; 2 250 and
3 375 frames); it is a small, hard set (cam1 scores only 41 % of the frames), so read it as a selection signal, not a
benchmark. `lifter` (no fit), 3 seeds v3ft vs v2b seed 1: held-out cam1 trunk 5.3 vs 12.8, neck 20.9 vs 22.5, upper arm 14.5 vs 15.5,
elbow 12.2 vs 16.3, kappa 0.47 vs 0.37, bias -0.28 vs -0.12; cam2 trunk 4.5 vs 6.1, neck 21.7 vs 15.1 (worse), upper arm
9.3 vs 15.1, elbow 12.9 vs 13.5, kappa 0.36 vs 0.34; tuning trunk 4.2 vs 5.6, neck 24.0 vs 22.9, elbow 9.5 vs 16.7, kappa
0.51 vs 0.46. The no-fit neck did not improve (as in v2, the neck gain needs the 2D fit).

Scored-frame coverage (share of frames with a score, `lifter_fit`): v3ft is a little lower than v2b / `hybrid_fit`
(tuning 76.3 vs 77.1 / 77.5 %; held-out cam1 65.1 vs 68.1 / 68.3 %; held-out cam2 **65.1 vs 76.0 / 76.2 %**; 8524 cam2 95.0
vs 96.1 / 96.4 %): the larger uncertainty on real-like input takes frames away from the fit's prior, and on held-out cam2
that is a 11-point loss, so the MAE there is on fewer frames.

### Versus `hybrid_fit` (v3ft 3-seed mean; "win" = better by more than the seed sd and 1 deg)

| cell (MAE deg) | trunk | upper arm | elbow | REBA kappa | REBA bias (abs) |
|---|---|---|---|---|---|
| held-out cam1 | 6.3 vs 11.0 win | 15.2 vs 17.9 win | 13.3 vs 13.0 tie | 0.39 vs 0.32 win | 0.29 vs 0.36 win |
| held-out cam2 | 4.8 vs 6.4 win | 10.5 vs 10.5 tie | 13.0 vs 18.2 win | 0.26 vs 0.47 **loss** | 1.16 vs 0.30 **loss** |
| tuning cam1 | 3.6 vs 5.7 win | 11.0 vs 10.6 tie | 11.8 vs 12.2 tie | 0.52 vs 0.42 win | 0.32 vs 0.16 loss |

Angles: 4 wins, 5 ties, 0 losses (neck not comparable). REBA: 2 wins, 1 clear loss on kappa. v2 had 3 losses in 12 cells
(elbow +3 deg on 2 of 3 sets, upper arm on cam2); those are gone, but REBA is where the clear win is missing. Why REBA
agreement drops on cam2 while the angles improve was not diagnosed (candidates: the neck is now scored from the lifter
while `hybrid_fit` takes a neutral neck, the lifter-fit's mean bias against the shifted frame set, the 11-point coverage
loss); the bias is more negative on cam2 for every lifter variant, v1 -0.80, v2 -0.75, v3 -1.16.

### Generalisation to another capture set-up (single seed, same recipe, real pairs from one set-up only)

Clip-mean MAE per set-up over tuning cam1 + held-out cam1 + held-out cam2 (A: 16 clips, B: 8 clips;
`scripts/lifter_setup_split.py`; tuning 909 is set-up A, 5124 B; held-out 541, 8410, 3327 A, 2193 B):

| model | A trunk / UA / elbow | B trunk / UA / elbow |
|---|---|---|
| hybrid_fit | 8.6 / 13.9 / 15.4 | 6.6 / 13.2 / 12.9 |
| v2b seed 1 | 7.6 / 12.6 / 17.2 | 6.8 / 14.4 / 11.9 |
| v3ft seed 1 (real from A and B) | 4.8 / 12.3 / 13.7 | 5.4 / 12.4 / 10.3 |
| setA (real from A: 5521, 5535) | **4.7** / 12.2 / 13.6 (seen) | **7.4** / 14.2 / 12.0 (unseen) |
| setB (real from B: 2274, 5319) | **6.9** / 11.6 / 16.3 (unseen) | **5.6** / 12.3 / 11.1 (seen) |

and on real pairs of participant 8524 (set-up B): setA 34.7 deg error (no better than v2b's 31.1), setB 18.2. A model
that never saw real pairs from a set-up gets none of the improvement on it (trunk 7.4 vs v2b 6.8 on B; 6.9 vs 7.6 on A;
trunk gain of the seen set-up: 2.9 deg on A and 1.2 deg on B; of the unseen one: 0.7 deg on A, -0.6 deg on B). Both set-ups' cameras are fixed lab cameras that the tuning and held-out
participants share with the training participants, so **the v3 benchmark gains above are measured on set-ups the real
pairs came from**. That is a legitimate in-distribution gain (a deployment with fixed cameras could train on its own
footage) but it is not evidence that v3 generalises to unseen phone footage, which is what customers upload; no number here
shows that. This is also why the real windows are zoomed/shifted: that augmentation was not enough to remove it. A
second validation set from different cameras (fc-val2) is the check that matters before any default change.

## Per-angle combination rule (chosen on tuning + 8524 only)

For each angle, pick the source (v3ft `lifter_fit` or `hybrid_fit`) with the lower mean MAE over tuning cam1 and 8524
cam1 / cam2 (3-seed mean for v3ft): trunk 5.2 vs 6.2 (v3), upper arm 12.2 vs 15.9 (v3), elbow 15.2 vs 20.1 (v3); the neck
has no `hybrid_fit` measurement. The rule picks v3 for every angle, so it equals v3ft; "elbow from `hybrid_fit`" is not
selected (it would be 13.0 / 18.2 on held-out cam1 / cam2 against v3's 13.3 / 13.0, a loss on cam2). Not a free win, no
pipeline change; the experimental substitution code was removed again.

## Verdict

- The hypothesis was half right. The real input is very different from the analytic noise (above), but making the
  synthetic noise like the real input does nothing (v3n, v3rn). What helps is real pairs, and the help is specific to the
  capture set-ups they come from.
- v3ft is the first lifter that is not worse than `hybrid_fit` on any angle cell (4 wins, 5 ties) and has the best trunk
  by a wide margin (-1.6 to -4.7 deg); the elbow weakness of v2 is fixed on the sets that share set-ups with the
  training participants.
- It is not a clear win on all three sets: REBA kappa 0.47 -> 0.26 and bias -0.30 -> -1.16 on held-out cam2, coverage
  -11 points there, neck without the fit no better, frontal upper arm still 16 deg on held-out cam1, 8524 REBA kappa
  0.05-0.17 for every method. `--angles` stays `hybrid_fit`. Proposal (not done): keep v3 as an option for
  fixed-camera deployments, and decide on a default only after a validation on cameras not used for training.
- Cost of the method: 150 videos / 2.2 GB and about 6 hours of pose passes (102 videos x 220 s, 6 in parallel) for no measured
  gain on unseen set-ups; more of the same participants would not fix that; whether more camera positions would is untested.

## Limits

- 4 training participants, 2 capture set-ups, 76 pairs of trials 1-3; extrinsics error (median 0.2 torso) is in every
  target; MediaPipe vs Xsens landmark definitions are learned implicitly, not corrected.
- Fine-tune only (6 000 steps from v2b): no from-scratch run, no tuning of the real fraction (0.3) or the augmentation.
- The control `ctl`, `v3n`, `v3rn`, `setA`, `setB` are single seed; the spread of the v3ft seeds (0.1-1.0 deg on the
  angle columns, 0.01-0.07 on REBA) says differences below 1-2 deg between those are not meaningful.
- `hybrid_fit` baseline moved since `lifter-v2.md` (J7): the old held-out neck baseline (23.0 / 24.5) is no longer
  measured; v3's neck (18.3 / 12.7 held-out) is better than v2's (20.3 / 15.5) but there is nothing to compare it to now.
- 8524 is 5 clips, one of 3 camera1 clips was dropped by the sync rule.

## Reproduce

```
# data (CC BY 4.0): training participants' videos (2.2 GB) and, from v2, their Xsens joints
python scripts/fetch_andy_train_video.py datasets/andy-train/video
python scripts/fetch_andy_train.py datasets/andy-train/xsens
# pairs: pose pass + plausibility + sync + camera fit, one npz + json per (trial, camera); caps parallel processes
ERGOCHECK_BENCH_CACHE=datasets/andy-train/cache python scripts/build_lifter_real.py \
    datasets/andy-train/video datasets/andy-train/xsens datasets/andy-train/pairs --workers 6
# noise statistics of the real input, and real vs synthetic error
python scripts/lifter_noise_stats_pairs.py datasets/andy-train/pairs datasets/andy-train/noise_real.json
python scripts/lifter_noise_real.py datasets/andy-train/pairs datasets/andy-train/xsens
# train (ML venv): v3ft seed s from v2b seed s
python scripts/train_lifter3.py --data cmu_25fps.npz --andy andy_25fps.npz --pairs datasets/andy-train/pairs \
    --out datasets/lifter3 --steps 6000 --lr 3e-4 --pct-start 0.1 --real-frac 0.3 \
    --init datasets/lifter2/v2b_s1.pt --name v3ft_s1 --seed 1 [--noise-stats ... | --real-participants 5521,5535]
# bench the five cells (val = participant 8524, `bench fetch --subset val`-style data under ERGOCHECK_DATASETS)
scripts/run_lifter_eval.sh v3ft1 datasets/lifter3/v3ft_s1.npz plaus_lifter,plaus_lifter_fit
python scripts/lifter_spread.py --pipeline plaus_lifter_fit "held-out cam1|v3ft=bench_runs/v3ft1-heldout-cam1,..."
python scripts/lifter_setup_split.py "v3ft s1=bench_runs/v3ft1-tuning-cam1,..."
```

Weights (12 MB each), videos, pairs and bench runs stay out of the repo. The val suite (`--suite val`, 8524 trials 1 of
Seq 2, 4, 6, both cameras) and its sync offsets / quality verdicts are in `bench/data/andy_sync*.json`; a stored sync
verdict `ok: false` makes `load_clips` skip that clip. Attribution: Maurice et al., IJRR 2019 (AndyData-lab-onePerson).
