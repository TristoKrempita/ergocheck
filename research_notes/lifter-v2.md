# Lifter v2 (J6b): structured output, uncertainty, ergonomic training data

Question: can the v1 lifter (`lifter-prototype.md`, on par with `hybrid_fit`) be made clearly better by (1) a structured
output with constant bone lengths and an uncertainty, (2) ergonomic mocap in the training mix, (3) using the uncertainty
inside the kinematic fit? Result in one line: **`lifter_fit` with v2 weights beats `hybrid_fit` on neck and trunk in every
cell (neck by 1.5-9 deg) and on upper arm on 2 of 3 sets, but loses on the elbow (+3 deg on 2 of 3 sets), on upper arm on
held-out cam2 (+2 deg), and is not better on REBA; the hard frontal upper-arm case is only partly improved.** It is a
real, seed-stable improvement over v1 and a partial win over `hybrid_fit`, not the clean win we wanted. `--angles` default
stays `hybrid_fit`. All numbers are MEASURED on the existing bench (`python -m ergocheck.bench`, same clips/frames
protocol as `heldout-validation.md`; the `hybrid_fit` and v1 rows reproduce the earlier notes exactly).

## What changed

- **Structured output** (`lift/skeleton.py`, `lift/model2.py`): the head predicts, per frame, a unit direction for each of
  14 bones of a kinematic tree (pelvis half width, trunk, shoulder half width, 3 head bones, 2 bones per arm and leg) and,
  per bone, ONE length for the whole window (time mean of a per-frame log-length output). Joints are rebuilt by walking
  the tree, so bone lengths are constant in time and pelvis/shoulders are left/right symmetric by construction (tested).
  Loss: MPJPE (torso units) + cosine loss on the 14 bone directions + 4 loss-only directions kept from v1 (ear -> nose head
  pitch, hip -> shoulder) + L1 on log lengths. Same dilated TCN trunk (3.26 M parameters), numpy-only runtime
  (`lift/infer.py`, v1 weight files still load).
- **Uncertainty**: a separate 1x1 head, fed with detached features (no gradient into the trunk), predicts a per-frame,
  per-bone angular sigma (radians). Trained by Gaussian NLL of the direction error angle with the direction detached, so it
  cannot trade accuracy for confidence. Exposed as `Lifter.predict_full(...)["sigma"]` (T x 14). Calibration is checked on
  the synthetic validation sets only: mean direction error / (1.25 x mean sigma) = 0.88 (CMU val) and 0.93 (AndyData
  val), i.e. slightly under-confident; it was NOT validated against bench errors.
- **Fit integration** (`lift/api.py`, no change to `fit3d.py`): `--angles lifter_fit` maps each landmark's bone sigma to a
  confidence (1 below 15 deg, 0 above 60 deg, linear) and scales the world visibility the fit sees by
  `0.3 + 0.7 * conf`; the fit already gates its direction prior with a 0.25 -> 0.75 visibility ramp, so uncertain
  bones lose weight against the 2D reprojection terms. v1 weights give conf = 1 (behaviour unchanged). `lifter_fit` now
  also writes `fit3d.npz` for the web player (cli); `--angles lifter` (no fit) cannot, there is no fit to export.
- **Ergonomic data** (`lift/xsens.py`, `scripts/fetch_andy_train.py`, `scripts/build_lifter_andy.py`): AndyData-lab-onePerson
  Xsens segment positions of participants 2274, 5319, 5521, 5535, 8524 (the five that are in neither bench suite; tuning
  = 909, 5124, held-out = 2193, 541, 8410, 3327; the fetch script refuses any other id). 75 trials, 2.64 h at 25 fps,
  streamed from the Zenodo zip by HTTP range (about 6 GB over the wire, nothing else kept). Segment origins give the 12 body
  joints directly (UpperArm origin = shoulder, Forearm = elbow, Hand = wrist, ...); nose/ears are synthesised from the Head
  origin and orientation with the same heuristic head model as CMU (`EAR_UP` 7.5 cm is a guess). Participant 8524 is held
  back for validation, so training uses 2274, 5319, 5521, 5535 (2.1 h) sampled 2x per frame next to CMU (about 32% of
  windows). The same synthetic cameras and noise model as v1 are applied to it. Licence: CC BY 4.0 (zenodo.org/records/3254403),
  attribution: Maurice et al., "Human Movement and Ergonomics: an Industry-Oriented Dataset for Collaborative Robotics",
  IJRR 2019. Same licence situation as the bench ground truth; the training participants never appear in the bench.
- Doc/default fixes: the v1 numbers were measured with `lifter_v1b.npz` (24 000 + 8 000 steps); `lifter_v1.npz` is a
  different, later 40 000-step run that was never benchmarked. The default path now points at `lifter_v2.npz`
  (a copy of the seed-1 weights below, chosen before looking at seed differences), `lifter-prototype.md` names v1b.

## Training and selection

24 000 steps, batch 128 x 180 frames, AdamW one-cycle 1e-3, about 0.13-0.25 s/step with other jobs on the machine, seeds
1, 2, 3 (different init and data stream). No checkpoint selection: the last checkpoint is exported and every number below
is from it. Choices were made on validation data of the training participants (CMU 7, 14, 49, 86, 143; AndyData 8524) or on
the tuning set, never on held-out. A first run NaN-ed at step 1100 (exp overflow in the sigma clamp; fixed by clamping in
log space and skipping non-finite steps). Synthetic validation (mean direction error, deg): AndyData 8524 upper arm
8.4, forearm 9.8, thigh 4.7, trunk 4.0 (CMU 12.6 / 18.5 / 8.8 / 4.7), identical for the three seeds within 0.3 deg.

Recipes compared (all single-seed unless stated): `v2cmu` = structured + uncertainty on CMU only; `v2andy` = + AndyData mix;
`v2b` (final, 3 seeds) = v2andy + the 4 loss-only directions from v1 (added because v2cmu's neck was worse than v1's).

## Results

MAE in deg vs Xsens, gross45 = share of frames with |error| > 45 deg, frontal = upper-arm MAE for views 0-30 deg,
REBA kappa = linear kappa vs the engine on GT angles, bias in score points. 8 clips per cell. `+/-` = sample sd over 3
seeds (v2b); one number = one run. Wins over `hybrid_fit` by more than the seed spread are in the verdict below.

`lifter_fit` (the recommended mode):

| set | model | trunk | neck | upper arm | elbow | UA gross45 % | neck gross45 % | frontal UA | REBA kappa | REBA bias |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out cam1 | hybrid_fit | 11.0 | 23.0 | 18.7 | **12.9** | 8.6 | 13.4 | 21.8 | 0.33 | **0.01** |
| | v1 lifter_fit | 10.1 | 20.9 | 18.7 | 18.3 | 7.4 | 8.6 | 23.2 | 0.27 | -0.32 |
| | v2b lifter_fit | **10.2 +/- 0.2** | **20.3 +/- 0.3** | **15.7 +/- 0.3** | 16.1 +/- 0.6 | 6.0 +/- 0.3 | 8.6 +/- 0.4 | **19.8 +/- 1.0** | 0.32 +/- 0.01 | -0.25 +/- 0.05 |
| held-out cam2 | hybrid_fit | 6.4 | 24.5 | **10.9** | 18.2 | 1.3 | 12.3 | 10.5 | 0.38 | **-0.53** |
| | v1 lifter_fit | 5.4 | 16.3 | 10.9 | 17.0 | 1.4 | 5.4 | 10.3 | 0.37 | -0.80 |
| | v2b lifter_fit | **5.5 +/- 0.2** | **15.5 +/- 0.2** | 12.8 +/- 0.6 | **13.7 +/- 0.8** | 1.6 +/- 0.1 | 5.1 +/- 1.0 | 11.5 +/- 1.4 | 0.34 +/- 0.01 | -0.75 +/- 0.07 |
| tuning cam1 | hybrid_fit | 5.7 | 16.9 | 11.6 | **12.2** | 2.9 | 2.7 | 10.6 | 0.39 | **-0.08** |
| | v1 lifter_fit | 4.3 | 17.8 | 11.1 | 18.1 | 0.6 | 1.1 | 10.0 | 0.36 | -0.35 |
| | v2b lifter_fit | **4.6 +/- 0.3** | **15.4 +/- 0.5** | **10.3 +/- 0.2** | 15.1 +/- 0.1 | 0.6 +/- 0.1 | 0.9 +/- 0.1 | **9.5 +/- 0.4** | **0.44 +/- 0.02** | -0.40 +/- 0.04 |

`lifter` (no fit, 3D from the network only):

| set | model | trunk | neck | upper arm | elbow | UA gross45 % | neck gross45 % | frontal UA | REBA kappa | REBA bias |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out cam1 | v1 lifter | 12.8 | 21.8 | 19.2 | 18.0 | 8.6 | 12.5 | 24.3 | 0.35 | -0.26 |
| | v2b lifter | 12.6 +/- 0.3 | 22.9 +/- 0.5 | 16.2 +/- 0.6 | 16.1 +/- 0.8 | 5.9 +/- 0.8 | 14.2 +/- 0.9 | 20.6 +/- 1.5 | 0.35 +/- 0.02 | -0.07 +/- 0.05 |
| held-out cam2 | v1 lifter | 5.4 | 15.1 | 10.8 | 17.8 | 1.1 | 2.9 | 8.1 | 0.36 | -1.00 |
| | v2b lifter | 5.9 +/- 0.5 | 14.7 +/- 0.8 | 16.5 +/- 1.2 | 13.2 +/- 1.0 | 1.9 +/- 0.6 | 2.4 +/- 0.4 | 14.6 +/- 3.3 | 0.35 +/- 0.03 | -0.91 +/- 0.05 |
| tuning cam1 | v1 lifter | 4.7 | 19.5 | 12.5 | 18.3 | 0.3 | 2.3 | 12.2 | 0.44 | -0.43 |
| | v2b lifter | 5.4 +/- 0.1 | 22.1 +/- 0.9 | 12.3 +/- 0.6 | 16.3 +/- 0.7 | 0.9 +/- 0.2 | 11.6 +/- 4.0 | 12.9 +/- 0.4 | 0.48 +/- 0.02 | -0.39 +/- 0.09 |

Per-seed `lifter_fit` rows (seed spread is 0.2-0.7 deg on trunk/neck/upper arm/elbow, up to 2 deg on frontal upper arm):
held-out cam1 trunk/neck/UA/elbow s1 10.4/20.6/15.4/16.0, s2 10.0/20.3/16.0/15.6, s3 10.1/20.1/15.8/16.8;
cam2 5.7/15.3/12.1/14.5, 5.4/15.4/13.0/13.6, 5.4/15.7/13.2/13.0; tuning 4.9/14.9/10.6/15.2, 4.6/15.6/10.2/15.0, 4.3/15.8/10.2/15.1.

Ablations (single seed, `lifter` / `lifter_fit` mode; differences below about 1-2 deg are within checkpoint noise as in v1):

| recipe | mode | cam1 trunk/neck/UA/elbow | cam2 | tuning |
|---|---|---|---|---|
| v1 | lifter | 12.8 / 21.8 / 19.2 / 18.0 | 5.4 / 15.1 / 10.8 / 17.8 | 4.7 / 19.5 / 12.5 / 18.3 |
| v2cmu (structure + uncertainty, CMU only) | lifter | 11.9 / 23.1 / 17.9 / 15.7 | 5.4 / 17.7 / 12.9 / 19.5 | 5.6 / 24.1 / 13.0 / 18.2 |
| v2andy (+ AndyData) | lifter | 12.7 / 22.7 / 16.6 / 15.5 | 5.8 / 14.1 / 15.6 / 14.3 | 5.9 / 21.3 / 12.6 / 17.3 |
| v2andy | lifter_fit | 10.0 / 19.7 / 14.2 / 15.8 | 5.5 / 15.2 / 11.9 / 15.2 | 5.6 / 14.8 / 11.1 / 15.5 |
| v2b (+ v1 loss-only directions), seed 1 | lifter_fit | 10.4 / 20.6 / 15.4 / 16.0 | 5.7 / 15.3 / 12.1 / 14.5 | 4.9 / 14.9 / 10.6 / 15.2 |

Reading the ablations: (a) structure alone (v2cmu) fixed the elbow a little on cam1 (18.0 -> 15.7) but not on tuning, and
made the neck worse; (b) adding AndyData helped upper arm on cam1 (17.9 -> 16.6) and elbow on cam2 (19.5 -> 14.3) but hurt
upper arm on cam2 (12.9 -> 15.6; with a +7 deg bias), so the data is not uniformly good; (c) the loss-only head/trunk
directions did not fix the lifter-mode neck (tuning 21.3 -> 22.1, within noise) - the neck gain only appears in `lifter_fit`,
where the 2D fit supplies the head pose; (d) the biggest and most reliable gain is the combination with the fit, as in v1.
The elbow was NOT fixed by bone-length structure, so the v1 guess ("no bone-length constraint") was wrong or at least
insufficient. A tuning-only trial that lowered the trust in the forearm prior in the fit (wrist world visibility x0 or x0.5)
did not help the elbow (tuning elbow 16.7 / 16.7 vs 15.5 at full trust) and was removed.

## Verdict

Versus `hybrid_fit` (v2b `lifter_fit`, 3-seed mean; "win" = better by more than the seed sd and 1 deg):

| cell (MAE deg) | trunk | neck | upper arm | elbow |
|---|---|---|---|---|
| held-out cam1 | 10.2 vs 11.0 (-0.8, tie) | 20.3 vs 23.0 (win) | 15.7 vs 18.7 (win) | 16.1 vs 12.9 (loss) |
| held-out cam2 | 5.5 vs 6.4 (-0.9, tie) | 15.5 vs 24.5 (win, -9) | 12.8 vs 10.9 (loss) | 13.7 vs 18.2 (win) |
| tuning cam1 | 4.6 vs 5.7 (-1.1, win) | 15.4 vs 16.9 (win) | 10.3 vs 11.6 (win) | 15.1 vs 12.2 (loss) |

- Wins in 7 of 12 cells, ties in 2, losses in 3. Neck is the consistent gain
  (also fewer gross failures: 13.4 -> 8.6 % and 12.3 -> 5.1 % on held-out, 2.7 -> 0.9 % on tuning), trunk is slightly
  better everywhere. The elbow is a consistent weakness (worse than `hybrid_fit` by about 3 deg on cam1 and tuning, better
  by 4.5 deg on cam2): `hybrid_fit`'s MediaPipe-world prior knows the forearm better than anything the lifter learned from
  mocap with synthetic noise.
- The case the work targeted, the frontal upper arm on held-out cam1, improved from 21.8 to 19.8 +/- 1.0 (a single
  seed reached 18.8; an earlier non-final model 13.8, which is a warning about how much a single model can differ). It is
  not solved, and on cam2 the frontal upper arm is 1 deg worse (11.5 vs 10.5, within spread).
- REBA agreement is not better: kappa 0.32 / 0.34 / 0.44 vs 0.33 / 0.38 / 0.39 (cam1 / cam2 / tuning), and the score bias
  is more negative on all three sets (-0.25 / -0.75 / -0.40 vs 0.01 / -0.53 / -0.08). With 8 clips these kappas are not
  distinguishable, but the bias is systematic: the lifter regresses towards neutral postures and under-scores.
- So the goal "clearly beats `hybrid_fit` on held-out (both cameras) without losing elsewhere" is NOT met: it wins
  neck and (cam1) upper arm, loses elbow and (cam2) upper arm, ties REBA. Recommendation: keep `hybrid_fit` as the
  default; `lifter_fit` (v2) is a better choice only if neck/trunk accuracy matters more than the elbow, or as a second
  opinion (the two fits disagree where one of them is wrong). A per-angle combination (neck/trunk/upper arm from the
  lifter fit, elbow from `hybrid_fit`) would take most wins and avoid the elbow loss (it needs two fits per video and was
  NOT tried: choosing it from these tables would be selection on held-out cells).

## What was not done, caveats

- **Detector in the loop (idea 3) not done.** It needs, per trial and camera, the video, the bench sync, a MediaPipe pass
  (about 10^5 frames for a useful sample, hours on this machine while it was also training) and an estimate of the camera
  heading relative to the Xsens world frame (the 3D target must be rotated into the camera's gravity-aligned axes; this
  is not given by the dataset). Kuopio was skipped too (36.7 GB, undocumented format). The elbow and REBA-bias findings
  suggest the real detector's error structure matters more than anything else left; this is the next step.
- The AndyData training participants work in the same lab as the bench's participants (same tasks, same rig, two camera
  positions), so the Andy gains on held-out are in-domain gains; a different workplace is not tested. The synthetic cameras
  do not imitate the two fixed AndyData views.
- Head landmarks are synthesised (CMU and Xsens); noise statistics come from 8 tuning clips; 8 clips per cell, three seeds
  of one recipe (the seeds share the data and the recipe, so spread understates the uncertainty of the recipe itself;
  `v2andy` vs `v2b` differ by up to 5 deg on one frontal cell with a single seed each); sync of 5 of the 16 held-out
  clips is doubtful (see `heldout-validation.md`).
- The uncertainty is calibrated on synthetic validation only. Its use in the fit changes the result only modestly
  (not ablated against `conf = 1` on the bench; v1 vs v2 in `lifter_fit` mixes it with all other changes).
- Two checks that the tests cannot do: `ergocheck ergo --angles lifter_fit` was run once end to end on a held-out clip
  (writes `fit3d.npz`, score 2.8 mean / 6 max); `--angles lifter` does not write `fit3d.npz`.

## Reproduce

```
# data (CC BY 4.0, ~6 GB streamed; writes 60 Hz joints), then the 25 fps training set
python scripts/fetch_andy_train.py datasets/andy-train/xsens
python scripts/build_lifter_andy.py datasets/andy-train/xsens datasets/andy-train/andy_25fps.npz
# train (ML venv with CUDA torch); seeds 1, 2, 3
PYTHONPATH=src formcheck-ml-venv/Scripts/python scripts/train_lifter2.py --data datasets/cmu-mocap/lifter/cmu_25fps.npz \
    --andy datasets/andy-train/andy_25fps.npz --out datasets/lifter2 --name v2b_s1 --steps 24000 --seed 1
# bench (one run per set and weights; ERGOCHECK_LIFTER picks the weights)
ERGOCHECK_LIFTER=.../v2b_s1.npz python -m ergocheck.bench run --dataset andy --suite heldout --camera camera1 \
    --pipelines plaus_lifter,plaus_lifter_fit --name v2b1-heldout-cam1
# tables with spread over seeds
python scripts/lifter_spread.py --pipeline plaus_lifter_fit "heldout-cam1|v2b=runs/v2b1-heldout-cam1,runs/v2b2-heldout-cam1,runs/v2b3-heldout-cam1"
```

Weights (12 MB each) and data stay out of the repo (`datasets/lifter2/`, `datasets/lifter/lifter_v2.npz`).
