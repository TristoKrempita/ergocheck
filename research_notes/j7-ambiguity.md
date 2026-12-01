# J7: depth-ambiguity flags and an honest neck

Product rule: never present an unbacked number as measured. J0b showed the default `hybrid_fit` engine reports wrong
numbers with confidence in known situations (frontal-view arm depth, the neck, deep trunk bends). This change flags
those cases (so a reviewer checks them) and fixes what the data supports. Angle method 5 -> 6 (fit paths only change;
`angle_method_for` is global, other paths score as before).

All numbers: AndyData-lab-onePerson vs Xsens, the bench's own frame pairs. Tuning = 8 clips of participants 5124 / 909,
camera1 (`--suite tuning --subset full`). Held-out = 16 clips of 4 unseen participants, camera1 and camera2 reported
separately (`--suite heldout`). **Every threshold below was derived on tuning only; held-out was measured, never tuned.**
Caveat carried over from J0b: five of 16 held-out clips have a doubtful video/Xsens sync, so held-out errors include
some sync error. Scoring of each clip is the same code path as `bench run` (pose cached, one kinematic fit per clip,
re-scored with each variant; the baseline reproduces the J0b tables exactly).

## What changed

1. **Neck: not measured** (`ergo3d.FIT_NECK_MEASURED = False`). The neck is scored at an assumed 21 deg (REBA neck
   score 2) and reported in `angles_not_measured`, the neck twist / side-bend adjustments are off, `ambiguity_flags`
   bit 64. `angle_neck_deg` therefore holds the assumption, not a measurement.
2. **Upper arm in frontal views** (`view_deg` <= 50): an upper arm fitted "behind the trunk" by more than 15 deg is
   taken as "in front" (sign veto), and the frame is flagged (bit 32) if it was vetoed or if the depth-mirrored arm
   (upper arm mirrored about the image plane, forearm and hand following) differs from the fitted elevation by more than
   60 deg. Flagged angles have their confidence capped at 0.3 (so they appear in `angles_low_conf`).
3. **Trunk in frontal views** (`view_deg` <= 45): bit 128 when the lean implied by the torso's image foreshortening
   (projected shoulder-hip length x fitted depth / focal / fitted torso length, relative to an upright torso under the
   fitted camera pitch) differs from the fitted lean by more than 20 deg. Flag only; the value is kept.
4. Outputs: `reba_scores.csv` column `ambiguity_flags`; OR-ed into `suspicious.json` frame flags (32, 128), events of
   kind `depth_ambiguous_arm` / `depth_ambiguous_trunk` (severity info), and `measurement.neck` /
   `summary.neck_measured` for the clip-wide neck. Bits 1/2/4/8/16 are unchanged, so old readers are unaffected.

Code: `src/ergocheck/ambiguity.py` (cues, flag bits, thresholds, suspicious.json merge), `ergo3d.py`, `cli.py`, `ergo.py`.

## Neck: the two options

The GT neck is the Xsens head-on-C7 flexion; for upright frames it already differs between people by tens of degrees
(upright-frame median per clip -4 to 49 deg), and the engine neck does not follow it:

| Option | tuning | held-out cam1 | held-out cam2 |
|---|---|---|---|
| fitted neck (before): MAE / bias | 16.9 / +0.4 | 23.0 / -8.8 | 24.5 / -14.0 |
| fitted neck, within-clip demeaned correlation (all views) | 0.2-0.5 | 0.2-0.4 | |
| A: per-clip calibration (shift by clip median over upright frames minus the tuning neutral): MAE | 17.0 | 23.9 | 25.8 |
| constant 21 deg: MAE | **14.4** | **18.2** | **20.8** |
| constant 0 deg: MAE | 23.3 | 24.7 | 19.5 |

- **Calibration (option A) does not help**: it is worse than the raw fit on all three sets. The per-clip upright offset
  is itself the thing that varies between people and clips, and it cannot be recovered from the head landmarks.
- **No reliable view condition exists.** On tuning, restricting to side views (>= 60 deg) gives fitted MAE 16.4 vs 15.4
  for a constant; demeaned within-clip, the fitted neck is no better than predicting the clip median in every view bin
  (`demeaned MAE` 11.6-18.5 vs 9.1-16.1 for "no change") on both sets. So the honest option is **not measured**
  (option B, implemented) rather than "measured in side views".
- What value to score at: REBA agreement of the neutral (frame-level, reference = engine on GT angles), kappa lin /
  bias, before -> after:

| Set | fit neck (before) | assumed 0 deg | assumed 15 deg | **assumed 21 deg (kept)** |
|---|---|---|---|---|
| tuning | 0.392 / -0.08 | 0.299 / -0.99 | 0.299 / -0.99 | **0.422 / +0.16** |
| held-out cam1 | 0.334 / +0.01 | 0.276 / -0.86 | 0.276 / -0.86 | 0.318 / +0.36 |
| held-out cam2 | 0.382 / -0.53 | 0.274 / -1.61 | 0.274 / -1.61 | **0.470 / -0.30** |

  (15 deg and 0 deg are both REBA neck score 1, so they tie.) 21 was picked on tuning (beats 0/15 and the fit); it is
  not worse on held-out cam2 (better) and about equal on cam1 (kappa -0.016, exact agreement 22% -> 27%). Using 21 is
  an assumption about typical working postures (48% of tuning GT frames, 49% / 33% of held-out cam1 / cam2, are above
  20 deg), not a measurement, which is why the neck is flagged and not presented as one.

## Upper arm and elbow

Mirror alternative (`gap`) and sign veto were built on the cached fits (no new fit). Findings on tuning:

- A sign veto is the one clear win. The GT upper arm is an unsigned elevation, it is never "behind", and in frontal
  views a fitted negative elevation beyond 15 deg is always wrong (293 tuning frames, MAE 45 -> 22 with the veto;
  held-out 172 frames, MAE 51 -> 15). Extension in side views is not touched (the bench cannot validate it either).
- Replacing flagged arm values by something else does **not** pay: on flagged frames (view <= 50, gap > 40) the fit has
  MAE 16.4 vs 35.8 for the 2D angle and 63 for the mirrored arm, so the fit is kept and the frame flagged. Temporal
  continuity from unflagged neighbours was not implemented for the same reason (the error is a constant offset over
  hundreds of frames, e.g. 3327 S4 cam1, not isolated flips).
- The elbow mirror gap has no predictive value (precision on tuning 0.11 at base rate 0.05; held-out 0.07-0.10 at base
  rates 0.09-0.20); no elbow flag is written.

Upper-arm MAE (deg) and gross rate (>45 deg), before -> after:

| Set | MAE | gross45 |
|---|---|---|
| tuning | 11.65 -> **10.61** | 2.9% -> 1.6% |
| held-out cam1 | 18.73 -> **17.89** | 8.6% -> 7.8% |
| held-out cam2 | 10.92 -> **10.54** | 1.3% -> 1.0% |

Elbow, trunk, knee, wrist: unchanged to within 0.2 deg (trunk exactly; the 0.1-0.2 deg differences are the frames that
change between "scored" and "not scored" via the neutral neck default).

### Flag precision / recall (bit 32 vs |upper-arm error| > 30 deg)

| Set | frames flagged | base rate of >30 | precision | recall | MAE flagged | MAE unflagged |
|---|---|---|---|---|---|---|
| tuning | 7.7% | 4.2% | 0.28 | 0.52 | 25.5 | 9.4 |
| held-out cam1 | 7.2% | 22.7% | 0.42 | 0.13 | 37.8 | 16.3 |
| held-out cam2 | 3.0% | 3.1% | 0.04 | 0.04 | 13.9 | 10.4 |
| held-out both | 5.1% | 12.8% | 0.30 | 0.12 | 30.8 | 13.3 |

Errors do concentrate in flagged frames (gross rate 30.5% vs 11.8% unflagged on held-out), but **recall is low**: most
held-out gross upper-arm errors are not depth-mirror cases (e.g. 3327 S4 cam1: fit 72 vs GT 40 with the 2D angle at
45 - a wrong depth magnitude, not a wrong sign, and a mirrored arm gives the same elevation). The flag therefore
catches the sign-type failures and not the magnitude-type ones. A cue that does predict the held-out errors (fit vs 2D
angle disagreement, AUC 0.71 on held-out) had no signal on tuning (AUC 0.55), so it was not adopted; it is the first
thing to try once tuning has more failures.

## Trunk

The foreshortening cue agrees with the fit in the tuning data (corr with GT 0.93 vs 0.95 for the fit at view < 30) and
does not beat it anywhere, so it is used as a flag only (bit 128). Tuning has no real trunk failures (>30 deg: 0.7% of
frames), so the 20 deg gap is a preset, not a tuned value.

| Set | frames flagged | precision (>30) | recall (>30) | MAE flagged | MAE unflagged |
|---|---|---|---|---|---|
| tuning | 1.8% | 0.03 | 0.09 | 5.5 | 5.7 |
| held-out cam1 | 2.1% | 0.43 | 0.14 | 31.3 | 10.5 |
| held-out cam2 | 2.3% | 0.04 | 0.27 | 8.2 | 6.3 |

Held-out cam1: flagged frames have MAE 31 vs 10.5, precision 0.43 (0.56 for >20 deg), but recall is 14%: the bulk of
the cam1 trunk gross errors are at views of 60-80 deg (8410 S1 / 541 S5: fit 70-80 deg, GT ~3-4 deg), where foreshortening
carries no information, and may partly be the doubtful cam1 sync. Not addressed here.

## REBA effect and full before / after (MAE deg, gross45 = share of |error| > 45)

| Set | Joint | MAE before | MAE after | gross45 before | gross45 after |
|---|---|---|---|---|---|
| tuning | upper arm | 11.65 | 10.61 | 2.9% | 1.6% |
| tuning | neck | 16.94 | not measured | 2.7% | - |
| tuning | trunk / elbow | 5.71 / 12.22 | 5.71 / 12.16 | 0.3% / 0.9% | 0.3% / 0.9% |
| held-out cam1 | upper arm | 18.73 | 17.89 | 8.6% | 7.8% |
| held-out cam1 | neck | 23.04 | not measured | 13.4% | - |
| held-out cam1 | trunk / elbow | 10.96 / 12.88 | 10.96 / 13.00 | 5.6% / 2.7% | 5.6% / 2.8% |
| held-out cam2 | upper arm | 10.92 | 10.54 | 1.3% | 1.0% |
| held-out cam2 | neck | 24.48 | not measured | 12.3% | - |
| held-out cam2 | trunk / elbow | 6.38 / 18.21 | 6.38 / 18.20 | 0.1% / 3.0% | 0.1% / 3.0% |

REBA agreement with the engine on GT angles (frame level, reference without twist/side-bend adjustments), before -> after:

| Set | exact | within 1 | bias | kappa lin | kappa quad |
|---|---|---|---|---|---|
| tuning | 33% -> 36% | 75% -> 76% | -0.08 -> +0.16 | 0.392 -> 0.422 | 0.460 -> 0.477 |
| held-out cam1 | 22% -> 27% | 65% -> 61% | +0.01 -> +0.36 | 0.334 -> 0.318 | 0.416 -> 0.430 |
| held-out cam2 | 23% -> 27% | 64% -> 73% | -0.53 -> -0.30 | 0.382 -> 0.470 | 0.496 -> 0.580 |

Full reference (both sides + twist / side-bend / abduction adjustments), before -> after:

| Set | exact | within 1 | bias | kappa lin | kappa quad |
|---|---|---|---|---|---|
| tuning | 34% -> 38% | 74% -> 77% | -0.41 -> -0.18 | 0.375 -> 0.399 | 0.413 -> 0.435 |
| held-out cam1 | 26% -> 32% | 68% -> 69% | -0.64 -> -0.29 | 0.343 -> 0.347 | 0.413 -> 0.432 |
| held-out cam2 | 17% -> 20% | 63% -> 71% | -0.99 -> -0.75 | 0.356 -> 0.409 | 0.498 -> 0.548 |

The REBA effect is a net improvement on both references except held-out cam1 on the simple reference (kappa lin
0.334 -> 0.318; within-1 65% -> 61%), and it comes mostly from replacing a fit neck that had a large bias by an assumed
typical one, not from better measurement.

## What the user sees

Reports and the platform: the neck row reads "not measured" (assumed score), and frames where the upper-arm depth or the
trunk lean cannot be seen from the camera angle are listed in "check these frames" with a plain-language reason.
The numbers there are the engine's best value with a low confidence, not a corrected one, except for the sign veto.

## Limits / next

- Arm flag recall on held-out is 12%: depth-magnitude errors are not detected. Needs more failure data on the tuning side
  (more participants with frontal clips) to derive a threshold for the fit-vs-2D disagreement cue.
- Trunk errors in side views at 60-80 deg (cam1) are unexplained; check the sync of those clips first.
- A learned lifter (J6) or an arm-length constraint in the fit may fix depth magnitude; this change only makes the
  failure visible.

## Reproduce

```
python -m ergocheck.bench run --dataset andy --suite tuning --subset full --pipelines plaus_hybrid_fit --name j7-tuning
python -m ergocheck.bench run --dataset andy --suite heldout --camera camera1 --pipelines plaus_hybrid_fit --name j7-h1
python -m ergocheck.bench run --dataset andy --suite heldout --camera camera2 --pipelines plaus_hybrid_fit --name j7-h2
```

The mirror-gap, foreshortening and neck-option statistics come from ad-hoc scripts over the cached fits and the same
frame pairs (`bench.evaluate.build_pairs`), not from a bench command.
