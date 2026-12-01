# Score the deep bends (J10)

Question: J8/J9 found that the frames the engine leaves unscored are the high-risk ones, and that recovering the pose is not enough. Is the unscored share caused by
the engine's trunk limits (`ergo3d.TRUNK_MAX_DEG = 110`, the fit's 100 deg inclination veto), and can a principled change score the genuine deep bends?
Result: **the limits are the cause on COMFI (ext2) only; on AndyData almost every unscored high-risk frame is a detector failure upstream of them.** A continuity-based veto
(`--deep-bends`) scores 88 more high-risk COMFI frames at no kappa cost, but adds 3 false deep bends on held-out AndyData and gains nothing there, and val could not be measured
(data not downloadable here), so it stays **behind a flag**. A higher-bracketing-score gap fill (`--gap-fill worse`) lifts all-frames kappa on 4 of 5 sets but drops heldout cam2, so it is a flag too.
Raw: `j10-deep-bends/{base,deep,loose}_*.json` (reasons blocks). Tool: `python -m ergocheck.bench.deepbends reasons|measure` (`bench/deepbends.py`).

## 1. Why are high-risk frames unscored?

`bench.deepbends` replays plaus_hybrid_fit and records the first step that dropped each GT-valid frame. Reasons, in pipeline order:
`no_detection` (no person landmarks with visibility >= 0.5 for the shoulders / hips: the detector returned nothing or the subject was lost),
`plaus_inverted` (plausibility layer: shoulders below hips for a run reaching 160 deg), `plaus_gap` (core landmarks removed by outlier / island rules),
`fit_not_fitted`, `fit_inclination` (fit veto, trunk > 100 deg from vertical), `fit_torso_conf` (fit residual too large: torso landmarks below the confidence floor),
`trunk_limit` (ergo3d, > 110 deg), `trunk_unmeasured`. High = GT REBA >= 8 (full reference).

Unscored high-risk GT frames by reason (n; mean GT trunk deg in brackets):

| suite | high frames | scored | no_detection | plaus_inverted | plaus_gap | fit_inclination | fit_torso_conf | fit_not_fitted | trunk_limit |
|---|---|---|---|---|---|---|---|---|---|
| tuning cam1 | 1070 | 148 | 464 (56) | 450 (47) | 5 | 1 | 1 | 1 | 0 |
| heldout cam1 | 1209 | 653 | 292 (74) | 250 (76) | 13 | 0 | 0 | 1 | 0 |
| heldout cam2 | 1413 | 1334 | 77 (34) | 0 | 1 | 1 | 0 | 0 | 0 |
| ext2 cam0 | 4858 | 4733 | 31 (88) | 0 | 2 | **87 (93)** | 5 | 0 | 0 |
| ext2 cam4 | 4858 | 4740 | 2 (82) | 87 (92) | 1 | 4 (93) | 24 (85) | 0 | 0 |
| val cam1 / cam2 | not measured: participant 8524 videos are not on this machine and `bench fetch --subset val` failed (HTTP 500) | | | | | | | | |

Mean GT REBA of the unscored frames is 8.0-8.3 for the high ones by construction; over all unscored frames 6.3-6.8 (tuning, no_detection / inverted) against 3.7 for the scored ones.

- **The trunk limits do not explain the AndyData gap**: `trunk_limit` is 0 in every suite and `fit_inclination` 0-1 frame. Raising 110 -> 130 / 100 -> 130 (the J9 patch) is a no-op there.
- AndyData: 85-100% of unscored high frames are `no_detection` or `plaus_inverted`. Frames viewed (`bench.deepbends` + overlay of the landmarks): the worker is crouched or bent over behind a shelf upright, partly hidden;
  `no_detection` frames carry no landmarks at all, `plaus_inverted` frames carry a mangled skeleton (shoulders below hips at about 174 deg, bones through the body), not a coherent upside-down person. There is no geometry to
  distinguish from a genuine bend: the detector output itself is garbage, which is why J9's retry on crops recovers some and measures them badly.
- COMFI cam0: the **fit inclination veto is the dominant cause (87 of 125)**, and these are genuine bends (GT trunk 93 deg). COMFI cam4: the inverted rule (87) and the fit's torso confidence (24) dominate; the 87 inverted ones have GT trunk 92 deg, so some
  deep bends are indeed flagged as 2D inversions (peak >= 160 deg), which we left alone: the same rule correctly removes the AndyData garbage.

## 2. Changes tried (each measured separately)

### a) Loosened fit limits (the J9 patch idea): rejected, not in the PR
Trunk flexion bound 100 -> 130 deg, gravity prior 105 -> 130, veto 100 -> 130 (continuity-gated), ergo3d 110 -> 135. It scored the COMFI bends (+103 frames on cam0) but the looser fit lets badly detected frames settle on false deep bends
that then warm-start the following frames (heldout cam1, participant 3327 seq 4: GT trunk 1-3 deg, fit 70-122 deg for ~270 frames):

| suite (all frames of the suite, baseline -> loosened) | scored-frame kappa | all-frames kappa | high scored | trunk MAE |
|---|---|---|---|---|
| heldout cam1 | 0.347 -> **0.318** | 0.253 -> **0.234** | 653 -> 653 | 10.96 -> 10.83 |
| heldout cam2 | 0.409 -> 0.408 | 0.401 -> **0.353** | 1334 -> 1334 | 6.38 -> 6.37 |
| ext2 cam0 | 0.477 -> 0.478 | 0.477 -> 0.479 | 4733 -> 4821 | 7.21 -> 7.21 |

Fails the kappa rule on heldout. Lesson: the gravity prior and bounds protect the fit; only the veto should move.

### b) `--deep-bends`: veto by temporal continuity, fit untouched (shipped behind a flag)
`FitConfig.deep_bends`: a frame beyond the 100 deg inclination is kept (up to 120 deg) when the previous fitted frame (<= `max_gap_frames` back) was accepted and the inclination moved by <= 25 deg
(`fit3d.trunk_continuity`; a bend ramps in, a detector inversion jumps); ergo3d then accepts up to 125 deg (`TRUNK_MAX_DEEP_DEG`). The fit itself (bounds, prior, warm starts) is bit-identical to the default
(a test pins `raw_params`), so frames the default scores are unchanged; the diff is only newly accepted frames.

| suite | scored | high scored | scored kappa (full ref) | all-frames kappa | MAE trunk / upper arm / lower arm / wrist / knee (default -> deep) |
|---|---|---|---|---|---|
| tuning cam1 | 6913 -> 6913 | 148 -> 148 | 0.399 -> 0.399 | 0.306 -> 0.306 | identical |
| heldout cam1 | 6145 -> 6148 | 653 -> 653 | 0.347 -> 0.347 | 0.253 -> 0.253 | 10.96 -> 11.01 / 17.89 / 13.00 / 17.27 / 15.92 |
| heldout cam2 | 6857 -> 6857 | 1334 -> 1334 | 0.409 -> 0.409 | 0.401 -> 0.401 | identical |
| ext2 cam0 | 40009 -> 40111 | 4733 -> **4821** (97.4 -> 99.2%) | 0.477 -> 0.478 | 0.477 -> 0.479 | 7.21 / 9.39 -> 9.44 / 33.79 -> 33.85 / 11.85 -> 11.86 / 14.37 -> **14.50** |
| ext2 cam4 | 39939 -> 39939 | 4740 -> 4740 | 0.336 -> 0.336 | 0.335 -> 0.335 | identical |

Bench (`bench run --pipelines plaus_hybrid_fit,plaus_hybrid_fit_deep,plaus_hybrid_fit_worse`, strict reference, heldout): cam1 kappa 0.318 -> 0.317, exact 26.8 -> 26.8; cam2 0.470 -> 0.470.

**Newly scored frames alone** (measured against GT, not just counted):

| set | n | trunk MAE / bias | upper arm MAE | REBA exact / within +-1 / MAE / bias | GT mean / engine mean REBA | GT high / engine high |
|---|---|---|---|---|---|---|
| ext2 cam0 | 102 | 10.3 / +10.3 | 34.5 | 34% / 77% / 0.88 / -0.47 | 7.86 / 7.39 | 86% / 45% |
| heldout cam1 | 3 | 108.9 / +108.9 (GT trunk about 0) | n/a | 0% / 33% / 2.0 / +2.0 | 2.0 / 4.0 | 0% / 0% |
| ext2 cam4 | 0 (6 in the loosened-fit run) | | | | | |

On COMFI cam0 the new frames are measured well enough to help (REBA within +-1 in 77%, trunk over-read 10 deg) but still call only 45% of the GT-high ones high. On heldout cam1 all 3 new frames are false bends.

### c) `--gap-fill worse`: unscored frames take the higher bracketing score (shipped behind a flag)
The report fills unscored frames with the nearest scored frame (`interpolated=True`); `worse` takes the higher-scored of the two frames around the gap instead (whole row from that frame). Since the unscored frames are the riskier ones, the nearest-frame
fill under-reports (bias -0.8 to -0.9). It does not change any scored frame, so per-joint MAE and scored-frame kappa are identical by construction. All-frames kappa (every GT-valid frame, fills included; offline on the per-frame tables):

| | tuning | heldout cam1 | heldout cam2 | ext2 cam0 | ext2 cam4 |
|---|---|---|---|---|---|
| nearest (default) | 0.306 | 0.253 | 0.401 | 0.477 | 0.335 |
| worse | 0.366 | 0.290 | **0.397** | 0.479 | 0.337 |
| fill bias (nearest -> worse) | -0.84 -> -0.70 | -0.77 -> -0.61 | -0.90 -> -0.87 | -0.25 -> -0.24 | -0.94 -> -0.93 |

Also tried a constant "assume REBA >= K for inverted / undetected frames": K=8 gives tuning 0.486 but heldout cam1 0.272 / cam2 0.247 (it is a tuning fit, 13-31% false-high rate); not implemented.

## 3. Decision (ship rule: held-out coverage of high-risk frames up, no joint MAE worse by > 0.2 deg, REBA kappa not down)

- `--deep-bends`: coverage of high-risk frames rises on held-out ext2 cam0 (+88) and nowhere else; per-joint MAE worst +0.13 (ext2 cam0 knee); kappa flat or +0.001 everywhere (scored and all frames). That clears the numeric rule on heldout + ext2, **but val
  could not be measured** (no data), heldout AndyData gains nothing, and 3 of the 3 new heldout cam1 frames are false 109 deg bends. One lab's genuine bends (COMFI) against a handful of false ones is not enough to change the default for every user:
  **kept behind `--deep-bends` (default off)**. To flip it: measure val, and look at whether the 3 false frames (participant 3327) can be removed.
- `--gap-fill worse`: lifts all-frames kappa on 4 of 5 sets (+0.002 to +0.060) but heldout cam2 drops 0.004, which the rule forbids, and it does not raise scored coverage. **Flag only (default `nearest`).**
- The dominant cause on AndyData (no detection / garbage inversion) is a detector limit; geometry cannot tell it from a posture, as the frames show nothing to recover. The next levers are J9's retry made trustworthy (lifter-seeded, J6) or a detector that survives occlusion by shelves.

## 4. warehouse_lift.mp4

Reference = `main` at 93def76. With the defaults and with `--deep-bends --gap-fill worse`, `reba_scores.csv`, `landmarks.parquet`, `landmarks_corrected.parquet`, `summary.json`, `suspicious.json` and `subjects.json`
are byte-identical to the reference (md5 equal): this clip has no frame beyond the limit and no gap that would be filled differently.

## Not done / caveats

- val (participant 8524) not measured (videos missing, fetch failed). Suite numbers above are tuning, heldout cam1 / cam2, ext2 cam0 / cam4.
- Reasons are classified by replaying the pipeline (`bench/deepbends.py`) with the faster fit of PR #27; the baseline tables were produced before the rebase onto it (the fit is bit-identical, checked on the numbers).
- Newly scored frame statistics on ext2 cam0 rest on 102 frames from few clips.
