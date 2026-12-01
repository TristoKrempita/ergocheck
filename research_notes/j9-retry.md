# Rotation-augmented pose retry for lost deep-bend frames (J9)

Question: J8 found that the frames the engine leaves unscored are the high-risk ones (tuning: GT REBA 6.3 vs 3.7 scored, 46% vs 2% high).
BlazePose drops or inverts people bent far forward. Does re-detecting those frames on rotated crops recover them, and correctly?
Result: **it recovers some frames, but they are poorly measured and it does not clear the held-out rule, so retry stays behind a flag** (`ergocheck ergo --pose-retry`, default off).
Raw results: `j9-retry/*-results.json` (bench run, both pose settings in one file) and `j9-retry/*-budget-{default,retry}.json` (J8 budget tool, coverage block).

## What retry does (`src/ergocheck/retry.py`)

After the normal pose pass, each frame of the chosen subject that is missing or inverted (shoulders below hips, J7/plausibility run rule) is run again on a square crop
around the subject (centred on the nearest good frame within 3 s, sized by the subject's median full skeleton), upright, then rotated 180 / 90 / 270. Landmarks of a rotated
detection are rotated back. A candidate must pass gates (>= 10 of 18 body landmarks seen, core joints seen, trunk not upside down, torso length 0.45-1.8x the subject's median,
every visible bone 0.35-1.7x its median, hip centre inside the expected region), so a retry can only add a frame, never replace a good one. Visibility is scaled by 0.85.
Detector unchanged (MediaPipe). Bench pose setting `retry` (`bench run --pose default,retry`); the engine (`ergo3d`, `fit3d`, plausibility) is untouched.

Not shipped: the previous attempt also raised the trunk drop limits (110 -> 130 deg in `ergo3d`, 100 -> 130 in `fit3d`) and filled gaps with the higher bracketing score. Those change
the retry-off output, so they were removed from this PR to measure retry in isolation; the idea (and a patch) remains an open follow-up.

## Method

`python -m ergocheck.bench run --pose default,retry --pipelines plaus_hybrid_fit` on tuning (camera1, full), heldout camera1 / camera2, val camera1 / camera2 (participant 8524) and ext2 (COMFI) cam0 / cam4,
then `python -m ergocheck.bench.budget --pose default|retry` for the coverage block. Same clips, same frames, same engine; only the landmark table differs.
HIGH coverage = share of GT-valid frames with GT REBA >= 8 that the engine scored.

## 1. Coverage

| suite | scored default | scored retry | frames added | GT-high frames scored (of all GT-high) default -> retry | all-frames kappa (gaps filled with nearest score) |
|---|---|---|---|---|---|
| tuning cam1 | 77.5% | 78.7% | +111 | 148 / 1070 (13.8%) -> 210 (19.6%) | 0.306 -> 0.306 |
| heldout cam1 | 68.3% | 70.5% | +200 | 653 / 1209 (54.0%) -> 756 (62.5%) | 0.253 -> 0.317 |
| heldout cam2 | 76.2% | 76.5% | +29 | 1334 / 1413 (94.4%) -> 1339 (94.8%) | 0.401 -> **0.355** |
| val cam1 | 43.0% | 46.8% | +86 | 46 / 46 | 0.120 -> 0.124 |
| val cam2 | 96.4% | 96.4% | 0 | 93 / 93 | 0.126 -> 0.126 |
| ext2 cam0 | 99.6% | 99.8% | +45 | 4733 / 4858 (97.4%) -> 4774 (98.3%) | 0.477 -> 0.477 |
| ext2 cam4 | 99.5% | 99.6% | +67 | 4740 / 4858 (97.6%) -> 4744 (97.7%) | 0.335 -> 0.336 |

Retry raises high-risk coverage on tuning, heldout cam1 and ext2 cam0 (small elsewhere), but only 1-2 points of overall coverage: most unscored tuning / heldout frames stay unscored
(not verified why: candidates are the engine's trunk drop limits and frames where the person is out of shot). The engine's high-risk share over all frames does not move (tuning 0.8% -> 0.9%, heldout cam1 3.5% -> 3.5%; GT 12-16%).

## 2. Are the retried frames right? (tuning cam1, frames scored only with retry, n = 114)

| | |
|---|---|
| trunk MAE / bias vs GT | 15.4 / +14.4 deg (scored frames overall: 5.7 / +3.5) |
| upper arm MAE (better side) | 22.8 deg (overall 10.6) |
| REBA exact / within +-1 / MAE | 21% / 67% / 1.38 |
| GT REBA mean / engine mean on these frames | 6.44 / 5.31 |
| GT high (>= 8) / engine high | 54% / 5% |

The recovered frames are the hard ones and are measured badly: the trunk is over-read by 14 deg and the engine still calls 95% of the GT-high ones not-high. Frames scored in both
(with the plausibility layer's smoothing shifted by the added neighbours) keep REBA exact 36.2% -> 36.3%, MAE 1.00 -> 1.00.
Recovered by rotation (all 101 retry clips): 0 deg crop 50%, 180 deg 33%, 90 deg 17%, 270 deg <1%; i.e. a plain square re-crop recovers half, the rotation about half.

## 3. Per-joint MAE (deg, scored frames; default -> retry)

| suite | trunk | upper arm | lower arm | wrist | knee |
|---|---|---|---|---|---|
| tuning cam1 | 5.71 -> 5.84 | 10.61 -> 10.58 | 12.16 -> 12.27 | 15.16 -> 15.35 | 12.36 -> 13.58 |
| heldout cam1 | 10.96 -> 11.29 | 17.89 -> 18.21 | 13.00 -> 13.08 | 17.27 -> 17.14 | 15.92 -> 15.85 |
| heldout cam2 | 6.38 -> 6.44 | 10.54 -> 10.58 | 18.20 -> 18.20 | 16.32 -> 16.26 | 10.90 -> 10.90 |
| val cam1 | 7.71 -> 7.64 | 19.15 -> 19.27 | 28.40 -> 26.53 | 12.08 -> 12.60 | 32.42 -> 29.83 |
| val cam2 | 5.08 -> 5.08 | 17.81 -> 17.81 | 19.58 -> 19.58 | 13.53 -> 13.53 | 9.03 -> 9.03 |
| ext2 cam0 | 7.21 -> 7.20 | 9.39 -> 9.43 | 33.79 -> 33.84 | 11.85 -> 11.86 | 14.37 -> 14.37 |
| ext2 cam4 | 13.62 -> 13.61 | 10.01 -> 9.98 | 30.27 -> 30.19 | 10.41 -> 10.40 | 12.50 -> 12.49 |

(Neck is not measured on the fitted path, J7.) Adding hard frames raises the MAE on tuning / heldout cam1 (trunk +0.13 / +0.33, upper arm +0.32 on heldout cam1); no suite improves on trunk or upper arm beyond 0.07.

## 4. REBA agreement (headline: strict reference, scored frames; default -> retry)

| suite | frames | linear kappa | exact | bias |
|---|---|---|---|---|
| tuning cam1 | 6913 -> 7024 | 0.422 -> 0.424 | 35.5 -> 35.2% | +0.16 -> +0.14 |
| heldout cam1 | 6145 -> 6345 | 0.318 -> 0.324 | 26.8 -> 26.4% | +0.36 -> +0.31 |
| heldout cam2 | 6857 -> 6886 | 0.470 -> 0.468 | 27.2 -> 27.0% | -0.30 -> -0.30 |
| val cam1 | 967 -> 1053 | 0.166 -> 0.129 | 24.2 -> 23.1% | +0.24 -> +0.37 |
| val cam2 | 3255 | 0.139 -> 0.139 | 26.1% | -0.17 |
| ext2 cam0 | 40009 -> 40054 | 0.468 -> 0.468 | 34.6 -> 34.6% | +0.24 -> +0.24 |
| ext2 cam4 | 39939 -> 40006 | 0.340 -> 0.340 | 29.3 -> 29.3% | -0.48 -> -0.48 |

Against the full reference (twist / side-bend / abduction) kappa is within +-0.002 everywhere except val cam1 (0.215 -> 0.214); exact moves by <= 0.6 points.

## 5. Runtime cost (from the cached per-clip retry metadata)

| suite | clips | frames | bad frames (missing + inverted) | recovered | detector calls | retry time | vs normal pose pass |
|---|---|---|---|---|---|---|---|
| tuning | 8 | 8923 | 1876 | 160 | 2763 | 167 s | +28% |
| heldout | 16 | 18000 | 4375 | 295 | 5686 | 379 s | +34% |
| val | 5 | 5625 | 1278 | 127 | 1612 | 115 s | +26% |
| ext2 | 72 | 80304 | 243 | 107 | 716 | 60 s | +0.8% |

It needs a second decode of the clip and up to 4 detector calls per bad frame; it is cheap where few frames are bad and about a third on top of the pose pass where many are.
`warehouse_lift.mp4` (single person, 23.5 s): 1 bad frame, 0 recovered, 1.1 s. With retry off, `reba_scores.csv`, `landmarks.parquet`, `landmarks_corrected.parquet`, `suspicious.json`, `subjects.json`
and `summary.json` are byte-identical to the unmodified `main` code.

## Decision

Rule: default-on only if retry raises high-risk coverage AND does not worsen per-joint MAE or REBA kappa on heldout and ext2.

- High-risk coverage: raised (tuning +5.8 pts, heldout cam1 +8.5, ext2 cam0 +0.9, others <= 0.4): passes.
- Held-out per-joint MAE: **fails** (heldout cam1 trunk +0.33, upper arm +0.32; heldout cam2 trunk +0.06, upper arm +0.04); ext2 is neutral.
- Held-out REBA kappa: scored-frame kappa is flat (+0.006 / -0.002 / 0.000 / 0.000) but all-frame kappa on heldout cam2 falls 0.401 -> 0.355; val cam1 falls 0.166 -> 0.129. **Fails.**
- The frames it adds are measured poorly (trunk MAE 15 deg, over-read 14 deg), so the high-risk share the report shows does not change (engine high 5% of the recovered frames vs GT 54%).

So retry is **opt-in** (`--pose-retry`, bench `--pose retry`). Where it helps (more of a worker's bent-over seconds get a measurement) it is still a measurement with a large positive trunk bias.

## Next

1. The retried skeletons need a correction before they can be trusted: the +14 deg trunk bias suggests the rotated detections flatten the pose; a lifter / fit seeded from the retry crop (J6) is the likely route.
2. The engine's trunk drop limits (110 / 100 deg) were not tuned on retry output; the earlier patch (130 deg) is worth a separate, measured experiment.
3. `bench budget` as a sub-command does not accept leading options after `budget` (argparse REMAINDER); use `python -m ergocheck.bench.budget` directly.
