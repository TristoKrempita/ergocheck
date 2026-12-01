# GPU 2D detector evaluation: RTMPose vs MediaPipe (J3)

Question: would a GPU 2D detector (RTMPose via ONNX Runtime CUDA) fix the detector-level failures seen in the
held-out validation (unscored frames, deep bends, frontal ambiguity), and is it faster than MediaPipe on CPU?

**Verdict: do not switch the default.** On this benchmark RTMPose is not a clear accuracy win (better knee,
coverage and some trunk/neck numbers; clearly worse upper arm, elbow, wrist and every `hybrid_fit` joint except
knee), the licence of the weights that make it good is not cleared for commercial use, and the end-to-end
speed gain is small because the person detector and the fit3d stage dominate. It stays as an opt-in evaluation
backend (`--detector rtmpose`). Numbers below are measured; reasons in the last section are labelled as
hypotheses.

## What was built and run

- `src/ergocheck/rtm.py`: YOLOX person boxes -> RTMPose-m halpe26 (256x192, SimCC decode, mmpose affine crop with
  1.25 padding) on onnxruntime CUDA; boxes feed the existing multi-person tracking (`tracking.py`) through
  `pose.py` (`--detector rtmpose`, `rtmpose-2d`; lazy imports, so the CLI runs without onnxruntime).
- Mapping to the 33 MediaPipe landmark ids: the 26 halpe26 keypoints give nose, eyes, ears, shoulders, elbows,
  wrists, hips, knees, ankles, heels and foot_index (= big toe). **Missing:** eye inner/outer, mouth, pinky, index,
  thumb (both sides). Visibility = SimCC score / 0.8, clipped (a crude, untuned calibration). `img_z` is 0.
- RTMPose has no depth, and fit3d needs MediaPipe-style world landmarks. Two modes:
  `rtmpose` = RTMPose image landmarks + MediaPipe heavy run on the same padded box for world landmarks, hands
  and eye/mouth points (needed for `hybrid_fit`); `rtmpose-2d` = no MediaPipe at all, world NaN (2D angles only, and
  no wrist because there are no hand points).
- Detector used: mmpose's YOLOX-m "humanart" end2end ONNX. The Megvii COCO YOLOX (s/m/l/x) was tried first and
  misses the small, bent-over, dark-suited worker (frames with a box on a 80-frame probe of 2193 S3 cam1:
  yolox_s 46, m 57, l 59, x 61, humanart-m 79). Two boxes of different height for one bent person made the tracker
  see two people; I added containment de-duplication (`dedupe_contained`) after looking at tuning clip 909 S1 only.
- Suites, pipelines and metrics are unchanged (`python -m ergocheck.bench`, plus `analysis.py` for gross errors
  and per-camera splits). Pose settings `rtm` / `rtm2d` were added to the bench runner. Nothing was tuned on the held-out
  clips: the only tuning decisions (detector choice, de-duplication, visibility scale) were made on tuning clips.
- Machine: RTX 3070, shared with another job (fc-lifter training; GPU 40% utilised by others during runs) and
  with 3 to 4 parallel benchmark processes on the CPU. Treat all timings as pessimistic for both backends.

## Accuracy (MAE degrees vs Xsens, each pipeline on the frames it scored; MP = MediaPipe)

Same suites as the held-out validation note (tuning = 8 clips; held-out cam1 / cam2 = 8 clips each). MP numbers
reproduce `heldout-validation.md`. Pipelines: `2d` = plausibility + 2D angles, `fit` = plausibility + hybrid_fit.
Because the pipelines score different frames the MAEs are not on matched frames (RTM scores more frames, see
coverage); I did not compute matched-frame intervals, so small differences should not be read as significant.

| Joint | tuning 2d MP / RTM | tuning fit MP / RTM | cam1 2d MP / RTM | cam1 fit MP / RTM | cam2 2d MP / RTM | cam2 fit MP / RTM |
|---|---|---|---|---|---|---|
| Trunk | 8.0 / 9.8 | 5.7 / 7.8 | 14.7 / 11.1 | 11.0 / 11.2 | 8.8 / 6.3 | 6.4 / 8.3 |
| Neck | 24.9 / 23.3 | 16.9 / 20.7 | 30.2 / 23.6 | 23.0 / 24.2 | 20.0 / 23.5 | 24.5 / 21.9 |
| Upper arm | 19.1 / 22.8 | 11.6 / 13.0 | 23.5 / 34.6 | 18.7 / 24.7 | 17.5 / 25.3 | 10.9 / 20.1 |
| Elbow | 21.5 / 21.0 | 12.2 / 17.9 | 22.6 / 25.2 | 12.9 / 23.7 | 20.4 / 25.7 | 18.2 / 27.1 |
| Wrist | 14.6 / 26.2 | 15.1 / 20.8 | 19.1 / 28.7 | 17.3 / 24.6 | 17.1 / 17.3 | 16.3 / 18.5 |
| Knee | 13.1 / 8.9 | 12.2 / 9.0 | 14.9 / 10.6 | 16.0 / 11.1 | 9.4 / 9.0 | 10.9 / 9.5 |

### Coverage (share of GT frames scored) and gross errors (share of scored frame-joints with error > 45 deg)

| Set / pipeline | frames scored MP / RTM | gross >45: trunk | neck | upper arm | elbow | wrist | knee |
|---|---|---|---|---|---|---|---|
| tuning 2d | 78% / 77% | 0.5 / 4.0% | 15.9 / 11.2% | 6.5 / 10.5% | 13.8 / 15.4% | 2.5 / 14.0% | 4.4 / 3.3% |
| tuning fit | 77% / 75% | 0.3 / 0.0% | 2.7 / 9.4% | 2.9 / 2.8% | 0.9 / 3.8% | 2.5 / 9.6% | 4.8 / 3.3% |
| cam1 2d | 70% / 83% | 11.0 / 5.9% | 20.1 / 10.0% | 18.4 / 24.2% | 13.9 / 14.1% | 4.8 / 18.6% | 5.4 / 2.6% |
| cam1 fit | 68% / 79% | 5.6 / 1.6% | 13.4 / 13.8% | 8.6 / 13.7% | 2.7 / 10.9% | 3.9 / 11.8% | 4.9 / 3.2% |
| cam2 2d | 81% / 90% | 0.7 / 0.0% | 9.6 / 8.7% | 5.2 / 13.1% | 14.4 / 19.1% | 2.3 / 7.0% | 3.5 / 1.9% |
| cam2 fit | 76% / 82% | 0.1 / 0.0% | 12.3 / 13.0% | 1.3 / 10.8% | 3.0 / 14.4% | 2.3 / 7.4% | 3.6 / 1.8% |

Per-joint coverage (angle available): knee 26% -> 66% (tuning), 48% -> 79% (cam1), 49% -> 82% (cam2);
upper arm 50% -> 81% (cam1 2d). Wrist falls from 54% -> 31% (tuning 2d) and 37% -> 22% (cam1) because the hand
points only exist where the MediaPipe crop pass found a pose. Full per-joint tables are in
`research_notes/detector-eval/analysis-*.json`.

### REBA (frame level vs engine on GT angles; "full" = the both-sides reference with adjustments)

| Set / pipeline | bias MP / RTM | kappa lin MP / RTM | kappa quad MP / RTM | exact MP / RTM | within 1 MP / RTM | full-ref bias | full-ref kappa lin |
|---|---|---|---|---|---|---|---|
| tuning 2d | -0.49 / -0.47 | 0.40 / 0.37 | 0.44 / 0.44 | 33 / 38% | 76 / 82% | -0.94 / -0.80 | 0.34 / 0.26 |
| tuning fit | -0.08 / +0.17 | 0.39 / 0.33 | 0.46 / 0.42 | 33 / 35% | 75 / 82% | -0.41 / -0.20 | 0.37 / 0.38 |
| cam1 2d | -0.52 / -0.57 | 0.29 / 0.38 | 0.33 / 0.38 | 22 / 25% | 56 / 68% | -1.14 / -1.02 | 0.22 / 0.25 |
| cam1 fit | +0.01 / -0.22 | 0.33 / 0.16 | 0.42 / 0.19 | 22 / 29% | 65 / 62% | -0.64 / -0.67 | 0.34 / 0.16 |
| cam2 2d | -0.97 / -1.00 | 0.42 / 0.45 | 0.50 / 0.57 | 28 / 23% | 63 / 63% | -1.49 / -1.45 | 0.27 / 0.32 |
| cam2 fit | -0.53 / -0.41 | 0.38 / 0.30 | 0.50 / 0.42 | 23 / 20% | 64 / 65% | -0.99 / -0.82 | 0.36 / 0.27 |

REBA agreement is mixed: RTMPose is a little better under `2d` on cam1/cam2 (kappa +0.09 / +0.03 lin) and worse
under `hybrid_fit` (cam1 0.33 -> 0.16). The REBA frame sets differ in size (RTM scores 8 to 18% more frames on
held-out), so these are not matched either.

### 2D-only RTMPose (no MediaPipe at all), tuning suite, `2d` angles

`rtm2d` (world NaN, no hand points): coverage 77%; MAE trunk 9.0, neck 21.7, upper arm 20.7, elbow 21.3, knee 8.9;
wrist unavailable (0%). So the RTMPose 2D keypoints alone are as good as the mixed variant for those joints;
the hybrid variant's extra MediaPipe pass buys world landmarks for `hybrid_fit`, nothing else here. (Held-out not run
for `rtm2d`.)

## Speed (frames/s; one 300-frame 1280x720 slice, 909 S1 cam1 from 20 s; whole pipeline up to landmarks)

| Backend | fps | per-stage (ms/frame, 300 frames) |
|---|---|---|
| MediaPipe default (`ergocheck ergo` pre-scan + single-pose pass, CPU) | 14.1 | not instrumented |
| RTMPose 2D (GPU) | 16.8 | YOLOX-m detector 46, RTMPose 7 per person (250 people-frames of 300), rest decode/track |
| RTMPose + MediaPipe world (GPU + CPU) | 9.2 | detector 53, RTMPose 8, MediaPipe on box 41 |

Over all 24 clips of the accuracy runs (parallel jobs, GPU shared): detector 99 ms/frame, RTMPose 16, MediaPipe on
box 75, whole pose pass 199 ms/frame (5 fps); rtm2d on the tuning clips 56 ms/frame. The post-detector stages
(read from cached landmarks, same load): plausibility + 2D angles about 12 ms/frame; plausibility + `hybrid_fit`
49 to 97 ms/frame, i.e. fit3d is 35 to 85 ms/frame and now costs as much as the detector. The RTMPose network itself
is cheap (about 5 ms batch-1 on an idle 3070, 7 ms here); the 46 ms is the YOLOX-m end2end model plus
CPU resize on a shared machine, which I did not optimise. Conclusion: the GPU does not buy a large speed-up
unless the person detector is replaced by something cheaper or run less than once per frame.

## Why (hypotheses, not measured)

- Upper arm / elbow / wrist worse: halpe26 has no hand points; the wrist angle needs index/pinky and MediaPipe's
  hand landmarks are the only source. RTM's visibility scale (score/0.8) was never calibrated, so the plausibility
  layer and fit3d, whose gates were tuned to MediaPipe's visibility, may weight RTM joints differently.
- `hybrid_fit` is worse for RTM: fit3d's direction terms use MediaPipe world landmarks, which in the hybrid mode come
  from a second, differently cropped pass and can disagree with the RTMPose image points (a mixed observation set).
- The coverage gain is real but small in absolute terms on tuning (77% vs 78%) and sizeable on held-out
  (+13 / +9 points); the 2193 S3 cam1 clip (24% scored for MediaPipe) was not analysed per clip here.

## What fit3d / plausibility would need for the new keypoints

1. A depth source for RTM-only operation: fit3d needs world directions. Options: a 2D-to-3D lifter trained on clean
   data, or fit3d with a depth-prior-free objective (reprojection + joint limits only); currently a missing world
   makes it unconstrained in depth.
2. Calibrate the visibility mapping (isotonic fit of SimCC score to "keypoint within X px of GT" on the tuning set)
   and re-derive the plausibility gates and fit3d `_gate` thresholds from it.
3. Add halpe26 points the engine can use: `head_top`, `neck`, `pelvis` (spine and neck angles without ear/shoulder
   proxies) and both toes; hands need a separate hand model (RTMPose hand5 is body-licence-unclear too) or stay MediaPipe.
4. Per-joint backend choice is an option the data hints at (RTM for knee/trunk 2D, MediaPipe for arms), but a
   blended product is more complexity than evidence here.

## Limits

- Weights used are not shippable (see `detector-licences.md`): body7 halpe26 RTMPose and the Human-Art YOLOX.
  A COCO-only RTMPose + Megvii COCO YOLOX would likely lose accuracy (the COCO YOLOX missed 20 to 40% of bent frames
  at the default threshold) and has no published ONNX.
- No matched-frame statistics or bootstrap intervals; one RTMPose size (m, 256x192; an x/384x288 model was
  downloaded but not evaluated); one detector setting; the 5 held-out clips with unreliable sync are included as before.
- An earlier RTM run without the box de-duplication gave nearly the same tuning numbers (2d trunk 9.8, upper arm 22.8;
  fit trunk 7.9, upper arm 13.1), so the de-duplication did not drive the result.

## Reproduce

```
set ERGOCHECK_RTM_DIR=<dir with the ONNX files>  ERGOCHECK_RTM_DET="yolox_m_8xb8*/**/end2end.onnx"
python -m ergocheck.bench run --suite heldout --pose rtm --pipelines plausibility,plaus_hybrid_fit
python research_notes/detector-eval/analysis.py rtm out.json     # per-camera tables + gross errors
```
Needs `onnxruntime-gpu[cuda,cudnn]` in a separate venv; MediaPipe stays the default and needs none of it.
