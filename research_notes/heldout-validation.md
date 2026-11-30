# Held-out validation of the 3D engine (J0b)

Question: do the gains of the default `--angles hybrid_fit` path over the image-plane `2d` path hold on people
and camera views the engine was never tuned on? Measurement only, no engine code changed (code `393faf3`).

## Method

- Ground truth: Xsens MVN joint angles of AndyData-lab-onePerson (Zenodo 3254403, CC BY 4.0), converted to
  ergonomic definitions by `bench/xsens_gt.py` (unchanged).
- Pipelines (unchanged): `plausibility` = plausibility layer + 2D angles; `plaus_hybrid_fit` = plausibility layer +
  `hybrid_fit` angles (the default of `ergocheck ergo`). Same pose pass (`default`: 4 people + tracking).
- Tuning suite = `--suite tuning --subset full`: participants 5124 and 909, camera1, 8 windows of 45 s (the clips
  the engine was tuned on). Held-out suite = `--suite heldout`: 4 new participants, 8 trials, one fixed 45 s window
  each (start 30 s), both cameras = 16 clips, 18 000 frames. Windows were fixed before any engine result was seen.
  The two suites are reported separately and never pooled. camera1 and camera2 are reported separately.
- Fetch: `bench fetch --subset heldout` pulls single members out of the remote Zenodo zips by HTTP range
  requests (stdlib). Disk: 348 MB for the 16 videos, 8 label files and 8 trimmed Xsens parquets
  (about 0.8 GB of Xsens CSV streamed in total, 8 x ~100 MB compressed); well under 1.5 GB.
- Time sync: same method as the tuning clips, `view.estimate_offset` (cross-correlate detected shoulder-centre
  height with Xsens shoulder-centre height, 0.04 s grid). Differences: the search range is widened to -30..+40 s
  (a tuning offset, -12.04 s, was already outside the old default of -10..+40) and the whole trial is correlated
  instead of the 45 s window (a first pass on the 45 s windows gave ambiguous peaks, e.g. +36.3 s and -30 s at the
  search edge; the whole-trial pass agrees with the window pass to within 0.3 s on 4 of the 7 camera1 trials that have both, and differs by 1.3 s on 541 S3). The
  command is `bench sync --subset heldout`; offsets are stored in `bench/data/andy_sync.json`, peak quality
  (r, runner-up r2 more than 1 s away, valid frames) in `bench/data/andy_sync_quality.json`. No engine parameter
  was touched.
- Extras on the bench itself: `--suite`, `--camera`, `sync`, camera-aware ids/paths (camera1 keys unchanged),
  and one bug fix: `view._lm_xy` wrote into a read-only array when landmarks were already float64.

## Held-out set

| Participant | Setup | Trials (window 30-75 s) | Cameras |
|---|---|---|---|
| 2193 | B | Seq 3 T1, Seq 5 T1 | 1, 2 |
| 541 | A | Seq 3 T1, Seq 5 T1 | 1, 2 |
| 8410 | A | Seq 1 T1, Seq 2 T1 | 1, 2 |
| 3327 | A | Seq 3 T1, Seq 4 T1 | 1, 2 |

All 1280x720, 25 fps. Only one B-setup participant fits in the budget; participants 2274, 5319, 5521, 5535, 8524
were not used. Camera positions differ per setup; the view-angle strata below come from the GT heading, not from
the camera label. Sizes per video 10-26 MB.

### Sync diagnostics (whole-trial correlation)

camera2 offsets cluster tightly (-3.08 to -3.36 s on 7 of 8 trials; 3327 Seq 4: -1.96 s), a strong sign they are
right. camera1 offsets vary per trial (-5.96 to -14.24 s, like the tuning clips: -0.84 to -12.04 s), and the peaks
are weaker.

| Clip | cam1 offset | r | r - r2 | cam2 offset | r | r - r2 |
|---|---|---|---|---|---|---|
| 2193 S3 | -7.24 | 0.51 | 0.00 | -3.20 | 0.89 | 0.16 |
| 2193 S5 | -5.96 | 0.71 | 0.14 | -3.12 | 0.85 | 0.17 |
| 541 S3 | -9.08 | 0.77 | 0.13 | -3.16 | 0.63 | 0.12 |
| 541 S5 | -14.24 | 0.69 | 0.12 | -3.28 | 0.66 | 0.04 |
| 8410 S1 | -6.84 | 0.60 | 0.10 | -3.08 | 0.77 | 0.15 |
| 8410 S2 | -7.12 | 0.65 | 0.02 | -3.36 | 0.73 | 0.09 |
| 3327 S3 | -10.92 | 0.94 | 0.11 | -3.28 | 0.90 | 0.09 |
| 3327 S4 | -11.76 | 0.92 | 0.06 | -1.96 | 0.82 | 0.03 |

Five of 16 clips fail the rule "r >= 0.6 and r - r2 >= 0.05" (2193 S3 cam1, 8410 S1 cam1, 8410 S2 cam1,
541 S5 cam2, 3327 S4 cam2); I did not drop them from the headline numbers and the sync error of those
clips is unknown. 2193 S3 cam1 (r 0.51, gap 0.00) is the one I consider unreliable; it also has only 24% of frames
scored. The tuning clips' offsets were estimated from 45 s windows with the same method and never validated at
this level, so the tuning numbers carry the same kind of uncertainty. Sensitivity: restricting to the 11 clips that
pass the rule changes the picture little (below).

## Results

All numbers are MAE in degrees vs Xsens, "2d -> hybrid_fit", over frames scored by the respective pipeline (the
bench's own report). Reproduced tuning numbers match the brief (trunk 8.0 -> 5.7, neck 24.9 -> 16.9, upper arm
19.1 -> 11.6, elbow 21.5 -> 12.2).

| Joint | tuning (cam1, 8 clips) | held-out cam1 (8 clips) | held-out cam2 (8 clips) |
|---|---|---|---|
| Trunk flexion | 8.0 -> 5.7 | 14.7 -> 11.0 | 8.8 -> 6.4 |
| Neck flexion | 24.9 -> 16.9 | 30.2 -> 23.0 | 20.0 -> **24.5** |
| Upper-arm elevation | 19.1 -> 11.6 | 23.5 -> 18.7 | 17.5 -> 10.9 |
| Elbow flexion | 21.5 -> 12.2 | 22.6 -> 12.9 | 20.4 -> **18.2** |
| Wrist | 14.6 -> 15.1 | 19.1 -> 17.3 | 17.1 -> 16.3 |
| Knee | 13.1 -> 12.2 | 14.9 -> 16.0 | 9.4 -> 10.9 |

Because each pipeline scores different frames, here is the same on matched frames (both pipelines scored, GT
present), with a 95% clip-level bootstrap interval of the change (hybrid_fit minus 2d, degrees; negative = better):

| Joint | tuning | held-out cam1 | held-out cam2 |
|---|---|---|---|
| Trunk | -2.2 [-5.2, 0.7] | -2.2 [-5.3, 0.9] | -2.0 [-3.2, -0.9] |
| Neck | -7.9 [-15.2, -0.8] | -7.2 [-15.0, -0.6] | **+4.3 [-1.6, 11.0]** |
| Upper arm | -7.0 [-12.9, -3.1] | -3.2 [-13.7, 7.0] | -6.6 [-9.1, -3.5] |
| Elbow | -9.5 [-15.3, -4.6] | -10.6 [-16.1, -5.7] | -0.8 [-11.4, 7.4] |
| Wrist | -1.1 [-2.4, -0.2] | -1.2 [-2.9, 0.0] | +0.1 [-0.3, 0.5] |
| Knee | -0.3 [-1.6, 1.5] | +0.4 [0.0, 0.8] | +1.2 [0.3, 2.4] |

Matched-frame signed bias, 2d -> fit: neck tuning +12.1 -> +0.4, cam1 +5.4 -> -8.8, cam2 -0.9 -> -14.0; elbow
tuning -0.6 -> +0.6, cam1 +9.7 -> -0.6, cam2 +10.3 -> +12.3.

### REBA (frame-level, pipeline vs engine on GT angles; "ref" = both sides + twist/side-bend/abduction)

| Set | pipeline | scored frames | exact | within 1 | bias | level exact | kappa lin | kappa quad | ref bias | ref kappa lin |
|---|---|---|---|---|---|---|---|---|---|---|
| tuning | 2d | 6970 | 33% | 76% | -0.49 | 64% | 0.40 | 0.44 | -0.94 | 0.34 |
| tuning | hybrid_fit | 6913 | 33% | 75% | -0.08 | 62% | 0.39 | 0.46 | -0.41 | 0.37 |
| held-out cam1 | 2d | 6316 | 22% | 56% | -0.52 | 57% | 0.29 | 0.33 | -1.14 | 0.22 |
| held-out cam1 | hybrid_fit | 6145 | 22% | 65% | +0.01 | 58% | 0.33 | 0.42 | -0.64 | 0.34 |
| held-out cam2 | 2d | 7330 | 28% | 63% | -0.97 | 59% | 0.42 | 0.50 | -1.49 | 0.27 |
| held-out cam2 | hybrid_fit | 6857 | 23% | 64% | -0.53 | 56% | 0.38 | 0.50 | -0.99 | 0.36 |

The brief quotes a tuning REBA bias of -1.06 -> -0.30; at this commit I get -0.49 -> -0.08 (reference without
adjustments) and -0.94 -> -0.41 (full reference). I do not know which definition produced -1.06 -> -0.30; the
direction (2d under-scores, hybrid_fit less so) agrees. Kappa is about 0.3 to 0.5 everywhere: REBA action levels
are only moderately reproduced even on the tuning set.

### Coverage (frames scored of 9000 / 8923)

tuning 78% (2d) / 77% (fit); cam1 70% / 68%; cam2 81% / 76%. Per joint the fit scores more upper-arm and elbow
frames than 2d (cam1 upper arm 50% -> 59%, elbow 41% -> 51%); the cam1 clip 2193 S3 is scored on only 24% of its
frames by both pipelines. Full per-joint coverage, per-clip tables and view/visibility strata are in
`heldout-validation/report-*.md`.

### Sensitivity: 11 sync-confident clips only (matched frames, 2d -> fit MAE)

cam1: trunk 10.9 -> 10.0, neck 31.1 -> 21.1, upper arm 20.0 -> 20.5, elbow 19.9 -> 10.4;
cam2: trunk 8.5 -> 6.5, neck 22.2 -> 24.9, upper arm 18.6 -> 10.9, elbow 18.4 -> 21.2.
Same conclusions: dropping the doubtful syncs does not rescue the neck on cam2 or the elbow on cam2.

## Findings

1. The gains largely hold but are smaller and uneven. Trunk (-2 deg on all three sets, significant on cam2) and
   the elbow on cam1 (-10.6, almost identical to tuning) and upper arm on cam2 (-6.6) reproduce. Absolute errors
   on held-out data are clearly worse than on the tuning clips (trunk 11.0 / 6.4 vs 5.7; upper arm 18.7 / 10.9
   vs 11.6), so the tuning-set numbers over-state accuracy for new people, mostly via cam1.
2. Two regressions against the 2D path on cam2: neck (+4.3, interval includes 0, matched bias -14 deg) and elbow
   (no gain, bias stays +12 deg). Scored trunk frames by view bin (0-30 / 30-60 / 60-90 deg): cam1 58% / 11% / 31%, cam2 32% / 52% / 16%, so cam2 is mostly oblique.
3. The neck "gain" on the tuning set is mostly a mean-offset effect, not tracking. Correlation of the fitted neck
   angle with GT is 0.34 (tuning), 0.16 (cam1), 0.35 (cam2), i.e. the neck is hardly measured; 2d's bias
   (+12 on tuning) was larger than the fit's, but on cam2 the sign flips and the fit is the worse one. Do not
   claim neck accuracy yet.
4. Gross failures (|error| > 45 deg) drop for most joints with the fit (elbow 14% -> 2-4%, upper arm 18% -> 9% on
   cam1, neck 20% -> 13% on cam1) but are not gone: neck 12% on cam2 vs 10% for 2d, and the fit introduces new
   failures the 2D path does not have (below).
5. REBA agreement moves from "weak" to "slightly less weak": cam1 kappa 0.29 -> 0.33 (full reference 0.22 -> 0.34),
   cam2 0.42 -> 0.38 (full reference 0.27 -> 0.36). On the simple reference cam2 exact agreement falls 28% -> 23%.
   Bias improves everywhere on the full reference.
6. By view (matched frames, held-out, MAE 2d -> fit; frontal / oblique / side): trunk 9.7 -> 8.0 / 10.1 -> 8.5 /
   4.0 -> 3.7; upper arm 16.9 -> 17.9 / 18.6 -> 12.7 / 18.0 -> 11.7; elbow 17.6 -> 15.9 / 29.4 -> 16.1 /
   16.4 -> 13.7; neck 21.8 -> 22.3 / 23.8 -> 25.9 / 19.0 -> 17.4; wrist unchanged. So the upper arm gets no benefit
   in frontal views (slightly worse) and the neck none in any view; the fit pays off in oblique and side views.

### Concrete frame examples (clip window time; frame index within the 45 s window)

- Upper arm, 3327 S4 cam1 (view 12-18 deg, near frontal), frames 200-500: GT elevation constant at 39-40 deg,
  2d 43-47, hybrid_fit 71-74. A +33 deg offset for 300 frames: with the arm held still in a frontal view the fit
  places the elbow far in front of or away from the shoulder (depth is not observable in a frontal view). Likely cause, not verified: the fitted arm depth is
  unconstrained by the image. Per-clip MAE of this clip went 8 -> 30.
- Elbow, 541 S3 cam2 (view 1-18 deg, frontal), frames 780-810: GT elbow flexion 1-8 deg (arm straight), 2d 3-25,
  hybrid_fit 31-76 deg. Likely cause, not verified: the forearm foreshortens toward the camera and the fit bends the
  straight arm. Elbow MAE for this clip is 20 (2d) vs 20 (fit).
- Upper arm sign flip, 8410 S2 cam2 (view 2-6 deg), frames 39-41: GT +71 deg, 2d +80 to +99, hybrid_fit -64 to
  -84 deg. Likely cause, not verified: front/back ambiguity of a frontal view.
- Trunk, 541 S5 cam1, frames 100-180: GT trunk flexion constant at 71-73 deg (a deep bend) for the whole stretch;
  most frames are not scored at all and the two scored ones read 2d 55 / fit 26 and 55 / 25. The trunk MAE of this
  clip is 24 (2d) and 22 (fit). Likely cause, not verified: a bend toward or away from the camera is foreshortened.
- Neck, 3327 S3 cam1, frame 681: GT -2.5, 2d 23.5, fit 129.3 deg (glitch); 8410 S2 cam1, frames 279-280: GT 45,
  2d 43, fit -39 (sign flip). Neck angle is the least stable output of the fit.

## Top 3 recommended engine fixes (by expected impact; reasoning from the measurements, not tested)

1. Resolve front/back and depth ambiguity in frontal views for the arms. Frontal views (view < 30) are about
   40-45% of the held-out frames and carry most of the new gross errors (upper-arm flips, elbow over-flexion,
   +33 deg constant offsets). Suggested direction (untested): pull the fit's arm depth toward the 2D angle when the view
   is frontal and landmark z does not support the fitted depth, and veto sign flips of the elevation against the 2D angle beyond e.g. 40 deg. Largest REBA contribution
   (upper arm and elbow weigh heavily).
2. Stop reporting the fitted neck as measured, and fix its sign/range. Neck correlation to GT is 0.16-0.35 and the
   error is bias-dominated (cam2 bias -14 deg, one sign-flipped frame run of -39 vs +45). Either calibrate the
   neutral head offset with the same N-pose logic as the GT (the GT neck is N-pose calibrated, position-based
   neck carries a natural forward-head offset of 10-25 deg) or fall back to the 2D neck and flag it "not measured"
   when view is not side-on. Neck is a REBA input with scores 1-2; a wrong bias shifts the table lookups.
3. Trunk in deep bends toward or away from the camera. 541 S5 shows 70 deg GT read as 25 deg; the trunk
   gross-failure rate is 5.6% (cam1) vs 0.1% (cam2). Use the pelvis-to-shoulder vector's foreshortening
   (shoulder width / torso length ratio, already computed by `bench/view.py`) as a flexion cue so a forward-leaning
   torso in a frontal view is not clipped. Secondary: more scored frames (cam1 clip 2193 S3 only 24%).

Also: before trusting the camera1 numbers more, improve the sync (sub-second accuracy needs a better signal than
shoulder height: use the Xsens-derived and detected hand/wrist speed together), and re-run with at least two windows
per trial and the five unused participants (2274, 5319, 5521, 5535, 8524) to tighten the intervals; with 8 clips
per cell most upper-arm and elbow intervals are still wide.

## Reproduce

```
python -m ergocheck.bench fetch --subset heldout        # ~0.8 GB streamed, 348 MB on disk
python -m ergocheck.bench sync  --subset heldout        # whole-trial pose pass, ~45 min
python -m ergocheck.bench run --dataset andy --suite heldout --camera camera1 --pipelines plausibility,plaus_hybrid_fit --name heldout-cam1
python -m ergocheck.bench run --dataset andy --suite heldout --camera camera2 --pipelines plausibility,plaus_hybrid_fit --name heldout-cam2
python -m ergocheck.bench run --dataset andy --suite tuning --subset full --pipelines plausibility,plaus_hybrid_fit --name tuning-full
```

Raw bench reports of the three runs: `research_notes/heldout-validation/report-*.md`. The matched-frame statistics,
bootstrap intervals and frame examples above come from an ad-hoc script over the same per-frame pairs
(`bench.evaluate.build_pairs`), not from a bench command.
