# Second independent validation set: COMFI (J0c)

Question: do the AndyData numbers (tuning + held-out, `heldout-validation.md`, `lifter-v2.md`) hold in a different lab,
with a different camera, different people, different tasks and a different ground-truth system?
Measurement only. **No engine code and no parameter was changed or tuned on this set** (engine = `ca76b26`, bench
changes only). Candidate search and licence checks: `second-dataset-candidates.md`.

## Dataset

COMFI, LAAS-CNRS (Chalabi et al.), Zenodo 17206264 (files in v5, record 18163808), **CC BY 4.0** (verified via the
Zenodo API). 18 participants, 24 tasks, 4 webcams 1280x720 at 40 Hz, Qualisys optical mocap hardware-aligned to the
video (one mocap row per video frame; all 72 videos match the row count exactly). No account or login needed; single
files are read out of the 6-11 GB zips with HTTP range requests (`bench fetch --subset ext2`).

Subset (fixed before any engine result was seen, never swapped): 6 participants (1118, 1602, 2198, 4279, 4612, 4801; one
pair per video archive) x 6 tasks (Lifting, QuickLifting, Picking, Crouching, Squatting, SideOverhead) x 2 cameras
(cam0 and cam4, opposite sides of the room) = 72 clips, first 30 s of each trial (shorter trials: all of it) = 80 304
frames, 2.2 GB on disk. Suite name `--suite ext2`, dataset `comfi`, reported per camera, never pooled with the AndyData
suites.

Run: `python -m ergocheck.bench run --suite ext2 --camera cam0|cam4 --pipelines plausibility,plaus_hybrid_fit,plaus_lifter_fit`
(run as four processes, two per camera, to use the cores; the pose pass is shared and cached; raw outputs in
`second-dataset-eval/`). Pose pass `default` (4 people + tracking, CPU), lifter weights `lifter_v2.npz` (trained on other
AndyData participants, never on COMFI).

## Ground truth and definitional differences (they matter)

Adapter `bench/comfi.py` computes angles from the aligned **joint-centre positions** with the unchanged
`bench/xsens_gt.py` functions, so trunk, upper arm, elbow and knee use exactly the AndyData definitions.

| Quantity | COMFI GT | Difference to AndyData GT |
|---|---|---|
| trunk, upper arm (elevation), elbow, knee | geometric, from COMFI joint centres (shoulder = glenohumeral centre, regressed from markers) | same formulas. COMFI centres come from marker regression, Xsens from its biomechanical model |
| neck | C7 marker -> mean of 4 head-band markers, relative to the trunk axis | AndyData uses the N-pose-calibrated Xsens joint angle (T1C7 + C1Head). COMFI neck is purely geometric, no calibration; it reads about -1 deg at quiet standing |
| wrist | 180 - angle(elbow, wrist, mid of 2nd/5th metacarpal markers): total forearm-hand bend | AndyData: sqrt(deviation^2 + flexion^2) of the Xsens joint. Both are a total bend, but the marker version depends on where the hand markers sit (resting value 10-25 deg) |
| elbow | shoulder-elbow-wrist interior angle, as in `xsens_gt` | see finding 6 (resting offset of unclear origin) |

Sync: the dataset's own alignment is used (offset 0). Independent check (`bench sync --subset ext2`, the same
shoulder-height cross-correlation as the AndyData sync, window +-3 s): all 72 clips give an offset between -0.28 and
-0.04 s, median -0.08 s (about 3 frames), peak correlation r median 0.997, 8 clips below 0.9 (SideOverhead clips, r
0.70-0.94, still the right offset). That is the opposite of the AndyData situation, where offsets of -1 to -14 s had to
be estimated. Not applied; a residual 0.08 s lag only matters in fast motion.

Other differences from AndyData: participants are shirtless / in shorts with reflective markers (a cue the engine has
never seen; no workwear), faces are blurred (hurts ear/head landmarks and therefore the neck), a clean lab with a stool
and a toolbox, 40 fps not 25, lab volunteers (18 people). Different tasks: far more deep trunk flexion and squatting than
the AndyData assembly work.

## Results (MAE vs GT in degrees, per camera; 2d = `plausibility` pipeline, then hybrid_fit, then lifter_fit)

All 72 clips, 40 152 frames per camera. "-" = the pipeline does not measure it (hybrid_fit scores the neck at an
assumed value, by design; those frames are excluded, as in the AndyData runs).

| Joint | cam0 2d | cam0 hybrid_fit | cam0 lifter_fit | cam4 2d | cam4 hybrid_fit | cam4 lifter_fit |
|---|---|---|---|---|---|---|
| Trunk | 13.0 | **7.2** | 8.6 | 12.3 | 13.6 | **11.8** |
| Neck | 18.0 | - | 16.9 | 17.2 | - | 21.9 |
| Upper arm | 23.4 | **9.4** | 9.9 | 16.0 | **10.0** | 12.6 |
| Elbow (finding 6) | 36.9 | 33.8 | 31.1 | 44.5 | 30.3 | 30.6 |
| Wrist | 10.6 | 11.8 | 11.3 | 10.9 | 10.4 | 10.8 |
| Knee | 15.4 | 14.4 | 14.2 | 13.0 | 12.5 | 12.4 |

Gross failures (|error| > 45 deg, % of scored frames):

| Joint | cam0 2d | cam0 hybrid_fit | cam0 lifter_fit | cam4 2d | cam4 hybrid_fit | cam4 lifter_fit |
|---|---|---|---|---|---|---|
| Trunk | 3.2 | 0.0 | 0.0 | 3.6 | 3.5 | 0.6 |
| Neck | 7.9 | - | 0.4 | 5.6 | - | 5.1 |
| Upper arm | 19.9 | 0.6 | 1.7 | 10.9 | 1.5 | 3.7 |
| Elbow | 26.2 | 17.3 | 9.8 | 42.1 | 13.8 | 8.9 |
| Knee | 9.4 | 5.8 | 6.2 | 5.6 | 5.4 | 5.2 |

Signed bias (pred minus GT), correlation r and per-joint scored-frame counts are in `second-dataset-eval/tables.md`.
Key ones: trunk bias -10.2 / -1.7 / -7.4 (cam0) and -10.6 / -12.3 / -11.0 (cam4); trunk r 0.74 -> 0.92 -> 0.93 (cam0),
0.77 -> 0.81 -> 0.90 (cam4); upper arm r 0.73 -> 0.92 (cam0); neck r 0.21 / 0.64 (2d / lifter_fit, cam0), 0.30 / 0.54
(cam4); wrist r 0.00-0.08 for every pipeline.

REBA (frame level, pipeline score vs the engine applied to GT angles; wrist GT from the markers):

| Set | pipeline | frames | exact | within 1 | bias | level exact | kappa lin | kappa quad |
|---|---|---|---|---|---|---|---|---|
| cam0 | 2d | 40123 | 31% | 66% | -0.89 | 57% | 0.36 | 0.47 |
| cam0 | hybrid_fit | 40009 | 35% | 76% | +0.24 | 66% | 0.47 | 0.54 |
| cam0 | lifter_fit | 40018 | 27% | 65% | -0.69 | 56% | 0.42 | 0.55 |
| cam4 | 2d | 39968 | 29% | 66% | -0.99 | 54% | 0.31 | 0.39 |
| cam4 | hybrid_fit | 39939 | 29% | 65% | -0.48 | 56% | 0.34 | 0.43 |
| cam4 | lifter_fit | 39948 | 23% | 63% | -0.83 | 51% | 0.35 | 0.50 |

Coverage (frames with a REBA score): 99-100% for all six, i.e. no coverage problem on this clean set (AndyData
held-out: 68-81%). Joint-level coverage: elbow/wrist/upper arm scored on 69-98% of frames, lowest on cam4 (the back
view: 27.9 k of 40.2 k elbow frames with 2d).

Per task (mean of clip MAEs over both cameras, 2d -> hybrid_fit -> lifter_fit), trunk / upper arm: Lifting
7.4 -> 7.9 -> 8.2 / 13.8 -> 7.8 -> 9.1; QuickLifting 9.0 -> 8.9 -> 9.1 / 26.1 -> 7.0 -> 8.5; Picking
25.0 -> 16.1 -> 13.9 / 25.8 -> 10.1 -> 13.3; Crouching 15.7 -> 11.3 -> 12.2 / 16.2 -> 8.3 -> 13.1; Squatting
14.5 -> 12.9 -> 12.7 / 17.9 -> 13.7 -> 14.5; SideOverhead 4.8 -> 5.5 -> 5.3 / 17.1 -> 10.6 -> 9.7. Full table in
`tables.md`. The big trunk errors are Picking, Crouching and Squatting (deep flexion).

## Comparison with AndyData (hybrid_fit, MAE deg)

| Joint | AndyData tuning (cam1) | AndyData held-out cam1 / cam2 | COMFI cam0 / cam4 |
|---|---|---|---|
| Trunk | 5.7 | 11.0 / 6.4 | 7.2 / 13.6 |
| Upper arm | 11.6 | 18.7 / 10.9 | 9.4 / 10.0 |
| Elbow | 12.2 | 12.9 / 18.2 | 33.8 / 30.3 (finding 6) |
| Knee | 12.2 | 16.0 / 10.9 | 14.4 / 12.5 |
| Wrist | 15.1 | 17.3 / 16.3 | 11.8 / 10.4 (different definition) |
| REBA kappa lin | 0.39 | 0.33 / 0.38 | 0.47 / 0.34 |
| 2d -> fit change, trunk | -2.2 | -2.2 / -2.0 | -5.8 / +1.3 |
| 2d -> fit change, upper arm | -7.0 | -3.2 / -6.6 | -14.0 / -6.0 |

## Findings

1. **The main gain reproduces on a new lab: the upper arm.** hybrid_fit upper-arm MAE 9.4 / 10.0 deg vs 23.4 / 16.0 for
   the 2D path; gross failures 20% -> 0.6% (cam0) and 11% -> 1.5% (cam4). Same direction as AndyData held-out, larger
   on cam0. Not tuned on COMFI; camera, people and GT system are all different.
2. **Trunk: partial.** cam0 7.2 vs 13.0 (2d) is a clear gain, but on cam4 hybrid_fit (13.6) is no better than 2d (12.3)
   and both carry a -11 to -12 deg bias (deep-flexion frames under-read from the back view). AndyData held-out showed the
   same view dependence (cam1 11.0, cam2 6.4): realistic trunk MAE is 7-14 deg depending on view, not the 5.7 of the
   tuning set.
3. **lifter_fit does not beat hybrid_fit here.** It trails on cam0 trunk (8.6 vs 7.2), upper arm (9.9 vs 9.4; 12.6 vs
   10.0 on cam4) and cam0 REBA (kappa 0.42 vs 0.47, exact 27% vs 35%); it wins cam4 trunk (11.8 vs 13.6, r 0.90 vs
   0.81), has fewer gross elbow/trunk failures, and is the only path that measures the neck. On AndyData the lifter-v2
   note found "neck and trunk win, elbow loss, REBA tie"; here the neck is mixed (16.9 vs 2d 18.0 on cam0, 21.9 vs 17.2
   on cam4), so its neck advantage does not clearly transfer. The lifter was trained on other AndyData participants, so
   part of its AndyData result is in-domain benefit; on this independent set it is about at parity with hybrid_fit and
   not ahead on REBA. Keep `hybrid_fit` as the default.
4. **Neck is still not reliably measured.** r 0.21 (2d) / 0.64 (lifter_fit) on cam0, 0.30 / 0.54 on cam4; MAE 17-22 deg;
   lifter_fit bias -15 / -21 deg. COMFI blurs faces (removes the ear/face cue) and the GT neck is uncalibrated, so
   this test is fair but partly handicapped. Do not claim neck accuracy.
5. **Wrist is not measured by any pipeline** (r 0.0-0.08). The MAE of 10-12 deg is the spread of a mostly constant GT.
   Treat wrist as defaulted.
6. **Elbow: do not read the 30-45 deg MAE as an engine regression.** The GT reads about 48 deg of elbow flexion at quiet
   standing with the arms hanging (4279 Lifting, first 30 frames: GT 48.6, 2d 3.2, hybrid_fit 17.9, cam0). Three GT routes
   agree on roughly that value for frame 0 (joint-centre 48.6, marker-based shoulder-elbow-wrist 44, the dataset's own
   IK elbow 41.7). In the frame I looked at (a still, not frame 0) the arms hang almost straight. So either the subjects'
   relaxed elbows really are about 40 deg bent, or the shoulder-centre / acromion geometry inflates it; I cannot decide
   without a calibration pose, and I did not subtract an offset (that would be tuning on the test set). What can be
   said: the offset is nearly constant (bias -30 to -43 for every pipeline), the correlation shows tracking (r 0.88-0.89
   on cam0, 0.64-0.81 on cam4), and the fit reduces gross failures (cam4 42% -> 14% -> 9%). The elbow is excluded from
   the headline conclusions; REBA agreement includes it and is depressed by it for every pipeline.
7. **REBA agreement is moderate and view-dependent**, like AndyData: kappa (linear) 0.31-0.47, level exact 51-66%.
   hybrid_fit is the best on both cameras; bias -0.5 to +0.2 vs -0.9 to -1.0 for 2d. Knee under-read in deep squats
   (bias -11 to -14 deg, 5-9% gross) is the largest remaining lower-body error.

## Verdict

The upper-arm gain of the 3D fit path is real and transfers to an independent lab, camera and mocap system, as does a
smaller trunk gain on the better view. The tuning-set numbers (trunk 5.7, elbow 12) over-state accuracy for new people
and views: expect trunk 7-14, upper arm 9-10, knee 12-14 deg. The learned lifter gives no reliable advantage over
`hybrid_fit` outside AndyData. Neck and wrist remain unmeasured in practice; the elbow comparison is inconclusive
because the GT elbow here has a ~30 deg resting offset of unclear origin.

## Limits

- 6 participants, young volunteers, 2 cameras on opposite sides; no confidence intervals (no clip-level bootstrap
  run); pipeline differences of 1-2 deg are within what I would call noise.
- No workwear, little occlusion; reflective markers on the skin.
- cam0/cam4 are two of the four webcams (0 and 2 face the start pose, 4 and 6 the opposite side).
