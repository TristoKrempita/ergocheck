# REBA error budget (J8)

Question: with `--angles hybrid_fit` the joint-angle MAE is much better than the 2D path, yet frame-level REBA
agreement stays poor (exact 22-38%, linear kappa 0.34-0.48 on the main suites). What drives it, and what is the biggest lever?
Measurement only plus one benchmark tool; **no engine behaviour changed** (see "What I changed" for why).
Engine = default `plaus_hybrid_fit` at `859c03d`; tool = `python -m ergocheck.bench budget` (`bench/budget.py`, test `tests/test_bench_budget.py`).
Raw results: `reba-error-budget/<run>.json` (`*_tol5.json` = trunk upright band 5 deg for both sides).

## Method

- Every scored (non-interpolated) frame: the engine's per-side `compute_reba` inputs are captured as the 3D scorer calls it (angles,
  twist/side-bend/abduction/shoulder-raise adjustments), and a reference REBA is built from the ground truth with the same
  rules as the bench's `reba_full`: both sides, worse side kept, GT trunk twist > 20 deg, GT side-bend > 20 deg, GT abduction > 30 deg
  (and arm elevation > 20), no neck adjustment, no shoulder-raise (the GT cannot supply those two). Frames need GT for both sides.
- **Substitute-one**: the engine's input for one component is replaced by the GT's, REBA recomputed (worse side), agreement with the reference re-measured.
  The gain is that component's share of the disagreement when it is fixed alone.
- **Only-one-wrong** (leave-one-out): GT everywhere except one component. What is left when every *other* error is removed, so it does not suffer from
  errors cancelling each other (they do: see below).
- Suites: tuning = AndyData camera1 `--subset full` (8 clips), heldout camera1 / camera2 (8 clips each), ext2 = COMFI cam0 / cam4 (36 clips each), val = participant 8524
  camera1 / camera2 (3 clips each). Frames are those the engine scored; the "frames scored" row gives the count.
- Check: the recomputed engine REBA equals the pipeline's `reba_final` on 100% of frames in every suite.

frames scored | [6913, 6145, 6857, 40009, 39939, 967, 3255]

## 1. Where the disagreement comes from (linear kappa vs the full reference; engine = baseline)

Substitute one component with the GT value (higher = that component was costing more):

| | tuning cam1 | heldout cam1 | heldout cam2 | ext2 cam0 | ext2 cam4 | val cam1 | val cam2 |
|---|---|---|---|---|---|---|---|
| baseline kappa | 0.40 | 0.35 | 0.41 | 0.48 | 0.34 | 0.21 | 0.12 |
| GT for trunk | 0.60 | 0.51 | 0.50 | 0.65 | 0.52 | 0.28 | 0.31 |
| GT for upper_arm | 0.46 | 0.46 | 0.43 | 0.50 | 0.37 | 0.35 | 0.25 |
| GT for arm abducted | 0.45 | 0.35 | 0.37 | 0.49 | 0.34 | 0.22 | 0.12 |
| GT for wrist | 0.43 | 0.37 | 0.45 | 0.50 | 0.39 | 0.20 | 0.18 |
| GT for legs | 0.37 | 0.40 | 0.48 | 0.57 | 0.49 | 0.32 | 0.26 |
| GT for lower_arm | 0.40 | 0.36 | 0.42 | 0.48 | 0.35 | 0.32 | 0.14 |
| GT for neck | 0.30 | 0.35 | 0.38 | 0.49 | 0.33 | 0.26 | 0.14 |
| GT for trunk twist/side-bend | 0.40 | 0.37 | 0.41 | 0.46 | 0.34 | 0.22 | 0.09 |
| GT for shoulder raised | 0.40 | 0.35 | 0.41 | 0.48 | 0.34 | 0.21 | 0.12 |
| GT for all angles | 0.85 | 0.87 | 0.95 | 0.93 | 0.94 | 0.88 | 0.92 |
| GT for all adjustments | 0.45 | 0.37 | 0.37 | 0.47 | 0.34 | 0.22 | 0.09 |

Only that component is wrong (everything else GT; lower = that component alone costs more):

| | tuning cam1 | heldout cam1 | heldout cam2 | ext2 cam0 | ext2 cam4 | val cam1 | val cam2 |
|---|---|---|---|---|---|---|---|
| baseline kappa | 0.40 | 0.35 | 0.41 | 0.48 | 0.34 | 0.21 | 0.12 |
| only trunk wrong | 0.73 | 0.68 | 0.87 | 0.84 | 0.71 | 0.82 | 0.82 |
| only neck wrong | 0.81 | 0.81 | 0.93 | 0.86 | 0.86 | 0.84 | 0.78 |
| only legs wrong | 0.79 | 0.73 | 0.70 | 0.78 | 0.82 | 0.60 | 0.74 |
| only upper_arm wrong | 0.84 | 0.75 | 0.67 | 0.90 | 0.83 | 0.86 | 0.65 |
| only lower_arm wrong | 0.96 | 0.91 | 0.91 | 0.93 | 0.90 | 0.83 | 0.86 |
| only wrist wrong | 0.80 | 0.83 | 0.83 | 0.87 | 0.86 | 0.67 | 0.76 |
| only trunk twist/side-bend wrong | 0.99 | 0.92 | 0.98 | 0.97 | 0.98 | 0.97 | 0.99 |
| only arm abducted wrong | 0.86 | 0.95 | 0.96 | 0.95 | 0.95 | 0.91 | 0.93 |

Reading it:

- **Trunk is the largest single component on 6 of 7 sets** (tuning 0.40 -> 0.60, heldout 0.35 -> 0.51 / 0.41 -> 0.50, COMFI 0.48 -> 0.65 / 0.34 -> 0.52, val cam2 0.12 -> 0.31). On val cam1 the upper arm (0.35) and legs (0.32) edge it (0.28).
  When *only* the trunk is wrong kappa is 0.68-0.87 (tuning .73, heldout .68/.87).
- No component alone explains it: with the GT for all six angles kappa is 0.85-0.95 everywhere (the remaining gap is adjustments plus the reference's 'unmeasurable' parts), and the single-component gains do not add up
  (the angle errors partly cancel: giving the GT neck lowers kappa on tuning, 0.40 -> 0.30, because the assumed 21 deg neck over-scores and the under-read knee / wrist under-score).
- **Neck**: engine neck is a constant (21 deg, REBA score 2, 'not measured'); it matches the GT neck score in 54-76% of frames, i.e. like always saying 'score 2'. Costs 0.07-0.22 kappa when it is the only error.
- **Legs**: the knee is unmeasured (default 0) in 87-94% of frames of participant 5124 (tuning), where the GT knee is >= 30 deg in up to 67% of frames; legs alone cost 0.18-0.40.
- **Wrist**: the engine wrist matches the GT wrist score in 33-48% of frames (a constant would match 56-69% on AndyData; but the GT wrist is the magnitude of the 3D joint angle, so it is >= 15 deg most of the time, see below).
- **Adjustments** are minor (twist/side-bend <= 0.08 alone, abduction <= 0.14): engine side-bend fires in 3-9% of frames on heldout cam1 / COMFI while the GT has 0.7-1.5%; abduction is under-detected on COMFI (10-11% vs 19%) and tuning (2% vs 5%), over-detected on heldout cam1 (8.5% vs 3.2%). Shoulder-raise never fires (and the GT has none).
  Switching them off changes kappa by -0.04 to +0.03 depending on the set (slightly better on tuning / held cam1, slightly worse on held cam2 / ext2 / val cam2); they are not a lever.

## 2. Reference side: what is a mismatch and what is engine error

| Reference variant (engine unchanged) | tuning / held cam1 / held cam2 / ext cam0 / ext cam4 / val cam1 / val cam2 |
|---|---|
| full reference (the headline above) | .40 / .35 / .41 / .48 / .34 / .21 / .12 |
| no adjustments, worse side | .46 / .36 / .42 / .47 / .34 / .13 / .07 |
| no adjustments, engine's own side | .42 / .32 / .47 / .47 / .34 / .17 / .14 |
| **both engine and reference read with a 5 deg upright band** | **.51 / .42 / .47 / .42 / .26 / .46 / .27** |
| reference only 5 deg band | .44 / .34 / .46 / .45 / .33 / .37 / .22 |
| engine only 5 deg band (reference strict) | .33 / .32 / .34 / .41 / .23 / .22 / .12 |

Full table with exact agreement and bias is in the JSON files.

- **The +-1 deg 'upright' band of the REBA trunk score is a reference problem.** `reba.score_trunk` scores 1 only when |flexion| < 1 deg (the cut-off the platform's Go/TS vectors pin), otherwise 2 up to 20 deg.
  On tuning the GT is below 1 deg in 729 of 6913 frames (11%) and the engine in 769 (11%), but the two sets barely overlap: only 100 frames are upright in both, 667 engine-upright frames are GT 'bent 1-20' and 592 GT-upright frames are scored bent by the engine (it also over-reads the trunk by +3.5 deg on average).
  No camera method can resolve 1 deg, so this boundary is noise for every pipeline. Reading 'upright' as < 5 deg on both sides lifts kappa by +0.06 to +0.25 on 5 of 7 sets (tuning .40 -> .51, heldout .35 -> .42, val cam1 .21 -> .46);
  it hurts COMFI (cam0 .48 -> .42, cam4 .34 -> .26), where the engine trunk under-reads (bias -2 to -12 deg in `second-dataset-eval.md`) and the wider band makes it score 1 where the GT is bent.
  With the 5 deg band the trunk is still the largest single component (tuning .51 -> .73 when GT trunk is substituted), so the band is *not* the whole trunk problem, it is about a third of it.
- **Adjustment rules are not the problem**: dropping the GT's adjustments from the reference moves kappa by -0.08 to +0.06 (it increases on tuning, decreases on val), the engine's twist cut-off (30) vs the reference's 20 is a wash (GT twist fires in 0.1-1.8% of frames).
- **Neck**: the reference uses the real neck while the engine deliberately does not measure it. That is engine error (J7), not a reference mismatch: a user gets a REBA built on an assumed neck. It costs 0.1-0.2 kappa when it is the only error.
- **Wrist (AndyData)** reference is `sqrt(deviation^2 + flexion^2)` of the Xsens joint, REBA scores the flexion/extension (+1 for deviation), so the GT is >= 15 deg in 56-69% of frames and the reference is biased high;
  the engine's 2D wrist cannot reproduce that. A constant wrist of 20 deg would improve tuning (kappa .40 -> .44) and held1 (.347 -> .354) but cost val cam1 (.215 -> .194), so I left it.
- Side choice: the reference takes the worse of the two GT sides, the engine the worse of its two noisy sides; 'engine side' vs 'worse side' references differ by up to 0.07 kappa, no systematic direction.

## 3. Coverage (frames the engine does not score)

| | tuning cam1 | heldout cam1 | heldout cam2 | ext2 cam0 | ext2 cam4 | val cam1 | val cam2 |
|---|---|---|---|---|---|---|---|
| scored_frac | 0.77 | 0.68 | 0.76 | 1.00 | 0.99 | 0.43 | 0.96 |
| gt_reba_mean_scored | 3.65 | 4.18 | 4.70 | 4.31 | 4.31 | 3.69 | 3.62 |
| gt_reba_mean_unscored | 6.30 | 5.30 | 4.13 | 7.88 | 6.50 | 3.56 | 3.41 |
| gt_high_frac_scored | 0.02 | 0.11 | 0.19 | 0.12 | 0.12 | 0.05 | 0.03 |
| gt_high_frac_unscored | 0.46 | 0.19 | 0.04 | 0.87 | 0.55 | 0.00 | 0.00 |
| gt_high_frac_all | 0.12 | 0.13 | 0.16 | 0.12 | 0.12 | 0.02 | 0.03 |
| engine_high_frac_all | 0.01 | 0.04 | 0.04 | 0.06 | 0.04 | 0.01 | 0.01 |
| filled_exact | 0.04 | 0.16 | 0.04 | 0.10 | 0.00 | 0.17 | 0.02 |
| filled_bias | -3.12 | -1.79 | -1.39 | -0.51 | -3.23 | -1.05 | -1.20 |
| all_frames_kappa_lin | 0.31 | 0.25 | 0.40 | 0.48 | 0.34 | 0.12 | 0.13 |


- The engine scores 43-100% of the GT-valid frames. **The frames it misses are the demanding ones**: on tuning the unscored frames have a GT REBA of 6.3 against 3.7 for the scored ones, 46% of them 'high' (>= 8) against 2%; COMFI cam4: 55% (cam0: only a handful of frames are unscored).
  Cause (checked on the worst tuning clip, participant 909 camera1 at 80 s): in deep bends the pose detector returns a body that is upside down in the image (shoulders below hips, 2D trunk angle ~170 deg, constant visibility 0.4)
  while the true trunk is ~75 deg; the plausibility layer marks them and `ergo3d` drops frames with a trunk beyond 110 deg or unmeasured. This is a pose-detection limit, not a scoring one.
- So the kappa above is measured on the easy 80% of frames. Over all GT-valid frames, if the product carries the nearest scored frame forward (the `interpolated` rows), exact agreement on those frames is 0-17% with bias -0.5 to -3.2, and the share of 'high-risk' frames is 1-6% of frames against 12-16% in the GT (on tuning/heldout/COMFI).
  Over all frames kappa is 0.12-0.48 (heldout cam1 .25, tuning .31), lower than the scored-only kappa on tuning, heldout cam1 and val cam1, about equal elsewhere. **The worst REBA failure is the missing and under-scored high-risk frames, not the frame-level kappa**; time-above-threshold in the report is understated.
  On val camera1 only 43% of frames are scored (participant 8524, setup B) and kappa is 0.21.

## What I changed

- **Benchmark tool, no engine change.** `bench/budget.py` + `python -m ergocheck.bench budget` (substitution table, leave-one-out table, reference variants, coverage and the `--upright-tol` resolution-matched reading), with a unit test.
  The existing `bench run` report is unchanged (strict reference); the resolution-matched number is reported next to it in this note, because a +-1 deg band is below what any pipeline can measure.
- **No engine change shipped.** The largest lever, the trunk, is a mixture of (a) the 1 deg band (reference/rule resolution, shared by `reba.py` and pinned by the platform vectors, so not changed), (b) a frontal-view over-read of +4 to +7 deg on tuning (side views +1.3) and
  (c) gross failures in deep bends that are not scored at all. I replayed each candidate engine-side fix on the per-frame tables of all suites (tuned on tuning and val only, then looked at heldout and ext2, none of them touched the engine):

| Candidate (replayed) | tuning | val c1 / c2 | held c1 / c2 | ext c0 / c4 | verdict |
|---|---|---|---|---|---|
| trunk -2 / -4 deg (frontal views), strict band | .40 -> .37 / .35 | not run | not run | not run | worse: errors cancel, REBA bias gets more negative |
| trunk upright band 5 deg in the engine only | .40 -> .33 | .21/.12 -> .22/.12 | .35/.41 -> .32/.34 | .48/.34 -> .41/.23 | worse on strict reference and on COMFI; better only if the reference changes too |
| trunk frontal shift -4 deg with 5 deg band both sides | .51 -> .55 | not run | .42 -> .44 | COMFI trunk bias is negative: would worsen | rejected (calibration tuned on a metric I redefined, wrong sign on COMFI) |
| unmeasured knee default 10 / 20 / 30 deg instead of 0 | .40 / .40 / .33 | | | | no gain, 30 worse |
| constant wrist 20 deg ('not measured') | .40 -> .44 | .215 -> .194 (c1) | .347 -> .354 (c1) | not run | mixed, reference-dependent, not shipped |

  Per the rule that an engine change must not worsen heldout or ext2, none qualifies. Raising the trunk accuracy itself (frontal-view depth, deep-bend detection) needs a better pose / lifting model, which is J6 / pose work, not a scoring tweak.

## Before / after

Nothing in the engine changed, so the engine numbers are the same before and after (kappa linear, strict reference):
tuning 0.40, heldout cam1 0.35 / cam2 0.41, ext2 cam0 0.48 / cam4 0.34, val 0.21 / 0.12; exact 38 / 32 / 20 / 36 / 27 / 27 / 23%.
The only difference is the new, resolution-matched reading (5 deg upright band, both sides): 0.51 / 0.42 / 0.47 / 0.42 / 0.26 / 0.46 / 0.27 (it is not an engine improvement).

## Priorities this suggests

1. Missing high-risk frames: deep-bend detection (upside-down body) and what the report does for unscored frames; do not carry the nearest score over a bend.
2. Trunk accuracy in frontal views (+4 to +7 deg over-read) and at 60-80 deg views, with a model, not a constant.
3. Decide on the platform-wide upright tolerance (the engine, Go and TS) before judging the trunk score at the 1 deg level.
4. Knee measured in only 5-13% of frames for the table-occluded participant; the 'unmeasured = straight' assumption biases legs down by about 0.4 REBA.
