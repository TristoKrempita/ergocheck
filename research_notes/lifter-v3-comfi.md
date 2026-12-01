# Lifter v3 on COMFI, and why v3 loses REBA on AndyData held-out cam2 (J6d, negative result)

Follow-up to `lifter-v3.md` (J6c). That note left two things open: (1) the v3 gains were measured on capture set-ups the
real training pairs came from, so "a second validation set from different cameras is the check that matters"; (2) REBA
kappa fell on held-out cam2 (0.47 -> 0.26) together with an 11-point coverage loss, "not diagnosed". J6d does both.
Nothing was trained here: "v3" is the J6c fine-tune (v3ft, seeds 1-3, `scripts/train_lifter3.py`); the weights are not in
the repo, they were exported by J6c (`ERGOCHECK_LIFTER=<weights.npz>`).

Result in one line: **on COMFI, an independent lab with different cameras, v3 is not better than `hybrid_fit` (trunk
worse on cam0 and better on cam4, upper arm similar, elbow worse on both, REBA kappa not better, REBA bias worse), and
the cam2 REBA loss is a coverage collapse plus a consistent negative score bias, not a visibility problem. Do not ship;
`--angles` stays `hybrid_fit`.**

## Setup

- Data: COMFI (`bench/comfi.py`, Qualisys optical mocap GT, CC BY 4.0), `--suite ext2`, cameras cam0 and cam4,
  36 clips / 40 152 frames per camera (6 participants x 6 tasks), pose `default`, plausibility layer on.
- Models (pipelines `plaus_*`): `hybrid_fit` (current default), v2 (`lifter_fit`, v2b weights), v3 (`lifter_fit`, v3ft
  seeds 1-3). Same bench and metrics as `lifter-v2.md`; run at git 859c03d (before the J8 budget tool, which does not touch
  the engine). `hybrid_fit` and v2 are single deterministic runs; v3 is mean +/- sample sd over 3 seeds.
- Command per run: `scripts/run_comfi_lifter.sh <tag> <weights.npz> <cam>` (about 50 min per run). Table:
  `scripts/comfi_table.py` (reproduces the table below from `bench_runs/*/results.json`).

## COMFI results

MAE in deg vs mocap; gross45 = share of frames with |error| > 45 deg (%); REBA kappa = linear kappa against REBA on GT
angles; bias in score points; exact = exact REBA score match (%); coverage = share of frames scored (%).

| camera | model | trunk | upper arm | elbow | knee | gross45 trunk | gross45 UA | gross45 elbow | gross45 knee | REBA kappa | REBA bias | exact % | coverage % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cam0 | hybrid_fit | 7.2 | 9.4 | 33.8 | 14.4 | 0.0 | 0.6 | 17.3 | 5.8 | 0.47 | 0.24 | 35 | 99.6 |
| cam0 | v2 | 8.6 | 9.9 | 31.1 | 14.2 | 0.0 | 1.7 | 9.8 | 6.2 | 0.42 | -0.69 | 27 | 99.7 |
| cam0 | v3 (3 seeds) | 10.4 +/- 0.8 | 11.8 +/- 0.7 | 35.3 +/- 0.4 | 14.5 +/- 0.1 | 0.0 | 1.8 +/- 0.8 | 20.9 +/- 0.7 | 6.6 +/- 0.2 | 0.44 +/- 0.01 | -0.72 +/- 0.04 | 29 +/- 0 | 99.9 |
| cam4 | hybrid_fit | 13.6 | 10.0 | 30.3 | 12.5 | 3.5 | 1.5 | 13.8 | 5.4 | 0.34 | -0.48 | 29 | 99.5 |
| cam4 | v2 | 11.8 | 12.6 | 30.6 | 12.4 | 0.6 | 3.7 | 8.9 | 5.2 | 0.35 | -0.83 | 23 | 99.5 |
| cam4 | v3 (3 seeds) | 11.4 +/- 0.4 | 9.2 +/- 0.1 | 37.4 +/- 0.5 | 12.4 +/- 0.1 | 0.9 +/- 0.2 | 1.5 +/- 0.2 | 23.7 +/- 2.1 | 5.3 +/- 0.0 | 0.32 +/- 0.01 | -0.94 +/- 0.02 | 24 +/- 1 | 99.4 +/- 0.1 |

Reading it (v3 minus `hybrid_fit`, a difference counts when it exceeds the seed sd and 1 deg):

- Trunk: cam0 +3.2 deg worse; cam4 -2.2 deg better (but `hybrid_fit` is itself weak there, 13.6). Not a consistent gain.
- Upper arm: cam0 +2.4 worse; cam4 -0.8 (tie).
- Elbow: +1.5 (cam0, tie-ish) and +7.1 (cam4) worse; gross45 elbow 21-24 % against 14-17 %. v3 does not keep the
  elbow fix it showed on AndyData. Note the elbow level on COMFI is dominated by a systematic offset every model shares
  (elbow bias about -33 to -39 deg in every view stratum of the v3 cam0 run), so the elbow column is a poor absolute
  measure here; the relative ranking is what moved.
- Knee: tie. REBA kappa: tie to slightly worse (0.44 vs 0.47, 0.32 vs 0.34). REBA bias: v3 is 0.9-1.0 point lower than
  `hybrid_fit` on both cameras (-0.72 vs +0.24, -0.94 vs -0.48); exact match 29 vs 35 % and 24 vs 29 %.
- v3 vs v2: v3 is worse than v2 on cam0 for trunk, upper arm and elbow and on cam4 for the elbow, better on cam4 trunk
  and upper arm; kappa +0.02 / -0.03. So the real-pair fine-tune does not help on a lab it did not see.
- Coverage on COMFI is 99.4-99.9 % for everyone: the collapse below does not occur here.

Together with `lifter-v3.md` (the gains exist on set-ups present in the real pairs) this answers the open question:
**the v3 gain does not transfer to unseen cameras.**

## Why held-out cam2 lost REBA (AndyData, not COMFI)

Diagnosis of the J6c held-out cam2 loss, 8 clips, 9 000 frames, `scripts/lifter_cam2_diag.py` (per-frame dump) and
`scripts/lifter_cam2_report.py` (summary); measurement only, nothing tuned.

1. **Coverage collapse on one clip.** Scored share per clip, `hybrid_fit` / v2 / v3 seeds 1-3:
   P3327 Setup A Seq 4: 67.1 / 67.0 / **0.8 / 0.8 / 0.8** %; P541 Seq 3: 85.7 / 85.7 / 71.3 / 69.9 / 70.5 %; P541 Seq 5:
   80.0 / 79.7 / 76.4-76.7 %; P8410 Seq 1: 72.6 / 72.4 / 70.0-70.3 %; the other four clips are within 1 point.
   Overall scored frames: `hybrid_fit` 76.2 %, v2 76.0 %, v3 65.0-65.2 % (all unscored frames have a NaN trunk; every
   frame with a trunk is scored). v3 scores 5 817 frames in common with `hybrid_fit`, drops 997 that `hybrid_fit` scores
   and adds 10.
2. **The dropped frames are the bent-over ones.** Mean GT trunk flexion 59.6 deg and mean GT REBA 5.6 on the dropped
   frames against 26.2 deg and 4.0 on the common ones. These are exactly the high-risk frames, so a coverage loss there
   is not neutral for a risk report.
3. **It is not a visibility problem.** The four torso joints of the frames that v2 scores and v3 drops have mean
   visibility 1.00 (985 frames); the unscored frames overall have visibility 0.21 (v2) and 0.45 (v3). The 2D input is
   fine; v3's lifter output is what the fit cannot use. (The first guess in the J6d task, "torso visibility drops",
   is refuted by this number.)
4. **Mechanism seen in the fit** (`scripts/lifter_fit_probe.py`, P3327 Seq 4): the kinematic fit runs on all 651 bent
   frames for both models, but the median fit cost on bent frames is 25.9 for v2 and **582** for v3 (other frames 21 / 664),
   and a torso is present on 754 frames for v2 (651 bent) against **9 frames (0 bent)** for v3. P541 Seq 3: torso present
   on bent frames 394 (v2) vs 232 (v3), cost 39.6 vs 80.6. P2193 Seq 3 (no collapse): costs 12.7 vs 20.5. So the v3
   lifter's 3D on bent-over frames is inconsistent with the 2D it was given by an order of magnitude, and the fit's
   torso gate discards it. Why the lifter does that (an inverted or "upside-down" trunk past the 105 deg limit of the
   fit, hypothesis behind `lifter_incl_probe.py`; not confirmed, the probe output was not kept) is NOT established.
5. **Coverage is only part of the REBA loss.** On the 5 817 frames all models score, kappa is still `hybrid_fit` 0.42
   against v2 0.26 and v3 0.25-0.28, and the REBA bias is -0.38 (`hybrid_fit`), -0.96 (v2), -1.09 to -1.23 (v3). The
   sub-score biases that carry it: neck -0.22 to -0.27 (v3) vs +0.29, upper arm -0.21 to -0.23 vs -0.03, group A
   (neck/trunk/legs) -0.61 to -0.71 vs +0.20. Angle MAE on those frames is not worse (trunk 4.4-5.1 vs 5.9, neck 14.5-15.1
   vs 19.7), so the angles are on average better while the scores are systematically lower: the lifter under-estimates
   exactly the angle excursions that cross REBA thresholds (trunk bias -2.7 to -3.3 deg vs +1.0, neck -1.1 to -1.4 vs +4.0).
   A mean-regression effect of a lifter trained to minimise squared error, which a threshold-based score punishes.

## Conclusion

- Do not ship v3 and do not change the default: on an independent lab (COMFI) it is not better than `hybrid_fit`, REBA
  is not better and is biased low on both datasets, and on AndyData cam2 it silently drops the bent-over frames of
  some clips.
- The J6c in-distribution gain stays a valid statement for fixed cameras that match the training footage; nothing here
  supports using it on customer phone video.

## Next steps (only if the lifter line is continued)

1. Run `scripts/lifter_incl_probe.py` on P3327 Seq 4 and keep its output: find out whether the v3 trunk on bent frames
   is inverted or just too large. Without that the fix is a guess.
2. A guard, not a tune: when the fit cost of a lifter torso is far above that of its own other frames, fall back to
   `hybrid_fit` for that frame instead of dropping it; evaluate on COMFI cam0/cam4 only after it is fixed on AndyData
   tuning (J6c's rule: no selection on held-out).
3. Add a bias-aware objective (or a calibration of the score thresholds against lifter output) before more data: the
   REBA bias is -0.7 to -1.2 for every lifter variant, v1 to v3, on both datasets.
4. If real pairs are used again, they must include camera positions other than the lab's two, and the evaluation must
   hold out a whole camera set-up; COMFI (pairs would need the Qualisys skeleton) is the natural second source.

## Reproduce

`scripts/run_comfi_lifter.sh` (COMFI runs), `scripts/comfi_table.py` (table), `scripts/lifter_cam2_diag.py` +
`scripts/lifter_cam2_report.py` (cam2 decomposition), `scripts/lifter_fit_probe.py`, `scripts/lifter_incl_probe.py`,
`scripts/lifter_nan_probe.py` (clip-level probes, hard-coded to the P3327 Seq 4 clip). Raw logs, the per-frame
parquet dumps and `bench_runs/` were not committed.
