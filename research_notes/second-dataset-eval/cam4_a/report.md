# Accuracy benchmark: ext2_cam4_a

- code: `ca76b26+dirty`; subset `ext2`; pose `default`; pipelines plausibility, plaus_hybrid_fit
- datasets: comfi
- pose seconds (cold, excluded when cached): 0; total wall 3136 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## comfi:default/plausibility

Clips: 36, frames: 40152, frames scored: 100%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 39968 | 100% | 12.3 | 18.3 | -10.6 | -39.9 | 18.8 | 42% | 61% | 71% | -17.9 | 45% / 20% | 12.3 |
| Neck flexion | 39968 | 100% | 17.2 | 22.9 | -6.0 | -49.4 | 37.5 | 22% | 42% | 56% | +0.6 | 64% / 44% | 17.2 |
| Upper-arm elevation | 34174 | 85% | 16.0 | 24.3 | -5.1 | -51.6 | 41.5 | 35% | 55% | 66% | +3.9 | 30% / 29% | 20.0 |
| Elbow (flexion) | 27857 | 69% | 44.5 | 47.6 | -42.9 | -83.6 | -2.1 | 0% | 1% | 2% | -29.4 | 62% / 94% | 39.7 |
| Wrist deflection | 27114 | 68% | 10.9 | 15.0 | -5.9 | -32.9 | 21.0 | 28% | 54% | 75% | +1.9 | 61% / 24% | 14.3 |
| Knee flexion | 37413 | 93% | 13.0 | 19.5 | -11.9 | -42.3 | 18.4 | 32% | 58% | 75% | -18.9 | 31% / 17% | 19.0 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39968 | 29% | 66% | 1.40 | -0.99 | 54% | 0.31 | 0.39 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39968 | 22% | 55% | 1.74 | -1.47 | 48% | 0.26 | 0.34 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 13.4 (15146) | 9.8 (5603) | 6.5 (7520) |
| Neck flexion | 17.2 (15146) | 23.9 (5603) | 11.0 (7520) |
| Upper-arm elevation | 19.3 (12474) | 15.2 (4935) | 14.1 (6106) |
| Elbow (flexion) | 44.7 (10751) | 42.0 (3856) | 46.8 (6090) |
| Wrist deflection | 9.4 (10532) | 11.9 (3682) | 11.8 (5980) |
| Knee flexion | 12.0 (13213) | 11.9 (5514) | 4.4 (7016) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 12.3 (39962) | 12.0 (6) | - |
| Neck flexion | 17.2 (39962) | 14.4 (6) | - |
| Upper-arm elevation | 15.7 (33265) | 15.4 (2) | 25.4 (907) |
| Elbow (flexion) | 44.6 (27326) | 31.0 (2) | 41.4 (529) |
| Wrist deflection | 10.5 (25215) | 2.9 (8) | 16.7 (1891) |
| Knee flexion | 13.0 (36756) | 42.9 (6) | 16.7 (651) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 5306 | 2243 | 6% | 175 | 3 | 2243 | 0.16 | 0.99 | 0% | 1% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam4@0+30 | 914 | 100% | 8.5 | 11.2 | 36.7 | 6.7 |
| 1118_QuickLifting.cam4@0+30 | 1200 | 100% | 5.9 | 26.4 | 43.5 | 12.0 |
| 1118_Picking.cam4@0+30 | 1200 | 100% | 32.6 | 27.1 | 48.6 | 21.2 |
| 1118_Crouching.cam4@0+30 | 849 | 100% | 24.2 | 16.2 | 40.7 | 22.0 |
| 1118_Squatting.cam4@0+30 | 1200 | 100% | 16.5 | 24.4 | 39.7 | 17.8 |
| 1118_SideOverhead.cam4@0+30 | 1200 | 100% | 4.9 | 12.5 | 30.6 | 6.5 |
| 1602_Lifting.cam4@0+30 | 1200 | 100% | 8.6 | 13.7 | 44.7 | 7.0 |
| 1602_QuickLifting.cam4@0+30 | 1049 | 100% | 9.4 | 24.0 | 48.3 | 6.8 |
| 1602_Picking.cam4@0+30 | 1200 | 100% | 27.4 | 25.1 | 43.4 | 18.2 |
| 1602_Crouching.cam4@0+30 | 923 | 100% | 12.3 | 5.5 | 46.5 | 13.5 |
| 1602_Squatting.cam4@0+30 | 1200 | 100% | 9.1 | 7.4 | 39.7 | 14.8 |
| 1602_SideOverhead.cam4@0+30 | 1200 | 100% | 3.8 | 18.1 | 68.9 | 4.9 |
| 2198_Lifting.cam4@0+30 | 1200 | 100% | 6.8 | 11.6 | 35.6 | 7.8 |
| 2198_QuickLifting.cam4@0+30 | 1200 | 100% | 8.8 | 29.1 | 36.9 | 5.9 |
| 2198_Picking.cam4@0+30 | 1200 | 100% | 25.2 | 14.3 | 50.6 | 17.3 |
| 2198_Crouching.cam4@0+30 | 852 | 100% | 12.8 | 6.2 | 33.5 | 10.9 |
| 2198_Squatting.cam4@0+30 | 1200 | 100% | 11.8 | 10.4 | 35.6 | 8.3 |
| 2198_SideOverhead.cam4@0+30 | 1200 | 100% | 4.5 | 13.7 | 54.5 | 3.8 |
| 4279_Lifting.cam4@0+30 | 1200 | 100% | 7.6 | 16.6 | 38.5 | 5.9 |
| 4279_QuickLifting.cam4@0+30 | 1200 | 100% | 8.4 | 27.0 | 46.4 | 8.6 |
| 4279_Picking.cam4@0+30 | 1200 | 85% | 33.4 | 14.0 | 53.4 | 39.3 |
| 4279_Crouching.cam4@0+30 | 582 | 100% | 11.8 | 7.1 | 49.2 | 22.7 |
| 4279_Squatting.cam4@0+30 | 1200 | 100% | 19.4 | 7.7 | 30.9 | 24.3 |
| 4279_SideOverhead.cam4@0+30 | 1200 | 100% | 4.5 | 22.6 | 50.9 | 4.6 |
| 4612_Lifting.cam4@0+30 | 1200 | 100% | 7.8 | 11.2 | 42.2 | 8.0 |
| 4612_QuickLifting.cam4@0+30 | 1200 | 100% | 5.8 | 18.8 | 50.7 | 9.7 |
| 4612_Picking.cam4@0+30 | 1200 | 100% | 22.5 | 11.9 | 49.2 | 19.2 |
| 4612_Crouching.cam4@0+30 | 895 | 100% | 11.0 | 6.2 | 41.6 | 16.2 |
| 4612_Squatting.cam4@0+30 | 1200 | 100% | 10.3 | 2.2 | 33.8 | 32.5 |
| 4612_SideOverhead.cam4@0+30 | 1200 | 100% | 7.5 | 19.5 | 36.9 | 7.6 |
| 4801_Lifting.cam4@0+30 | 1047 | 100% | 6.5 | 8.1 | 43.1 | 9.8 |
| 4801_QuickLifting.cam4@0+30 | 979 | 100% | 6.4 | 28.0 | 48.4 | 9.0 |
| 4801_Picking.cam4@0+30 | 1200 | 100% | 15.3 | 18.0 | 43.3 | 12.5 |
| 4801_Crouching.cam4@0+30 | 862 | 100% | 21.6 | 29.8 | 46.7 | 18.3 |
| 4801_Squatting.cam4@0+30 | 1200 | 100% | 11.9 | 17.2 | 48.0 | 27.9 |
| 4801_SideOverhead.cam4@0+30 | 1200 | 100% | 2.7 | 11.8 | 46.9 | 4.5 |

## comfi:default/plaus_hybrid_fit

Clips: 36, frames: 40152, frames scored: 99%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 39939 | 99% | 13.6 | 18.5 | -12.3 | -39.4 | 14.8 | 29% | 52% | 66% | -16.7 | 44% / 21% | 13.6 |
| Neck flexion | 0 | 0% | - | - | - | - | - | - | - | - | - | - / - | 13.1 |
| Upper-arm elevation | 36503 | 91% | 10.0 | 14.1 | -2.2 | -29.6 | 25.1 | 36% | 65% | 80% | -6.3 | 32% / 31% | 14.0 |
| Elbow (flexion) | 30928 | 77% | 30.3 | 33.5 | -29.0 | -61.7 | 3.6 | 3% | 6% | 12% | -29.7 | 64% / 88% | 31.0 |
| Wrist deflection | 30171 | 75% | 10.4 | 14.6 | -4.0 | -31.5 | 23.5 | 31% | 58% | 78% | +5.4 | 59% / 35% | 13.4 |
| Knee flexion | 37923 | 94% | 12.5 | 19.4 | -11.1 | -42.3 | 20.1 | 40% | 62% | 74% | -17.5 | 31% / 18% | 18.3 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39939 | 29% | 65% | 1.34 | -0.48 | 56% | 0.34 | 0.43 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39939 | 27% | 60% | 1.50 | -0.92 | 54% | 0.34 | 0.43 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 16.4 (15146) | 11.8 (5603) | 6.2 (7520) |
| Neck flexion | - (0) | - (0) | - (0) |
| Upper-arm elevation | 7.4 (12790) | 8.8 (5536) | 10.1 (7450) |
| Elbow (flexion) | 31.9 (11597) | 28.3 (4655) | 29.8 (7425) |
| Wrist deflection | 8.9 (11358) | 10.8 (4511) | 11.4 (7313) |
| Knee flexion | 10.8 (13250) | 11.9 (5536) | 4.9 (7482) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 13.6 (39934) | 15.8 (5) | - |
| Neck flexion | - (0) | - (0) | - |
| Upper-arm elevation | 9.7 (35579) | 17.0 (2) | 22.8 (922) |
| Elbow (flexion) | 30.1 (30245) | 41.0 (2) | 37.0 (681) |
| Wrist deflection | 10.0 (27287) | 3.2 (7) | 14.6 (2877) |
| Knee flexion | 12.4 (37343) | 41.8 (5) | 19.4 (575) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 5306 | 2243 | 6% | 175 | 3 | 2243 | 0.15 | 1.44 | 0% | 1% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam4@0+30 | 914 | 100% | 9.3 | 9.1 | 29.1 | 6.3 |
| 1118_QuickLifting.cam4@0+30 | 1200 | 100% | 8.9 | 7.6 | 28.2 | 8.9 |
| 1118_Picking.cam4@0+30 | 1200 | 100% | 34.4 | 7.1 | 29.4 | 20.5 |
| 1118_Crouching.cam4@0+30 | 849 | 98% | 15.1 | 12.4 | 29.3 | 22.9 |
| 1118_Squatting.cam4@0+30 | 1200 | 100% | 16.8 | 30.7 | 24.3 | 17.1 |
| 1118_SideOverhead.cam4@0+30 | 1200 | 100% | 6.9 | 9.2 | 23.2 | 5.8 |
| 1602_Lifting.cam4@0+30 | 1200 | 100% | 11.0 | 7.5 | 34.6 | 8.6 |
| 1602_QuickLifting.cam4@0+30 | 1049 | 100% | 13.1 | 4.9 | 30.3 | 4.8 |
| 1602_Picking.cam4@0+30 | 1200 | 100% | 30.1 | 6.9 | 31.4 | 13.1 |
| 1602_Crouching.cam4@0+30 | 923 | 100% | 20.5 | 7.9 | 27.6 | 14.7 |
| 1602_Squatting.cam4@0+30 | 1200 | 100% | 15.0 | 9.0 | 28.0 | 14.6 |
| 1602_SideOverhead.cam4@0+30 | 1200 | 100% | 6.7 | 11.1 | 46.5 | 4.6 |
| 2198_Lifting.cam4@0+30 | 1200 | 100% | 8.1 | 6.0 | 25.1 | 6.9 |
| 2198_QuickLifting.cam4@0+30 | 1200 | 100% | 11.7 | 6.5 | 24.1 | 10.9 |
| 2198_Picking.cam4@0+30 | 1200 | 100% | 22.7 | 14.0 | 35.8 | 18.3 |
| 2198_Crouching.cam4@0+30 | 852 | 100% | 18.1 | 9.2 | 20.7 | 11.1 |
| 2198_Squatting.cam4@0+30 | 1200 | 100% | 14.3 | 15.8 | 19.3 | 8.6 |
| 2198_SideOverhead.cam4@0+30 | 1200 | 100% | 5.3 | 17.0 | 31.8 | 5.1 |
| 4279_Lifting.cam4@0+30 | 1200 | 100% | 7.6 | 7.3 | 31.2 | 5.9 |
| 4279_QuickLifting.cam4@0+30 | 1200 | 100% | 8.5 | 8.4 | 30.2 | 6.8 |
| 4279_Picking.cam4@0+30 | 1200 | 83% | 18.9 | 13.1 | 47.3 | 37.5 |
| 4279_Crouching.cam4@0+30 | 582 | 100% | 12.2 | 6.1 | 26.7 | 23.4 |
| 4279_Squatting.cam4@0+30 | 1200 | 100% | 18.2 | 9.1 | 31.9 | 24.9 |
| 4279_SideOverhead.cam4@0+30 | 1200 | 100% | 4.7 | 13.4 | 30.0 | 4.5 |
| 4612_Lifting.cam4@0+30 | 1200 | 100% | 9.3 | 8.0 | 36.8 | 6.7 |
| 4612_QuickLifting.cam4@0+30 | 1200 | 100% | 7.7 | 7.4 | 38.8 | 7.2 |
| 4612_Picking.cam4@0+30 | 1200 | 100% | 29.6 | 6.8 | 31.8 | 16.8 |
| 4612_Crouching.cam4@0+30 | 895 | 100% | 13.4 | 8.2 | 28.4 | 19.1 |
| 4612_Squatting.cam4@0+30 | 1200 | 100% | 14.0 | 8.7 | 30.0 | 32.4 |
| 4612_SideOverhead.cam4@0+30 | 1200 | 100% | 7.2 | 7.6 | 26.8 | 7.6 |
| 4801_Lifting.cam4@0+30 | 1047 | 100% | 5.8 | 6.3 | 29.8 | 8.0 |
| 4801_QuickLifting.cam4@0+30 | 979 | 100% | 7.8 | 5.6 | 29.7 | 5.2 |
| 4801_Picking.cam4@0+30 | 1200 | 100% | 17.8 | 7.1 | 24.8 | 10.7 |
| 4801_Crouching.cam4@0+30 | 862 | 100% | 22.4 | 5.0 | 35.4 | 18.2 |
| 4801_Squatting.cam4@0+30 | 1200 | 100% | 15.9 | 21.3 | 30.8 | 26.6 |
| 4801_SideOverhead.cam4@0+30 | 1200 | 100% | 4.2 | 13.3 | 23.8 | 4.3 |

