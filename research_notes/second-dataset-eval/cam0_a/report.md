# Accuracy benchmark: ext2_cam0_a

- code: `ca76b26+dirty`; subset `ext2`; pose `default`; pipelines plausibility, plaus_hybrid_fit
- datasets: comfi
- pose seconds (cold, excluded when cached): 0; total wall 2939 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## comfi:default/plausibility

Clips: 36, frames: 40152, frames scored: 100%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 40123 | 100% | 13.0 | 18.9 | -10.2 | -41.4 | 21.1 | 39% | 59% | 68% | -14.4 | 45% / 21% | 13.0 |
| Neck flexion | 40123 | 100% | 18.0 | 24.8 | -5.0 | -52.6 | 42.6 | 21% | 42% | 58% | +2.0 | 63% / 44% | 18.0 |
| Upper-arm elevation | 38481 | 96% | 23.4 | 34.5 | -15.9 | -76.0 | 44.3 | 26% | 43% | 53% | +0.9 | 31% / 27% | 23.6 |
| Elbow (flexion) | 37756 | 94% | 36.9 | 40.2 | -34.3 | -75.4 | 6.8 | 1% | 4% | 8% | -24.6 | 62% / 91% | 35.8 |
| Wrist deflection | 37490 | 93% | 10.6 | 14.0 | -5.0 | -30.7 | 20.8 | 32% | 57% | 75% | +2.6 | 54% / 31% | 11.2 |
| Knee flexion | 37169 | 93% | 15.4 | 25.8 | -14.2 | -56.4 | 28.0 | 41% | 59% | 70% | -33.6 | 27% / 11% | 21.8 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40123 | 31% | 66% | 1.29 | -0.89 | 57% | 0.36 | 0.47 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40123 | 24% | 57% | 1.64 | -1.45 | 50% | 0.32 | 0.43 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 14.6 (9522) | 10.7 (10593) | 11.5 (11985) |
| Neck flexion | 20.4 (9522) | 22.1 (10593) | 14.0 (11985) |
| Upper-arm elevation | 25.6 (9450) | 23.6 (10233) | 19.2 (10825) |
| Elbow (flexion) | 42.0 (9034) | 39.5 (10009) | 30.9 (10774) |
| Wrist deflection | 10.1 (8854) | 11.0 (9924) | 9.3 (10774) |
| Knee flexion | 13.9 (8344) | 12.1 (9583) | 11.5 (11523) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 13.0 (40095) | 38.1 (28) | - |
| Neck flexion | 18.0 (40095) | 58.4 (28) | - |
| Upper-arm elevation | 23.2 (38020) | 60.3 (22) | 39.5 (439) |
| Elbow (flexion) | 36.9 (37200) | 59.3 (18) | 40.6 (538) |
| Wrist deflection | 10.3 (35945) | 8.2 (18) | 16.5 (1527) |
| Knee flexion | 15.0 (36462) | 59.7 (16) | 35.7 (691) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 3048 | 1490 | 4% | 146 | 6 | 1487 | 0.18 | 0.55 | 0% | 0% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam0@0+30 | 914 | 100% | 7.6 | 15.5 | 35.5 | 5.3 |
| 1118_QuickLifting.cam0@0+30 | 1200 | 100% | 11.2 | 22.3 | 40.1 | 2.5 |
| 1118_Picking.cam0@0+30 | 1200 | 100% | 29.3 | 44.8 | 29.1 | 20.6 |
| 1118_Crouching.cam0@0+30 | 849 | 100% | 22.1 | 25.6 | 36.1 | 17.6 |
| 1118_Squatting.cam0@0+30 | 1200 | 100% | 15.0 | 15.7 | 36.3 | 18.1 |
| 1118_SideOverhead.cam0@0+30 | 1200 | 100% | 5.2 | 17.5 | 43.1 | 4.9 |
| 1602_Lifting.cam0@0+30 | 1200 | 100% | 9.8 | 18.6 | 39.2 | 8.1 |
| 1602_QuickLifting.cam0@0+30 | 1049 | 100% | 12.3 | 20.8 | 38.5 | 3.1 |
| 1602_Picking.cam0@0+30 | 1200 | 100% | 21.9 | 24.4 | 41.7 | 24.9 |
| 1602_Crouching.cam0@0+30 | 923 | 100% | 17.3 | 21.7 | 43.7 | 28.0 |
| 1602_Squatting.cam0@0+30 | 1200 | 100% | 17.8 | 61.7 | 29.7 | 32.8 |
| 1602_SideOverhead.cam0@0+30 | 1200 | 100% | 4.9 | 18.5 | 28.6 | 3.0 |
| 2198_Lifting.cam0@0+30 | 1200 | 100% | 5.9 | 13.4 | 34.4 | 7.5 |
| 2198_QuickLifting.cam0@0+30 | 1200 | 100% | 11.1 | 29.8 | 36.8 | 10.3 |
| 2198_Picking.cam0@0+30 | 1200 | 100% | 21.4 | 15.1 | 50.5 | 22.6 |
| 2198_Crouching.cam0@0+30 | 852 | 100% | 12.7 | 11.2 | 35.9 | 26.2 |
| 2198_Squatting.cam0@0+30 | 1200 | 100% | 13.4 | 10.1 | 35.5 | 21.5 |
| 2198_SideOverhead.cam0@0+30 | 1200 | 100% | 2.8 | 16.0 | 33.0 | 5.4 |
| 4279_Lifting.cam0@0+30 | 1200 | 100% | 6.6 | 20.5 | 36.4 | 6.5 |
| 4279_QuickLifting.cam0@0+30 | 1200 | 100% | 8.7 | 30.3 | 37.8 | 10.4 |
| 4279_Picking.cam0@0+30 | 1200 | 98% | 32.6 | 47.0 | 50.3 | 30.3 |
| 4279_Crouching.cam0@0+30 | 582 | 100% | 10.8 | 13.7 | 52.0 | 20.7 |
| 4279_Squatting.cam0@0+30 | 1200 | 100% | 29.2 | 39.7 | 14.7 | 42.8 |
| 4279_SideOverhead.cam0@0+30 | 1200 | 100% | 5.9 | 22.7 | 26.5 | 4.6 |
| 4612_Lifting.cam0@0+30 | 1200 | 100% | 6.7 | 14.5 | 44.5 | 5.8 |
| 4612_QuickLifting.cam0@0+30 | 1200 | 100% | 6.3 | 30.3 | 40.6 | 13.4 |
| 4612_Picking.cam0@0+30 | 1200 | 100% | 23.0 | 39.9 | 45.0 | 19.0 |
| 4612_Crouching.cam0@0+30 | 895 | 100% | 11.8 | 31.6 | 36.3 | 28.8 |
| 4612_Squatting.cam0@0+30 | 1200 | 100% | 9.8 | 4.6 | 17.7 | 25.4 |
| 4612_SideOverhead.cam0@0+30 | 1200 | 100% | 6.1 | 16.0 | 49.9 | 6.1 |
| 4801_Lifting.cam0@0+30 | 1047 | 100% | 6.1 | 10.3 | 35.0 | 6.9 |
| 4801_QuickLifting.cam0@0+30 | 979 | 100% | 13.2 | 26.0 | 36.0 | 8.3 |
| 4801_Picking.cam0@0+30 | 1200 | 100% | 15.8 | 28.6 | 41.3 | 14.2 |
| 4801_Crouching.cam0@0+30 | 862 | 100% | 20.1 | 20.0 | 41.0 | 45.2 |
| 4801_Squatting.cam0@0+30 | 1200 | 100% | 10.1 | 13.2 | 38.8 | 25.6 |
| 4801_SideOverhead.cam0@0+30 | 1200 | 100% | 5.0 | 16.6 | 25.9 | 4.0 |

## comfi:default/plaus_hybrid_fit

Clips: 36, frames: 40152, frames scored: 100%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 40009 | 100% | 7.2 | 9.4 | -1.7 | -19.8 | 16.4 | 45% | 73% | 90% | -4.0 | 44% / 43% | 7.2 |
| Neck flexion | 0 | 0% | - | - | - | - | - | - | - | - | - | - / - | 13.1 |
| Upper-arm elevation | 39871 | 99% | 9.4 | 13.0 | +4.6 | -19.3 | 28.5 | 40% | 65% | 79% | +10.2 | 33% / 41% | 9.5 |
| Elbow (flexion) | 39334 | 98% | 33.8 | 36.4 | -33.6 | -60.7 | -6.5 | 1% | 4% | 8% | -33.7 | 63% / 88% | 33.5 |
| Wrist deflection | 39085 | 97% | 11.8 | 16.0 | -4.3 | -34.5 | 26.0 | 28% | 53% | 71% | +3.6 | 59% / 36% | 12.2 |
| Knee flexion | 37315 | 93% | 14.4 | 22.8 | -13.2 | -49.7 | 23.3 | 37% | 59% | 70% | -27.9 | 29% / 15% | 20.8 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40009 | 35% | 76% | 0.99 | +0.24 | 66% | 0.47 | 0.54 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40009 | 36% | 73% | 1.03 | -0.24 | 64% | 0.48 | 0.57 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 8.0 (9522) | 7.5 (10593) | 6.8 (11985) |
| Neck flexion | - (0) | - (0) | - (0) |
| Upper-arm elevation | 8.1 (9502) | 8.0 (10561) | 10.5 (11906) |
| Elbow (flexion) | 36.3 (9191) | 37.0 (10388) | 27.5 (11872) |
| Wrist deflection | 10.8 (9024) | 11.5 (10306) | 11.5 (11872) |
| Knee flexion | 16.4 (8453) | 11.2 (9553) | 9.7 (11726) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 7.2 (39988) | 3.5 (21) | - |
| Neck flexion | - (0) | - (0) | - |
| Upper-arm elevation | 9.4 (39662) | 33.0 (20) | 15.5 (189) |
| Elbow (flexion) | 33.7 (39031) | 56.3 (18) | 40.2 (285) |
| Wrist deflection | 11.6 (37728) | 10.9 (18) | 17.7 (1339) |
| Knee flexion | 14.0 (36769) | 51.8 (11) | 39.7 (535) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 3048 | 1490 | 4% | 146 | 6 | 1487 | 0.11 | 1.13 | 0% | 1% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam0@0+30 | 914 | 100% | 8.5 | 9.9 | 29.8 | 7.2 |
| 1118_QuickLifting.cam0@0+30 | 1200 | 100% | 8.4 | 9.6 | 36.6 | 10.4 |
| 1118_Picking.cam0@0+30 | 1200 | 100% | 6.8 | 9.5 | 39.2 | 18.3 |
| 1118_Crouching.cam0@0+30 | 849 | 100% | 6.0 | 10.1 | 29.7 | 17.8 |
| 1118_Squatting.cam0@0+30 | 1200 | 100% | 16.8 | 12.5 | 22.4 | 20.4 |
| 1118_SideOverhead.cam0@0+30 | 1200 | 100% | 4.9 | 7.5 | 29.7 | 5.6 |
| 1602_Lifting.cam0@0+30 | 1200 | 100% | 8.6 | 8.2 | 35.8 | 7.6 |
| 1602_QuickLifting.cam0@0+30 | 1049 | 100% | 6.3 | 8.2 | 38.3 | 8.4 |
| 1602_Picking.cam0@0+30 | 1200 | 100% | 9.4 | 7.7 | 41.0 | 24.4 |
| 1602_Crouching.cam0@0+30 | 923 | 100% | 5.1 | 4.5 | 36.5 | 21.9 |
| 1602_Squatting.cam0@0+30 | 1200 | 100% | 4.2 | 14.3 | 32.7 | 17.9 |
| 1602_SideOverhead.cam0@0+30 | 1200 | 100% | 5.3 | 14.6 | 26.7 | 3.6 |
| 2198_Lifting.cam0@0+30 | 1200 | 100% | 6.2 | 6.7 | 24.2 | 7.6 |
| 2198_QuickLifting.cam0@0+30 | 1200 | 100% | 8.2 | 7.1 | 32.2 | 12.1 |
| 2198_Picking.cam0@0+30 | 1200 | 100% | 7.4 | 14.0 | 46.6 | 20.0 |
| 2198_Crouching.cam0@0+30 | 852 | 100% | 4.1 | 6.8 | 23.6 | 24.8 |
| 2198_Squatting.cam0@0+30 | 1200 | 100% | 11.3 | 12.8 | 25.8 | 22.5 |
| 2198_SideOverhead.cam0@0+30 | 1200 | 100% | 5.7 | 7.6 | 18.6 | 5.7 |
| 4279_Lifting.cam0@0+30 | 1200 | 100% | 6.0 | 9.7 | 29.8 | 7.0 |
| 4279_QuickLifting.cam0@0+30 | 1200 | 100% | 8.6 | 7.8 | 36.0 | 8.4 |
| 4279_Picking.cam0@0+30 | 1200 | 88% | 5.9 | 21.3 | 47.2 | 23.2 |
| 4279_Crouching.cam0@0+30 | 582 | 100% | 7.8 | 6.3 | 41.4 | 23.1 |
| 4279_Squatting.cam0@0+30 | 1200 | 100% | 8.0 | 7.1 | 36.3 | 23.8 |
| 4279_SideOverhead.cam0@0+30 | 1200 | 100% | 4.5 | 9.1 | 22.2 | 4.4 |
| 4612_Lifting.cam0@0+30 | 1200 | 100% | 8.1 | 7.9 | 36.4 | 8.7 |
| 4612_QuickLifting.cam0@0+30 | 1200 | 100% | 9.5 | 4.7 | 43.1 | 9.8 |
| 4612_Picking.cam0@0+30 | 1200 | 100% | 5.1 | 8.5 | 45.3 | 19.3 |
| 4612_Crouching.cam0@0+30 | 895 | 100% | 6.3 | 12.1 | 37.7 | 28.2 |
| 4612_Squatting.cam0@0+30 | 1200 | 100% | 5.8 | 7.9 | 45.6 | 26.0 |
| 4612_SideOverhead.cam0@0+30 | 1200 | 100% | 6.6 | 7.7 | 39.7 | 6.8 |
| 4801_Lifting.cam0@0+30 | 1047 | 100% | 5.8 | 7.1 | 31.3 | 7.7 |
| 4801_QuickLifting.cam0@0+30 | 979 | 100% | 7.6 | 6.9 | 38.3 | 9.8 |
| 4801_Picking.cam0@0+30 | 1200 | 100% | 5.1 | 5.8 | 38.0 | 11.1 |
| 4801_Crouching.cam0@0+30 | 862 | 100% | 4.8 | 11.5 | 37.6 | 40.6 |
| 4801_Squatting.cam0@0+30 | 1200 | 100% | 14.3 | 15.0 | 26.2 | 26.2 |
| 4801_SideOverhead.cam0@0+30 | 1200 | 100% | 3.9 | 9.0 | 20.3 | 4.3 |

