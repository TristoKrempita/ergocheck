# Accuracy benchmark: ext2_cam4_b

- code: `ca76b26+dirty`; subset `ext2`; pose `default`; pipelines plaus_lifter_fit
- datasets: comfi
- pose seconds (cold, excluded when cached): 0; total wall 2659 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## comfi:default/plaus_lifter_fit

Clips: 36, frames: 40152, frames scored: 99%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 39948 | 99% | 11.8 | 15.0 | -11.0 | -30.9 | 8.9 | 28% | 50% | 68% | -13.8 | 44% / 25% | 11.8 |
| Neck flexion | 39908 | 99% | 21.9 | 25.5 | -20.8 | -49.8 | 8.2 | 11% | 22% | 34% | -21.0 | 64% / 15% | 21.8 |
| Upper-arm elevation | 36442 | 91% | 12.6 | 18.3 | -6.6 | -40.1 | 27.0 | 38% | 61% | 72% | -0.3 | 32% / 31% | 16.4 |
| Elbow (flexion) | 30859 | 77% | 30.6 | 32.6 | -29.9 | -55.3 | -4.4 | 2% | 5% | 8% | -26.9 | 62% / 88% | 31.2 |
| Wrist deflection | 30127 | 75% | 10.8 | 14.8 | -4.3 | -32.1 | 23.6 | 29% | 56% | 76% | +4.3 | 60% / 35% | 13.7 |
| Knee flexion | 37938 | 94% | 12.4 | 18.9 | -11.0 | -41.2 | 19.2 | 40% | 61% | 74% | -16.9 | 31% / 18% | 18.1 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39948 | 23% | 63% | 1.34 | -0.83 | 51% | 0.35 | 0.50 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 39948 | 19% | 54% | 1.59 | -1.27 | 47% | 0.33 | 0.48 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 13.6 (15146) | 11.6 (5603) | 7.1 (7520) |
| Neck flexion | 25.5 (15146) | 17.7 (5603) | 12.8 (7520) |
| Upper-arm elevation | 14.1 (12790) | 7.8 (5531) | 9.7 (7399) |
| Elbow (flexion) | 32.3 (11565) | 29.1 (4678) | 30.8 (7374) |
| Wrist deflection | 9.2 (11341) | 11.9 (4517) | 11.7 (7262) |
| Knee flexion | 10.8 (13242) | 11.5 (5533) | 4.8 (7499) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 11.8 (39943) | 4.9 (5) | - |
| Neck flexion | 21.9 (39905) | 9.0 (3) | - |
| Upper-arm elevation | 12.4 (35664) | 15.5 (2) | 19.4 (776) |
| Elbow (flexion) | 30.6 (30232) | 33.4 (2) | 29.3 (625) |
| Wrist deflection | 10.4 (27520) | 2.9 (8) | 15.2 (2599) |
| Knee flexion | 12.2 (37406) | 41.2 (5) | 21.7 (527) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 5306 | 2243 | 6% | 175 | 3 | 2243 | 0.10 | 0.82 | 0% | 0% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam4@0+30 | 914 | 100% | 10.4 | 9.3 | 30.4 | 6.4 |
| 1118_QuickLifting.cam4@0+30 | 1200 | 100% | 11.1 | 10.4 | 33.0 | 9.0 |
| 1118_Picking.cam4@0+30 | 1200 | 100% | 26.0 | 14.1 | 35.3 | 21.9 |
| 1118_Crouching.cam4@0+30 | 849 | 98% | 14.1 | 18.8 | 30.6 | 20.5 |
| 1118_Squatting.cam4@0+30 | 1200 | 100% | 13.5 | 37.6 | 24.5 | 17.0 |
| 1118_SideOverhead.cam4@0+30 | 1200 | 100% | 6.7 | 10.1 | 21.0 | 6.1 |
| 1602_Lifting.cam4@0+30 | 1200 | 100% | 11.5 | 11.6 | 35.3 | 8.1 |
| 1602_QuickLifting.cam4@0+30 | 1049 | 100% | 13.7 | 8.6 | 33.5 | 5.0 |
| 1602_Picking.cam4@0+30 | 1200 | 100% | 20.4 | 10.3 | 34.0 | 13.5 |
| 1602_Crouching.cam4@0+30 | 923 | 100% | 14.3 | 18.4 | 30.8 | 14.4 |
| 1602_Squatting.cam4@0+30 | 1200 | 100% | 15.2 | 11.1 | 30.9 | 14.7 |
| 1602_SideOverhead.cam4@0+30 | 1200 | 100% | 4.5 | 12.7 | 41.1 | 4.5 |
| 2198_Lifting.cam4@0+30 | 1200 | 100% | 8.6 | 10.8 | 28.9 | 6.7 |
| 2198_QuickLifting.cam4@0+30 | 1200 | 100% | 12.1 | 10.4 | 30.2 | 11.0 |
| 2198_Picking.cam4@0+30 | 1200 | 100% | 18.0 | 11.7 | 36.6 | 17.8 |
| 2198_Crouching.cam4@0+30 | 852 | 100% | 13.1 | 14.0 | 21.5 | 10.5 |
| 2198_Squatting.cam4@0+30 | 1200 | 100% | 12.3 | 17.9 | 16.2 | 8.8 |
| 2198_SideOverhead.cam4@0+30 | 1200 | 100% | 5.5 | 10.7 | 31.8 | 4.2 |
| 4279_Lifting.cam4@0+30 | 1200 | 100% | 9.2 | 12.2 | 30.9 | 6.1 |
| 4279_QuickLifting.cam4@0+30 | 1200 | 100% | 9.4 | 9.0 | 33.9 | 7.2 |
| 4279_Picking.cam4@0+30 | 1200 | 85% | 12.5 | 11.5 | 41.3 | 36.8 |
| 4279_Crouching.cam4@0+30 | 582 | 100% | 11.8 | 9.8 | 36.8 | 22.8 |
| 4279_Squatting.cam4@0+30 | 1200 | 100% | 15.8 | 6.3 | 21.9 | 24.4 |
| 4279_SideOverhead.cam4@0+30 | 1200 | 100% | 4.4 | 12.0 | 27.2 | 4.4 |
| 4612_Lifting.cam4@0+30 | 1200 | 100% | 10.7 | 8.0 | 35.9 | 7.1 |
| 4612_QuickLifting.cam4@0+30 | 1200 | 100% | 8.6 | 12.4 | 34.8 | 7.5 |
| 4612_Picking.cam4@0+30 | 1200 | 100% | 17.9 | 13.2 | 37.7 | 17.4 |
| 4612_Crouching.cam4@0+30 | 895 | 100% | 12.3 | 23.1 | 31.1 | 16.1 |
| 4612_Squatting.cam4@0+30 | 1200 | 100% | 6.5 | 6.2 | 31.7 | 32.6 |
| 4612_SideOverhead.cam4@0+30 | 1200 | 100% | 7.9 | 12.9 | 28.3 | 7.5 |
| 4801_Lifting.cam4@0+30 | 1047 | 100% | 6.7 | 8.0 | 31.0 | 7.8 |
| 4801_QuickLifting.cam4@0+30 | 979 | 100% | 9.0 | 12.1 | 30.2 | 4.8 |
| 4801_Picking.cam4@0+30 | 1200 | 100% | 17.2 | 10.2 | 27.7 | 11.1 |
| 4801_Crouching.cam4@0+30 | 862 | 100% | 21.7 | 19.6 | 30.4 | 17.2 |
| 4801_Squatting.cam4@0+30 | 1200 | 100% | 12.8 | 19.7 | 20.1 | 26.8 |
| 4801_SideOverhead.cam4@0+30 | 1200 | 100% | 3.2 | 9.5 | 25.2 | 4.0 |

