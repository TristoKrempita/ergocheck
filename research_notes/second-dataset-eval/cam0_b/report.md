# Accuracy benchmark: ext2_cam0_b

- code: `ca76b26+dirty`; subset `ext2`; pose `default`; pipelines plaus_lifter_fit
- datasets: comfi
- pose seconds (cold, excluded when cached): 0; total wall 2731 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## comfi:default/plaus_lifter_fit

Clips: 36, frames: 40152, frames scored: 100%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 40018 | 100% | 8.6 | 11.1 | -7.4 | -23.7 | 8.8 | 39% | 68% | 82% | -9.2 | 45% / 30% | 8.6 |
| Neck flexion | 40018 | 100% | 16.9 | 19.6 | -14.6 | -40.4 | 11.3 | 13% | 28% | 45% | -13.6 | 64% / 24% | 16.9 |
| Upper-arm elevation | 39833 | 99% | 9.9 | 14.1 | -1.0 | -28.6 | 26.6 | 34% | 68% | 83% | +4.7 | 33% / 38% | 10.0 |
| Elbow (flexion) | 39298 | 98% | 31.1 | 33.4 | -30.1 | -58.5 | -1.6 | 3% | 6% | 11% | -26.6 | 64% / 87% | 30.8 |
| Wrist deflection | 39044 | 97% | 11.3 | 15.3 | -3.9 | -32.9 | 25.1 | 30% | 55% | 74% | +2.0 | 56% / 38% | 11.6 |
| Knee flexion | 37305 | 93% | 14.2 | 23.2 | -12.9 | -50.6 | 24.7 | 43% | 60% | 70% | -27.5 | 29% / 15% | 20.5 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40018 | 27% | 65% | 1.24 | -0.69 | 56% | 0.42 | 0.55 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 40018 | 21% | 55% | 1.50 | -1.17 | 50% | 0.38 | 0.53 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 8.2 (9522) | 7.8 (10593) | 8.7 (11985) |
| Neck flexion | 19.0 (9522) | 17.0 (10593) | 13.2 (11985) |
| Upper-arm elevation | 8.2 (9502) | 10.4 (10564) | 10.0 (11882) |
| Elbow (flexion) | 34.7 (9190) | 31.2 (10392) | 28.6 (11848) |
| Wrist deflection | 10.1 (9024) | 10.8 (10304) | 11.3 (11848) |
| Knee flexion | 15.3 (8441) | 11.2 (9561) | 9.6 (11703) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 8.6 (39997) | 4.0 (21) | - |
| Neck flexion | 16.9 (39997) | 30.1 (21) | - |
| Upper-arm elevation | 9.8 (39579) | 38.4 (21) | 17.3 (233) |
| Elbow (flexion) | 31.0 (38961) | 52.2 (19) | 39.8 (318) |
| Wrist deflection | 11.1 (37719) | 11.6 (19) | 16.4 (1306) |
| Knee flexion | 13.8 (36727) | 52.6 (11) | 37.6 (567) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 40152 | 3048 | 1490 | 4% | 146 | 6 | 1487 | 0.09 | 0.85 | 0% | 0% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| 1118_Lifting.cam0@0+30 | 914 | 100% | 8.2 | 8.3 | 32.8 | 5.6 |
| 1118_QuickLifting.cam0@0+30 | 1200 | 100% | 6.7 | 5.9 | 31.8 | 11.0 |
| 1118_Picking.cam0@0+30 | 1200 | 100% | 10.5 | 10.0 | 32.6 | 18.5 |
| 1118_Crouching.cam0@0+30 | 849 | 100% | 14.6 | 7.3 | 32.3 | 17.3 |
| 1118_Squatting.cam0@0+30 | 1200 | 100% | 16.8 | 23.4 | 17.6 | 19.3 |
| 1118_SideOverhead.cam0@0+30 | 1200 | 100% | 6.7 | 7.0 | 32.4 | 5.1 |
| 1602_Lifting.cam0@0+30 | 1200 | 100% | 9.1 | 8.3 | 37.3 | 7.4 |
| 1602_QuickLifting.cam0@0+30 | 1049 | 100% | 7.2 | 6.6 | 35.1 | 7.8 |
| 1602_Picking.cam0@0+30 | 1200 | 100% | 12.1 | 9.8 | 41.2 | 23.6 |
| 1602_Crouching.cam0@0+30 | 923 | 100% | 10.9 | 8.6 | 35.5 | 21.2 |
| 1602_Squatting.cam0@0+30 | 1200 | 100% | 11.2 | 6.7 | 10.8 | 19.6 |
| 1602_SideOverhead.cam0@0+30 | 1200 | 100% | 4.9 | 12.6 | 20.2 | 3.3 |
| 2198_Lifting.cam0@0+30 | 1200 | 100% | 6.2 | 6.8 | 28.7 | 7.4 |
| 2198_QuickLifting.cam0@0+30 | 1200 | 100% | 8.3 | 6.3 | 27.7 | 12.2 |
| 2198_Picking.cam0@0+30 | 1200 | 100% | 7.7 | 23.3 | 44.3 | 20.6 |
| 2198_Crouching.cam0@0+30 | 852 | 100% | 6.9 | 7.3 | 25.8 | 25.1 |
| 2198_Squatting.cam0@0+30 | 1200 | 100% | 15.1 | 16.5 | 21.6 | 22.0 |
| 2198_SideOverhead.cam0@0+30 | 1200 | 100% | 3.8 | 6.0 | 18.5 | 5.2 |
| 4279_Lifting.cam0@0+30 | 1200 | 100% | 6.4 | 10.6 | 32.6 | 6.6 |
| 4279_QuickLifting.cam0@0+30 | 1200 | 100% | 7.7 | 6.8 | 33.7 | 8.7 |
| 4279_Picking.cam0@0+30 | 1200 | 89% | 6.0 | 24.1 | 44.1 | 22.3 |
| 4279_Crouching.cam0@0+30 | 582 | 100% | 9.6 | 8.4 | 43.4 | 22.1 |
| 4279_Squatting.cam0@0+30 | 1200 | 100% | 11.1 | 5.1 | 33.5 | 24.2 |
| 4279_SideOverhead.cam0@0+30 | 1200 | 100% | 6.1 | 8.5 | 22.8 | 4.1 |
| 4612_Lifting.cam0@0+30 | 1200 | 100% | 7.1 | 9.1 | 37.4 | 6.3 |
| 4612_QuickLifting.cam0@0+30 | 1200 | 100% | 6.0 | 7.2 | 34.3 | 8.8 |
| 4612_Picking.cam0@0+30 | 1200 | 100% | 5.0 | 13.8 | 42.4 | 17.4 |
| 4612_Crouching.cam0@0+30 | 895 | 100% | 8.6 | 10.5 | 33.6 | 27.8 |
| 4612_Squatting.cam0@0+30 | 1200 | 100% | 8.0 | 4.2 | 37.6 | 28.4 |
| 4612_SideOverhead.cam0@0+30 | 1200 | 100% | 5.6 | 7.4 | 36.9 | 6.4 |
| 4801_Lifting.cam0@0+30 | 1047 | 100% | 5.0 | 5.8 | 31.2 | 7.4 |
| 4801_QuickLifting.cam0@0+30 | 979 | 100% | 9.8 | 6.2 | 30.0 | 9.4 |
| 4801_Picking.cam0@0+30 | 1200 | 100% | 14.0 | 7.6 | 33.3 | 10.6 |
| 4801_Crouching.cam0@0+30 | 862 | 100% | 8.6 | 11.0 | 33.9 | 39.9 |
| 4801_Squatting.cam0@0+30 | 1200 | 100% | 14.5 | 19.2 | 22.0 | 28.6 |
| 4801_SideOverhead.cam0@0+30 | 1200 | 100% | 3.9 | 7.3 | 20.5 | 4.4 |

