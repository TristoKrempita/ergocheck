# Accuracy benchmark: heldout-cam2

- code: `393faf3+dirty`; subset `heldout`; pose `default`; pipelines plausibility, plaus_hybrid_fit
- datasets: andy
- pose seconds (cold, excluded when cached): 0; total wall 646 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## andy:default/plausibility

Clips: 8, frames: 9000, frames scored: 81%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 7330 | 81% | 8.8 | 14.7 | +2.6 | -25.9 | 31.0 | 37% | 68% | 86% | +1.3 | 42% / 41% | 8.8 |
| Neck flexion | 6996 | 78% | 20.0 | 26.7 | -0.2 | -52.4 | 52.1 | 17% | 34% | 50% | +8.4 | 35% / 45% | 19.8 |
| Upper-arm elevation | 4402 | 49% | 17.5 | 25.1 | -1.6 | -50.6 | 47.5 | 20% | 38% | 56% | +8.2 | 53% / 49% | 33.5 |
| Elbow (flexion) | 3411 | 38% | 20.4 | 27.3 | +10.2 | -39.4 | 59.8 | 17% | 34% | 51% | +20.7 | 72% / 87% | 21.5 |
| Wrist deflection | 3301 | 37% | 17.1 | 23.3 | -6.9 | -50.5 | 36.7 | 23% | 39% | 53% | -0.0 | 69% / 42% | 22.3 |
| Knee flexion | 4434 | 49% | 9.4 | 16.6 | -5.1 | -36.0 | 25.9 | 54% | 72% | 83% | -15.5 | 16% / 8% | 12.1 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 7330 | 28% | 63% | 1.36 | -0.97 | 59% | 0.42 | 0.50 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 7330 | 14% | 54% | 1.72 | -1.49 | 43% | 0.27 | 0.41 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 8.0 (1831) | 8.4 (2939) | 5.1 (926) |
| Neck flexion | 17.5 (1831) | 21.5 (2711) | 18.6 (820) |
| Upper-arm elevation | 18.7 (1605) | 16.3 (1097) | 13.6 (424) |
| Elbow (flexion) | 15.2 (1082) | 30.2 (951) | 16.6 (328) |
| Wrist deflection | 16.1 (1035) | 18.8 (930) | 16.9 (324) |
| Knee flexion | 10.3 (1543) | 11.4 (1252) | 5.5 (600) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 8.6 (7291) | 62.3 (39) | - |
| Neck flexion | 20.1 (6806) | 19.4 (39) | 16.9 (151) |
| Upper-arm elevation | 16.8 (3581) | 65.4 (10) | 19.9 (811) |
| Elbow (flexion) | 17.0 (2580) | 34.1 (3) | 31.2 (828) |
| Wrist deflection | 15.6 (1631) | 10.7 (5) | 18.7 (1665) |
| Knee flexion | 8.4 (3363) | 37.6 (3) | 12.3 (1068) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 9000 | 4261 | 675 | 8% | 109 | 7 | 673 | 0.82 | 2.51 | 0% | 1% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_2193_Setup_B_Seq_3_Trial_1.camera2@30+45 | 1125 | 99% | 8.5 | 18.1 | 10.6 | 9.7 |
| Participant_2193_Setup_B_Seq_5_Trial_1.camera2@30+45 | 1125 | 100% | 6.5 | 19.0 | 15.8 | 9.0 |
| Participant_541_Setup_A_Seq_3_Trial_1.camera2@30+45 | 1125 | 86% | 9.7 | 22.5 | 20.1 | 13.7 |
| Participant_541_Setup_A_Seq_5_Trial_1.camera2@30+45 | 1125 | 80% | 5.0 | 11.1 | 38.6 | 16.3 |
| Participant_8410_Setup_A_Seq_1_Trial_1.camera2@30+45 | 1125 | 77% | 12.3 | 18.9 | 32.1 | 13.8 |
| Participant_8410_Setup_A_Seq_2_Trial_1.camera2@30+45 | 1125 | 43% | 10.3 | 23.2 | 19.7 | 12.1 |
| Participant_3327_Setup_A_Seq_3_Trial_1.camera2@30+45 | 1125 | 98% | 7.6 | 15.7 | 12.6 | 5.0 |
| Participant_3327_Setup_A_Seq_4_Trial_1.camera2@30+45 | 1125 | 68% | 13.1 | 17.6 | 11.7 | 5.5 |

## andy:default/plaus_hybrid_fit

Clips: 8, frames: 9000, frames scored: 76%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 6857 | 76% | 6.4 | 8.5 | +2.2 | -14.0 | 18.3 | 53% | 78% | 90% | +1.7 | 45% / 45% | 6.4 |
| Neck flexion | 6552 | 73% | 24.5 | 30.5 | -14.0 | -67.2 | 39.3 | 12% | 24% | 37% | -1.9 | 33% / 21% | 25.2 |
| Upper-arm elevation | 5424 | 60% | 10.9 | 14.7 | +0.5 | -28.3 | 29.3 | 30% | 54% | 76% | -3.6 | 52% / 49% | 20.8 |
| Elbow (flexion) | 4233 | 47% | 18.2 | 22.5 | +11.1 | -27.4 | 49.5 | 18% | 34% | 47% | +7.5 | 68% / 70% | 18.9 |
| Wrist deflection | 4127 | 46% | 16.3 | 22.2 | -5.9 | -47.9 | 36.1 | 23% | 41% | 55% | +5.2 | 69% / 43% | 21.4 |
| Knee flexion | 5020 | 56% | 10.9 | 18.1 | -5.0 | -39.0 | 29.1 | 45% | 65% | 77% | -8.2 | 21% / 13% | 12.4 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6857 | 23% | 64% | 1.37 | -0.53 | 56% | 0.38 | 0.50 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6857 | 17% | 63% | 1.50 | -0.99 | 49% | 0.36 | 0.50 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 5.5 (1827) | 8.0 (2593) | 4.1 (865) |
| Neck flexion | 27.9 (1822) | 25.5 (2440) | 13.2 (718) |
| Upper-arm elevation | 10.5 (1744) | 12.1 (1558) | 10.1 (658) |
| Elbow (flexion) | 21.0 (1144) | 13.9 (1355) | 15.7 (505) |
| Wrist deflection | 15.3 (1123) | 17.3 (1311) | 16.1 (493) |
| Knee flexion | 13.0 (1479) | 11.6 (1595) | 5.2 (806) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 6.4 (6851) | 17.0 (4) | 13.4 (2) |
| Neck flexion | 24.5 (6539) | 9.8 (4) | 16.1 (9) |
| Upper-arm elevation | 11.2 (4507) | 19.8 (3) | 9.4 (914) |
| Elbow (flexion) | 19.0 (3002) | 40.2 (3) | 16.2 (1228) |
| Wrist deflection | 15.5 (1889) | 16.8 (15) | 17.0 (2223) |
| Knee flexion | 9.6 (4031) | 37.7 (4) | 16.2 (985) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 9000 | 4261 | 675 | 8% | 109 | 7 | 673 | 0.60 | 2.85 | 0% | 2% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_2193_Setup_B_Seq_3_Trial_1.camera2@30+45 | 1125 | 88% | 7.8 | 12.5 | 14.4 | 8.8 |
| Participant_2193_Setup_B_Seq_5_Trial_1.camera2@30+45 | 1125 | 75% | 6.0 | 12.6 | 15.3 | 10.8 |
| Participant_541_Setup_A_Seq_3_Trial_1.camera2@30+45 | 1125 | 86% | 9.4 | 11.1 | 13.0 | 13.8 |
| Participant_541_Setup_A_Seq_5_Trial_1.camera2@30+45 | 1125 | 80% | 5.4 | 11.1 | 15.8 | 14.6 |
| Participant_8410_Setup_A_Seq_1_Trial_1.camera2@30+45 | 1125 | 73% | 5.3 | 10.8 | 23.4 | 14.6 |
| Participant_8410_Setup_A_Seq_2_Trial_1.camera2@30+45 | 1125 | 43% | 6.3 | 12.0 | 15.1 | 11.2 |
| Participant_3327_Setup_A_Seq_3_Trial_1.camera2@30+45 | 1125 | 98% | 4.1 | 9.4 | 23.9 | 8.7 |
| Participant_3327_Setup_A_Seq_4_Trial_1.camera2@30+45 | 1125 | 67% | 6.8 | 10.1 | 19.7 | 9.1 |

