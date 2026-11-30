# Accuracy benchmark: heldout-cam1

- code: `393faf3+dirty`; subset `heldout`; pose `default`; pipelines plausibility, plaus_hybrid_fit
- datasets: andy
- pose seconds (cold, excluded when cached): 0; total wall 615 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## andy:default/plausibility

Clips: 8, frames: 9000, frames scored: 70%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 6316 | 70% | 14.7 | 25.8 | +2.7 | -47.5 | 53.0 | 44% | 66% | 74% | +11.4 | 37% / 35% | 14.7 |
| Neck flexion | 6274 | 70% | 30.2 | 40.6 | +5.2 | -73.7 | 84.1 | 13% | 23% | 31% | +20.0 | 48% / 53% | 30.1 |
| Upper-arm elevation | 4532 | 50% | 23.5 | 35.7 | -13.5 | -78.3 | 51.3 | 23% | 45% | 59% | -3.2 | 35% / 37% | 34.4 |
| Elbow (flexion) | 3719 | 41% | 22.6 | 30.1 | +9.6 | -46.3 | 65.6 | 13% | 31% | 47% | +34.6 | 56% / 80% | 25.8 |
| Wrist deflection | 3370 | 37% | 19.1 | 26.0 | -2.1 | -52.9 | 48.7 | 22% | 39% | 52% | +15.9 | 61% / 49% | 18.3 |
| Knee flexion | 4309 | 48% | 14.9 | 21.1 | -10.6 | -46.3 | 25.2 | 29% | 51% | 63% | -33.8 | 29% / 21% | 15.6 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6316 | 22% | 56% | 1.46 | -0.52 | 57% | 0.29 | 0.33 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6316 | 26% | 61% | 1.49 | -1.14 | 50% | 0.22 | 0.27 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 13.0 (1723) | 17.9 (331) | 2.9 (916) |
| Neck flexion | 26.5 (1697) | 35.5 (331) | 19.5 (915) |
| Upper-arm elevation | 15.1 (1540) | 34.9 (184) | 20.0 (874) |
| Elbow (flexion) | 19.9 (1152) | 23.2 (155) | 16.3 (833) |
| Wrist deflection | 29.8 (1044) | 11.9 (145) | 9.3 (810) |
| Knee flexion | 18.8 (1175) | 12.9 (205) | 12.0 (204) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 13.9 (6201) | 59.4 (115) | - |
| Neck flexion | 30.2 (6161) | 32.1 (101) | 45.6 (12) |
| Upper-arm elevation | 23.2 (3964) | 35.0 (5) | 25.2 (563) |
| Elbow (flexion) | 20.1 (2832) | 50.2 (5) | 30.4 (882) |
| Wrist deflection | 19.1 (1586) | 27.9 (25) | 18.9 (1759) |
| Knee flexion | 15.4 (3757) | 10.7 (15) | 11.7 (537) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 9000 | 4281 | 675 | 8% | 147 | 5 | 674 | 1.47 | 3.34 | 0% | 2% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_2193_Setup_B_Seq_3_Trial_1@30+45 | 1125 | 24% | 33.4 | 60.0 | 14.3 | 9.4 |
| Participant_2193_Setup_B_Seq_5_Trial_1@30+45 | 1125 | 81% | 3.7 | 19.2 | 17.4 | 24.9 |
| Participant_541_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 55% | 11.0 | 21.1 | 26.5 | 11.9 |
| Participant_541_Setup_A_Seq_5_Trial_1@30+45 | 1125 | 57% | 28.7 | 17.5 | 16.5 | 9.5 |
| Participant_8410_Setup_A_Seq_1_Trial_1@30+45 | 1125 | 85% | 22.4 | 41.0 | 27.2 | 13.2 |
| Participant_8410_Setup_A_Seq_2_Trial_1@30+45 | 1125 | 89% | 13.5 | 14.7 | 35.1 | 10.4 |
| Participant_3327_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 100% | 13.4 | 33.0 | 32.9 | 16.0 |
| Participant_3327_Setup_A_Seq_4_Trial_1@30+45 | 1125 | 70% | 6.6 | 7.6 | 9.6 | 22.2 |

## andy:default/plaus_hybrid_fit

Clips: 8, frames: 9000, frames scored: 68%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 6145 | 68% | 11.0 | 19.5 | +4.9 | -32.1 | 41.9 | 46% | 64% | 83% | +13.9 | 38% / 46% | 11.0 |
| Neck flexion | 6145 | 68% | 23.0 | 30.3 | -8.8 | -65.7 | 48.0 | 18% | 32% | 42% | -4.4 | 49% / 37% | 23.0 |
| Upper-arm elevation | 5288 | 59% | 18.7 | 27.0 | -0.0 | -52.9 | 52.8 | 21% | 45% | 60% | -3.0 | 27% / 36% | 25.6 |
| Elbow (flexion) | 4577 | 51% | 12.9 | 17.9 | -0.9 | -36.0 | 34.1 | 30% | 54% | 69% | +3.2 | 53% / 61% | 17.4 |
| Wrist deflection | 4162 | 46% | 17.3 | 23.6 | -3.3 | -49.1 | 42.6 | 25% | 43% | 55% | +5.2 | 66% / 54% | 18.4 |
| Knee flexion | 4378 | 49% | 16.0 | 21.6 | -11.7 | -47.2 | 23.8 | 27% | 45% | 56% | -25.0 | 31% / 23% | 16.4 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6145 | 22% | 65% | 1.38 | +0.01 | 58% | 0.33 | 0.42 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6145 | 26% | 68% | 1.35 | -0.64 | 57% | 0.34 | 0.41 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 10.8 (1682) | 12.1 (330) | 3.4 (915) |
| Neck flexion | 16.2 (1682) | 28.9 (330) | 20.7 (915) |
| Upper-arm elevation | 21.8 (1610) | 21.0 (302) | 12.3 (912) |
| Elbow (flexion) | 12.1 (1362) | 19.5 (200) | 12.6 (862) |
| Wrist deflection | 25.9 (1208) | 11.8 (183) | 9.8 (840) |
| Knee flexion | 19.1 (1161) | 10.2 (225) | 14.8 (255) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 11.0 (6131) | 12.5 (14) | - |
| Neck flexion | 23.0 (6120) | 26.9 (14) | 25.8 (11) |
| Upper-arm elevation | 18.5 (4849) | 8.4 (5) | 21.9 (434) |
| Elbow (flexion) | 12.3 (3751) | 39.9 (8) | 15.1 (818) |
| Wrist deflection | 16.3 (2334) | 27.0 (33) | 18.5 (1795) |
| Knee flexion | 16.1 (4007) | 10.7 (15) | 14.4 (356) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 9000 | 4281 | 675 | 8% | 147 | 5 | 674 | 1.65 | 2.87 | 1% | 1% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_2193_Setup_B_Seq_3_Trial_1@30+45 | 1125 | 24% | 12.9 | 35.0 | 15.5 | 12.4 |
| Participant_2193_Setup_B_Seq_5_Trial_1@30+45 | 1125 | 81% | 3.0 | 11.5 | 12.1 | 20.6 |
| Participant_541_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 55% | 6.7 | 15.3 | 13.2 | 14.8 |
| Participant_541_Setup_A_Seq_5_Trial_1@30+45 | 1125 | 51% | 22.0 | 14.6 | 15.5 | 11.7 |
| Participant_8410_Setup_A_Seq_1_Trial_1@30+45 | 1125 | 81% | 16.7 | 13.4 | 12.8 | 12.0 |
| Participant_8410_Setup_A_Seq_2_Trial_1@30+45 | 1125 | 85% | 9.1 | 10.0 | 19.7 | 10.7 |
| Participant_3327_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 100% | 9.2 | 26.8 | 11.5 | 18.7 |
| Participant_3327_Setup_A_Seq_4_Trial_1@30+45 | 1125 | 70% | 13.1 | 31.7 | 6.3 | 22.0 |

