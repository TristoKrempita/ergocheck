# Accuracy benchmark: tuning-full

- code: `393faf3+dirty`; subset `full`; pose `default`; pipelines plausibility, plaus_hybrid_fit
- datasets: andy
- pose seconds (cold, excluded when cached): 0; total wall 1178 s

Errors are `pipeline - ground truth` in degrees; MAE/RMSE are over frames where both exist; `coverage` is the share of GT frames the pipeline gave a measured value for. Hand-annotated 2D sets measure image-plane angles only and are labelled as such.

## andy:default/plausibility

Clips: 8, frames: 8923, frames scored: 78%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 6970 | 78% | 8.0 | 11.8 | -2.5 | -25.1 | 20.1 | 51% | 74% | 81% | -4.4 | 32% / 29% | 8.0 |
| Neck flexion | 6970 | 78% | 24.9 | 31.1 | +12.1 | -44.1 | 68.2 | 11% | 21% | 32% | +20.9 | 48% / 71% | 24.9 |
| Upper-arm elevation | 5481 | 61% | 19.1 | 32.5 | -11.0 | -70.8 | 48.9 | 20% | 37% | 54% | +7.5 | 40% / 32% | 21.6 |
| Elbow (flexion) | 4902 | 55% | 21.5 | 29.4 | -0.5 | -58.0 | 57.1 | 21% | 38% | 51% | +32.7 | 60% / 83% | 23.8 |
| Wrist deflection | 4821 | 54% | 14.6 | 20.1 | +2.9 | -36.0 | 41.8 | 22% | 44% | 63% | +12.8 | 43% / 49% | 15.8 |
| Knee flexion | 2344 | 26% | 13.1 | 20.3 | -9.2 | -44.6 | 26.2 | 39% | 57% | 69% | -19.6 | 18% / 8% | 25.3 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6970 | 33% | 76% | 1.03 | -0.49 | 64% | 0.40 | 0.44 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6970 | 24% | 68% | 1.24 | -0.94 | 57% | 0.34 | 0.38 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 11.8 (3289) | 5.8 (566) | 2.7 (2116) |
| Neck flexion | 30.9 (3289) | 21.1 (566) | 16.6 (2116) |
| Upper-arm elevation | 15.8 (2706) | 13.4 (380) | 16.0 (1709) |
| Elbow (flexion) | 18.7 (2499) | 14.0 (316) | 24.4 (1539) |
| Wrist deflection | 15.5 (2481) | 14.8 (316) | 12.3 (1505) |
| Knee flexion | 13.9 (1238) | 16.6 (156) | 5.8 (311) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 8.0 (6931) | 6.7 (39) | - |
| Neck flexion | 24.9 (6931) | 32.8 (39) | - |
| Upper-arm elevation | 18.8 (4933) | 65.8 (14) | 21.3 (534) |
| Elbow (flexion) | 19.3 (4140) | 11.7 (11) | 33.3 (751) |
| Wrist deflection | 13.5 (2879) | 29.9 (23) | 16.0 (1919) |
| Knee flexion | 12.7 (1888) | 12.1 (8) | 14.9 (448) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 8923 | 3413 | 623 | 7% | 133 | 4 | 623 | 1.11 | 3.99 | 0% | 2% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_5124_Setup_B_Seq_1_Trial_1@20+45 | 1125 | 100% | 3.6 | 18.6 | 18.2 | 3.7 |
| Participant_5124_Setup_B_Seq_4_Trial_2@30+45 | 1125 | 97% | 14.3 | 15.1 | 16.0 | 22.4 |
| Participant_909_Setup_A_Seq_1_Trial_1@20+45 | 1125 | 74% | 5.3 | 13.7 | 22.8 | 11.2 |
| Participant_909_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 65% | 5.2 | 7.6 | 31.3 | 13.3 |
| Participant_5124_Setup_B_Seq_1_Trial_1@80+45 | 1125 | 100% | 14.3 | 17.2 | 10.5 | 6.0 |
| Participant_5124_Setup_B_Seq_4_Trial_2@90+45 | 1125 | 94% | 3.4 | 18.7 | 30.9 | 14.6 |
| Participant_909_Setup_A_Seq_1_Trial_1@80+45 | 1048 | 41% | 8.2 | 18.0 | 23.3 | 13.5 |
| Participant_909_Setup_A_Seq_3_Trial_1@90+45 | 1125 | 51% | 7.3 | 66.8 | 35.1 | 15.0 |

## andy:default/plaus_hybrid_fit

Clips: 8, frames: 8923, frames scored: 77%. GT type: 3d.

### Per-joint angle error (pipeline - ground truth, degrees)

| Joint | n | coverage | MAE | RMSE | bias | LoA low | LoA high | <=5 | <=10 | <=15 | peak err (p95) | time above thr. GT / pred | MAE incl. defaults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Trunk flexion | 6913 | 77% | 5.7 | 8.8 | +3.5 | -12.3 | 19.3 | 63% | 84% | 90% | +7.4 | 32% / 38% | 5.7 |
| Neck flexion | 6902 | 77% | 16.9 | 20.9 | +0.4 | -40.5 | 41.4 | 15% | 30% | 50% | +0.9 | 48% / 64% | 16.9 |
| Upper-arm elevation | 6534 | 73% | 11.6 | 17.7 | +0.0 | -34.7 | 34.7 | 31% | 59% | 78% | +4.7 | 36% / 37% | 13.1 |
| Elbow (flexion) | 5953 | 67% | 12.2 | 15.5 | +2.2 | -27.9 | 32.4 | 23% | 48% | 71% | +7.6 | 58% / 59% | 13.5 |
| Wrist deflection | 5838 | 65% | 15.1 | 20.9 | -0.6 | -41.5 | 40.4 | 23% | 43% | 60% | +4.2 | 55% / 60% | 16.4 |
| Knee flexion | 2521 | 28% | 12.2 | 19.7 | -7.1 | -43.1 | 29.0 | 46% | 62% | 73% | -1.4 | 21% / 12% | 24.4 |

Time-above thresholds: Trunk flexion > 20 deg, Neck flexion > 20 deg, Upper-arm elevation > 45 deg, Elbow (flexion) outside 60-100 deg, Wrist deflection > 15 deg, Knee flexion >= 30 deg.

### REBA agreement (frame level, pipeline vs engine applied to GT angles)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6913 | 33% | 75% | 0.99 | -0.08 | 62% | 0.39 | 0.46 |

### REBA agreement vs the full reference (both sides, worse side, with the trunk twist / side-bend / arm-abduction adjustments the ground truth supplies)

| frames | score exact | within +-1 | score MAE | score bias | risk level exact | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|---|---|---|---|
| 6913 | 34% | 74% | 1.02 | -0.41 | 61% | 0.37 | 0.41 |

### MAE (n) by view angle (0 = frontal, 90 = side)

| Joint | frontal (0-30) | oblique (30-60) | side (60-90) |
|---|---|---|---|
| Trunk flexion | 7.2 (3265) | 6.3 (566) | 2.9 (2116) |
| Neck flexion | 16.6 (3265) | 16.7 (561) | 15.2 (2110) |
| Upper-arm elevation | 10.6 (3176) | 9.1 (513) | 10.4 (2028) |
| Elbow (flexion) | 11.3 (2934) | 15.2 (441) | 10.9 (1835) |
| Wrist deflection | 16.3 (2872) | 18.6 (440) | 12.7 (1799) |
| Knee flexion | 11.2 (1308) | 19.2 (172) | 9.8 (393) |

### MAE (n) by landmark visibility

| Joint | clear (>0.8) | occluded (<0.5) | partial (0.5-0.8) |
|---|---|---|---|
| Trunk flexion | 5.7 (6901) | 3.4 (12) | - |
| Neck flexion | 16.9 (6890) | 13.5 (12) | - |
| Upper-arm elevation | 11.2 (6178) | 56.9 (12) | 18.9 (344) |
| Elbow (flexion) | 12.1 (5423) | 20.0 (12) | 12.9 (518) |
| Wrist deflection | 14.6 (4191) | 22.1 (23) | 16.3 (1624) |
| Knee flexion | 11.0 (2064) | 7.2 (8) | 18.3 (449) |

### Glitch metrics (cleaned landmarks, both sides; scored-angle jitter)

| frames | raw glitch frames | glitch frames | glitch rate | events | kin | bone | trunk jerk | elbow jerk | trunk jumps | elbow jumps |
|---|---|---|---|---|---|---|---|---|---|---|
| 8923 | 3413 | 623 | 7% | 133 | 4 | 623 | 0.99 | 3.20 | 0% | 2% |

### Per clip

| clip | frames | scored | trunk MAE | upper arm MAE | elbow MAE | knee MAE |
|---|---|---|---|---|---|---|
| Participant_5124_Setup_B_Seq_1_Trial_1@20+45 | 1125 | 100% | 3.9 | 7.1 | 9.9 | 24.8 |
| Participant_5124_Setup_B_Seq_4_Trial_2@30+45 | 1125 | 97% | 4.9 | 7.5 | 11.4 | 21.1 |
| Participant_909_Setup_A_Seq_1_Trial_1@20+45 | 1125 | 73% | 5.7 | 12.1 | 10.9 | 12.5 |
| Participant_909_Setup_A_Seq_3_Trial_1@30+45 | 1125 | 65% | 3.9 | 9.2 | 11.4 | 7.3 |
| Participant_5124_Setup_B_Seq_1_Trial_1@80+45 | 1125 | 100% | 8.3 | 12.4 | 12.6 | 6.9 |
| Participant_5124_Setup_B_Seq_4_Trial_2@90+45 | 1125 | 94% | 6.2 | 14.4 | 12.5 | 16.9 |
| Participant_909_Setup_A_Seq_1_Trial_1@80+45 | 1048 | 41% | 6.9 | 13.5 | 18.2 | 13.0 |
| Participant_909_Setup_A_Seq_3_Trial_1@90+45 | 1125 | 48% | 6.5 | 25.9 | 16.4 | 15.4 |

