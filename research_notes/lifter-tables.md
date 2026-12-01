
### MAE (deg), all scored frames

| set | pipeline | trunk | neck | upper_arm | lower_arm | wrist | knee |
|---|---|---|---|---|---|---|---|
| tuning | plaus_hybrid_fit | 5.7 | 16.9 | 11.6 | 12.2 | 15.1 | 12.2 |
| tuning | plausibility | 8.0 | 24.9 | 19.1 | 21.5 | 14.6 | 13.1 |
| tuning | plaus_lifter | 4.7 | 19.5 | 12.5 | 18.3 | 15.3 | 12.2 |
| tuning | plaus_lifter_fit | 4.3 | 17.8 | 11.1 | 18.1 | 15.2 | 12.3 |
| cam1 | plaus_hybrid_fit | 11.0 | 23.0 | 18.7 | 12.9 | 17.3 | 16.0 |
| cam1 | plausibility | 14.7 | 30.2 | 23.5 | 22.6 | 19.1 | 14.9 |
| cam1 | plaus_lifter | 12.8 | 21.8 | 19.2 | 18.0 | 18.0 | 16.1 |
| cam1 | plaus_lifter_fit | 10.1 | 20.9 | 18.7 | 18.3 | 18.0 | 15.9 |
| cam2 | plaus_hybrid_fit | 6.4 | 24.5 | 10.9 | 18.2 | 16.3 | 10.9 |
| cam2 | plausibility | 8.8 | 20.0 | 17.5 | 20.4 | 17.1 | 9.4 |
| cam2 | plaus_lifter | 5.4 | 15.1 | 10.8 | 17.8 | 16.4 | 10.7 |
| cam2 | plaus_lifter_fit | 5.4 | 16.3 | 10.9 | 17.0 | 16.2 | 10.5 |

### Gross error rate (|err| > 45 deg, % of paired frames)

| set | pipeline | trunk | neck | upper_arm | lower_arm | wrist | knee |
|---|---|---|---|---|---|---|---|
| tuning | plaus_hybrid_fit | 0.3 | 2.7 | 2.9 | 0.9 | 2.5 | 4.8 |
| tuning | plausibility | 0.5 | 15.9 | 6.5 | 13.8 | 2.5 | 4.4 |
| tuning | plaus_lifter | 0.3 | 2.3 | 0.3 | 2.1 | 2.4 | 4.6 |
| tuning | plaus_lifter_fit | 0.3 | 1.1 | 0.6 | 2.3 | 2.5 | 5.1 |
| cam1 | plaus_hybrid_fit | 5.6 | 13.4 | 8.6 | 2.7 | 3.9 | 4.9 |
| cam1 | plausibility | 11.0 | 20.1 | 18.4 | 13.9 | 4.8 | 5.4 |
| cam1 | plaus_lifter | 7.1 | 12.5 | 8.6 | 3.7 | 4.6 | 5.3 |
| cam1 | plaus_lifter_fit | 5.5 | 8.6 | 7.4 | 4.2 | 4.8 | 5.2 |
| cam2 | plaus_hybrid_fit | 0.1 | 12.3 | 1.3 | 3.0 | 2.3 | 3.6 |
| cam2 | plausibility | 0.7 | 9.6 | 5.2 | 14.4 | 2.3 | 3.5 |
| cam2 | plaus_lifter | 0.0 | 2.9 | 1.1 | 1.1 | 2.0 | 3.4 |
| cam2 | plaus_lifter_fit | 0.0 | 5.4 | 1.4 | 0.9 | 2.2 | 3.3 |

### Upper arm, frontal view only (view 0-30 deg): MAE / n

| set | pipeline | frontal MAE | n | oblique MAE | side MAE |
|---|---|---|---|---|---|
| tuning | plaus_hybrid_fit | 10.6 | 3176 | 9.1 | 10.4 |
| tuning | plausibility | 15.8 | 2706 | 13.4 | 16.0 |
| tuning | plaus_lifter | 12.2 | 3185 | 8.0 | 12.9 |
| tuning | plaus_lifter_fit | 10.0 | 3175 | 10.8 | 11.4 |
| cam1 | plaus_hybrid_fit | 21.8 | 1610 | 21.0 | 12.3 |
| cam1 | plausibility | 15.1 | 1540 | 34.9 | 20.0 |
| cam1 | plaus_lifter | 24.3 | 1612 | 22.0 | 19.1 |
| cam1 | plaus_lifter_fit | 23.2 | 1609 | 20.5 | 18.8 |
| cam2 | plaus_hybrid_fit | 10.5 | 1744 | 12.1 | 10.1 |
| cam2 | plausibility | 18.7 | 1605 | 16.3 | 13.6 |
| cam2 | plaus_lifter | 8.1 | 1747 | 14.3 | 13.1 |
| cam2 | plaus_lifter_fit | 10.3 | 1743 | 11.9 | 9.3 |

### REBA vs engine on GT angles (frame level)

| set | pipeline | scored | bias | exact % | kappa lin | full-ref bias | full-ref kappa lin |
|---|---|---|---|---|---|---|---|
| tuning | plaus_hybrid_fit | 6913 | -0.08 | 33 | 0.39 | -0.41 | 0.37 |
| tuning | plausibility | 6970 | -0.49 | 33 | 0.40 | -0.94 | 0.34 |
| tuning | plaus_lifter | 6952 | -0.43 | 32 | 0.44 | -0.76 | 0.42 |
| tuning | plaus_lifter_fit | 6902 | -0.35 | 27 | 0.36 | -0.69 | 0.45 |
| cam1 | plaus_hybrid_fit | 6145 | 0.01 | 22 | 0.33 | -0.64 | 0.34 |
| cam1 | plausibility | 6316 | -0.52 | 22 | 0.29 | -1.14 | 0.22 |
| cam1 | plaus_lifter | 6285 | -0.26 | 25 | 0.35 | -0.92 | 0.28 |
| cam1 | plaus_lifter_fit | 6134 | -0.32 | 22 | 0.27 | -0.96 | 0.21 |
| cam2 | plaus_hybrid_fit | 6857 | -0.53 | 23 | 0.38 | -0.99 | 0.36 |
| cam2 | plausibility | 7330 | -0.97 | 28 | 0.42 | -1.49 | 0.27 |
| cam2 | plaus_lifter | 7278 | -1.00 | 21 | 0.36 | -1.45 | 0.30 |
| cam2 | plaus_lifter_fit | 6853 | -0.80 | 26 | 0.37 | -1.26 | 0.30 |

### Coverage (scored frames / frames)

| set | pipeline | scored % |
|---|---|---|
| tuning | plaus_hybrid_fit | 77 |
| tuning | plausibility | 78 |
| tuning | plaus_lifter | 78 |
| tuning | plaus_lifter_fit | 77 |
| cam1 | plaus_hybrid_fit | 68 |
| cam1 | plausibility | 70 |
| cam1 | plaus_lifter | 70 |
| cam1 | plaus_lifter_fit | 68 |
| cam2 | plaus_hybrid_fit | 76 |
| cam2 | plausibility | 81 |
| cam2 | plaus_lifter | 81 |
| cam2 | plaus_lifter_fit | 76 |
