# Phase 7, C v2: the final C on the official validation and test days

Generated 2026-12-06 00:45. Pre-registered 2026-12-05 23:00:51 (model sha256 1e7decbee7cd..., commit aa72a56, untracked files present).

- **A**: the analytical error-state Kalman filter (Phase 3).
- **B**: A with 10 noise constants learned through the filter (Phase 4 beta).
- **C beta**: B with a context GRU (Phase 5 beta; trained without validation).
- **C final**: B with Phase 5 v2's c1 GRU (32 units) at step 50, chosen on validation days; the final C. Run once here; A, B and C beta are their stored Phase 7 runs.

J is relative to the named reference (1 = equal, lower is better). The rule: J more than 1% better and better on at least 75% of the days.

## Test days (held out; run once: 2012-11-04, 2012-11-16, 2013-04-05)



### Mode: gps

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.21 | 5.09 | 2.85 | 1.72 | 0.93 | 0.996 | 0 | 12 | all pass |
| B: learned constants | 2.19 | 5.21 | 2.82 | 1.71 | 1.01 | 0.997 | 0 | 12 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.31 | 5.09 | 2.81 | 1.70 | 1.12 | 0.997 | 14 | 12 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.25 | 5.05 | 2.79 | 1.70 | 1.05 | 0.997 | 7 | 12 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9918 | 0.9918 | - | 2/3 | fail | -0.9% | +2.2% |
| C beta vs A | 1.0079 | 1.0079 | - | 2/3 | fail | +4.4% | -0.1% |
| C final vs A | 0.9901 | 0.9901 | - | 2/3 | fail | +1.6% | -0.9% |
| C final vs B | 0.9983 | 0.9983 | - | 2/3 | fail | +2.5% | -3.1% |
| C final vs C beta | 0.9826 | 0.9826 | - | 3/3 | pass | -2.7% | -0.8% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-11-04 | 1.55 | 1.63 | 1.78 | 1.76 | 1.0451 | 1.1154 | 1.0993 | 1.0518 | 0.9856 |
| 2012-11-16 | 2.02 | 1.99 | 2.00 | 1.97 | 0.9778 | 0.9894 | 0.9737 | 0.9958 | 0.9841 |
| 2013-04-05 | 3.33 | 3.15 | 3.10 | 3.11 | 0.9677 | 0.9397 | 0.9378 | 0.9694 | 0.9979 |

### Mode: outages

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.41 | 5.53 | 3.10 | 1.75 | 1.03 | 0.996 | 0 | 12 | all pass |
| B: learned constants | 2.40 | 5.36 | 3.02 | 1.73 | 1.07 | 0.997 | 0 | 12 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.47 | 5.42 | 3.08 | 1.74 | 1.25 | 0.995 | 14 | 12 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.43 | 5.39 | 3.05 | 1.74 | 1.17 | 0.997 | 14 | 12 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9773 | 0.9915 | 0.9631 | 2/3 | fail | -0.4% | -3.1% |
| C beta vs A | 0.9976 | 1.0110 | 0.9842 | 2/3 | fail | +2.4% | -1.9% |
| C final vs A | 0.9829 | 0.9979 | 0.9679 | 2/3 | fail | +0.6% | -2.4% |
| C final vs B | 1.0056 | 1.0064 | 1.0049 | 1/3 | fail | +1.0% | +0.7% |
| C final vs C beta | 0.9852 | 0.9870 | 0.9834 | 3/3 | pass | -1.7% | -0.5% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-11-04 | 1.91 | 1.99 | 2.24 | 2.13 | 1.0134 | 1.0902 | 1.0555 | 1.0414 | 0.9686 |
| 2012-11-16 | 1.88 | 1.91 | 1.95 | 1.91 | 0.9753 | 0.9883 | 0.9767 | 1.0004 | 0.9899 |
| 2013-04-05 | 3.70 | 3.56 | 3.61 | 3.58 | 0.9529 | 0.9560 | 0.9508 | 0.9976 | 0.9947 |

### No-GPS dead-reckoning band on the test days (D1: normalised RMS 0.7-1.5)

| method | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| A: analytical ESKF | 0.288 | no | 0.53 | 2.09 |
| B: learned constants | 0.283 | no | 0.46 | 2.09 |
| C beta: context GRU (Phase 5 beta) | 0.287 | no | 0.47 | 2.10 |
| C final: c1 step 50 (Phase 5 v2) | 0.285 | no | 0.47 | 2.10 |

## Official validation days (2 days; never used for fitting or selection by any method)

A, B and the beta C stored one summary row per day, so J here is per day and the last column is the mean over the two days.

### Mode: gps

| day | method | median m | p95 m | RMSE m | NEES | cov95 | checks | J vs A | J vs B |
|---|---|---|---|---|---|---|---|---|---|
| 2013-01-10 | A: analytical ESKF | 1.94 | 5.05 | 2.75 | 1.18 | 1.000 | all pass | 1.0000 | 1.0146 |
| 2013-01-10 | B: learned constants | 1.96 | 4.82 | 2.68 | 1.06 | 1.000 | all pass | 0.9862 | 1.0000 |
| 2013-01-10 | C beta: context GRU (Phase 5 beta) | 2.24 | 5.02 | 2.81 | 1.24 | 1.000 | all pass | 1.0682 | 1.0819 |
| 2013-01-10 | C final: c1 step 50 (Phase 5 v2) | 2.12 | 4.86 | 2.75 | 1.17 | 1.000 | all pass | 1.0345 | 1.0483 |
| 2013-02-23 | A: analytical ESKF | 2.99 | 5.57 | 3.35 | 1.58 | 0.989 | all pass | 1.0000 | 0.9871 |
| 2013-02-23 | B: learned constants | 3.03 | 5.53 | 3.40 | 1.81 | 0.984 | all pass | 1.0131 | 1.0000 |
| 2013-02-23 | C beta: context GRU (Phase 5 beta) | 3.06 | 5.41 | 3.42 | 1.98 | 0.975 | all pass | 1.0211 | 1.0079 |
| 2013-02-23 | C final: c1 step 50 (Phase 5 v2) | 3.06 | 5.41 | 3.40 | 1.91 | 0.977 | all pass | 1.0169 | 1.0037 |

Mean J vs A over the two days: A 1.0000, B 0.9996, C beta 1.0447, C final 1.0257

### Mode: outages

| day | method | median m | p95 m | RMSE m | NEES | cov95 | checks | J vs A | J vs B |
|---|---|---|---|---|---|---|---|---|---|
| 2013-01-10 | A: analytical ESKF | 1.48 | 3.65 | 2.03 | 0.93 | 1.000 | all pass | 1.0000 | 1.0728 |
| 2013-01-10 | B: learned constants | 1.43 | 3.37 | 1.90 | 0.77 | 1.000 | all pass | 0.9347 | 1.0000 |
| 2013-01-10 | C beta: context GRU (Phase 5 beta) | 1.44 | 3.63 | 2.03 | 0.91 | 1.000 | all pass | 0.9399 | 1.0021 |
| 2013-01-10 | C final: c1 step 50 (Phase 5 v2) | 1.41 | 3.53 | 1.97 | 0.84 | 1.000 | all pass | 0.9361 | 1.0000 |
| 2013-02-23 | A: analytical ESKF | 2.75 | 5.45 | 3.25 | 1.37 | 0.992 | all pass | 1.0000 | 0.9886 |
| 2013-02-23 | B: learned constants | 2.86 | 5.47 | 3.26 | 1.57 | 0.991 | all pass | 1.0119 | 1.0000 |
| 2013-02-23 | C beta: context GRU (Phase 5 beta) | 2.93 | 5.45 | 3.28 | 1.73 | 0.990 | all pass | 1.0226 | 1.0104 |
| 2013-02-23 | C final: c1 step 50 (Phase 5 v2) | 2.88 | 5.45 | 3.27 | 1.67 | 0.991 | all pass | 1.0149 | 1.0029 |

Mean J vs A over the two days: A 1.0000, B 0.9733, C beta 0.9813, C final 0.9755

## C final's 14 training days (training vs held-out)

The days c1 was fitted on (B and C beta were fitted on 9 of the 22 training days; A was tuned on the training split). Compare with the held-out sections.

### Mode: gps

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.93 | 6.05 | 3.51 | 1.45 | 1.93 | 0.953 | 0 | 14 | all pass |
| B: learned constants | 2.72 | 5.70 | 3.28 | 1.43 | 1.70 | 0.971 | 0 | 15 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.57 | 5.56 | 3.16 | 1.43 | 1.62 | 0.976 | 0 | 15 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.62 | 5.62 | 3.20 | 1.43 | 1.68 | 0.972 | 0 | 15 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9288 | 0.9288 | - | 13/14 | pass | -7.3% | -5.8% |
| C beta vs A | 0.8871 | 0.8871 | - | 13/14 | pass | -12.1% | -8.0% |
| C final vs A | 0.9016 | 0.9016 | - | 13/14 | pass | -10.5% | -7.0% |
| C final vs B | 0.9707 | 0.9707 | - | 13/14 | pass | -3.5% | -1.3% |
| C final vs C beta | 1.0163 | 1.0163 | - | 3/14 | fail | +1.8% | +1.1% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-01-08 | 3.56 | 3.40 | 3.38 | 3.33 | 0.9763 | 0.9737 | 0.9646 | 0.9879 | 0.9906 |
| 2012-02-02 | 3.57 | 3.35 | 3.39 | 3.39 | 0.9473 | 0.9403 | 0.9458 | 0.9986 | 1.0059 |
| 2012-02-04 | 3.95 | 3.69 | 3.42 | 3.56 | 0.9341 | 0.8786 | 0.9061 | 0.9700 | 1.0314 |
| 2012-02-05 | 3.90 | 3.29 | 3.07 | 3.10 | 0.8539 | 0.7974 | 0.8086 | 0.9469 | 1.0141 |
| 2012-02-18 | 3.45 | 3.07 | 2.89 | 2.95 | 0.9024 | 0.8490 | 0.8663 | 0.9600 | 1.0205 |
| 2012-02-19 | 2.97 | 2.66 | 2.48 | 2.56 | 0.9193 | 0.8772 | 0.8967 | 0.9752 | 1.0227 |
| 2012-03-25 | 3.53 | 3.36 | 3.17 | 3.26 | 0.9298 | 0.8758 | 0.9016 | 0.9696 | 1.0295 |
| 2012-04-29 | 3.03 | 2.56 | 2.17 | 2.34 | 0.8573 | 0.7411 | 0.7917 | 0.9233 | 1.0688 |
| 2012-05-11 | 1.80 | 1.67 | 1.51 | 1.61 | 0.9447 | 0.8957 | 0.9167 | 0.9702 | 1.0255 |
| 2012-08-04 | 2.17 | 1.88 | 1.88 | 1.84 | 0.8953 | 0.8750 | 0.8721 | 0.9742 | 0.9965 |
| 2012-09-28 | 3.07 | 2.63 | 2.48 | 2.55 | 0.8716 | 0.8428 | 0.8591 | 0.9855 | 1.0197 |
| 2012-10-28 | 2.40 | 2.50 | 2.44 | 2.50 | 1.0397 | 1.0299 | 1.0417 | 1.0020 | 1.0118 |
| 2012-11-17 | 1.24 | 1.12 | 1.12 | 1.11 | 0.9464 | 0.9164 | 0.9104 | 0.9640 | 0.9934 |
| 2012-12-01 | 3.23 | 3.18 | 3.13 | 3.14 | 0.9813 | 0.9661 | 0.9750 | 0.9935 | 1.0092 |

### Mode: outages

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.92 | 5.99 | 3.50 | 1.46 | 1.85 | 0.959 | 0 | 14 | all pass |
| B: learned constants | 2.71 | 5.71 | 3.27 | 1.44 | 1.64 | 0.977 | 0 | 15 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.58 | 5.57 | 3.15 | 1.44 | 1.56 | 0.980 | 0 | 15 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.65 | 5.61 | 3.20 | 1.44 | 1.63 | 0.977 | 0 | 15 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9299 | 0.9273 | 0.9325 | 12/14 | pass | -7.3% | -4.8% |
| C beta vs A | 0.8946 | 0.8885 | 0.9008 | 13/14 | pass | -11.8% | -7.0% |
| C final vs A | 0.9123 | 0.9061 | 0.9185 | 12/14 | pass | -9.5% | -6.4% |
| C final vs B | 0.9811 | 0.9772 | 0.9850 | 12/14 | pass | -2.3% | -1.7% |
| C final vs C beta | 1.0198 | 1.0200 | 1.0197 | 3/14 | fail | +2.7% | +0.7% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-01-08 | 2.81 | 2.89 | 2.92 | 2.88 | 1.0377 | 1.0372 | 1.0302 | 0.9928 | 0.9935 |
| 2012-02-02 | 3.46 | 3.17 | 3.17 | 3.19 | 0.9537 | 0.9513 | 0.9456 | 0.9914 | 0.9950 |
| 2012-02-04 | 4.16 | 3.90 | 3.74 | 3.83 | 0.9557 | 0.9119 | 0.9359 | 0.9794 | 1.0265 |
| 2012-02-05 | 3.74 | 3.11 | 2.91 | 2.94 | 0.8613 | 0.8022 | 0.8162 | 0.9478 | 1.0175 |
| 2012-02-18 | 3.64 | 3.19 | 2.89 | 3.01 | 0.8936 | 0.8291 | 0.8524 | 0.9534 | 1.0289 |
| 2012-02-19 | 2.71 | 2.48 | 2.23 | 2.34 | 0.9395 | 0.8986 | 0.9167 | 0.9756 | 1.0209 |
| 2012-03-25 | 3.61 | 3.35 | 3.19 | 3.27 | 0.9369 | 0.8992 | 0.9166 | 0.9781 | 1.0196 |
| 2012-04-29 | 2.84 | 2.38 | 2.04 | 2.22 | 0.8580 | 0.7363 | 0.7938 | 0.9252 | 1.0787 |
| 2012-05-11 | 2.01 | 1.83 | 1.64 | 1.73 | 0.9195 | 0.8926 | 0.9021 | 0.9809 | 1.0120 |
| 2012-08-04 | 2.41 | 2.02 | 1.97 | 1.92 | 0.8895 | 0.8394 | 0.8533 | 0.9595 | 1.0179 |
| 2012-09-28 | 3.18 | 2.63 | 2.48 | 2.57 | 0.8644 | 0.8399 | 0.8533 | 0.9870 | 1.0166 |
| 2012-10-28 | 2.41 | 2.54 | 2.47 | 2.57 | 1.0146 | 0.9782 | 1.0115 | 0.9971 | 1.0393 |
| 2012-11-17 | 1.27 | 1.15 | 1.21 | 1.17 | 0.9400 | 0.9539 | 0.9528 | 1.0136 | 0.9996 |
| 2012-12-01 | 3.60 | 3.59 | 3.57 | 3.64 | 0.9878 | 0.9819 | 0.9959 | 1.0072 | 1.0146 |

## Phase 5 v2 held-out days (8 training-split days c1 never trained on)

4 validation days (they chose step 50, so they slightly favour C final) and 4 development-test days. Stored scores; nothing rerun.

### Mode: gps

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.50 | 6.55 | 3.57 | 1.38 | 1.92 | 0.931 | 0 | 13 | all pass |
| B: learned constants | 2.35 | 6.06 | 3.40 | 1.37 | 1.78 | 0.942 | 0 | 13 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.30 | 5.96 | 3.40 | 1.36 | 1.86 | 0.940 | 4 | 14 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.31 | 5.94 | 3.38 | 1.36 | 1.84 | 0.941 | 0 | 13 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9430 | 0.9430 | - | 7/8 | pass | -5.9% | -7.5% |
| C beta vs A | 0.9301 | 0.9301 | - | 6/8 | pass | -7.9% | -9.1% |
| C final vs A | 0.9293 | 0.9293 | - | 7/8 | pass | -7.8% | -9.3% |
| C final vs B | 0.9855 | 0.9855 | - | 5/8 | fail | -2.0% | -2.0% |
| C final vs C beta | 0.9992 | 0.9992 | - | 4/8 | fail | +0.0% | -0.2% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-01-15 | 2.60 | 2.75 | 2.95 | 2.80 | 1.0348 | 1.0903 | 1.0543 | 1.0189 | 0.9675 |
| 2012-03-31 | 3.74 | 3.55 | 3.77 | 3.70 | 0.9514 | 0.9829 | 0.9691 | 1.0186 | 0.9860 |
| 2012-05-26 | 2.01 | 1.74 | 1.56 | 1.59 | 0.8795 | 0.8279 | 0.8369 | 0.9511 | 1.0116 |
| 2012-08-20 | 2.04 | 1.96 | 1.92 | 1.95 | 0.9803 | 0.9727 | 0.9757 | 0.9951 | 1.0034 |
| 2012-01-22 | 3.59 | 3.09 | 2.97 | 3.02 | 0.8649 | 0.8264 | 0.8395 | 0.9706 | 1.0159 |
| 2012-02-12 | 2.39 | 1.96 | 2.02 | 1.96 | 0.8747 | 0.8885 | 0.8709 | 0.9957 | 0.9799 |
| 2012-03-17 | 2.78 | 2.53 | 2.34 | 2.44 | 0.9367 | 0.8838 | 0.9103 | 0.9716 | 1.0303 |
| 2012-06-15 | 1.47 | 1.45 | 1.58 | 1.47 | 0.9986 | 1.0397 | 0.9997 | 1.0011 | 0.9622 |

### Mode: outages

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF | 2.58 | 6.85 | 3.72 | 1.41 | 2.02 | 0.921 | 0 | 13 | all pass |
| B: learned constants | 2.47 | 6.39 | 3.55 | 1.39 | 1.90 | 0.930 | 0 | 13 | all pass |
| C beta: context GRU (Phase 5 beta) | 2.45 | 6.18 | 3.53 | 1.38 | 1.97 | 0.930 | 11 | 14 | all pass |
| C final: c1 step 50 (Phase 5 v2) | 2.46 | 6.22 | 3.52 | 1.39 | 1.95 | 0.930 | 4 | 14 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9464 | 0.9569 | 0.9360 | 7/8 | pass | -4.3% | -6.6% |
| C beta vs A | 0.9373 | 0.9506 | 0.9239 | 7/8 | pass | -4.8% | -9.7% |
| C final vs A | 0.9405 | 0.9500 | 0.9310 | 7/8 | pass | -4.4% | -9.2% |
| C final vs B | 0.9937 | 0.9928 | 0.9946 | 6/8 | fail | -0.1% | -2.7% |
| C final vs C beta | 1.0035 | 0.9994 | 1.0076 | 2/8 | fail | +0.4% | +0.6% |

| day | A median m | B median m | C beta median m | C final median m | J B vs A | J C beta vs A | J C final vs A | J C final vs B | J C final vs C beta |
|---|---|---|---|---|---|---|---|---|---|
| 2012-01-15 | 2.32 | 2.45 | 2.66 | 2.55 | 1.0073 | 1.0886 | 1.0406 | 1.0328 | 0.9563 |
| 2012-03-31 | 3.83 | 3.44 | 3.72 | 3.63 | 0.9039 | 0.9160 | 0.9237 | 1.0214 | 1.0099 |
| 2012-05-26 | 2.13 | 1.83 | 1.56 | 1.63 | 0.8785 | 0.8235 | 0.8427 | 0.9586 | 1.0243 |
| 2012-08-20 | 2.29 | 2.20 | 2.19 | 2.18 | 0.9827 | 0.9677 | 0.9777 | 0.9951 | 1.0108 |
| 2012-01-22 | 3.71 | 3.25 | 3.10 | 3.15 | 0.8633 | 0.8301 | 0.8382 | 0.9710 | 1.0099 |
| 2012-02-12 | 2.29 | 2.08 | 2.14 | 2.07 | 0.9262 | 0.9370 | 0.9207 | 0.9946 | 0.9823 |
| 2012-03-17 | 3.00 | 2.87 | 2.61 | 2.76 | 0.9675 | 0.9037 | 0.9391 | 0.9706 | 1.0398 |
| 2012-06-15 | 1.68 | 1.54 | 1.59 | 1.55 | 0.9448 | 0.9287 | 0.9353 | 0.9886 | 1.0089 |
