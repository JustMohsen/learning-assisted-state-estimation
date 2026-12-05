# Phase 7: final comparison of A, B and C

Generated 2026-12-05 11:37.

- **A**: the analytical error-state Kalman filter (Phase 3, `baseline-a-v1`).
- **B**: A with 10 noise constants learned by gradient descent through the filter (Phase 4 beta, objective v2).
- **C**: B with a causal GRU that modulates 5 noise terms per step from sensor context (Phase 5 beta).

J is relative to the named reference (1 = equal, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days. Checks: D1 consistency (NEES mean, 95% coverage) and D22 GPS robustness (excursions, lock-out).

## Test days (held out; run once, 2012-11-04, 2012-11-16, 2013-04-05)

### Mode: gps

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF (Phase 3) | 2.21 | 5.09 | 2.85 | 1.72 | 0.93 | 0.996 | 0 | 12 | all pass |
| B: learned constants (Phase 4 beta) | 2.19 | 5.21 | 2.82 | 1.71 | 1.01 | 0.997 | 0 | 12 | all pass |
| C: context GRU on B (Phase 5 beta) | 2.31 | 5.09 | 2.81 | 1.70 | 1.12 | 0.997 | 14 | 12 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9918 | 0.9918 | - | 2/3 | fail | -0.9% | +2.2% |
| C vs A | 1.0079 | 1.0079 | - | 2/3 | fail | +4.4% | -0.1% |
| C vs B | 1.0162 | 1.0162 | - | 1/3 | fail | +5.3% | -2.3% |

| day | A median m | B median m | C median m | J B vs A | J C vs A | J C vs B |
|---|---|---|---|---|---|---|
| 2012-11-04 | 1.55 | 1.63 | 1.78 | 1.0451 | 1.1154 | 1.0673 |
| 2012-11-16 | 2.02 | 1.99 | 2.00 | 0.9778 | 0.9894 | 1.0119 |
| 2013-04-05 | 3.33 | 3.15 | 3.10 | 0.9677 | 0.9397 | 0.9713 |

### Mode: outages

| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|
| A: analytical ESKF (Phase 3) | 2.41 | 5.53 | 3.10 | 1.75 | 1.03 | 0.996 | 0 | 12 | all pass |
| B: learned constants (Phase 4 beta) | 2.40 | 5.36 | 3.02 | 1.73 | 1.07 | 0.997 | 0 | 12 | all pass |
| C: context GRU on B (Phase 5 beta) | 2.47 | 5.42 | 3.08 | 1.74 | 1.25 | 0.995 | 14 | 12 | all pass |

| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| B vs A | 0.9773 | 0.9915 | 0.9631 | 2/3 | fail | -0.4% | -3.1% |
| C vs A | 0.9976 | 1.0110 | 0.9842 | 2/3 | fail | +2.4% | -1.9% |
| C vs B | 1.0208 | 1.0197 | 1.0219 | 0/3 | fail | +2.8% | +1.2% |

| day | A median m | B median m | C median m | J B vs A | J C vs A | J C vs B |
|---|---|---|---|---|---|---|
| 2012-11-04 | 1.91 | 1.99 | 2.24 | 1.0134 | 1.0902 | 1.0756 |
| 2012-11-16 | 1.88 | 1.91 | 1.95 | 0.9753 | 0.9883 | 1.0112 |
| 2013-04-05 | 3.70 | 3.56 | 3.61 | 0.9529 | 0.9560 | 1.0030 |

### No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)

| method | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| A: analytical ESKF (Phase 3) | 0.288 | no | 0.53 | 2.09 |
| B: learned constants (Phase 4 beta) | 0.283 | no | 0.46 | 2.09 |
| C: context GRU on B (Phase 5 beta) | 0.287 | no | 0.47 | 2.10 |

### Literature context: position RMSE per test day (m)

Same days and whole sessions as Song et al. (their trajectory lengths match ours to the second). Not like-for-like: they filter at 1 Hz with gated GPS, the IMU's vendor heading and a start at the reference pose; we run at sensor rate with the FOG and raw GPS. Ours: GPS mode, RMSE over the reference graph nodes.

| method | 2012-11-04 | 2012-11-16 | 2013-04-05 | avg |
|---|---|---|---|---|
| **A: analytical ESKF (Phase 3)** | 2.21 | 2.49 | 3.67 | 2.79 |
| **B: learned constants (Phase 4 beta)** | 2.31 | 2.44 | 3.59 | 2.78 |
| **C: context GRU on B (Phase 5 beta)** | 2.44 | 2.45 | 3.46 | 2.78 |
| raw GPS (Phase 2 baseline, ours) | 306.60 | 188.90 | 463.70 | 319.73 |
| NCLT odometry (Phase 2 baseline, ours) | 67.80 | 63.49 | 92.82 | 74.70 |
| Song et al.: GPS only (gated) | 46.14 | 19.50 | 34.54 | 33.39 |
| Song et al.: wheel+GPS EKF | 18.76 | 12.29 | 8.94 | 13.33 |
| Song et al.: wheel+GPS KalmanNet arch. 1 | 15.52 | 7.81 | 7.09 | 10.14 |
| Song et al.: wheel+GPS KalmanNet arch. 2 | 14.90 | 8.92 | 8.49 | 10.77 |
| Song et al.: wheel+GPS Split-KalmanNet | 16.11 | 10.04 | 6.53 | 10.89 |
| Song et al.: wheel+GPS SIKNet (their best) | 14.43 | 7.69 | 6.00 | 9.37 |

## All splits side by side (pooled over the days of each split)

Training: the 22 training days (B and C were fitted on 9 of them). Validation: 2 days, never used for fitting or selection. Test: 3 days, run once.

### Mode: gps

| split | method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| train | A: analytical ESKF (Phase 3) | 2.78 | 6.22 | 3.53 | 1.43 | 1.92 | 0.945 | 0 | 14 | all pass |
| train | B: learned constants (Phase 4 beta) | 2.59 | 5.85 | 3.33 | 1.41 | 1.73 | 0.960 | 0 | 15 | all pass |
| train | C: context GRU on B (Phase 5 beta) | 2.47 | 5.73 | 3.25 | 1.40 | 1.71 | 0.963 | 4 | 15 | all pass |
| validation | A: analytical ESKF (Phase 3) | 2.46 | 5.31 | 3.05 | 1.25 | 1.38 | 0.994 | 0 | 8 | all pass |
| validation | B: learned constants (Phase 4 beta) | 2.50 | 5.17 | 3.04 | 1.26 | 1.43 | 0.992 | 0 | 8 | all pass |
| validation | C: context GRU on B (Phase 5 beta) | 2.65 | 5.21 | 3.11 | 1.28 | 1.61 | 0.987 | 0 | 8 | all pass |
| test | A: analytical ESKF (Phase 3) | 2.21 | 5.09 | 2.85 | 1.72 | 0.93 | 0.996 | 0 | 12 | all pass |
| test | B: learned constants (Phase 4 beta) | 2.19 | 5.21 | 2.82 | 1.71 | 1.01 | 0.997 | 0 | 12 | all pass |
| test | C: context GRU on B (Phase 5 beta) | 2.31 | 5.09 | 2.81 | 1.70 | 1.12 | 0.997 | 14 | 12 | all pass |

### Mode: outages

| split | method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| train | A: analytical ESKF (Phase 3) | 2.81 | 6.24 | 3.58 | 1.44 | 1.91 | 0.945 | 0 | 14 | all pass |
| train | B: learned constants (Phase 4 beta) | 2.63 | 5.94 | 3.38 | 1.42 | 1.74 | 0.959 | 0 | 15 | all pass |
| train | C: context GRU on B (Phase 5 beta) | 2.53 | 5.83 | 3.30 | 1.42 | 1.72 | 0.961 | 11 | 15 | all pass |
| validation | A: analytical ESKF (Phase 3) | 2.12 | 4.55 | 2.64 | 1.19 | 1.15 | 0.996 | 0 | 8 | all pass |
| validation | B: learned constants (Phase 4 beta) | 2.15 | 4.42 | 2.58 | 1.19 | 1.17 | 0.995 | 0 | 8 | all pass |
| validation | C: context GRU on B (Phase 5 beta) | 2.19 | 4.54 | 2.66 | 1.20 | 1.32 | 0.995 | 0 | 8 | all pass |
| test | A: analytical ESKF (Phase 3) | 2.41 | 5.53 | 3.10 | 1.75 | 1.03 | 0.996 | 0 | 12 | all pass |
| test | B: learned constants (Phase 4 beta) | 2.40 | 5.36 | 3.02 | 1.73 | 1.07 | 0.997 | 0 | 12 | all pass |
| test | C: context GRU on B (Phase 5 beta) | 2.47 | 5.42 | 3.08 | 1.74 | 1.25 | 0.995 | 14 | 12 | all pass |

## Compute cost (test days, GPS mode, one CPU core per session)

| method | filter us per IMU step | network s per session | session wall s | real-time factor |
|---|---|---|---|---|
| A: analytical ESKF (Phase 3) | 3805 | 0.0 | 837 | 6x |
| B: learned constants (Phase 4 beta) | 4056 | 0.0 | 894 | 5x |
| C: context GRU on B (Phase 5 beta) | 3383 | 0.9 | 743 | 6x |
