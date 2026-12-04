# WP7: final evaluation on the validation days

Generated 2026-12-04 09:33. `baseline` is the frozen configuration (D29); `wp5-tuned` is the WP5 search optimum, not adopted, shown as the Phase 4 reference. Graph-node horizontal error; NEES ideal 2, cov95 ideal 0.95.

## Pooled over both days (D1 / D22 checks)

| configuration | mode | median m | mean m | p95 m | max m | heading RMSE deg | NEES mean | cov95 | excursion longest s | good fixes locked out | checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | gps | 2.82 | 2.91 | 5.55 | 7.08 | 1.18 | 1.51 | 0.991 | 0 | 8 | all pass |
| `baseline` | outages | 2.55 | 2.70 | 5.28 | 7.76 | 1.19 | 1.29 | 0.994 | 0 | 8 | all pass |
| `baseline` | nogps | 35.57 | 41.59 | 106.48 | 188.44 | 12.97 | 4.63 | 0.838 | 271 | - | n/a (no-GPS band) |
| `baseline-no-nhc` | gps | 13.88 | 36.03 | 110.74 | 129.69 | 4.69 | 4.30 | 0.768 | 395 | 544 | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | outages | 14.33 | 33.98 | 115.42 | 135.03 | 4.48 | 4.30 | 0.756 | 154 | 474 | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | nogps | 114.04 | 216.57 | 880.48 | 964.10 | 13.52 | 1.77 | 0.996 | 4 | - | n/a (no-GPS band) |
| `wp5-tuned` | gps | 2.96 | 3.17 | 6.03 | 8.71 | 1.19 | 2.87 | 0.841 | 26 | 16 | FAIL nees_pos_cov95, gps_excursions |
| `wp5-tuned` | outages | 3.00 | 3.27 | 6.83 | 10.07 | 1.14 | 3.21 | 0.813 | 33 | 15 | FAIL nees_pos_cov95, gps_excursions |

(Without GPS the D1 / D22 GPS-mode checks do not apply; that mode is judged by the no-GPS band below.)

## Per day

| configuration | day | mode | median m | p95 m | max m | heading RMSE deg | NEES mean | cov95 | inj. outage median at 60 / 120 s m | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 2013-01-10 | gps | 1.94 | 5.05 | 6.22 | 1.35 | 1.18 | 1.000 | - / - | all pass |
| `baseline` | 2013-01-10 | outages | 1.48 | 3.65 | 4.07 | 1.20 | 0.93 | 1.000 | 1.77 / 2.47 | all pass |
| `baseline` | 2013-01-10 | nogps | 1.64 | 5.76 | 7.40 | 1.25 | 0.70 | 1.000 | - / - | n/a (no-GPS band) |
| `baseline` | 2013-02-23 | gps | 2.99 | 5.57 | 7.08 | 1.14 | 1.58 | 0.989 | - / - | all pass |
| `baseline` | 2013-02-23 | outages | 2.75 | 5.45 | 7.76 | 1.19 | 1.37 | 0.992 | 3.46 / 3.59 | all pass |
| `baseline` | 2013-02-23 | nogps | 42.62 | 124.18 | 188.44 | 14.29 | 5.48 | 0.804 | - / - | n/a (no-GPS band) |
| `baseline-no-nhc` | 2013-01-10 | gps | 11.57 | 59.94 | 64.62 | 1.16 | 4.88 | 0.652 | - / - | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | 2013-01-10 | outages | 14.91 | 59.32 | 63.90 | 1.19 | 5.47 | 0.630 | 10.30 / 12.52 | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | 2013-01-10 | nogps | 107.86 | 138.97 | 142.30 | 1.36 | 2.13 | 0.991 | - / - | n/a (no-GPS band) |
| `baseline-no-nhc` | 2013-02-23 | gps | 14.22 | 112.17 | 129.69 | 5.15 | 4.18 | 0.793 | - / - | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | 2013-02-23 | outages | 14.03 | 117.11 | 135.03 | 4.90 | 4.05 | 0.783 | 18.93 / 7.96 | FAIL nees_pos_mean, nees_pos_cov95, gps_excursions, gps_lockout |
| `baseline-no-nhc` | 2013-02-23 | nogps | 118.81 | 882.54 | 964.10 | 14.89 | 1.69 | 0.997 | - / - | n/a (no-GPS band) |
| `wp5-tuned` | 2013-01-10 | gps | 2.58 | 5.20 | 6.53 | 1.43 | 1.52 | 1.000 | - / - | all pass |
| `wp5-tuned` | 2013-01-10 | outages | 1.62 | 3.45 | 4.16 | 1.23 | 0.99 | 1.000 | 1.60 / 2.40 | all pass |
| `wp5-tuned` | 2013-02-23 | gps | 3.18 | 6.09 | 8.71 | 1.13 | 3.17 | 0.806 | - / - | FAIL nees_pos_cov95, gps_excursions |
| `wp5-tuned` | 2013-02-23 | outages | 3.30 | 6.98 | 10.07 | 1.12 | 3.69 | 0.773 | 4.39 / 5.37 | FAIL nees_pos_cov95, gps_excursions |

## Comparison methods (same scoring window)

| method | day | median m | p95 m | max m | heading RMSE deg |
|---|---|---|---|---|---|
| raw GPS | 2013-01-10 | 4.65 | 11.30 | 53.82 | 31.44 |
| NCLT odometry | 2013-01-10 | 11.93 | 34.72 | 41.32 | 3.50 |
| raw GPS | 2013-02-23 | 4.44 | 21.39 | 5905.02 | 39.44 |
| NCLT odometry | 2013-02-23 | 90.11 | 254.68 | 379.64 | 27.18 |

## Against the Phase 3 pilot baseline (15 November, `baseline-a-pilot`)

| day | mode | pilot median / p95 m | now median / p95 m | pilot heading deg | now heading deg |
|---|---|---|---|---|---|
| 2013-01-10 | gps | 3.98 / 6.32 | 1.94 / 5.05 | 1.37 | 1.35 |
| 2013-02-23 | gps | 4.30 / 65.94 | 2.99 / 5.57 | 2.24 | 1.14 |
| 2013-01-10 | outages | 4.41 / 6.96 | 1.48 / 3.65 | 1.29 | 1.20 |
| 2013-02-23 | outages | 4.27 / 67.82 | 2.75 / 5.45 | 2.77 | 1.19 |
| 2013-01-10 | nogps | 12.55 / 29.30 | 1.64 / 5.76 | 2.20 | 1.25 |
| 2013-02-23 | nogps | 135.82 / 366.03 | 42.62 / 124.18 | 38.97 | 14.29 |

## Injected outages: error since the outage start (both days pooled)

| method | n | median at 10 / 30 / 60 / 120 s m | p90 at 60 / 120 s m |
|---|---|---|---|
| baseline | 11 | 2.83 / 3.20 / 3.23 / 3.50 | 5.46 / 4.86 |
| baseline-no-nhc | 11 | 18.88 / 9.37 / 10.30 / 11.53 | 86.53 / 12.74 |
| wp5-tuned | 11 | 3.44 / 3.42 / 3.65 / 3.61 | 6.11 / 6.22 |
| NCLT odometry re-anchored (diagnostic) | 11 | 0.46 / 1.33 / 2.54 / 4.36 | 3.32 / 6.61 |

## No-GPS dead-reckoning band (`baseline`; D1: normalised RMS 0.7-1.5 at every horizon)

Score (mean abs ln z) 0.374, in band: no, z from 0.29 to 1.46.

| horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|
| 10 | 6 | 0.96 | 0.59 | 0.52 | 0.14 | 0.16 |
| 30 | 6 | 0.68 | 0.29 | 0.82 | 0.19 | 0.23 |
| 60 | 6 | 0.34 | 0.46 | 1.13 | 0.21 | 0.64 |
| 120 | 6 | 0.87 | 0.73 | 0.86 | 0.83 | 1.37 |
| 300 | 5 | 0.88 | 0.90 | 0.78 | 1.98 | 3.08 |
| 600 | 5 | 0.86 | 1.08 | 1.46 | 3.28 | 9.33 |
