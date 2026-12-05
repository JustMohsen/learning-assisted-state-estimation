# Phase 4 pilot (B) vs baseline A v1

Generated 2026-12-04 19:41. 22 training days, modes gps, outages. J is relative to `reference` (1 = reference, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days.

- `reference`: `{"filter": {"prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`
- `pilot-b`: `{"filter": {"gnss": {"error_gm_sigma_m": 1.094863693167952, "error_gm_slow_sigma_m": 0.5968080523542955, "error_white_sigma_m": 0.12880749331387673}, "nonholonomic": {"sigma_lateral_mps": 0.07929204221563452}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.06139256542486182}}}`

## Mode: gps

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.782 | 3.026 | 5.373 | 6.219 | 1.92 | 0.945 | 0 | 14 | 0 | all pass |
| `pilot-b` | 2.395 | 2.712 | 4.884 | 5.756 | 4.77 | 0.742 | 592 | 320 | 0 | FAIL pass_nees_pos_mean, pass_nees_pos_cov95, pass_gps_excursions, pass_gps_lockout |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `pilot-b` | 0.8846 | 0.8846 | - | 17/22 | pass | -13.9% | -7.4% | ok |

Per-day J:

| day | pilot-b |
|---|---|
| 2012-01-08 (dev) | 0.7222 |
| 2012-01-15 | 1.0671 |
| 2012-01-22 | 0.7545 |
| 2012-02-02 | 0.9679 |
| 2012-02-04 (dev) | 1.0010 |
| 2012-02-05 | 0.7852 |
| 2012-02-12 | 0.7904 |
| 2012-02-18 (dev) | 0.7526 |
| 2012-02-19 (dev) | 0.8813 |
| 2012-03-17 | 0.7605 |
| 2012-03-25 | 1.2373 |
| 2012-03-31 | 0.8816 |
| 2012-04-29 (dev) | 0.7460 |
| 2012-05-11 | 0.9719 |
| 2012-05-26 | 0.8060 |
| 2012-06-15 | 1.1911 |
| 2012-08-04 (dev) | 0.9327 |
| 2012-08-20 | 0.9741 |
| 2012-09-28 | 0.8310 |
| 2012-10-28 (dev) | 1.1036 |
| 2012-11-17 (dev) | 0.9605 |
| 2012-12-01 | 0.9353 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `pilot-b` | 0.8520 | 9/11 | pass |
| B | `pilot-b` | 0.9157 | 8/11 | fail |

## Mode: outages

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.812 | 3.059 | 5.487 | 6.241 | 1.91 | 0.945 | 0 | 14 | 0 | all pass |
| `pilot-b` | 2.439 | 2.814 | 5.022 | 5.977 | 4.85 | 0.735 | 803 | 291 | 0 | FAIL pass_nees_pos_mean, pass_nees_pos_cov95, pass_gps_excursions, pass_gps_lockout |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `pilot-b` | 0.8953 | 0.9006 | 0.8900 | 13/22 | fail | -13.3% | -4.2% | ok |

Per-day J:

| day | pilot-b |
|---|---|
| 2012-01-08 (dev) | 0.8453 |
| 2012-01-15 | 1.1184 |
| 2012-01-22 | 0.7489 |
| 2012-02-02 | 1.0610 |
| 2012-02-04 (dev) | 1.0394 |
| 2012-02-05 | 0.7824 |
| 2012-02-12 | 0.9258 |
| 2012-02-18 (dev) | 0.7482 |
| 2012-02-19 (dev) | 0.9416 |
| 2012-03-17 | 0.8064 |
| 2012-03-25 | 1.1672 |
| 2012-03-31 | 0.8801 |
| 2012-04-29 (dev) | 0.6448 |
| 2012-05-11 | 0.9937 |
| 2012-05-26 | 0.7473 |
| 2012-06-15 | 1.0543 |
| 2012-08-04 (dev) | 0.8918 |
| 2012-08-20 | 1.0181 |
| 2012-09-28 | 0.7944 |
| 2012-10-28 (dev) | 1.0079 |
| 2012-11-17 (dev) | 1.0104 |
| 2012-12-01 | 1.1013 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `pilot-b` | 0.8625 | 8/11 | fail |
| B | `pilot-b` | 0.9307 | 5/11 | fail |

## Split-half selection (outages mode)

- select on A: `pilot-b` (J 0.8625); on B: J 0.9307, rule fail; best on B: `pilot-b`
- select on B: `pilot-b` (J 0.9307); on A: J 0.8625, rule fail; best on A: `pilot-b`
- **stable**: both halves select the same finalist

## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)

all training days:

| finalist | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| `reference` | 0.114 | yes | 0.83 | 1.33 |
| `pilot-b` | 0.139 | no | 0.83 | 1.66 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `pilot-b` | 10 | 88 | 1.58 | 0.94 | 0.99 | 0.20 | 0.24 |
| `pilot-b` | 30 | 88 | 1.66 | 0.87 | 1.12 | 0.43 | 0.51 |
| `pilot-b` | 60 | 88 | 1.32 | 1.05 | 0.93 | 0.68 | 0.97 |
| `pilot-b` | 120 | 88 | 1.02 | 1.05 | 1.15 | 1.43 | 1.38 |
| `pilot-b` | 300 | 88 | 0.89 | 0.99 | 1.12 | 2.57 | 2.52 |
| `pilot-b` | 600 | 87 | 0.83 | 0.92 | 0.92 | 4.01 | 3.17 |
| `reference` | 10 | 88 | 1.33 | 0.90 | 0.99 | 0.21 | 0.25 |
| `reference` | 30 | 88 | 1.30 | 0.83 | 1.11 | 0.45 | 0.52 |
| `reference` | 60 | 88 | 1.18 | 0.99 | 0.92 | 0.75 | 0.97 |
| `reference` | 120 | 88 | 1.00 | 0.96 | 1.15 | 1.47 | 1.46 |
| `reference` | 300 | 88 | 0.89 | 0.96 | 1.12 | 2.56 | 2.54 |
| `reference` | 600 | 87 | 0.83 | 0.89 | 0.92 | 4.01 | 3.25 |

development days:

| finalist | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| `reference` | 0.154 | yes | 0.74 | 1.45 |
| `pilot-b` | 0.198 | no | 0.78 | 1.85 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `pilot-b` | 10 | 32 | 1.74 | 0.87 | 0.82 | 0.22 | 0.21 |
| `pilot-b` | 30 | 32 | 1.85 | 0.91 | 0.98 | 0.41 | 0.45 |
| `pilot-b` | 60 | 32 | 1.45 | 0.82 | 0.84 | 0.74 | 0.83 |
| `pilot-b` | 120 | 32 | 0.78 | 1.13 | 0.94 | 0.90 | 1.51 |
| `pilot-b` | 300 | 32 | 0.81 | 0.91 | 1.25 | 2.68 | 2.31 |
| `pilot-b` | 600 | 31 | 0.86 | 1.05 | 0.96 | 4.21 | 3.59 |
| `reference` | 10 | 32 | 1.45 | 0.93 | 0.82 | 0.23 | 0.26 |
| `reference` | 30 | 32 | 1.33 | 0.90 | 0.98 | 0.44 | 0.51 |
| `reference` | 60 | 32 | 1.30 | 0.74 | 0.85 | 0.87 | 0.81 |
| `reference` | 120 | 32 | 0.81 | 1.00 | 0.94 | 0.95 | 1.59 |
| `reference` | 300 | 32 | 0.82 | 0.89 | 1.26 | 2.69 | 2.30 |
| `reference` | 600 | 31 | 0.88 | 1.01 | 0.96 | 4.16 | 3.65 |

## Validation days (D4; WP7 baseline runs as A)

| day | mode | method | median m | p95 m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | outage 120 s m | checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013-01-10 | gps | A (v1) | 1.94 | 5.05 | 1.35 | 1.18 | 1.00 | 0.00 | 1.00 | - | all pass |
| 2013-01-10 | gps | B pilot | 3.11 | 5.12 | 1.48 | 4.09 | 0.80 | 0.00 | 44.00 | - | FAIL pass_nees_pos_mean, pass_nees_pos_cov95, pass_gps_lockout |
| 2013-01-10 | outages | A (v1) | 1.48 | 3.65 | 1.20 | 0.93 | 1.00 | 0.00 | 4.00 | 2.47 | all pass |
| 2013-01-10 | outages | B pilot | 2.06 | 3.73 | 1.27 | 2.49 | 0.97 | 0.00 | 44.00 | 3.50 | FAIL pass_gps_lockout |
| 2013-02-23 | gps | A (v1) | 2.99 | 5.57 | 1.14 | 1.58 | 0.99 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | gps | B pilot | 2.76 | 5.48 | 1.23 | 5.20 | 0.60 | 25.80 | 53.00 | - | FAIL pass_nees_pos_mean, pass_nees_pos_cov95, pass_gps_excursions, pass_gps_lockout |
| 2013-02-23 | outages | A (v1) | 2.75 | 5.45 | 1.19 | 1.37 | 0.99 | 0.00 | 8.00 | 3.59 | all pass |
| 2013-02-23 | outages | B pilot | 2.89 | 5.58 | 1.23 | 5.80 | 0.57 | 47.19 | 48.00 | 3.45 | FAIL pass_nees_pos_mean, pass_nees_pos_cov95, pass_gps_excursions, pass_gps_lockout |
