# Phase 5 beta (C) and Phase 4 beta (B) vs A

Generated 2026-12-05 11:00. 22 training days, modes gps, outages. J is relative to `reference` (1 = reference, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days.

- `reference`: `{"filter": {"prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`
- `beta-b`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.3808085976239557, "error_gm_slow_sigma_m": 1.297774098312666, "error_white_sigma_m": 0.2800951291322301}, "noise": {"process_var_mult": [5.100175273222285, 5.514841330160028, 1.0568308366282395, 1.004397402110212, 1.012589376703017, 1.0, 1.0, 1.0001064068628644, 1.0, 1.0, 1.0069690732033965]}, "nonholonomic": {"sigma_lateral_mps": 0.19465141612472667}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.14618718045297585}}}`
- `c-beta`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.3808085976239557, "error_gm_slow_sigma_m": 1.297774098312666, "error_white_sigma_m": 0.2800951291322301}, "learned_model": "reports/phase5_beta/model.pt", "noise": {"process_var_mult": [5.100175273222285, 5.514841330160028, 1.0568308366282395, 1.004397402110212, 1.012589376703017, 1.0, 1.0, 1.0001064068628644, 1.0, 1.0, 1.0069690732033965]}, "nonholonomic": {"sigma_lateral_mps": 0.19465141612472667}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.14618718045297585}}}`

## Mode: gps

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.782 | 3.026 | 5.373 | 6.219 | 1.92 | 0.945 | 0 | 14 | 0 | all pass |
| `beta-b` | 2.595 | 2.823 | 5.057 | 5.847 | 1.73 | 0.960 | 0 | 15 | 0 | all pass |
| `c-beta` | 2.469 | 2.744 | 4.912 | 5.729 | 1.71 | 0.963 | 4 | 15 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `beta-b` | 0.9344 | 0.9344 | - | 20/22 | pass | -6.7% | -6.0% | ok |
| `c-beta` | 0.9004 | 0.9004 | - | 19/22 | pass | -11.3% | -7.9% | ok |

Per-day J:

| day | beta-b | c-beta |
|---|---|---|
| 2012-01-08 (dev) | 0.9763 | 0.9737 |
| 2012-01-15 | 1.0348 | 1.0903 |
| 2012-01-22 | 0.8649 | 0.8264 |
| 2012-02-02 | 0.9473 | 0.9403 |
| 2012-02-04 (dev) | 0.9341 | 0.8786 |
| 2012-02-05 | 0.8539 | 0.7974 |
| 2012-02-12 | 0.8747 | 0.8885 |
| 2012-02-18 (dev) | 0.9024 | 0.8490 |
| 2012-02-19 (dev) | 0.9193 | 0.8772 |
| 2012-03-17 | 0.9367 | 0.8838 |
| 2012-03-25 | 0.9298 | 0.8758 |
| 2012-03-31 | 0.9514 | 0.9829 |
| 2012-04-29 (dev) | 0.8573 | 0.7411 |
| 2012-05-11 | 0.9447 | 0.8957 |
| 2012-05-26 | 0.8795 | 0.8279 |
| 2012-06-15 | 0.9986 | 1.0397 |
| 2012-08-04 (dev) | 0.8953 | 0.8750 |
| 2012-08-20 | 0.9803 | 0.9727 |
| 2012-09-28 | 0.8716 | 0.8428 |
| 2012-10-28 (dev) | 1.0397 | 1.0299 |
| 2012-11-17 (dev) | 0.9464 | 0.9164 |
| 2012-12-01 | 0.9813 | 0.9661 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `beta-b` | 0.9101 | 11/11 | pass |
| A | `c-beta` | 0.8688 | 11/11 | pass |
| B | `beta-b` | 0.9569 | 9/11 | pass |
| B | `c-beta` | 0.9316 | 8/11 | fail |

## Mode: outages

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.812 | 3.059 | 5.487 | 6.241 | 1.91 | 0.945 | 0 | 14 | 0 | all pass |
| `beta-b` | 2.629 | 2.865 | 5.169 | 5.940 | 1.74 | 0.959 | 0 | 15 | 0 | all pass |
| `c-beta` | 2.532 | 2.787 | 5.037 | 5.832 | 1.72 | 0.961 | 11 | 15 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `beta-b` | 0.9368 | 0.9383 | 0.9352 | 19/22 | pass | -6.5% | -4.8% | ok |
| `c-beta` | 0.9095 | 0.9083 | 0.9106 | 20/22 | pass | -10.0% | -6.6% | ok |

Per-day J:

| day | beta-b | c-beta |
|---|---|---|
| 2012-01-08 (dev) | 1.0377 | 1.0372 |
| 2012-01-15 | 1.0073 | 1.0886 |
| 2012-01-22 | 0.8633 | 0.8301 |
| 2012-02-02 | 0.9537 | 0.9513 |
| 2012-02-04 (dev) | 0.9557 | 0.9119 |
| 2012-02-05 | 0.8613 | 0.8022 |
| 2012-02-12 | 0.9262 | 0.9370 |
| 2012-02-18 (dev) | 0.8936 | 0.8291 |
| 2012-02-19 (dev) | 0.9395 | 0.8986 |
| 2012-03-17 | 0.9675 | 0.9037 |
| 2012-03-25 | 0.9369 | 0.8992 |
| 2012-03-31 | 0.9039 | 0.9160 |
| 2012-04-29 (dev) | 0.8580 | 0.7363 |
| 2012-05-11 | 0.9195 | 0.8926 |
| 2012-05-26 | 0.8785 | 0.8235 |
| 2012-06-15 | 0.9448 | 0.9287 |
| 2012-08-04 (dev) | 0.8895 | 0.8394 |
| 2012-08-20 | 0.9827 | 0.9677 |
| 2012-09-28 | 0.8644 | 0.8399 |
| 2012-10-28 (dev) | 1.0146 | 0.9782 |
| 2012-11-17 (dev) | 0.9400 | 0.9539 |
| 2012-12-01 | 0.9878 | 0.9819 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `beta-b` | 0.9165 | 10/11 | pass |
| A | `c-beta` | 0.8840 | 10/11 | pass |
| B | `beta-b` | 0.9528 | 9/11 | pass |
| B | `c-beta` | 0.9314 | 10/11 | pass |

## Split-half selection (outages mode)

- select on A: `c-beta` (J 0.8840); on B: J 0.9314, rule pass; best on B: `c-beta`
- select on B: `c-beta` (J 0.9314); on A: J 0.8840, rule pass; best on A: `c-beta`
- **stable**: both halves select the same finalist

## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)

all training days:

| finalist | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| `reference` | 0.114 | yes | 0.83 | 1.33 |
| `beta-b` | 0.128 | yes | 0.72 | 1.15 |
| `c-beta` | 0.136 | no | 0.70 | 1.15 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `beta-b` | 10 | 88 | 1.10 | 0.73 | 1.00 | 0.18 | 0.22 |
| `beta-b` | 30 | 88 | 1.09 | 0.72 | 1.11 | 0.39 | 0.49 |
| `beta-b` | 60 | 88 | 1.01 | 0.90 | 0.92 | 0.65 | 0.94 |
| `beta-b` | 120 | 88 | 0.91 | 0.88 | 1.15 | 1.39 | 1.42 |
| `beta-b` | 300 | 88 | 0.85 | 0.92 | 1.11 | 2.60 | 2.50 |
| `beta-b` | 600 | 87 | 0.81 | 0.87 | 0.91 | 3.97 | 3.31 |
| `c-beta` | 10 | 88 | 1.08 | 0.70 | 1.00 | 0.17 | 0.21 |
| `c-beta` | 30 | 88 | 1.07 | 0.71 | 1.12 | 0.38 | 0.48 |
| `c-beta` | 60 | 88 | 0.97 | 0.88 | 0.92 | 0.62 | 0.93 |
| `c-beta` | 120 | 88 | 0.88 | 0.88 | 1.15 | 1.35 | 1.41 |
| `c-beta` | 300 | 88 | 0.81 | 0.89 | 1.11 | 2.57 | 2.46 |
| `c-beta` | 600 | 87 | 0.81 | 0.87 | 0.91 | 3.97 | 3.27 |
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
| `beta-b` | 0.190 | no | 0.65 | 1.36 |
| `c-beta` | 0.196 | no | 0.63 | 1.34 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `beta-b` | 10 | 32 | 1.36 | 0.71 | 0.83 | 0.21 | 0.20 |
| `beta-b` | 30 | 32 | 1.10 | 0.77 | 0.97 | 0.38 | 0.47 |
| `beta-b` | 60 | 32 | 1.08 | 0.68 | 0.84 | 0.72 | 0.81 |
| `beta-b` | 120 | 32 | 0.65 | 0.87 | 0.94 | 0.88 | 1.48 |
| `beta-b` | 300 | 32 | 0.76 | 0.84 | 1.25 | 2.69 | 2.26 |
| `beta-b` | 600 | 31 | 0.84 | 0.98 | 0.94 | 4.13 | 3.60 |
| `c-beta` | 10 | 32 | 1.34 | 0.69 | 0.83 | 0.21 | 0.20 |
| `c-beta` | 30 | 32 | 1.07 | 0.78 | 0.97 | 0.36 | 0.46 |
| `c-beta` | 60 | 32 | 1.02 | 0.68 | 0.84 | 0.68 | 0.81 |
| `c-beta` | 120 | 32 | 0.63 | 0.84 | 0.94 | 0.83 | 1.45 |
| `c-beta` | 300 | 32 | 0.74 | 0.78 | 1.25 | 2.68 | 2.20 |
| `c-beta` | 600 | 31 | 0.83 | 0.97 | 0.94 | 4.12 | 3.49 |
| `reference` | 10 | 32 | 1.45 | 0.93 | 0.82 | 0.23 | 0.26 |
| `reference` | 30 | 32 | 1.33 | 0.90 | 0.98 | 0.44 | 0.51 |
| `reference` | 60 | 32 | 1.30 | 0.74 | 0.85 | 0.87 | 0.81 |
| `reference` | 120 | 32 | 0.81 | 1.00 | 0.94 | 0.95 | 1.59 |
| `reference` | 300 | 32 | 0.82 | 0.89 | 1.26 | 2.69 | 2.30 |
| `reference` | 600 | 31 | 0.88 | 1.01 | 0.96 | 4.16 | 3.65 |

## C against B (the value of context; J relative to B)

| mode | J | J_track | J_outage | days better | rule | median change | p95 change |
|---|---|---|---|---|---|---|---|
| gps | 0.9636 | 0.9636 | - | 18/22 | pass | -4.9% | -2.0% |
| outages | 0.9709 | 0.9681 | 0.9737 | 18/22 | pass | -3.7% | -1.8% |

## Validation days (A: WP7 baseline runs; B: Phase 4 beta)

| day | mode | method | median m | p95 m | heading RMSE deg | NEES | cov95 | excursion s | lock-out fixes | outage 120 s m | checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013-01-10 | gps | A v1 | 1.94 | 5.05 | 1.35 | 1.18 | 1.00 | 0.00 | 1.00 | - | all pass |
| 2013-01-10 | gps | B beta | 1.96 | 4.82 | 1.37 | 1.06 | 1.00 | 0.00 | 1.00 | - | all pass |
| 2013-01-10 | gps | C beta | 2.24 | 5.02 | 1.40 | 1.24 | 1.00 | 0.00 | 1.00 | - | all pass |
| 2013-01-10 | outages | A v1 | 1.48 | 3.65 | 1.20 | 0.93 | 1.00 | 0.00 | 4.00 | 2.47 | all pass |
| 2013-01-10 | outages | B beta | 1.43 | 3.37 | 1.21 | 0.77 | 1.00 | 0.00 | 4.00 | 2.23 | all pass |
| 2013-01-10 | outages | C beta | 1.44 | 3.63 | 1.22 | 0.91 | 1.00 | 0.00 | 4.00 | 2.14 | all pass |
| 2013-02-23 | gps | A v1 | 2.99 | 5.57 | 1.14 | 1.58 | 0.99 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | gps | B beta | 3.03 | 5.53 | 1.14 | 1.81 | 0.98 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | gps | C beta | 3.06 | 5.41 | 1.16 | 1.98 | 0.97 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | outages | A v1 | 2.75 | 5.45 | 1.19 | 1.37 | 0.99 | 0.00 | 8.00 | 3.59 | all pass |
| 2013-02-23 | outages | B beta | 2.86 | 5.47 | 1.17 | 1.57 | 0.99 | 0.00 | 8.00 | 3.95 | all pass |
| 2013-02-23 | outages | C beta | 2.93 | 5.45 | 1.19 | 1.73 | 0.99 | 0.00 | 8.00 | 3.97 | all pass |
