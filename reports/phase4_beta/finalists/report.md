# Phase 4 beta (B) vs baseline A v1

Generated 2026-12-05 05:03. 22 training days, modes gps, outages. J is relative to `reference` (1 = reference, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days.

- `reference`: `{"filter": {"prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`
- `beta-b`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.3808085976239557, "error_gm_slow_sigma_m": 1.297774098312666, "error_white_sigma_m": 0.2800951291322301}, "noise": {"process_var_mult": [5.100175273222285, 5.514841330160028, 1.0568308366282395, 1.004397402110212, 1.012589376703017, 1.0, 1.0, 1.0001064068628644, 1.0, 1.0, 1.0069690732033965]}, "nonholonomic": {"sigma_lateral_mps": 0.19465141612472667}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.14618718045297585}}}`

## Mode: gps

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.782 | 3.026 | 5.373 | 6.219 | 1.92 | 0.945 | 0 | 14 | 0 | all pass |
| `beta-b` | 2.595 | 2.823 | 5.057 | 5.847 | 1.73 | 0.960 | 0 | 15 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `beta-b` | 0.9344 | 0.9344 | - | 20/22 | pass | -6.7% | -6.0% | ok |

Per-day J:

| day | beta-b |
|---|---|
| 2012-01-08 (dev) | 0.9763 |
| 2012-01-15 | 1.0348 |
| 2012-01-22 | 0.8649 |
| 2012-02-02 | 0.9473 |
| 2012-02-04 (dev) | 0.9341 |
| 2012-02-05 | 0.8539 |
| 2012-02-12 | 0.8747 |
| 2012-02-18 (dev) | 0.9024 |
| 2012-02-19 (dev) | 0.9193 |
| 2012-03-17 | 0.9367 |
| 2012-03-25 | 0.9298 |
| 2012-03-31 | 0.9514 |
| 2012-04-29 (dev) | 0.8573 |
| 2012-05-11 | 0.9447 |
| 2012-05-26 | 0.8795 |
| 2012-06-15 | 0.9986 |
| 2012-08-04 (dev) | 0.8953 |
| 2012-08-20 | 0.9803 |
| 2012-09-28 | 0.8716 |
| 2012-10-28 (dev) | 1.0397 |
| 2012-11-17 (dev) | 0.9464 |
| 2012-12-01 | 0.9813 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `beta-b` | 0.9101 | 11/11 | pass |
| B | `beta-b` | 0.9569 | 9/11 | pass |

## Mode: outages

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.812 | 3.059 | 5.487 | 6.241 | 1.91 | 0.945 | 0 | 14 | 0 | all pass |
| `beta-b` | 2.629 | 2.865 | 5.169 | 5.940 | 1.74 | 0.959 | 0 | 15 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `beta-b` | 0.9368 | 0.9383 | 0.9352 | 19/22 | pass | -6.5% | -4.8% | ok |

Per-day J:

| day | beta-b |
|---|---|
| 2012-01-08 (dev) | 1.0377 |
| 2012-01-15 | 1.0073 |
| 2012-01-22 | 0.8633 |
| 2012-02-02 | 0.9537 |
| 2012-02-04 (dev) | 0.9557 |
| 2012-02-05 | 0.8613 |
| 2012-02-12 | 0.9262 |
| 2012-02-18 (dev) | 0.8936 |
| 2012-02-19 (dev) | 0.9395 |
| 2012-03-17 | 0.9675 |
| 2012-03-25 | 0.9369 |
| 2012-03-31 | 0.9039 |
| 2012-04-29 (dev) | 0.8580 |
| 2012-05-11 | 0.9195 |
| 2012-05-26 | 0.8785 |
| 2012-06-15 | 0.9448 |
| 2012-08-04 (dev) | 0.8895 |
| 2012-08-20 | 0.9827 |
| 2012-09-28 | 0.8644 |
| 2012-10-28 (dev) | 1.0146 |
| 2012-11-17 (dev) | 0.9400 |
| 2012-12-01 | 0.9878 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `beta-b` | 0.9165 | 10/11 | pass |
| B | `beta-b` | 0.9528 | 9/11 | pass |

## Split-half selection (outages mode)

- select on A: `beta-b` (J 0.9165); on B: J 0.9528, rule pass; best on B: `beta-b`
- select on B: `beta-b` (J 0.9528); on A: J 0.9165, rule pass; best on A: `beta-b`
- **stable**: both halves select the same finalist

## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)

all training days:

| finalist | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| `reference` | 0.114 | yes | 0.83 | 1.33 |
| `beta-b` | 0.128 | yes | 0.72 | 1.15 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `beta-b` | 10 | 88 | 1.10 | 0.73 | 1.00 | 0.18 | 0.22 |
| `beta-b` | 30 | 88 | 1.09 | 0.72 | 1.11 | 0.39 | 0.49 |
| `beta-b` | 60 | 88 | 1.01 | 0.90 | 0.92 | 0.65 | 0.94 |
| `beta-b` | 120 | 88 | 0.91 | 0.88 | 1.15 | 1.39 | 1.42 |
| `beta-b` | 300 | 88 | 0.85 | 0.92 | 1.11 | 2.60 | 2.50 |
| `beta-b` | 600 | 87 | 0.81 | 0.87 | 0.91 | 3.97 | 3.31 |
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

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `beta-b` | 10 | 32 | 1.36 | 0.71 | 0.83 | 0.21 | 0.20 |
| `beta-b` | 30 | 32 | 1.10 | 0.77 | 0.97 | 0.38 | 0.47 |
| `beta-b` | 60 | 32 | 1.08 | 0.68 | 0.84 | 0.72 | 0.81 |
| `beta-b` | 120 | 32 | 0.65 | 0.87 | 0.94 | 0.88 | 1.48 |
| `beta-b` | 300 | 32 | 0.76 | 0.84 | 1.25 | 2.69 | 2.26 |
| `beta-b` | 600 | 31 | 0.84 | 0.98 | 0.94 | 4.13 | 3.60 |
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
| 2013-01-10 | gps | B beta | 1.96 | 4.82 | 1.37 | 1.06 | 1.00 | 0.00 | 1.00 | - | all pass |
| 2013-01-10 | outages | A (v1) | 1.48 | 3.65 | 1.20 | 0.93 | 1.00 | 0.00 | 4.00 | 2.47 | all pass |
| 2013-01-10 | outages | B beta | 1.43 | 3.37 | 1.21 | 0.77 | 1.00 | 0.00 | 4.00 | 2.23 | all pass |
| 2013-02-23 | gps | A (v1) | 2.99 | 5.57 | 1.14 | 1.58 | 0.99 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | gps | B beta | 3.03 | 5.53 | 1.14 | 1.81 | 0.98 | 0.00 | 8.00 | - | all pass |
| 2013-02-23 | outages | A (v1) | 2.75 | 5.45 | 1.19 | 1.37 | 0.99 | 0.00 | 8.00 | 3.59 | all pass |
| 2013-02-23 | outages | B beta | 2.86 | 5.47 | 1.17 | 1.57 | 0.99 | 0.00 | 8.00 | 3.95 | all pass |
