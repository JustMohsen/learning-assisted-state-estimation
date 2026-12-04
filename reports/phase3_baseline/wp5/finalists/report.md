# WP5 finalists

Generated 2026-12-04 08:19. 22 training days, modes gps, outages. J is relative to `reference` (1 = reference, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days.

- `reference`: `{"filter": {"prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`
- `final`: `{"filter": {"gnss": {"error_gm_sigma_m": 1.7849999999999997, "error_gm_slow_sigma_m": 0.9729999999999999, "error_white_sigma_m": 0.21}, "noise": {"acc_noise_density": 0.27999999999999997}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`

## Mode: gps

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.782 | 3.026 | 5.373 | 6.219 | 1.92 | 0.945 | 0 | 14 | 0 | all pass |
| `final` | 2.381 | 2.677 | 4.872 | 5.763 | 2.03 | 0.944 | 227 | 24 | 0 | FAIL pass_gps_excursions |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `final` | 0.8774 | 0.8774 | - | 16/22 | fail | -14.4% | -7.3% | ok |

Per-day J:

| day | final |
|---|---|
| 2012-01-08 (dev) | 0.8417 |
| 2012-01-15 | 1.0453 |
| 2012-01-22 | 0.7664 |
| 2012-02-02 | 0.8754 |
| 2012-02-04 (dev) | 0.9318 |
| 2012-02-05 | 0.7661 |
| 2012-02-12 | 0.8854 |
| 2012-02-18 (dev) | 0.7193 |
| 2012-02-19 (dev) | 0.8681 |
| 2012-03-17 | 0.9100 |
| 2012-03-25 | 0.8818 |
| 2012-03-31 | 0.9771 |
| 2012-04-29 (dev) | 0.7277 |
| 2012-05-11 | 0.8635 |
| 2012-05-26 | 0.8077 |
| 2012-06-15 | 1.1535 |
| 2012-08-04 (dev) | 0.8235 |
| 2012-08-20 | 1.0097 |
| 2012-09-28 | 0.8434 |
| 2012-10-28 (dev) | 1.0179 |
| 2012-11-17 (dev) | 1.0092 |
| 2012-12-01 | 1.0238 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `final` | 0.8453 | 10/11 | pass |
| B | `final` | 0.9080 | 6/11 | fail |

## Mode: outages

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.812 | 3.059 | 5.487 | 6.241 | 1.91 | 0.945 | 0 | 14 | 0 | all pass |
| `final` | 2.442 | 2.737 | 5.053 | 5.869 | 2.05 | 0.942 | 227 | 27 | 0 | FAIL pass_gps_excursions |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `final` | 0.8946 | 0.8886 | 0.9006 | 18/22 | pass | -13.2% | -6.0% | ok |

Per-day J:

| day | final |
|---|---|
| 2012-01-08 (dev) | 0.9206 |
| 2012-01-15 | 1.0840 |
| 2012-01-22 | 0.7530 |
| 2012-02-02 | 0.9087 |
| 2012-02-04 (dev) | 1.0130 |
| 2012-02-05 | 0.7856 |
| 2012-02-12 | 0.9770 |
| 2012-02-18 (dev) | 0.7110 |
| 2012-02-19 (dev) | 0.8788 |
| 2012-03-17 | 0.9378 |
| 2012-03-25 | 0.9140 |
| 2012-03-31 | 0.9117 |
| 2012-04-29 (dev) | 0.7261 |
| 2012-05-11 | 0.8818 |
| 2012-05-26 | 0.7841 |
| 2012-06-15 | 0.9845 |
| 2012-08-04 (dev) | 0.7990 |
| 2012-08-20 | 0.9692 |
| 2012-09-28 | 0.8407 |
| 2012-10-28 (dev) | 0.9422 |
| 2012-11-17 (dev) | 1.0476 |
| 2012-12-01 | 1.0662 |

Split-half (A: 11 days, B: 11 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `final` | 0.8726 | 9/11 | pass |
| B | `final` | 0.9116 | 9/11 | pass |

## Split-half selection (outages mode)

- select on A: `final` (J 0.8726); on B: J 0.9116, rule pass; best on B: `final`
- select on B: `final` (J 0.9116); on A: J 0.8726, rule pass; best on A: `final`
- **stable**: both halves select the same finalist

## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)

all training days:

| finalist | score (mean abs ln z) | in band | z min | z max |
|---|---|---|---|---|
| `reference` | 0.114 | yes | 0.83 | 1.33 |
| `final` | 0.150 | no | 0.65 | 1.16 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `final` | 10 | 88 | 0.97 | 0.65 | 1.01 | 0.17 | 0.20 |
| `final` | 30 | 88 | 0.97 | 0.68 | 1.12 | 0.37 | 0.49 |
| `final` | 60 | 88 | 0.91 | 0.86 | 0.93 | 0.61 | 0.95 |
| `final` | 120 | 88 | 0.85 | 0.85 | 1.16 | 1.37 | 1.46 |
| `final` | 300 | 88 | 0.82 | 0.88 | 1.12 | 2.63 | 2.51 |
| `final` | 600 | 87 | 0.80 | 0.85 | 0.91 | 4.02 | 3.37 |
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
| `final` | 0.208 | no | 0.61 | 1.26 |

| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |
|---|---|---|---|---|---|---|---|
| `final` | 10 | 32 | 1.24 | 0.63 | 0.84 | 0.21 | 0.19 |
| `final` | 30 | 32 | 0.98 | 0.70 | 0.97 | 0.36 | 0.45 |
| `final` | 60 | 32 | 0.95 | 0.70 | 0.84 | 0.65 | 0.85 |
| `final` | 120 | 32 | 0.61 | 0.80 | 0.95 | 0.89 | 1.50 |
| `final` | 300 | 32 | 0.75 | 0.76 | 1.26 | 2.80 | 2.24 |
| `final` | 600 | 31 | 0.81 | 0.96 | 0.94 | 4.15 | 3.53 |
| `reference` | 10 | 32 | 1.45 | 0.93 | 0.82 | 0.23 | 0.26 |
| `reference` | 30 | 32 | 1.33 | 0.90 | 0.98 | 0.44 | 0.51 |
| `reference` | 60 | 32 | 1.30 | 0.74 | 0.85 | 0.87 | 0.81 |
| `reference` | 120 | 32 | 0.81 | 1.00 | 0.94 | 0.95 | 1.59 |
| `reference` | 300 | 32 | 0.82 | 0.89 | 1.26 | 2.69 | 2.30 |
| `reference` | 600 | 31 | 0.88 | 1.01 | 0.96 | 4.16 | 3.65 |
