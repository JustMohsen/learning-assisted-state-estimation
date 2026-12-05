# Phase 4 beta: summary (2026-12-05 05:39)

Chosen checkpoint: `step0100`.

| term | anchor (A v1) | factor | B value |
|---|---|---|---|
| acc_x | 0.05 | x2.258 | 0.1129 |
| acc_y | 0.05 | x2.348 | 0.1174 |
| acc_z | 0.05 | x1.028 | 0.0514 |
| gyr_x | 0.002 | x1.002 | 0.002004 |
| gyr_y | 0.002 | x1.006 | 0.002013 |
| acc_bias_rw | 0.0001 | x1.000 | 0.0001 |
| grade_rw | 0.01 | x1.003 | 0.01003 |
| wheel_sigma | 0.15 | x0.975 | 0.1462 |
| lateral_sigma | 0.2 | x0.973 | 0.1947 |
| gnss_sigma | 2.92 | x0.934 | 2.726 |

## Selection (development days)

| checkpoint | J mean | all checks |
|---|---|---|
| `step0050` | 0.9600 | pass |
| `step0100` | 0.9464 | pass |
| `step0150` | 0.9521 | pass |
| `step0211` | 0.9473 | pass |

Chosen: `step0100`.

22-day and validation report: [finalists/report.md](finalists/report.md)

## RTS check: per-state z (ideal ~1)

| mode | state | z_rms A | z_rms B |
|---|---|---|---|
| gps | p_n | 0.96 | 0.89 |
| gps | p_e | 1.08 | 0.72 |
| gps | p_d | 1.31 | 2.53 |
| gps | v_n | 1.86 | 0.89 |
| gps | v_e | 1.91 | 0.89 |
| gps | v_d | 1.21 | 1.70 |
| gps | th_x | 1.47 | 0.78 |
| gps | th_y | 2.07 | 0.94 |
| gps | th_z | 0.62 | 0.55 |
| gps | ba_x | 2.43 | 1.27 |
| gps | ba_y | 2.42 | 1.11 |
| gps | ba_z | 0.80 | 0.93 |
| gps | bg_x | 1.12 | 0.95 |
| gps | bg_y | 0.92 | 0.65 |
| gps | bg_z | 4.89 | 2.78 |
| gps | b_fog | 0.61 | 0.57 |
| gps | wheel_scale | 0.00 | 0.00 |
| gps | grade_n | 2.20 | 1.69 |
| gps | grade_e | 1.54 | 1.56 |
| outages | p_n | 1.18 | 0.89 |
| outages | p_e | 1.84 | 0.78 |
| outages | p_d | 0.97 | 1.78 |
| outages | v_n | 1.86 | 0.89 |
| outages | v_e | 1.91 | 0.89 |
| outages | v_d | 1.21 | 1.77 |
| outages | th_x | 1.47 | 0.78 |
| outages | th_y | 2.07 | 0.94 |
| outages | th_z | 0.62 | 0.56 |
| outages | ba_x | 2.42 | 1.27 |
| outages | ba_y | 2.42 | 1.11 |
| outages | ba_z | 0.80 | 0.93 |
| outages | bg_x | 1.12 | 0.95 |
| outages | bg_y | 0.92 | 0.65 |
| outages | bg_z | 4.92 | 2.83 |
| outages | b_fog | 0.63 | 0.54 |
| outages | wheel_scale | 0.00 | 0.00 |
| outages | grade_n | 2.21 | 1.69 |
| outages | grade_e | 1.55 | 1.56 |
