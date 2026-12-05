# Phase 5 beta: summary (2026-12-05 12:12)

Training: 190 steps. Mean over the last 10 steps of the log variance multipliers u (multiplier exp(u)) and their within-chunk std (context):

| term | mean u | exp(mean u) | within-chunk std of u |
|---|---|---|---|
| gnss | -0.039 | x0.962 | 0.024 |
| wheel | -0.060 | x0.942 | 0.083 |
| lateral | -0.039 | x0.962 | 0.090 |
| acc_x | +0.174 | x1.190 | 0.112 |
| acc_y | +0.245 | x1.278 | 0.186 |

Full tables: [finalists/report.md](finalists/report.md)

## RTS check: per-state z (ideal ~1)

| mode | state | z A | z B | z C |
|---|---|---|---|---|
| gps | p_n | 0.96 | 0.89 | 0.82 |
| gps | p_e | 1.08 | 0.72 | 0.81 |
| gps | p_d | 1.31 | 2.53 | 4.73 |
| gps | v_n | 1.86 | 0.89 | 0.77 |
| gps | v_e | 1.91 | 0.89 | 0.77 |
| gps | v_d | 1.21 | 1.70 | 1.25 |
| gps | th_x | 1.47 | 0.78 | 0.71 |
| gps | th_y | 2.07 | 0.94 | 0.83 |
| gps | th_z | 0.62 | 0.55 | 0.55 |
| gps | ba_x | 2.43 | 1.27 | 1.17 |
| gps | ba_y | 2.42 | 1.11 | 0.99 |
| gps | ba_z | 0.80 | 0.93 | 0.95 |
| gps | bg_x | 1.12 | 0.95 | 0.91 |
| gps | bg_y | 0.92 | 0.65 | 0.62 |
| gps | bg_z | 4.89 | 2.78 | 2.55 |
| gps | b_fog | 0.61 | 0.57 | 0.52 |
| gps | wheel_scale | 0.00 | 0.00 | 0.00 |
| gps | grade_n | 2.20 | 1.69 | 1.72 |
| gps | grade_e | 1.54 | 1.56 | 1.58 |
| outages | p_n | 1.18 | 0.89 | 0.84 |
| outages | p_e | 1.84 | 0.78 | 0.99 |
| outages | p_d | 0.97 | 1.78 | 2.12 |
| outages | v_n | 1.86 | 0.89 | 0.77 |
| outages | v_e | 1.91 | 0.89 | 0.77 |
| outages | v_d | 1.21 | 1.77 | 1.25 |
| outages | th_x | 1.47 | 0.78 | 0.71 |
| outages | th_y | 2.07 | 0.94 | 0.83 |
| outages | th_z | 0.62 | 0.56 | 0.58 |
| outages | ba_x | 2.42 | 1.27 | 1.17 |
| outages | ba_y | 2.42 | 1.11 | 1.00 |
| outages | ba_z | 0.80 | 0.93 | 0.95 |
| outages | bg_x | 1.12 | 0.95 | 0.92 |
| outages | bg_y | 0.92 | 0.65 | 0.62 |
| outages | bg_z | 4.92 | 2.83 | 2.59 |
| outages | b_fog | 0.63 | 0.54 | 0.53 |
| outages | wheel_scale | 0.00 | 0.00 | 0.00 |
| outages | grade_n | 2.21 | 1.69 | 1.72 |
| outages | grade_e | 1.55 | 1.56 | 1.58 |
