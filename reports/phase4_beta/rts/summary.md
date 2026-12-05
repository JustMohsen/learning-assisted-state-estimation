# RTS smoother check (WP6)

Graph-node position error, filter vs smoother (interior: without the last part of each segment). NEES ideal 2, cov95 ideal 0.95.

| mode | sessions | filter median / mean / p95 m | smoother median / mean / p95 m | interior filter | interior smoother | NEES filter / smoother | cov95 filter / smoother |
|---|---|---|---|---|---|---|---|
| gps | 8 | 2.63 / 2.80 / 5.19 | 2.39 / 2.52 / 4.69 | 2.61 / 2.78 | 2.35 / 2.44 | 1.57 / 1.63 | 0.984 / 0.981 |
| outages | 8 | 2.59 / 2.75 / 5.15 | 2.34 / 2.45 / 4.61 | 2.58 / 2.73 | 2.26 / 2.38 | 1.48 / 1.51 | 0.993 / 0.992 |

(session-weighted averages of per-session statistics; per session in sessions.csv)

Per error-state coordinate (interior outputs, pooled): variance kept by the smoother (1 = the future adds nothing) and the RMS of the correction over the removed standard deviation (ideal 1; >> 1: the filter is overconfident in that state).

| mode | state | var smoothed / filtered (median) | z RMS |
|---|---|---|---|
| gps | p_n | 0.728 | 0.89 |
| gps | p_e | 0.804 | 0.72 |
| gps | p_d | 1.036 | 2.53 |
| gps | v_n | 0.490 | 0.89 |
| gps | v_e | 0.487 | 0.89 |
| gps | v_d | 0.493 | 1.70 |
| gps | th_x | 0.478 | 0.78 |
| gps | th_y | 0.481 | 0.94 |
| gps | th_z | 0.692 | 0.55 |
| gps | ba_x | 0.929 | 1.27 |
| gps | ba_y | 0.929 | 1.11 |
| gps | ba_z | 0.740 | 0.93 |
| gps | bg_x | 0.578 | 0.95 |
| gps | bg_y | 0.579 | 0.65 |
| gps | bg_z | 1.000 | 2.78 |
| gps | b_fog | 0.854 | 0.57 |
| gps | wheel_scale | 1.000 | 0.00 |
| gps | grade_n | 0.497 | 1.69 |
| gps | grade_e | 0.498 | 1.56 |
| outages | p_n | 0.728 | 0.89 |
| outages | p_e | 0.822 | 0.78 |
| outages | p_d | 1.036 | 1.78 |
| outages | v_n | 0.489 | 0.89 |
| outages | v_e | 0.488 | 0.89 |
| outages | v_d | 0.494 | 1.77 |
| outages | th_x | 0.479 | 0.78 |
| outages | th_y | 0.481 | 0.94 |
| outages | th_z | 0.691 | 0.56 |
| outages | ba_x | 0.929 | 1.27 |
| outages | ba_y | 0.929 | 1.11 |
| outages | ba_z | 0.740 | 0.93 |
| outages | bg_x | 0.578 | 0.95 |
| outages | bg_y | 0.579 | 0.65 |
| outages | bg_z | 1.000 | 2.83 |
| outages | b_fog | 0.851 | 0.54 |
| outages | wheel_scale | 1.000 | 0.00 |
| outages | grade_n | 0.497 | 1.69 |
| outages | grade_e | 0.498 | 1.56 |
