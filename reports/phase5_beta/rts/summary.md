# RTS smoother check (WP6)

Graph-node position error, filter vs smoother (interior: without the last part of each segment). NEES ideal 2, cov95 ideal 0.95.

| mode | sessions | filter median / mean / p95 m | smoother median / mean / p95 m | interior filter | interior smoother | NEES filter / smoother | cov95 filter / smoother |
|---|---|---|---|---|---|---|---|
| gps | 8 | 2.51 / 2.69 / 5.04 | 2.25 / 2.40 / 4.47 | 2.49 / 2.67 | 2.19 / 2.32 | 1.50 / 1.55 | 0.984 / 0.981 |
| outages | 8 | 2.48 / 2.64 / 4.93 | 2.19 / 2.33 / 4.41 | 2.47 / 2.62 | 2.13 / 2.25 | 1.41 / 1.42 | 0.993 / 0.995 |

(session-weighted averages of per-session statistics; per session in sessions.csv)

Per error-state coordinate (interior outputs, pooled): variance kept by the smoother (1 = the future adds nothing) and the RMS of the correction over the removed standard deviation (ideal 1; >> 1: the filter is overconfident in that state).

| mode | state | var smoothed / filtered (median) | z RMS |
|---|---|---|---|
| gps | p_n | 0.724 | 0.82 |
| gps | p_e | 0.797 | 0.81 |
| gps | p_d | 1.036 | 4.73 |
| gps | v_n | 0.491 | 0.77 |
| gps | v_e | 0.488 | 0.77 |
| gps | v_d | 0.494 | 1.25 |
| gps | th_x | 0.480 | 0.71 |
| gps | th_y | 0.482 | 0.83 |
| gps | th_z | 0.687 | 0.55 |
| gps | ba_x | 0.929 | 1.17 |
| gps | ba_y | 0.930 | 0.99 |
| gps | ba_z | 0.740 | 0.95 |
| gps | bg_x | 0.578 | 0.91 |
| gps | bg_y | 0.579 | 0.62 |
| gps | bg_z | 1.000 | 2.55 |
| gps | b_fog | 0.850 | 0.52 |
| gps | wheel_scale | 1.000 | 0.00 |
| gps | grade_n | 0.497 | 1.72 |
| gps | grade_e | 0.498 | 1.58 |
| outages | p_n | 0.723 | 0.84 |
| outages | p_e | 0.816 | 0.99 |
| outages | p_d | 1.036 | 2.12 |
| outages | v_n | 0.491 | 0.77 |
| outages | v_e | 0.489 | 0.77 |
| outages | v_d | 0.493 | 1.25 |
| outages | th_x | 0.481 | 0.71 |
| outages | th_y | 0.482 | 0.83 |
| outages | th_z | 0.689 | 0.58 |
| outages | ba_x | 0.929 | 1.17 |
| outages | ba_y | 0.930 | 1.00 |
| outages | ba_z | 0.740 | 0.95 |
| outages | bg_x | 0.578 | 0.92 |
| outages | bg_y | 0.579 | 0.62 |
| outages | bg_z | 1.000 | 2.59 |
| outages | b_fog | 0.848 | 0.53 |
| outages | wheel_scale | 1.000 | 0.00 |
| outages | grade_n | 0.497 | 1.72 |
| outages | grade_e | 0.498 | 1.58 |
