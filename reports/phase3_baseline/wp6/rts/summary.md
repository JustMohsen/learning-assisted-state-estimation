# RTS smoother check (WP6)

Graph-node position error, filter vs smoother (interior: without the last part of each segment). NEES ideal 2, cov95 ideal 0.95.

| mode | sessions | filter median / mean / p95 m | smoother median / mean / p95 m | interior filter | interior smoother | NEES filter / smoother | cov95 filter / smoother |
|---|---|---|---|---|---|---|---|
| gps | 8 | 2.86 / 2.98 / 5.40 | 2.65 / 2.72 / 4.90 | 2.84 / 2.96 | 2.61 / 2.64 | 1.72 / 1.83 | 0.972 / 0.974 |
| outages | 8 | 2.79 / 2.90 / 5.25 | 2.54 / 2.63 / 4.78 | 2.75 / 2.87 | 2.48 / 2.56 | 1.59 / 1.69 | 0.980 / 0.979 |

(session-weighted averages of per-session statistics; per session in sessions.csv)

Per error-state coordinate (interior outputs, pooled): variance kept by the smoother (1 = the future adds nothing) and the RMS of the correction over the removed standard deviation (ideal 1; >> 1: the filter is overconfident in that state).

| mode | state | var smoothed / filtered (median) | z RMS |
|---|---|---|---|
| gps | p_n | 0.738 | 0.96 |
| gps | p_e | 0.812 | 1.08 |
| gps | p_d | 1.036 | 1.31 |
| gps | v_n | 0.453 | 1.86 |
| gps | v_e | 0.448 | 1.91 |
| gps | v_d | 0.493 | 1.21 |
| gps | th_x | 0.433 | 1.47 |
| gps | th_y | 0.444 | 2.07 |
| gps | th_z | 0.703 | 0.62 |
| gps | ba_x | 0.917 | 2.43 |
| gps | ba_y | 0.917 | 2.42 |
| gps | ba_z | 0.735 | 0.80 |
| gps | bg_x | 0.576 | 1.12 |
| gps | bg_y | 0.577 | 0.92 |
| gps | bg_z | 1.000 | 4.89 |
| gps | b_fog | 0.857 | 0.61 |
| gps | wheel_scale | 1.000 | 0.00 |
| gps | grade_n | 0.496 | 2.20 |
| gps | grade_e | 0.497 | 1.54 |
| outages | p_n | 0.737 | 1.18 |
| outages | p_e | 0.828 | 1.84 |
| outages | p_d | 1.036 | 0.97 |
| outages | v_n | 0.453 | 1.86 |
| outages | v_e | 0.450 | 1.91 |
| outages | v_d | 0.493 | 1.21 |
| outages | th_x | 0.434 | 1.47 |
| outages | th_y | 0.444 | 2.07 |
| outages | th_z | 0.702 | 0.62 |
| outages | ba_x | 0.917 | 2.42 |
| outages | ba_y | 0.917 | 2.42 |
| outages | ba_z | 0.735 | 0.80 |
| outages | bg_x | 0.576 | 1.12 |
| outages | bg_y | 0.577 | 0.92 |
| outages | bg_z | 1.000 | 4.92 |
| outages | b_fog | 0.856 | 0.63 |
| outages | wheel_scale | 1.000 | 0.00 |
| outages | grade_n | 0.496 | 2.21 |
| outages | grade_e | 0.497 | 1.55 |
