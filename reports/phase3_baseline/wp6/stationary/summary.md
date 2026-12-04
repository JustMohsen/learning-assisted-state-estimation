# Stationary-period check (WP6, D10)

8 sessions, 35 stops (>= 20 s at < 0.05 m/s, trimmed 2 s), 22 min in total; 6 more stops left out, where the reference has no samples or does not move at all (a held pose: 2012-01-08 31 s, 2012-02-04 40 s, 2012-02-19 24 s, 2012-08-04 17 s, 2012-10-28 20 s, 2012-11-17 56 s).

| mode | quantity | median | p90 | max |
|---|---|---|---|---|
| gps | speed_rms_mps | 0.02513 | 0.03231 | 0.04247 |
| gps | speed_max_mps | 0.08291 | 0.113 | 0.2652 |
| gps | speed_sigma_mps | 0.08631 | 0.1008 | 0.1029 |
| gps | disp_est_m | 0.2629 | 0.7796 | 5.498 |
| gps | disp_ref_m | 0.017 | 0.07897 | 0.2247 |
| gps | path_est_m | 0.5285 | 1.222 | 3.415 |
| gps | dheading_err_deg (abs) | 0.06252 | 0.2594 | 2.053 |
| gps | heading_drift_degph (abs) | 9.912 | 18.82 | 195.3 |
| gps | z_heading (abs) | 0.4588 | 0.9049 | 1.239 |
| nogps | speed_rms_mps | 0.02513 | 0.03268 | 0.0435 |
| nogps | speed_max_mps | 0.08291 | 0.1127 | 0.2641 |
| nogps | speed_sigma_mps | 0.08646 | 0.1008 | 0.1029 |
| nogps | disp_est_m | 0.194 | 0.6777 | 1.532 |
| nogps | disp_ref_m | 0.017 | 0.07897 | 0.2247 |
| nogps | path_est_m | 0.5285 | 1.245 | 3.415 |
| nogps | dheading_err_deg (abs) | 0.06176 | 0.1618 | 0.4045 |
| nogps | heading_drift_degph (abs) | 8.516 | 11.12 | 25.99 |
| nogps | z_heading (abs) | 0.09575 | 0.7991 | 1.017 |

Heading change at stops without GPS: RMS z = 0.41 (1 = the claimed heading uncertainty explains it).
