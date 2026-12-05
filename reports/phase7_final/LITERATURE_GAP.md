# Why our filters beat the published NCLT KalmanNet numbers

*5 December 2026, after Phase 7. Numbers: `scripts/literature_gap.py` → [literature_gap/](literature_gap/) (read-only: no filter runs, nothing tuned). Main comparison: [README.md](README.md), [report.md](report.md).*

## The question

On the three test days our filters reach about **2.8 m** position RMSE. Song et al. publish **13.3 m** for their wheel+GPS EKF and **9.4–10.9 m** for their KalmanNet variants. A gap that large calls for an explanation before it is trusted.

## Short answer

- **The gap is between the classical filters, not the learned ones.**
  - Song et al. report a classical baseline, their wheel+GPS EKF, at 13.3 m. Our classical filter A gets 2.8 m, about **4.8×** better.
  - In both studies the learned methods land near their own classical baseline. Theirs improve on it by about 30% (13.3 → 9.4 m); ours change test-day accuracy by about 1%.
- **We found no leakage.**
- **The gap traces to sensor use and GPS handling:**
  - the heading input (a fibre-optic gyro against the IMU's own heading, which is off by about 12° RMS);
  - rejection of bad GPS fixes;
  - GPS delay modelling;
  - a small frame bias in their GPS.
- **Not yet verified:** we have not rerun their filter.

## 1. Test-day comparison

Means over the 3 test days. "GPS on": GPS throughout. "Outages": 9 injected GPS outages per day. "No GPS": GPS cut at 4 start times per day, giving 12 runs per horizon.

| Measure | Mode | A (classic) | B (learned constants) | C (GRU) | Song et al. |
|---|---|---|---|---|---|
| Position RMSE (m) | GPS on | 2.79 | 2.78 | 2.78 | EKF 13.33; KalmanNet 10.14 / 10.77; Split-KalmanNet 10.89; SIKNet 9.37 |
| | outages | 3.03 | 2.97 | 3.04 | not reported |
| Median position error (m), pooled | GPS on | 2.21 | 2.19 | 2.31 | not reported |
| | outages | 2.41 | 2.40 | 2.47 | not reported |
| p95 position error (m), pooled | GPS on | 5.09 | 5.21 | 5.09 | not reported |
| | outages | 5.53 | 5.36 | 5.42 | not reported |
| Error 30 / 60 / 120 s into an outage (m) | outages | 3.02 / 2.90 / 2.92 | 2.67 / 2.69 / 2.87 | 2.60 / 2.78 / 2.86 | not reported |
| RMS error 2 / 10 min after GPS is cut (m) | no GPS | 2.49 / 10.3 | 2.42 / 10.4 | 2.44 / 10.5 | not reported |
| Heading RMSE (°), pooled | GPS on | 1.72 | 1.71 | 1.70 | not reported |
| Velocity RMSE (m/s) | both | 0.212 | 0.201 | 0.201 | not reported |
| Drift over 60 s windows (m) | GPS on | 2.05 | 2.04 | 2.03 | not reported |
| Position NEES (ideal ≈ 1), pooled | GPS on / outages | 0.93 / 1.03 | 1.01 / 1.07 | 1.12 / 1.25 | not reported |
| Consistency and GPS-robustness checks | both | all pass | all pass | all pass | not reported |
| J against A (rule: < 0.99 and ≥ 75% of days) | GPS on / outages | 1 / 1 | 0.992 / 0.977 | 1.008 / 0.998 | |

Song et al.'s table ("RMSE in Meters for Different Methods on Test Dataset", FilterNet repository) gives only position RMSE per day, with GPS.

### Per day: position RMSE (m), GPS on

| Day | A | B | C | Song EKF | KalmanNet (arch. 1) | SIKNet (their best) |
|---|---|---|---|---|---|---|
| 2012-11-04 | 2.21 | 2.31 | 2.44 | 18.76 | 15.52 | 14.43 |
| 2012-11-16 | 2.49 | 2.44 | 2.45 | 12.29 | 7.81 | 7.69 |
| 2013-04-05 | 3.67 | 3.59 | 3.46 | 8.94 | 7.09 | 6.00 |
| Average | 2.79 | 2.78 | 2.78 | 13.33 | 10.14 | 9.37 |

## 2. Leakage checks: none found

| Possible leak | Finding |
|---|---|
| RTK GPS or ground truth as a filter input | The filter reads only consumer GPS (`gps.csv`, `lase.data.session.load_inputs`). RTK is loaded only by `load_diagnostics`, for analysis. |
| A friendlier scoring subset | Whole sessions are scored: node coverage 1.0, 70–82 min a day, about 970 nodes. The dense-reference RMSE agrees within 0.15 m. |
| Aligning the estimate to ground truth before scoring | The scoring code fits no alignment. Scoring starts 10 s after the start. |
| A GPS frame fitted to data | The frame origin, Earth radii and GPS lever arm come from the NCLT paper (`configs/data/nclt_calibration.yaml`). |
| Tuning on test days | No test-day run before Phase 7. The day used for diagnosis in Phase 3 was 2013-02-23, a validation day (D4). |
| A head start | Both start from the ground-truth pose. Song et al. initialise position and yaw from ground truth too. |
| Calibration from the same dataset | The GPS error model, wheel-scale trend and FOG bias prior were measured on the 22 training days only. This is ordinary calibration; Song et al. also train on NCLT training days. |

## 3. What their classical filter does differently

From Song et al.'s public preprocessing (`data/NCLT/preprocess.py`) and two measurements of our own:

| Ingredient | Song et al. | Ours | Size of effect |
|---|---|---|---|
| **Heading source** | The IMU's own heading output (`ms25_euler`, magnetometer-aided) | Fibre-optic gyro inside a 23-state filter | **Measured:** their heading input is off by **10.7–12.4° RMS** per test day (median ~5°, p95 18–22°, spikes of 87–179°), even after removing the best constant offset (~7°). Our filters' heading RMSE is **1.7°**. |
| **Bad GPS fixes** | Preprocessing drops only fix mode < 3 and fixes outside a box around campus | Chi-square gate on a correlated GPS error model; a 5-fix re-acquisition rule; no forced acceptance after a timeout | Our own November pilot filter, with the same sensors, had p95 **66 m** on 2013-02-23. Removing its timeout-based acceptance alone gave **5.6 m** (Phase 3 WP3). On the test days A accepted no gross fix. |
| **GPS reporting delay** | Not modelled: the latest fix at each 1 Hz step | Measured 1.15 s delay, modelled | About 1–2 m along-track at walking speed. Delay plus correlation modelling: NEES 36 → 2.45, p95 7.4 → 6.6 m (Phase 3 WP2). |
| **GPS frame** | Linearised at their own origin plus hand-set offsets onto the ground-truth frame | The NCLT paper's projection | **Measured:** their offsets are off by (1.07, 1.41) m north/east, a constant **1.8 m** GPS bias. On its own it would lift 2.8 m to about 3.3 m. |
| **Model and rate** | Planar 6-state filter at 1 Hz, nearest sample | 23-state ESKF at sensor rate (IMU and FOG biases, wheel-scale trend, terrain grade, GPS error states) | Smaller effects, not separated |

**How a few bad minutes make a 15 m RMSE.** Suppose a filter follows bad GPS at about 60 m error for 5 minutes of an 80-minute session. That alone gives an RMSE of √(5/80 × 60²) ≈ 15 m, the size of Song et al.'s per-day numbers (6–19 m) and the failure our own pilot showed. RMSE is ruled by such episodes. A's worst error on any test day is 6–8 m.

## 4. What is not verified

- **Their filter and scoring code:** we read only their preprocessing, so their in-filter gating and process model are not checked, nor whether their RMSE is 2D or 3D, or which steps it covers.
- **Tails as the driver:** they publish no medians or percentiles, so this explanation is the best supported one, not a demonstrated one.
- **The decisive test (Track E, not run):**
  - either run their public code on their preprocessing and score its output with our scorer;
  - or degrade A step by step toward their setup (vendor heading instead of the FOG, 1 Hz, no delay model, a plain gate) and watch the RMSE climb.

  Use training or validation days for this, not the test days.

## Suggested wording for the write-up

> Our classical baseline is about 4.8× more accurate than the classical baseline of Song et al. on the same three test days (2.8 m against 13.3 m position RMSE). The difference traces to sensor use (a fibre-optic gyro against the IMU's heading output, which is off by about 12° RMS), the handling of bad GPS fixes, and GPS delay modelling. In both studies, learned methods land near their own classical baseline. We have not reproduced their pipeline, so the comparison is context, not a controlled result.
