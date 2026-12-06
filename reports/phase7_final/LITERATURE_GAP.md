# Why our filters beat the published NCLT KalmanNet numbers

*5 December 2026, after Phase 7; section 4 and the NEES correction added the same evening. Numbers: `scripts/literature_gap.py` and `scripts/gps_quality.py` → [literature_gap/](literature_gap/) (read-only: no filter runs, nothing tuned). Main comparison: [README.md](README.md), [report.md](report.md).*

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
| Horizontal position NEES (2 dof, ideal 2), pooled | GPS on / outages | 0.93 / 1.03 | 1.01 / 1.07 | 1.12 / 1.25 | not reported |
| Nodes inside the 95% position ellipse (ideal 0.95) | GPS on / outages | 0.996 / 0.996 | 0.997 / 0.997 | 0.997 / 0.995 | not reported |
| Consistency and GPS-robustness checks | both | all pass | all pass | all pass | not reported |
| J against A (rule: < 0.99 and ≥ 75% of days) | GPS on / outages | 1 / 1 | 0.992 / 0.977 | 1.008 / 0.998 | |

**Position uncertainty is conservative, not calibrated.** NEES near 1 against an ideal of 2, with 99.6% of nodes inside the 95% ellipses, means the filters report about twice the position variance they achieve. The D1 checks (mean NEES at most 4, coverage at least 85%) admit wide ellipses. The reference shares odometry with the filters and neighbouring nodes are correlated, so treat these as coverage against the released reference, not proof of calibration. An earlier version of this note gave the ideal as 1; that was wrong.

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
| Tuning on test days | No filter run on a test day before Phase 7. The day used for diagnosis in Phase 3 was 2013-02-23, a validation day (D4). **Disclosure:** Phase 1 inspected all 27 days for data conventions, and Phase 2 scored the raw GPS and the lab's odometry on every day, test days included. Those were data checks; no parameter was set from them. |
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

## 4. Further evidence (re-challenge, 5 December evening)

Three independent checks, none of which runs a filter or reads a test day. Numbers: `scripts/gps_quality.py` → [literature_gap/gps_quality.csv](literature_gap/gps_quality.csv), 22 training-phase days.

### 4a. Raw NCLT GPS: a 3 m core with km-scale outliers

The Garmin fixes a naive filter would accept (valid, fix mode ≥ 3), with the 1.15 s delay removed, against the ground-truth antenna position:

| Raw consumer GPS, mean of 22 days | Value |
|---|---|
| Median error | 3.3 m |
| p95 | 12 m |
| Fixes off by more than 10 m | 6.4% |
| Worst fix per day | 570 m on average, up to 2.3 km |
| RMSE | 23 m |
| RMSE without the fixes off by more than 10 m | 4.0 m |
| "GPS follower" (latest fix at every node, trust every fix) | RMSE 53 m |
| **A on the same days** | **RMSE 3.4 m** |

FusionCore (2026) measured the same GPS independently and reports matching values (2012-01-08: median/p95 3.7/20.1 m, against our 3.6/17.0 m). RMSE on NCLT is ruled by rare, enormous GPS outliers. A filter that rejects them lands near the 3–4 m core. One that follows some of them lands anywhere from 6 m to 100 m.

### 4b. The ground truth is not a hidden advantage

- **How it is built:** a SLAM graph over all sessions from odometry (the same wheels and FOG we use), lidar scan matching between nodes within 8 m, and RTK GPS. Between nodes it is filled in with odometry.
- **It is not the odometry:** the lab's own wheel+FOG odometry (`odometry_mu_100hz.csv`, the only baseline the lab published, no GPS) drifts from it by 1.5–3.5% of distance.
- **We score only at the optimised graph nodes,** never at odometry-filled points. Dense scoring agrees within 0.15 m.
- **The reference is good to about a metre:**
  - a lidar map localiser matches it to 0.28 m mean (Schaefer et al. 2019);
  - the RTK receiver agrees with it to about 1 m median once its ~1 s delay is removed. At the fix time the horizontal median is 2.0 m (our check, lever arm applied).
- **Every study scores against this same reference,** so it gives no one a relative advantage.

### 4c. Other published NCLT results

| Study | Sensors | FOG? | Position result |
|---|---|---|---|
| Truzman et al., OIKF (IEEE Sensors J. 2024), test day 2013-04-05 | GNSS only, outlier-robust KF | No | raw GNSS ≈ 440 m RMSE; plain KF ≈ 190 m; χ² gate ≈ 19 m; theirs ≈ 17 m |
| Song et al. (IEEE SPL 2024; SIKNet, Information Fusion 2026), our 3 test days | wheel + GPS + IMU heading | No | EKF 13.3 m; best learned 9.4 m |
| FusionCore (arXiv 2026), 12 days | IMU + wheel + GPS, 23-state UKF, χ² gate | No | ATE RMSE 9.7–98 m after alignment |
| KalmanNet (Revach et al., IEEE TSP 2022) | odometry velocity, no GPS | No | dead reckoning; not comparable |
| FoGNet (Zhao et al., IV 2020) | FOG + wheels, no GPS | Yes | dead reckoning; not comparable |
| **Ours, A** (2013-04-05 / mean of 3 test days) | FOG + wheels + IMU + GPS, gated, delay modelled | **Yes** | **3.7 / 2.8 m** |

We found no published GPS-aided NCLT filter that uses the FOG, and none in the 2–4 m range. Our result is unusual in the literature, not contradicted by it. It sits below the raw GPS median because FOG+wheel dead reckoning smooths the GPS noise and the gate removes the outliers.

## 5. What is not verified

- **Their filter and scoring code:** we read only their preprocessing, so their in-filter gating and process model are not checked, nor whether their RMSE is 2D or 3D, or which steps it covers.
- **Tails as the driver:** they publish no medians or percentiles, so this explanation is the best supported one, not a demonstrated one.
- **The decisive test (Track E, not run):**
  - either run their public code on their preprocessing and score its output with our scorer;
  - or degrade A step by step toward their setup (vendor heading instead of the FOG, 1 Hz, no delay model, a plain gate) and watch the RMSE climb.

  Use training or validation days for this, not the test days.

## Suggested wording for the write-up

> On three held-out NCLT days, starting from the reference pose and fusing a fibre-optic gyro, IMU, wheel encoders and consumer GPS, our classical error-state filter reaches about 2.8 m horizontal RMSE against the NCLT SLAM reference. That is about 4.8× lower than the classical baseline of Song et al. on the same days (13.3 m). The difference traces to sensor use (a fibre-optic gyro against the IMU's heading output, which is off by about 12° RMS), the rejection of bad GPS fixes, and GPS delay modelling. Raw NCLT GPS has a 3 m median but a 23 m RMSE from rare km-scale outliers, so published RMSEs mostly measure how many outliers a filter lets through. In both studies, learned methods land near their own classical baseline. We have not reproduced their pipeline, so the comparison is context, not a controlled result.
