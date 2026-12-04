# Phase 3 Report: the Classical ESKF (Baseline A, `baseline-a-v1`)

*4 December 2026. Plans: [PHASE_3_BASELINE.md](../../plans/PHASE_3_BASELINE.md) (original, 14–15 November) and [PHASE_3_COMPLETION.md](../../plans/PHASE_3_COMPLETION.md) (completion, WP0–WP7, decisions D1–D29). Log: [PHASE_3_WORKLOG.md](../../plans/PHASE_3_WORKLOG.md). Status: **complete, pending the user's acceptance.** The November pilot baseline (tag `baseline-a-pilot`) and its report are in the git history; its numbers appear below only for comparison.*

## Summary

Baseline A is a classical error-state Kalman filter (IMU, FOG, wheel encoders, consumer GPS) that is **accurate and honest about its uncertainty**. The goal of the completion work was a filter whose accuracy and consistency improve together because the model structure is right, not because one noise level is inflated to cover another error.

On the 22 training days (full sessions), against the pilot:

| | Pilot (`baseline-a-pilot`) | **Baseline A (`baseline-a-v1`)** |
|---|---|---|
| Position median / p95, all sensors | 3.09 / 7.71 m | **2.78 / 6.22 m** |
| Position NEES mean (2 dof, ideal 2) / 95% coverage (ideal 0.95) | 48.7 / 0.14 | **1.92 / 0.945** |
| Heading RMSE / heading NEES (ideal 1) | 1.91° / 25.1 | **1.43° / 1.30** |
| Drift over 60 s (graph-node relative pose error) | 3.34 m | **1.65 m** |
| Injected outages: median error 120 s after the outage start | 4.60 m | **3.30 m** |
| Confident-wrong excursions (D22) | – (not measured) | **none** |
| No-GPS dead reckoning, normalised errors 10–600 s (D1 band 0.7–1.5) | 8.9 / 7.9 at 600 s, NEES 165 (development days) | **0.83–1.33 at every horizon** |

Every acceptance check (D1, D1a/D22) passes on all 22 training days in both GPS modes.

**Validation days (WP7, one pass):**
- All sensors: median / p95 1.94 / 5.05 m on 2013-01-10 and 2.99 / 5.57 m on 2013-02-23 (pilot: 3.98 / 6.32 and 4.30 / **65.9 m**). Heading 1.2°, NEES 1.51, coverage 0.99, every check passes.
- Injected outages: 3.5 m median error 120 s into an outage (pilot 6.1 m).
- No GPS: 1.6 m median on 2013-01-10. On 2013-02-23 it is 43 m, from a FOG offset that only GPS can observe.

The noise values are **not tuned for accuracy** (user decision D29). The WP5 search found a configuration ~14% more accurate in median on the training days (GPS error σ ×0.7, accelerometer noise ×5.6). It absorbs unmodelled motion into inflated noise, leaves the no-GPS band and produces 200–227 s confident-wrong excursions on the two hardest GPS days. On the validation days it is **less** accurate than Baseline A and fails coverage on 2013-02-23. That gain is left for the learned part of the project (Phase 4) to earn honestly.

## 1. What was built

An error-state Kalman filter in PyTorch (float64, batch-first; `src/lase/filter/`), configured entirely by [configs/parameters.yaml](../../configs/parameters.yaml), where every value is named, commented and sourced (`[measured]`, `[datasheet]`, `[tuned]`, `[design]`, `[user decision]`).

| Part | Design |
|---|---|
| State | IMU position, velocity, attitude (quaternion), accelerometer / gyro / FOG biases, wheel-speed scale, GPS error (2 Gauss–Markov processes per axis, off), terrain gradient. 23 error coordinates. The wheel scale is a Schmidt *consider* state fixed from a date trend. |
| Propagation | Midpoint IMU integration; body-z rotation from the FOG (inverse-variance fusion with the gyro z); exact first-order transition (= autograd to 1e-8); Earth-rate compensation (D7). FOG-bias prior centred on the measured effective drift, +8.5°/h, σ 7.8°/h (D7). |
| Wheel update | Forward speed at the axle with lever arm, scale and the encoder pitch-rate term (reported speed = s·v + R_w·q, R_w = 0.24 m). χ² gate with a 0.25 s rejection-run limit (D9). |
| Constraints | Soft lateral no-slip (σ 0.2 m/s) and vertical velocity with a terrain-gradient state (`grade` mode). |
| Consider directions (D8) | Wheel and constraint updates leave world yaw, the FOG bias and position unchanged (`heading_consider`, `position_consider`): odometry-like dead reckoning, honest heading. |
| GPS update | Horizontal antenna position at 1 Hz, **1.15 s reporting delay** modelled as p_ant − L·v (D16). **Correlation-aware σ per fix** (WP2 candidate B, D19): the measured two-time-scale error (fast 2.55 m / 23 s, slow 1.39 m / 950 s, white 0.3 m) sets the update weight from the time since the last accepted fix; the gate and NIS use the single-fix covariance (D14). |
| GPS robustness | 99.9% gate; re-acquisition after a gap needs 5 consistent, plausible fixes; fixes in the first 15 s after a gap are not used for re-acquisition (R2); **no time-based recovery** (R1): the honest gate decides (D23). |
| Learned interface | `HeadOutputs` (bias drift, wheel residual, variance multipliers) with neutral values, so the learned methods reuse this code. |
| Output | `NavEstimate` at the axle centre with a 5×5 covariance, scored only through the evaluation harness. |
| Tools | Scorecard (`scripts/scorecard.py`: graph-node accuracy, NEES by GPS age, NIS, innovation whiteness, GPS diagnostics, D1 / D22 checks); no-GPS consistency band (`lase.evaluation.dead_reckoning`); RTS smoother (`lase.filter.smoother`, `scripts/rts_check.py`); stationary-period check (`scripts/stationary_check.py`); WP5 search driver (`scripts/wp5_search.py`, `wp5_runner.py`, `wp5_finalists.py`); WP7 evaluation (`scripts/wp7_validation.py`). |

## 2. How it was checked

| Check | Result |
|---|---|
| Propagation mean vs NumPy strapdown | Equal to 1e-9 over 300 irregular steps |
| Transition F, update Jacobians vs autograd | Equal to 1e-8 / 1e-10 (incl. the GPS delay term and the course update) |
| Sequential updates vs batch weighted least squares | Equal to 1e-10 |
| Propagated covariance vs Monte Carlo (400 runs) | Variance ratios 0.88–1.15 |
| Matched-noise simulation (class defaults) | NEES 2.25 (ideal 2); clean 3 cm RMSE |
| Simulator ↔ filter wheel and GPS models | Tied by tests (wheel model incl. the rocking term; simulated fixes match the filter's delayed GPS prediction within 0.1 m) |
| RTS smoother | Equal to a textbook RTS on a linear-Gaussian model (1e-9); beats the filter on the matched simulation (RMSE < 0.9×) with a sane NEES |
| Acceptance on real data | Graph-node NEES and 95% coverage (D1), no-GPS band at 10–600 s (D1), confident-wrong excursions and good-fix lock-outs (D22), every training day, both GPS modes |

Tests: 156 unit and 34 validation tests pass.

## 3. Results

Accuracy is the horizontal position error at the graph nodes (LiDAR/RTK-anchored reference poses); "drift" is the 60 s relative pose error between graph nodes. Modes: **all sensors**; **injected outages** (GPS withheld in up to 9 seeded windows of 30 / 60 / 120 s per session); **no GPS**.

### 3.1 Training days (22 full sessions; `wp5/finalists/reference`)

| Mode | Median / mean / p95 m | Heading RMSE | NEES mean / cov95 | Heading NEES | Drift 60 s | Excursions | Good fixes locked out (max) |
|---|---|---|---|---|---|---|---|
| All sensors | 2.78 / 3.03 / 6.22 | 1.43° | 1.92 / 0.945 | 1.30 | 1.65 m | none | 14 (limit 30) |
| Injected outages | 2.81 / 3.06 / 6.24 | 1.44° | 1.91 / 0.945 | 1.29 | 1.72 m | none | 14 |

Injected outages: median error 3.30 m at 120 s after the outage start.

**No-GPS dead reckoning** (22 days × 4 reference starts; normalised RMS, ideal 1, D1 band 0.7–1.5): in band at every horizon, score (mean |ln z|) 0.114.

| Horizon | 10 s | 30 s | 60 s | 120 s | 300 s | 600 s |
|---|---|---|---|---|---|---|
| z along-track | 1.33 | 1.30 | 1.18 | 1.00 | 0.89 | 0.83 |
| z cross-track | 0.90 | 0.83 | 0.99 | 0.96 | 0.96 | 0.89 |
| heading √NEES | 0.99 | 1.11 | 0.92 | 1.15 | 1.12 | 0.92 |
| error along / cross (RMS) | 0.21 / 0.25 m | 0.45 / 0.52 m | 0.75 / 0.97 m | 1.47 / 1.46 m | 2.56 / 2.54 m | 4.01 / 3.25 m |

The remaining tilt: slightly overconfident along-track at 10–60 s (1.2–1.3), slightly under-confident late (0.83 at 600 s).

### 3.2 Validation days (WP7; `wp7/`)

One pass over both validation days (D4), with the configuration frozen beforehand (D29). 2013-01-10 (17 min) had not been used since the November pilot. 2013-02-23 (80 min) was diagnosed in WP3, so it confirms rather than tests blind.

| Baseline A | 2013-01-10: median / p95 | 2013-02-23: median / p95 | Heading RMSE | Pooled NEES / cov95 | D1 / D22 |
|---|---|---|---|---|---|
| **All sensors** | **1.94 / 5.05 m** (pilot 3.98 / 6.32) | **2.99 / 5.57 m** (pilot 4.30 / 65.9) | 1.35° / 1.14° | 1.51 / 0.991 | all pass (no excursion, ≤ 8 good fixes locked out) |
| **Injected outages** | **1.48 / 3.65 m** (pilot 4.41 / 6.96) | **2.75 / 5.45 m** (pilot 4.27 / 67.8) | 1.20° / 1.19° | 1.29 / 0.994 | all pass |
| **No GPS** | **1.64 / 5.76 m** (pilot 12.6 / 29.3) | **42.6 / 124 m** (pilot 136 / 366) | 1.25° / 14.3° (pilot 2.2° / 39.0°) | – | band below |
| Without the lateral constraint, all sensors | 11.6 / 59.9 m | 14.2 / 112 m | 1.16° / 5.15° | 4.30 / 0.77 | fails all four |
| Raw GPS (comparison) | 4.65 / 11.3 m | 4.44 / 21.4 m | 31° / 39° (course) | | |
| NCLT wheel + FOG odometry, no GPS (comparison) | 11.9 / 34.7 m | 90.1 / 255 m | 3.5° / 27.2° | | |

**Injected GPS outages** (11 windows on the two days; `wp7/outage_growth.png`): median error 2.83 m at 10 s, 3.20 at 30 s, 3.23 at 60 s, **3.50 m at 120 s** (pilot 4.0 → 6.1 m); p90 4.86 m at 120 s. NCLT odometry re-anchored on the true pose at each outage start (diagnostic, perfect start): 4.36 m at 120 s.

Reading:
- With GPS, Baseline A beats raw GPS by a third to a half in median and 2–4× in p95, and every acceptance check passes on both days. The pilot's 2013-02-23 failure (p95 66 m) is gone.
- In outages its error grows by ~0.7 m from 10 s to 120 s. At 120 s it is below odometry restarted from a perfect pose.
- Without GPS, 2013-01-10 is 8× better than the pilot. On 2013-02-23 the 80-min run still drifts 14° in heading (pilot 39°). That day's FOG offset lies outside the FOG-bias prior (+8.5 ± 7.8°/h), and only GPS observes it (limitation 4). Over the full 80 minutes the claimed uncertainty does not cover it: heading NEES 3.5, position NEES 5.5, cov95 0.80.
- The lateral constraint stays essential: without it the filter's velocity runs away and the gate then locks out good GPS (474–544 fixes).

**No-GPS band on the validation days** (`wp7/dr_summary.csv`): only 6 runs (5 at 300–600 s), because 2013-01-10 is short, so each RMS has ±30% sampling scatter. Score 0.374, not in band. The misses are on the safe side: under-confident at 30–60 s (z 0.29–0.68, errors 0.2–0.6 m). At 120–600 s the values are 0.86–1.08, and the heading reaches 1.46 at 600 s (the 2013-02-23 FOG offset). On the 22 training days (88 runs) the band holds at every horizon (section 3.1).

**The WP5 optimum on the validation days** (same pass; not adopted, D29) is *worse* than Baseline A. With all sensors, median / p95 2.96 / 6.03 m against 2.82 / 5.55 m. In outages, 3.00 / 6.83 m against 2.55 / 5.28 m. On 2013-02-23 it fails coverage (0.81–0.84) and the excursion check (26–33 s). Its 14% training-day gain does not carry over to unseen days.

### 3.3 Simulation (WP6; `sim_scenarios_wp6-reference.json`, 2013-01-10 trajectory)

| Scenario | Pilot: median / p95, NEES | **Baseline A: median / p95, NEES** |
|---|---|---|
| clean | 0.36 / 1.26 m, 1.2 | 1.33 / 3.41 m, 0.71 |
| matched | 0.48 / 1.29 m, 1.3 | 0.95 / 2.49 m, 0.48 |
| nominal (correlated GPS) | 1.78 / 4.63 m, 21.3 | 1.14 / 3.42 m, **0.96** |
| slip | 1.86 / 3.23 m, 13.6 | 3.18 / 6.75 m, 3.73 |
| gps_degraded | 2.27 / 5.20 m, 18.9 | 1.26 / 2.85 m, **0.65** |
| realistic (fitted to the real data; now with the 1.15 s GPS delay) | 1.69 / 3.36 m, **10.5** | 1.03 / 4.25 m, **0.69** |

The realistic-scenario NEES falls from 10.5 (overconfident) to 0.69 (slightly under-confident). Baseline A is built for the real sensors: its GPS model expects correlated errors and its FOG-bias prior is centred at +8.5°/h, so on the idealised scenarios (clean, matched: white GPS, no FOG offset) it is less accurate and under-confident. The class defaults still reproduce the textbook results there (clean 3 cm, matched NEES 2.25; `sim_scenarios_defaults.json`). The realistic scenario's wheel noise was re-checked after the simulator gained the rocking term: removing it from the real residuals raises their robust σ (0.035 → 0.040 m/s), so the fitted 0.05 m/s does not double-count it (`sim_fit_wheels.json`).

### 3.4 Stationary periods (WP6; `wp6/stationary/`)

Stops as in WP1.4 (mean wheel speed < 0.05 m/s for ≥ 20 s, trimmed 2 s), 8 development days, with and without GPS: 35 stops, 22 min. Six more are left out because the reference holds a fixed pose there (no samples, or bit-identical poses). On 2012-08-04 the Segway pivots 33° in place by the FOG and the wheels while the reference does not move. The filter follows the FOG, and only the reference makes it look like a 33° error.

| At stops, no GPS | Estimate | Reference |
|---|---|---|
| Net displacement, median / p90 / max | 0.19 / 0.68 / 1.53 m | 0.017 / 0.079 / 0.22 m |
| Path length (integrated speed), median | 0.53 m | – |
| Speed RMS / claimed σ | 0.025 / 0.086 m/s | – |
| Heading change error, median / p90 / max | 0.06 / 0.16 / 0.40° | – |
| Heading z (error / claimed σ growth), RMS | 0.41 | ideal 1 |

**Heading at rest is right and honest.** **Position creeps** by ~0.3 m per minute of standstill: the filter follows the wheels' balancing jitter (0.025 m/s RMS, as WP1.4 measured on the raw wheels) and its back-and-forth does not quite cancel. With GPS, the estimate also moves when fixes pull it (up to 5.5 m on one stop). A zero-velocity update would hold it; by user decision D10 the standstill behaviour is unchanged in Phase 3 (limitation 2).

### 3.5 RTS smoother (WP6; `wp6/rts/`)

A fixed-interval Rauch–Tung–Striebel smoother over 300 s segments of each run (`lase.filter.smoother`), on the filter's own steps, 8 development days. "Interior" leaves out the last 60 s of each segment, where the smoother has little future data.

| Mode | Filter: median / mean / p95 (interior median / mean) | Smoother | NEES / cov95, filter → smoother |
|---|---|---|---|
| All sensors | 2.86 / 2.98 / 5.40 m (2.84 / 2.96) | **2.65 / 2.72 / 4.90 m (2.61 / 2.64)** | 1.72 / 0.972 → 1.83 / 0.974 |
| Injected outages | 2.79 / 2.90 / 5.25 m (2.75 / 2.87) | **2.54 / 2.63 / 4.78 m (2.48 / 2.56)** | 1.59 / 0.980 → 1.69 / 0.979 |

The smoother is 8–11% more accurate and stays consistent: better on 7 of 8 days, equal on 2012-08-04, worse on 2012-11-17 (1.26 → 1.48 m, the day where the filter is most under-confident, NEES 0.45).

**Which states is the filter overconfident in?** Per error-state coordinate: the smoother's correction divided by the standard deviation the future data removes (ideal RMS 1; > 1 means the filter claimed more certainty than it had). All sensors, interior outputs:

| | Position n / e | Heading | FOG bias | Velocity n / e | Roll / pitch | Accelerometer bias x / y | Terrain grade n / e |
|---|---|---|---|---|---|---|---|
| z RMS | 0.96 / 1.08 | 0.62 | 0.61 | 1.86 / 1.91 | 1.47 / 2.07 | 2.43 / 2.42 | 2.20 / 1.54 |

The outputs (position, heading) and the FOG bias are honest. The overconfidence sits in the **pitch/vertical channel**: velocity, pitch, the accelerometer biases and the terrain gradient, about 2×. That is the Segway's balancing motion, which the propagation model does not contain and the honest accelerometer noise (D29) does not cover. The WP5 optimum covered it with 5.6× the noise. (The gyro z bias shows z 4.9 but its variance is not reduced at all, ratio 1.00: the FOG observes body-z rotation, so that number has no meaning.)

### 3.6 What tuning for accuracy would buy (WP5; D29)

The WP5 coordinate search (`wp5/decisions.md`; 8 development days, injected-outage mode; objective D24) moved three things: the start priors (0.5 m / 0.3 m/s → 0.1 m / 0.15 m/s, chosen on the no-GPS band, **adopted**), the GPS error σ (×0.7) and the accelerometer noise density (×5.6, 0.05 → 0.28). It kept Earth rate on (off: 13% worse), the vertical mode, the encoder pitch coefficient, the gate and the bias random walks.

On all 22 training days (`wp5/finalists/report.md`):

| | Baseline A | WP5 optimum (not adopted) |
|---|---|---|
| All sensors: median / p95 | 2.78 / 6.22 m | 2.38 / 5.76 m (−14% / −7%; better on 16/22 days) |
| Injected outages: median / p95 | 2.81 / 6.24 m | 2.44 / 5.87 m (−13% / −6%; 18/22 days; split-half stable) |
| Position NEES / cov95 | 1.92 / 0.945 | 2.03 / 0.944 |
| Heading NEES | 1.30 | 1.77 |
| Confident-wrong excursions | none | **227 s on 2012-01-15, 203–210 s on 2012-03-17 (fails D22)** |
| No-GPS band | in band (0.83–1.33) | out (cross-track 0.65) |
| Validation days (WP7), all sensors / outages: median / p95 | 2.82 / 5.55, 2.55 / 5.28 m | 2.96 / 6.03, 3.00 / 6.83 m; fails coverage and excursions on 2013-02-23 |

It does not generalise either: on the validation days it is less accurate than Baseline A (section 3.2). Why it is not adopted (D29, decided before the validation pass): the noise values are kept physical. The accelerometer's own white noise is 2–5e-4 m/s²/√Hz (measured at rest); 0.05 already covers unmodelled motion (the Segway's balancing, sampled at 50 Hz), and 0.28 covers more of it, by making the filter lean on the wheels and constraints. The tighter GPS σ is overconfident exactly when GPS goes bad, on the two hardest GPS days, which are not in the development set. **This is the Phase 4 target:** a learned, motion- and context-dependent noise model should recover these ~14% without losing consistency.

## 4. What changed since the pilot (completion WP0–WP6)

| Step | Problem | Change | Effect (22 training days) |
|---|---|---|---|
| WP0 | No common yardstick | Scorecard on full sessions; development set (8 days); graph-node NEES | Pilot: median 3.09 m, NEES 49, cov95 0.14 |
| WP1 | Dead reckoning overconfident by structure (GPS-free heading 2–3× worse than raw FOG) | Consider directions (D8); wheel-gate run limit (D9); FOG-bias prior centred on the measured drift (D7) | GPS-free at 600 s (development days): errors 19 → 4.6 m, NEES 165 → 1.4; median 3.09 → 2.81 m, NEES 49 → 36 |
| WP2 | Correlated GPS error treated as white (60 s of fixes ≈ 1.7 independent ones); 1.15 s reporting delay | Delay model (D16); correlation-aware σ per fix (B, D19) | NEES 36 → 2.45, cov95 0.20 → 0.95, heading NEES 17 → 1.31, p95 7.40 → 6.56 m |
| WP3 | Time-based GPS recovery took bad fixes (6 of 9 harmful); 2013-02-23 p95 66 m | No recovery (R1) and a 15 s settling time (R2) (D23) | No excursions; NEES 1.88; p95 6.56 → 6.22 m; 2013-02-23 p95 65.3 → 5.6 m |
| WP4 | GPS speed/course unused | Investigated; the course update is worse on every headline | Not adopted (D21); code off by default |
| WP5 | Remaining scalars never tuned on full sessions | Coordinate search; start priors adopted; noise values kept honest (D29) | No-GPS band in D1 at every horizon |
| WP6 | Missing validation checks | Simulation re-run, stationary check, RTS smoother | Sections 3.3–3.5 |

## 5. Known limitations (for Phase 4)

1. **Unmodelled pitch dynamics** (sections 3.5, 3.6): the Segway's balancing motion is not in the propagation model. The internal velocity, pitch, accelerometer-bias and terrain-gradient estimates are ~2× overconfident (RTS), although position and heading stay honest; inflating the accelerometer noise to cover it would buy ~14% in median at the cost of consistency on bad-GPS days. The INS velocity runaways of WP1 have the same root.
2. **Standstill drift** (section 3.4): no zero-velocity update (D10, user decision).
3. **Consistent-bias re-acquisition after a gap** (2012-03-17; D26): re-acquisition locks on a consistent but biased fix cluster; bounded (11 → 16 m), no excursion.
4. **FOG bias without GPS is a sensor limitation** (WP1.4): standstill yaw rate does not reveal it, and the per-session offset (σ 7.8°/h around +8.5°/h) is only observable through GPS. On 2013-02-23 the offset lies outside the prior: 80 min without GPS drift 14° in heading, and the claimed uncertainty does not cover it (heading NEES 3.5).
5. **Compute:** 8–17 min per full session per process (Python loop, batch 1); Phase 4 training needs batching or compilation.

## 6. Reproduce

```bash
uv run pytest tests/unit tests/validation                       # 156 unit + 34 validation tests
uv run python scripts/scorecard.py NAME --all --modes gps,outages     # 22 training days (scorecard/NAME)
uv run python scripts/wp5_runner.py                              # the WP5 search, batch by batch (wp5/)
uv run python scripts/wp5_finalists.py                           # 22-day finalists, band, split-half (wp5/finalists)
uv run python scripts/sim_baseline.py --override FILE --tag TAG  # simulation scenarios
uv run python scripts/stationary_check.py OUT                     # stationary periods (development days)
uv run python scripts/rts_check.py OUT                            # RTS smoother (development days)
uv run python scripts/wp7_validation.py                          # validation days (WP7; with the user, D4)
```
