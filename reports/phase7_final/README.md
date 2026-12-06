# Phase 7: final comparison of A, B and C (beta scope)

*5 December 2026. Full tables: [report.md](report.md). Protocol: [plans/PHASE_4_BETA.md §4b](../../plans/PHASE_4_BETA.md), pre-registered in [preregistration.json](preregistration.json) (committed before any test result). Code: `scripts/phase7_final.py`.*

## The three methods

| | Method | What is learned | Phase report |
|---|---|---|---|
| **A** | Analytical error-state Kalman filter (IMU + FOG + wheels + GPS, measured GPS error model) | nothing: physical and measured noise values | [Phase 3](../phase3_baseline/README.md) |
| **B** | A with 10 noise constants learned by gradient descent through the filter (objective v2: task loss + error NLL) | 10 scalars | [Phase 4 beta](../phase4_beta/README.md) |
| **C** | B with a causal GRU (4,965 parameters) that modulates 5 noise terms per step from sensor context | a small network | [Phase 5 beta](../phase5_beta/README.md) |

The test days (2012-11-04, 2012-11-16, 2013-04-05) ran **once**, for all three methods together, after all three were frozen. That was the user's decision of 5 December, 02:15.

**Final C.** Phase 5 v2 later retrained C with validation-based checkpoint choice (c1, step 50). It ran once on the test and validation days on 5–6 December; see [Addendum: the final C](#addendum-the-final-c-phase-5-v2-run-once). The tables below are the beta C.

## Headline results

### Median position error (m) on every split; graph nodes, pooled per split

| Split | Mode | A | B | C |
|---|---|---|---|---|
| Training (22 days; B, C fitted on 9) | GPS | 2.78 | 2.59 | **2.47** |
| | Outages | 2.81 | 2.63 | **2.53** |
| Validation (2 days) | GPS | **2.46** | 2.50 | 2.65 |
| | Outages | **2.12** | 2.15 | 2.19 |
| **Test (3 days, once)** | GPS | 2.21 | **2.19** | 2.31 |
| | Outages | 2.41 | **2.40** | 2.47 |

On validation, the rows are means of the two per-day values. Training and test rows are pooled over nodes.

### J by the tuning rule (1 = equal; lower is better; the rule: J < 0.99 and better on ≥ 75% of the days)

| Comparison | Training: GPS / outages | Test: GPS / outages |
|---|---|---|
| B vs A | **0.934 / 0.937, pass** | 0.992 / 0.977 (2/3 days), fail |
| C vs A | **0.900 / 0.910, pass** | 1.008 / 0.998 (2/3 days), fail |
| C vs B (value of context) | **0.964 / 0.971, pass** | 1.016 / 1.021 (1/3 and 0/3 days), fail |

### Consistency and robustness

All three methods pass every D1 consistency check and every D22 GPS-robustness check (NEES, 95% coverage, excursions, lock-out), on the training, validation and test days, in both modes.

The position checks pass with room to spare because the position uncertainty is **conservative**. Horizontal NEES has 2 degrees of freedom (ideal mean 2); the test-day means are 0.93–1.25, and 99.5–99.7% of nodes fall inside the 95% ellipses. The D1 thresholds (mean at most 4, coverage at least 85%) admit such wide ellipses.

## Reading

1. **All three filters are accurate and on the safe side.** Median errors are 2.2–2.8 m, with every consistency and GPS-robustness check passing on every split; the position uncertainty is conservative (about twice the achieved variance). That's the main achievement, and it comes from the analytical design of A (Phase 3).
2. **Learning helps where it was fitted, and the gain doesn't survive held-out days.**
   - On the training days, B improves on A by 6–7% and C by 9–11%, both passing the rule.
   - On the validation and test days, the three are within about ±5% of each other, and no method passes the rule against another.
   - B's held-out changes point mostly the right way (test, outage mode: J 0.977, p95 −3.1%; validation p95 −3%), but they're within noise.
   - C's context adds nothing on held-out days. Its median is worst on validation, and its NEES rises a little (test 1.12–1.25 vs A's ~1.0).
3. **B's real gain is structural.** The RTS smoother check shows B makes the pitch block honest: velocity, roll, pitch and accelerometer-bias z go from 1.5–2.4 to 0.8–1.3, which horizontal position metrics don't capture.
4. **The central question, at beta scope.** Context-dependent noise adaptation (C) **did not** beat the best fixed settings (B) on held-out days. With 9 training days, one seed and ~5k parameters, the context mapping fits the training days' situations and doesn't transfer.
5. **Shared limitation: GPS-free heading on the test days.**
   - All three methods are outside the no-GPS band on the test days, with heading z up to 2.1.
   - One run on 2012-11-16 dominates, with heading NEES 25. Without it, heading z is 1.57.
   - There are only 12 runs per horizon. GPS-free heading rests on the FOG-bias model, which no learned method touched.
6. **Literature context, not like-for-like:**
   - Our filters average 2.8 m position RMSE on Song et al.'s three test days.
   - Their published numbers are 13.3 m for their wheel+GPS EKF and 9.4 m for their best KalmanNet.
   - The protocols differ (sensor rate with the FOG and the measured GPS error model, against 1 Hz with gated GPS and vendor heading), so the ~3–4× gap reflects the sensor model and fusion design as much as the method.
   - **Follow-up ([LITERATURE_GAP.md](LITERATURE_GAP.md)):**
     - The gap is between the classical filters: their EKF scores 13.3 m against A's 2.8 m.
     - No leakage was found.
     - It traces to their heading input (the IMU's own heading, measured at ~12° RMS off against our 1.7°), bad-fix handling, the unmodelled 1.15 s GPS delay, and a 1.8 m bias in their GPS frame offsets.
     - Their filter has not been rerun (Track E).
7. **Cost:** every method runs about 5–6× faster than real time on one CPU core (Python/PyTorch, float64). C's network adds under 1 s per 80 min session.

## Addendum: the final C (Phase 5 v2), run once

*5–6 December 2026. Full tables: [c_v2/report.md](c_v2/report.md). Pre-registered in [c_v2/preregistration.json](c_v2/preregistration.json) (23:00:51, before any session). Code: `scripts/phase7_c_v2.py`.*

Phase 5 v2 ([report](../phase5_v2/README.md)) retrained C on 14 training-split days. It chose the checkpoint (c1, a 32-unit GRU, step 50) by J on 4 validation days and judged it on 4 development-test days, without touching the official validation or test days. That one model then ran once on the 3 test days and the 2 official validation days in both modes, plus the no-GPS band, and was also scored on its 14 training days. A, B and the beta C were not rerun.

### J of the final C on every day set (GPS / outages; rule: J < 0.99 and better on ≥ 75% of the days)

| Day set | vs A | vs B (the value of context) | vs C beta |
|---|---|---|---|
| Its 14 training days | 0.902 / 0.912, pass | **0.971 / 0.981, pass** | 1.016 / 1.020 |
| 8 held-out training-split days (4 chose step 50) | 0.929 / 0.941, pass | 0.986 / 0.994, fail | 0.999 / 1.004 |
| 2 official validation days (per-day J) | 1.03 and 1.02 / 0.94 and 1.01 | 1.05 and 1.00 / 1.00 and 1.00 | |
| **3 test days (once)** | **0.990 / 0.983, fail (2/3 days)** | **0.998 / 1.006, fail** | **0.983 / 0.985, pass (3/3 days)** |

### Test days

| Mode | Measure | A | B | C beta | C final |
|---|---|---|---|---|---|
| GPS | position RMSE, mean of days (m) | 2.79 | 2.78 | 2.78 | **2.76** |
| | median / p95, pooled (m) | 2.21 / 5.09 | 2.19 / 5.21 | 2.31 / 5.09 | 2.25 / **5.05** |
| Outages | position RMSE, mean of days (m) | 3.03 | **2.97** | 3.04 | 3.00 |
| | median / p95, pooled (m) | 2.41 / 5.53 | 2.40 / 5.36 | 2.47 / 5.42 | 2.43 / 5.39 |
| Both | position NEES (ideal 2) | 0.93 / 1.03 | 1.01 / 1.07 | 1.12 / 1.25 | 1.05 / 1.17 |
| No GPS | band score (in band?) | 0.288 (no) | 0.283 (no) | 0.287 (no) | 0.285 (no) |

Every D1 and D22 check passes for the final C, on every day set. All 10 held-out sessions, 72 band rows and 28 training sessions came back; the runner stops on any missing session.

### Reading

1. **Validation-based retraining worked as intended.** The final C beats the beta C on every test day in both modes (J 0.983 / 0.985).
2. **Context still adds nothing over fixed learned settings on held-out data.** Against B, the final C gains 2–3% on its training days, about 1% on the held-out training-split days, and nothing on the validation and test days (J 0.998 / 1.006). That is the overfitting signature Phase 5 v2 measured, now confirmed on days no decision touched.
3. **Final ranking on the test days:** A, B, C beta and C final are within about 2% of each other, and no method passes the rule against another on 3 days. The robust finding is B's gain over A on the 8 held-out training-split days (J 0.943 / 0.946, 7/8 days). It is smaller and not significant on the 3 test days (0.992 / 0.977).
4. **The shared no-GPS heading limitation is unchanged** (z up to 2.1, driven by one run on 2012-11-16).

## Known issues and limitations

*Added 5 December evening, after an external code review ([../NCLT_REVIEW.md](../NCLT_REVIEW.md)) and our own checks.*

- **Output Jacobian (verified bug, not fixed).** The heading row of the output Jacobian is exact only at zero pitch, and the velocity rows leave out the lever-arm terms (`src/lase/filter/runner.py`, `_output_jacobian`). This affects the reported heading and velocity variances (heading NEES, coverage) and the NLL term of B's and C's training loss. Position estimates and position NEES are unaffected. On NCLT the pitch is small (median 1.5°, p95 6.6°), so the effect is small. A fix means retraining B and C.
- **C's GPS history at chunk boundaries (reported by the review, not verified by us).** In training, the outage mask covers only the current chunk, so the GRU's 30 s warm-up for the next chunk sees GPS fixes the filter never had. Inference masks the whole run. This touches C's training (beta and v2), not its evaluation.
- **Conservative position uncertainty.** See *Consistency and robustness*: the checks show coverage against the released reference, not calibration. The reference shares odometry with the filters and neighbouring nodes are correlated.
- **Few held-out days.** 3 test and 2 validation days; the day-to-day spread of J (about ±5%) is larger than the differences between methods.
- **Test days seen in data checks.** Phase 1 inspected all 27 days for data conventions, and Phase 2 scored the raw GPS and the lab's odometry on every day. No parameter was set from them, and no filter ran on a test day before this phase.
- **Completeness of the test run.** The Phase 7 runner would have pooled around a failed session. We checked: every method has 6 of 6 sessions, 0 failed, and all 216 band rows. The final-C runner (`scripts/phase7_c_v2.py`) stops on any missing session.
- **Not run:** Track E (degrading A toward Song et al.'s setup) and a reproduction of a published learned filter.

## What this beta scope leaves open (if the project continues)

- **B:**
  - a wider accelerometer prior;
  - learnable vertical-constraint σ and the FOG / gyro-z bias terms (the GPS-free heading limitation above);
  - 3 seeds.
- **C:**
  - more training days or regularisation, with seeds and checkpoint selection on the development days;
  - the time-shuffle null test;
  - heads added one at a time.
- **Not run:** Track D (a learned-gain comparator) and Track E (reproducing Song et al. under their protocol).
- **Training cost:** the autograd graph needs ~3 GB per chunk. A batched or checkpointed runner would allow more streams and steps on this laptop.
