# Phase 7: final comparison of A, B and C (beta scope)

*5 December 2026. Full tables: [report.md](report.md). Protocol: [plans/PHASE_4_BETA.md §4b](../../plans/PHASE_4_BETA.md), pre-registered in [preregistration.json](preregistration.json) (committed before any test result). Code: `scripts/phase7_final.py`.*

## The three methods

| | Method | What is learned | Phase report |
|---|---|---|---|
| **A** | Analytical error-state Kalman filter (IMU + FOG + wheels + GPS, measured GPS error model) | nothing: physical and measured noise values | [Phase 3](../phase3_baseline/README.md) |
| **B** | A with 10 noise constants learned by gradient descent through the filter (objective v2: task loss + error NLL) | 10 scalars | [Phase 4 beta](../phase4_beta/README.md) |
| **C** | B with a causal GRU (4,965 parameters) that modulates 5 noise terms per step from sensor context | a small network | [Phase 5 beta](../phase5_beta/README.md) |

The test days (2012-11-04, 2012-11-16, 2013-04-05) ran **once**, for all three methods together, after all three were frozen. That was the user's decision of 5 December, 02:15.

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

## Reading

1. **All three filters are accurate and honest.** Median errors are 2.2–2.8 m, with every consistency and GPS-robustness check passing on every split. That's the main achievement, and it comes from the analytical design of A (Phase 3).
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
