# Phase 4 pilot, re-based on Baseline A v1

*4 December 2026. The November pilot's method (3 learned σ, 9 training days, 30 s chunks warm-started from A, error-only Huber loss, 40 AdamW steps), re-run against `baseline-a-v1` and judged by the agreed rule ([PHASE_4_TRAINING.md §1b](../../../plans/PHASE_4_TRAINING.md)). Code: `scripts/phase4_pilot.py`. Full tables: [finalists/report.md](finalists/report.md).*

## Learned values

| | Anchor (A v1) | Factor | B |
|---|---|---|---|
| GPS σ (single-fix, whole error model) | 2.92 m | ×0.43 | 1.25 m |
| Wheel σ | 0.15 m/s | ×0.41 | 0.061 m/s |
| Lateral σ | 0.20 m/s | ×0.40 | 0.079 m/s |

All three shrank further than in November (×0.73 / 0.43 / 0.43).

## Verdict: rejected by the rule

| | A v1 | Pilot B |
|---|---|---|
| 22 days, GPS mode: median / p95 | 2.78 / 6.22 m | 2.40 / 5.76 m (−14%; J 0.885, 17/22 days: passes the accuracy part) |
| 22 days, outage mode: J | — | 0.895, 13/22 days: fails the rule |
| NEES / 95% coverage (GPS mode) | 1.92 / 0.945 | 4.77 / 0.74 (fails D1) |
| Longest excursion (GPS / outages) | 0 / 0 s | 592 / 803 s (fails D22 on ~20 of 22 days) |
| Good fixes locked out (max) | 14 | 320 |
| No-GPS band | in band | out of band (z up to 1.66) |
| Validation 2013-01-10, GPS mode: median | 1.94 m | 3.11 m (fails D1 and the lock-out check) |
| Validation 2013-02-23, GPS mode | 2.99 m, all pass | 2.76 m, fails all four checks |

## Reading

- **More accurate on average, but overconfident and fragile.** It's the pattern of WP5's tuned configuration, only stronger.
- **An honest A doesn't remove the drift.** The error-only loss rewards trusting the measurements, and nothing in a short chunk charges for an overconfident covariance.
- **The simulation check of the Phase 4 beta shows why** (`scripts/phase4_beta.py sim`). The error-only gradient on the accelerometer noise is 60–100× weaker than the gradient with the error-NLL term, and it barely points back to the truth.
- **Consequence:** the new objective (D8) is required. It is under test in the Phase 4 beta ([plans/PHASE_4_BETA.md](../../../plans/PHASE_4_BETA.md)).
