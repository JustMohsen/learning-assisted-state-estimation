# Phase 4 beta: learned constants with the new objective (method B)

*4–5 December 2026. Plan: [plans/PHASE_4_BETA.md](../../plans/PHASE_4_BETA.md). Code: `scripts/phase4_beta.py`, `src/lase/training/beta.py`. Judged by the agreed rule (PHASE_4_TRAINING.md §1b) against baseline A v1 (`baseline-a-v1`).*

## Verdict: accepted as method B (beta scope)

- **It passes the agreed rule.** On all 22 training days, in both modes:
  - J is 0.934 in GPS mode (20/22 days better) and 0.937 in outage mode (19/22);
  - the median falls by 6.7%;
  - every D1 consistency and D22 GPS-robustness check passes.

  B also stays inside the no-GPS band and passes every check on both validation days. It is the first learned configuration in the project to do so; the re-based pilot failed D1 and D22.
- **The main target is met: the pitch block is honest.** RTS z, ideal ~1:
  - velocity 1.9 → 0.9;
  - roll / pitch 1.5 / 2.1 → 0.8 / 0.9;
  - accelerometer bias x / y 2.4 → 1.3 / 1.1;
  - grade north 2.2 → 1.7.
- **Caveats:**
  - On the 2 validation days, accuracy is about A's: better on the clean day, slightly worse on the GPS-failure day.
  - The vertical channel is now more overconfident: z of down position 1.3 → 2.5, down velocity 1.2 → 1.7.
  - The gyro-z bias is still overconfident (4.9 → 2.8).

## What B is

- **Parameters:** 10 noise constants, each value = A's value · e^δ, learned by gradient descent through the differentiable filter:
  - accelerometer noise in body x / y / z;
  - gyro noise in x / y;
  - accelerometer bias random walk;
  - terrain-grade random walk;
  - wheel σ, lateral-constraint σ, and GPS σ (the whole correlated error model).
- **Objective v2 (D8):** per chunk, the mean over dense-reference samples of a Huber task loss plus the error NLL (½eᵀS⁻¹e + ½ log det S). Here e = (north, east, v_n, v_e, heading) and S is the filter's own output covariance. Above d² = 25 the NLL grows linearly.
- **Anchor penalty:** Σ(δ/σ_a)² once per optimiser step, with σ_a = 1.5 for the accelerometer terms and 0.7 for the rest.
- **Training layout:** 9 training days as chronological streams, with state and covariance carried from one 40 s chunk to the next. The first 10 s of each chunk carry the gradient without a loss. Every 2nd chunk withholds GPS (outage chunk).
- **Evaluation:** B is written into configuration overrides, so every Phase 3 tool scores it unchanged:
  - `noise.process_var_mult` (new, None in Phase 3);
  - the measurement σ.

## What B learned (checkpoint 100, chosen on the development days)

| Term | A v1 | Factor | B |
|---|---|---|---|
| Accelerometer noise x | 0.05 m/s²/√Hz | **×2.26** | 0.113 |
| Accelerometer noise y | 0.05 | **×2.35** | 0.117 |
| Accelerometer noise z | 0.05 | ×1.03 | 0.051 |
| Gyro noise x / y | 0.002 rad/s/√Hz | ×1.00 / ×1.01 | 0.002 |
| Accelerometer bias random walk | 1e-4 | ×1.00 | 1e-4 |
| Terrain-grade random walk | 0.01 /√m | ×1.00 | 0.010 |
| Wheel σ | 0.15 m/s | ×0.97 | 0.146 |
| Lateral-constraint σ | 0.20 m/s | ×0.97 | 0.195 |
| GPS σ (single fix, whole model) | 2.92 m | ×0.93 | 2.73 |

- **Only horizontal accelerometer noise moves.** Variance goes up ×5.1 (x) and ×5.5 (y). A's 0.05 is itself a stand-in for unmodelled motion (the sensor is 2–5e-4), and the data want more of it.
  - The anchor penalty is the binding constraint. On acc x/y, its gradient (~0.68) cancels a data gradient of −0.4 to −1.0 for the whole run.
  - WP5's accuracy-only optimum was ×5.6 in σ.
- **The pitch-block process terms stay at A** (vertical accelerometer, gyro x/y, bias and grade random walks, all ≤ ×1.03). Their data gradients are 10–10⁵× smaller than the horizontal accelerometer's. With this objective and these outputs (horizontal position, velocity, heading), they carry almost no signal.
- **The measurement σ stay within 7% of A.** The re-based pilot shrank all three to ×0.40–0.43 with the error-only loss. **Objective v2 removes the overconfidence drift**, as the simulation check predicted.

## Training

- **Run:** 211 optimiser steps in 4.5 h (the time cap; 400 were planned) at a median of 75 s per step, with 9 workers.
  - The run was at background priority (nice 15) for its whole length, at the user's request for the evening.
  - It had no GPU (D9).
- **Loss:** it isn't comparable from step to step, because each step's 9 chunks come from different parts of the days. Averaged over 25–50-step windows, the 5-dof output d² sits at 8–12 (ideal 5), so B's outputs are still about 1.4× overconfident during training.
- **Smoke balance** (`smoke_balance.csv`): the penalty alone would stop acc x/y at δ ≈ 0.6–0.7 against the first step's data gradient, so the pre-approved fallback (weight 0.1) wasn't needed.
- **Simulation sanity check** (accelerometer noise from a wrong start, on data with known noise):
  - the v2 gradient points back from both sides (−0.36 at δ = −1, +0.60 at δ = +1);
  - the error-only gradient is 60–100× weaker and barely points back.

## Selection (8 development days, both modes, against A)

| Checkpoint | Mean J | All checks |
|---|---|---|
| step 50 | 0.960 | pass |
| **step 100** | **0.946** | **pass** |
| step 150 | 0.952 | pass |
| step 211 | 0.947 | pass |

Checkpoint 100:

| Mode | J | Days better | Rule | Median | p95 | NEES (A → B) | Coverage (A → B) |
|---|---|---|---|---|---|---|---|
| GPS | 0.946 | 7/8 | pass | −5.1% | −5.5% | 1.71 → 1.56 | 0.974 → 0.985 |
| Outages | 0.947 | 6/8 | pass | −4.8% | −1.4% | 1.57 → 1.47 | 0.982 → 0.993 |

- **Checks:** there are no excursions, and lock-out stays at A's 10 good fixes.
- **Stability:** all four checkpoints are within 0.015 in J of each other, so the result doesn't hinge on which one is picked.

Full tables: [select/report.md](select/report.md).

## By the agreed rule

### 22 training days, both modes (J against A; the tuning rule and D1/D22 on the pooled days)

| Mode | J | Days better | Rule | Median (A → B) | p95 (A → B) | NEES (A → B) | Coverage (A → B) | Excursions | Lock-out (max good fixes) | Checks |
|---|---|---|---|---|---|---|---|---|---|---|
| GPS | **0.934** | 20/22 | **pass** | 2.78 → 2.59 m (−6.7%) | 6.22 → 5.85 m (−6.0%) | 1.92 → 1.73 | 0.945 → 0.960 | 0 → 0 s | 14 → 15 | all pass |
| Outages | **0.937** (track 0.938, outage 0.935) | 19/22 | **pass** | 2.81 → 2.63 m (−6.5%) | 6.24 → 5.94 m (−4.8%) | 1.91 → 1.74 | 0.945 → 0.959 | 0 → 0 s | 14 → 15 | all pass |

- **Worst days:** in GPS mode, 2012-10-28 (J 1.04) and 2012-01-15 (1.035); in outage mode, 2012-01-08 (1.04) and 2012-10-28 (1.015). The rest are better.
- **The re-based pilot (error-only loss) failed** the same table: NEES 4.77, coverage 0.74, excursions up to 803 s.

### No-GPS dead-reckoning band (D1: normalised RMS 0.7–1.5 at every horizon; 22 days × 4 starts)

| | Score (mean abs ln z) | In band | z min | z max |
|---|---|---|---|---|
| A v1 | 0.114 | yes | 0.83 | 1.33 |
| B | 0.128 | **yes** | 0.72 | 1.15 |

B is a little more conservative without GPS: z max falls from 1.33 to 1.15, and the lowest z is 0.72, cross-track at the 10 s horizon. Both are inside the band.

### Validation days (never used for fitting or selection; A = WP7's baseline runs)

| Day | Mode | Median A → B | p95 A → B | NEES A → B | 120 s outage error A → B | Checks (A, B) |
|---|---|---|---|---|---|---|
| 2013-01-10 (clean) | GPS | 1.94 → 1.96 m | 5.05 → **4.82** m | 1.18 → 1.06 | – | all pass, all pass |
| 2013-01-10 | Outages | 1.48 → **1.43** m | 3.65 → **3.37** m | 0.93 → 0.77 | 2.47 → **2.23** m | all pass, all pass |
| 2013-02-23 (GPS failure) | GPS | 2.99 → 3.03 m | 5.57 → 5.53 m | 1.58 → 1.81 | – | all pass, all pass |
| 2013-02-23 | Outages | **2.75** → 2.86 m | 5.45 → 5.47 m | 1.37 → 1.57 | **3.59** → 3.95 m | all pass, all pass |

- **Robustness holds:** B passes every consistency and GPS-robustness check on both days.
- **The accuracy gain doesn't clearly carry over.** On the clean day B is better (p95 −5 to −8%, outage error −10%). On the GPS-failure day it is slightly worse in outage mode (median +4%, outage error +10%).
- **Net reading:** B ≈ A on the 2 validation days. Two days can't confirm or refute a 6–7% gain.

### RTS smoother check: per-state z on the development days (the main target; ideal ~1)

z is the RMS of (filter − smoothed) error normalised by the filter's own σ. Values above 1 mean overconfident.

| State | A v1 | B | |
|---|---|---|---|
| Velocity north / east | 1.86 / 1.91 | **0.89 / 0.89** | fixed |
| Roll / pitch (θx / θy) | 1.47 / 2.07 | **0.78 / 0.94** | fixed |
| Accelerometer bias x / y | 2.43 / 2.42 | **1.27 / 1.11** | mostly fixed |
| Grade north / east | 2.20 / 1.54 | 1.69 / 1.56 | partly |
| Gyro-z bias | 4.89 | 2.78 | better, still overconfident |
| Position north / east | 0.96 / 1.08 | 0.89 / 0.72 | slightly conservative |
| **Position down / velocity down** | 1.31 / 1.21 | **2.53 / 1.70** | **worse** |

GPS mode is shown; outage mode is nearly identical (`summary.md`).

## Learnings

1. **Objective v2 is what makes learning safe.**
   - The error-only loss rewards trusting the measurements: the pilot's σ went to ×0.4, giving overconfidence and GPS lock-out.
   - The error-NLL term holds the measurement σ near their physical values (×0.93–0.97) while still letting the real fix through.
2. **The missing noise was in the horizontal accelerometer, not in the pitch block's own process terms.**
   - Raising horizontal accelerometer noise ×2.3 in σ fixed velocity, roll, pitch and the accelerometer-bias z.
   - The likely physical reading: unmodelled specific-force disturbances from vibration, terrain and the Segway's own balancing motion.
   - The gyro x/y, bias and grade random walks had 10–10⁵× smaller gradients and stayed at A.
3. **The prior binds.** The data push accelerometer x/y further than ×2.3; WP5's accuracy-only optimum was ×5.6. A wider prior might give more accuracy, at the risk the validation days flag.
4. **The vertical channel moved the wrong way.** Down-position and down-velocity z got worse. The natural lever is a learnable vertical-constraint σ, not in the beta. The gyro-z bias needs the FOG and bias terms, also not learned.
5. **Training converged early.** Checkpoints from step 50 to 211 are within 0.015 in J, so 400 steps weren't needed.
6. **Compute:**
   - 75 s per step with 9 workers at background priority.
   - Measured afterwards, a training worker's memory is the autograd graph of its 40 s chunk, 1.8–3.2 GB. Session loading is only 0.4 GB. So 9 workers need ~27 GB on this 16 GB laptop and page, which roughly doubles the step time.
   - A full Phase 4 needs gradient checkpointing, shorter chunks, or fewer parallel streams.
   - Evaluation dominates the night: about 30 min per selection checkpoint, 81 min for 22 days × 2 modes, at full priority with 10 workers.

## Keep / change for a full Phase 4

| Keep | Change or add |
|---|---|
| Objective v2 (error NLL with the filter's own output covariance) | A wider accelerometer prior (σ_a 1.5 → 2.5), checked on the validation days |
| Chronological day streams with outage chunks | A vertical-constraint σ multiplier; the FOG and gyro-z bias terms |
| B as configuration overrides (every Phase 3 tool runs it) | 3 seeds; the innovation NLL (α > 0) |
| Selection on the development days, then the 22-day rule | 2 selection checkpoints instead of 4 (choice insensitive); a batched runner for step time |
