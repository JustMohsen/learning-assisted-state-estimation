# Phase 4 beta: learned constants with the new objective, in one day

**Result (5 December 2026, 05:40):** B is accepted (beta scope). It passes the rule on 22 days in both modes, stays in the no-GPS band, passes every check on the validation days (accuracy ≈ A), and the pitch block is honest by the RTS check. Report: [reports/phase4_beta/README.md](../reports/phase4_beta/README.md).

*Planned 4 December 2026 at the user's request: a one-day version of Phase 4, done in the pilot's spirit. The full plan ([PHASE_4_TRAINING.md](./PHASE_4_TRAINING.md), estimated at 2–5 weeks) stays the reference; what the beta cuts is listed in section 6 as open items. Decisions D8 (objective v2), D9 (this laptop, CPU only) and D10 (no threshold learning) apply.*

## 1. Question

With the new objective (D8), does method B, learned by gradient descent through the filter, make the **pitch block** honest and more accurate without breaking anything? The judge is the agreed rule (PHASE_4_TRAINING.md §1b):
- all 22 training days in both modes, with the tuning rule and the D1/D22 checks on every day;
- the no-GPS band;
- then the validation days.

## 2. What B learns (10 parameters)

Every value is anchor × e^δ, starting at Baseline A v1 (δ = 0). The process-noise terms use `HeadOutputs.process_var_mult` (variance multiplier e^{2δ}); the measurement terms use the existing variance multipliers.

| Term | Anchor (A v1) | σ_anchor (log) | Why |
|---|---|---|---|
| Accelerometer noise, body x / y / z | 0.05 m/s²/√Hz | 1.5 | Main target. The anchor is itself a stand-in for unmodelled motion (sensor 2–5e-4; WP5 optimum ×5.6, δ = 1.7), so the prior is wide |
| Gyro noise, body x / y (roll, pitch rate) | 0.002 rad/s/√Hz | 0.7 | pitch block |
| Accelerometer bias random walk | 1e-4 | 0.7 | pitch block (RTS z 2.4) |
| Terrain-grade random walk | 0.01 /√m | 0.7 | pitch block (RTS z 2.2 / 1.5) |
| Wheel σ | 0.15 m/s | 0.7 | measurement, jointly (the pilot's set) |
| Lateral-constraint σ | 0.2 m/s | 0.7 | measurement |
| GPS factor (whole error model) | 2.92 m single-fix | 0.7 | measurement |

Not learned: gyro z, the FOG terms and the bias priors (slow group); vertical σ (no multiplier yet); model constants; thresholds (D10).

## 3. Training (objective v2, D8)

- **Data:** the pilot's 9 training days, one worker per day.
- **Chronological streams:**
  - each day runs from its start as one stream, with state and covariance carried from chunk to chunk (gradients cut at chunk boundaries), so the covariance is B's own;
  - a stream wraps to the session start at the end.
- **Chunks:** 80 s each. The first 20 s carry the gradient without a loss (so the covariance's dependence on δ is seen, pilot learning L2); the loss is on the last 60 s.
- **Two chunk types:** alternating per stream, so half the chunks are outage chunks, with GPS withheld over the loss window (as in the outages mode).
- **Loss per chunk:** the mean over loss-window samples (dense reference, 50 Hz) of:
  - **Huber task loss** on the normalised position, heading and velocity errors (as in the pilot);
  - **β · error NLL** = ½ eᵀΣ⁻¹e + ½ log det Σ, over e = (north, east, v_n, v_e, heading). Σ is the filter's own output covariance (axle centre, `_output_jacobian`). β = 1.
  - **Innovation NLL:** α = 0 in the beta.
- **Anchor penalty:** Σ (δ/σ_anchor)², added once per optimiser step, not divided by the number of chunks (D8). The smoke run checks that the data and penalty gradients are of comparable size, so neither swamps the other.
  - **Fallback, pre-approved by the user (4 December, evening):** if the smoke run shows the penalty would stop all 10 deltas below 0.1 against the first step's data gradient, its weight drops from 1.0 to 0.1. That is still ~150× the pilot's penalty. Otherwise it stays at 1.0.
- **Optimiser:**
  - AdamW, peak learning rate 0.05, 5 warm-up steps, cosine decay to 1e-3, gradient clip 1.0;
  - about 200 steps, or what fits in ~5 h at the measured step time;
  - a checkpoint every 25 steps.

## 4. Evaluation (overnight, automatic, resumable)

1. **Selection** (training data only, D6):
   - checkpoints at about 25%, 50%, 75% and 100% of the run, on the 8 development days in both modes;
   - J against A with the tuning rule and the D1/D22 checks;
   - A's runs come from the stored WP5 `reference` finalist;
   - pick the best J among the checkpoints that pass every check. If none passes, the best J is reported as failing.
2. **The chosen B, by the section 1b rule:**
   - all 22 training days in both modes;
   - the no-GPS band;
   - the validation days (against WP7);
   - test days untouched.
3. **The main target's own measure:** the RTS smoother check on the development days, giving the per-state z for velocity, pitch, accelerometer bias and grade (ideal ~1; A has 1.5–2.4).

B is evaluated through configuration overrides: the measurement σ with `config_with`, the process noise with a new optional `noise.process_var_mult` (None in Phase 3), so every Phase 3 tool runs unchanged.

### 4b. Test days: run once (added 5 December 2026, 00:45, at the user's request)

**Deferred to Phase 7 (user decision, 5 December 02:15).** The user plans to finish the project, Phase 7 included, within a day. So A, B and C (Phase 5) run on the test days together, once all three are frozen, and nobody sees a test number before then. The protocol below now lives in `scripts/phase7_final.py`, which runs A, B and C together. `phase4_beta.py test` only points there.

**Why:** the project may stop after this phase, so the user wants a held-out score for Phase 4 next to Phase 3's. No phase has run the 3 test days yet (2012-11-04, 2012-11-16, 2013-04-05). Phase 3 reported the validation days only, and Phase 2 ran only its fixed reference baselines (raw GPS, NCLT odometry) on them.

**What runs, after the night pipeline, as its last step (`scripts/phase4_beta.py test`):**
- **Both configurations, frozen beforehand:**
  - A = `baseline-a-v1` (the WP5 `reference` overrides);
  - B = the checkpoint chosen by selection on the training days, i.e. the `beta-b` overrides evaluated in step 4.2.
- **Both modes** on the 3 test days, plus the no-GPS dead-reckoning band (4 starts per day).

**What is reported, whatever the outcome:**
- for each mode, pooled over the 3 days, A and B side by side:
  - median, mean, p95 position error;
  - NEES, 95% coverage, longest excursion, lock-out;
  - the D1/D22 checks;
- J of B against A, the tuning rule and the per-day J;
- the no-GPS band score for A and for B;
- **literature context** (added 02:10, before any result): whole-session position RMSE per test day for A and B (GPS mode) next to Song et al.'s published numbers on the same 3 days, and next to Phase 2's fixed baselines (raw GPS, NCLT odometry).
  - Song et al.'s numbers come from the FilterNet repository's table "RMSE in Meters for Different Methods on Test Dataset". The best is the wheel+GPS EKF at 13.33 m average, or 9.37 m for SIKNet.
  - It is not like-for-like: they filter at 1 Hz with gated GPS, the IMU's vendor heading and a start at the reference pose.

**Rules:**
- The run happens once. It is resumable only after a crash, with the same frozen configurations.
- No configuration, threshold or choice changes after the results are seen.
- With 3 days the tuning rule needs B better on all 3 (75% rounded up). The result is a small-sample confirmation, not a new selection.

## 5. Day plan (Friday 4 → Saturday 5 December)

| When | What |
|---|---|
| 14:00–16:00 | Code and tests in a worktree (light work; the re-based pilot is evaluating). Pieces: `noise.process_var_mult` in the configuration; differentiable output covariance in the training loop; `lase.training.beta` (streams, outage chunks, objective v2); `scripts/phase4_beta.py` |
| 16:00–16:30 | Pilot results. Merge into main; full unit suite |
| 16:30–17:30 | **Smoke run:** 2 days × 5 steps, measuring step time, memory and gradient balance. **Simulation sanity check:** from a wrong start (accelerometer δ = ±1) on simulated data with known noise, does the objective-v2 gradient point back to the truth, and does the task-only gradient? |
| 17:30–~22:30 | Training (~200 steps) |
| ~22:30–~03:30 | Overnight pipeline: selection (~2 h), 22 days in both modes (~70 min), no-GPS band (~20 min), validation days (~15 min), RTS check (~35 min); then the test days, run once (§4b, ~40 min) |
| Saturday morning (~2 h) | Report (`reports/phase4_beta/`): learned values, B vs A by the rule, pitch-block z, learnings, and what the full Phase 4 should keep or change. Commit with the user's OK |

**Fallbacks:**
- **Memory too high** at 80 s chunks (16 GB, ≤ 9 workers): 20 + 40 s chunks, or 8 workers.
- **Steps over 2 min:** fewer steps (at least 100).
- **A crash overnight:** every stage is resumable from its saved outputs.

## 6. Cut from the full Phase 4 (open items)

| Cut | Full-plan step |
|---|---|
| Batched masked runner, profiling | 2 |
| 1 seed (not 3) | 4 |
| Simulation recovery reduced to a gradient-direction check | 3 |
| Innovation NLL (α = 0); loss on the dense reference, not the graph nodes | D2 / D8 |
| Vertical-constraint σ (needs a multiplier), gyro z, FOG terms, bias priors, the slow-group grid | 4, 5 |
| Model constants (encoder coefficient, wheel-scale offset) and the wheel-scale diagnostic | 5 |
| Fixed monitoring chunk set (the selection replays stand in) | 1 |
| Context test for Phase 5 | 6 |

## 7. Exit

- The learned values, with an interpretation for the pitch block.
- B against A by the §1b rule (22 days, both modes, every check), the no-GPS band and the validation days.
- The pitch-block z from the RTS check.
- Learnings, and a keep/change list for the full Phase 4.

A result of "B ≈ A" (the prior holds) or "B overconfident again" is a valid outcome and is reported as such.
