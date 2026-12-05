# Phase 5 beta: method C (context GRU) on top of B, in one day

*Planned 5 December 2026, ~02:40, during the final sprint ([FINAL_SPRINT.md](./FINAL_SPRINT.md)). The user asked for an expedited Phase 5 with the highest-ROI items only, at my discretion. DEVELOPMENT_PLAN §9 stays the reference for a full Phase 5; section 6 lists what the beta cuts.*

## 1. Question

Does **context-dependent** noise adaptation beat the best **fixed** settings? That is the central question of the project (PROJECT_SCOPE, DEVELOPMENT_PLAN §9).

- **Same base, same training:** C starts from the frozen Phase 4 beta B and is trained exactly like B, so C vs B isolates the value of context.
- **Judge:** C vs A and C vs B by the agreed rule:
  - 22 training days in both modes, with the tuning rule and the D1/D22 checks on every day;
  - the no-GPS band;
  - the validation days.
- **Test days:** Phase 7 runs A, B and C there together.

## 2. Method C

- **Base:** B's configuration (`reports/phase4_beta/finalists/beta-b/override.yaml`: A v1 plus B's learned noise). C's outputs **multiply** B's variances.
- **Network:** a GRU, 32 hidden units, over the Phase 5 pilot's 16 causal, sensor-only features on a 10 Hz grid:
  - IMU means and vibration;
  - wheel speeds;
  - wheel and FOG turn rates;
  - GPS recency, satellites and fix mode;
  - GPS-vs-wheel speed consistency.

  The features come from the streams the filter sees, so GPS is withheld in outages.
- **Outputs (5):** log variance multipliers u for GPS, wheel, the lateral constraint, and accelerometer noise in body x and y.
  - These are the terms B moved (accelerometer x/y), plus the measurement trusts that context should modulate (slip, GPS degradation).
  - Each u = tanh(z)·ln 4, so multipliers lie in [¼, 4] (σ ×0.5–2).
  - The head starts at zero, so **untrained C = B exactly** (unit test).
- **Hidden state:** each 40 s block gets its GRU state from the preceding 30 s of features, in training and evaluation alike. The network never sees sequences longer than in training (unit test: evaluation blocks = training chunks).

## 3. Training

- **Streams and objective:** B's exactly:
  - the same 9 training days, chronological streams with carried state and covariance;
  - 40 s chunks with a 10 s lead-in;
  - every 2nd chunk an outage chunk;
  - objective v2 through the same `chunk_loss`: Huber task loss + error NLL, robust above d² = 25.
- **Output penalty:** weight · Σ_k mean_t (u_k / (2·0.7))². This is B's anchor penalty in per-step form, so C stays at B unless the data says otherwise.
- **Optimiser:**
  - AdamW, learning rate 3e-3 (the pilot's), 5 warm-up steps, cosine decay to 1e-4, gradient clip 1.0;
  - up to 300 steps or 3.5 h;
  - a checkpoint every 25 steps.
- **Seeds:** 1 (the full plan has 3).

## 4. Evaluation (pre-registered)

- **Model:** the **final model** is evaluated. There is no checkpoint selection (cut for time). The training log shows whether the run converged.
- **Rule:**
  - C on all 22 training days, both modes, with the tuning rule and D1/D22 against A, and J against B;
  - the no-GPS band;
  - the validation days (2013-01-10, 2013-02-23) next to A (WP7) and B.
- **Context diagnostics:** the mean of u (C's global shift from B) and its within-chunk standard deviation (how much C actually varies with context), per term.
- **RTS smoother check** on the development days, if time allows.
- **Outcomes:** "C ≈ B" (no usable context, or a gain inside the noise) and "C worse" are valid outcomes and are reported as such.

## 5. Timeline (5 December)

| When | What |
|---|---|
| 02:40–06:00 | Code and unit tests in a worktree while the Phase 4 beta night pipeline runs; smoke run once B is frozen |
| ~06:30–10:30 | Training (after the Phase 4 pipeline frees the CPU) |
| ~10:30–13:00 | Evaluation: 22 days × 2 modes, band, validation, report; RTS |
| then | Phase 7 (A, B, C on the test days) |

## 6. Cut from a full Phase 5 (DEVELOPMENT_PLAN §9)

| Cut | Full plan |
|---|---|
| One head group (noise multipliers); no bias-drift or wheel-residual heads | Heads added one at a time, each evaluated alone, then combined |
| 1 seed, final model only | 3 seeds; checkpoint selection |
| No encoder or loss ablations (GRU only, objective v2 only) | GRU vs IMU encoder + GRU vs temporal CNN vs small transformer; MSE vs NLL |
| No simulation test with injected slip and GPS-noise bursts | Head outputs should track the injected truth |
| No time-shuffle null test | Performance should fall back to B's |
| No real-data proxy checks (GPS trust vs GPS error, etc.) | Diagnostics, not labels |
| Track D (learned-gain comparator) not run | Runs alongside Phase 5 |
