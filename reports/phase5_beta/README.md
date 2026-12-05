# Phase 5 beta: a context GRU on top of B (method C)

*5 December 2026. Plan: [plans/PHASE_5_BETA.md](../../plans/PHASE_5_BETA.md). Code: `src/lase/learning/cnet.py`, `src/lase/training/c_beta.py`, `scripts/phase5_beta.py`. Judged against A v1 and the Phase 4 beta B by the agreed rule.*

> **Status:** complete (12:15). Phase 7 compares A, B and C on the test days: [reports/phase7_final/README.md](../phase7_final/README.md).

## The question

Does **context-dependent** noise adaptation beat the best **fixed** settings? That is the project's central question.

C starts from the frozen B and is trained exactly like B: same days, streams, chunks, outage chunks and objective v2. So C − B isolates the value of context.

## What C is

- **Network:** a GRU with 32 hidden units over 16 causal, sensor-only features on a 10 Hz grid:
  - IMU means and vibration;
  - wheel speeds;
  - wheel and FOG turn rates;
  - GPS recency, satellites and fix mode;
  - GPS-vs-wheel speed consistency.

  The features come from the streams the filter sees, so GPS is withheld in outages.
- **Outputs:** 5 log variance multipliers u, each bounded to [¼, 4] and multiplied onto B's variances:
  - GPS;
  - wheel;
  - lateral constraint;
  - accelerometer noise in body x and y.
- **Start:** an untrained C equals B exactly. A unit test checks this, and a real-data check through `run_session` agrees to 6 decimals in all three modes.
- **Hidden state:** each 40 s block gets its GRU state from the preceding 30 s of features, in training and evaluation alike. A unit test checks that evaluation blocks equal training chunks.
- **Evaluation:** `filter.learned_model` names the saved model, so every Phase 3 tool scores C unchanged. 4,965 parameters; the network adds ~2–3 s per 80 min session.

## Training

- **Setup:** B's 9 days and B's objective, plus a per-step output penalty Σ_k mean_t (u_k/1.4)².
  - AdamW at 3e-3 with cosine decay, gradient clip 1.0.
  - Up to 300 steps or 3.5 h.
- **Memory:** the training autograd graph needs 1.8–3.2 GB per worker, so 9 workers page on 16 GB at ~65 s per step, as B did.

### What C learned (190 steps in 3.5 h, the time cap)

Each entry is the log variance multiplier u relative to B: the mean over chunks / the standard deviation within a chunk (context). Multiplier = e^u, σ factor = e^{u/2}.

| Steps | GPS | Wheel | Lateral | Accelerometer x | Accelerometer y |
|---|---|---|---|---|---|
| 0–25 | −0.09 / 0.01 | −0.09 / 0.02 | −0.02 / 0.01 | +0.14 / 0.01 | +0.21 / 0.01 |
| 50–100 | −0.04 / 0.02 | −0.04 / 0.06 | −0.01 / 0.07 | +0.20 / 0.05 | +0.26 / 0.14 |
| 150–190 | −0.06 / 0.02 | −0.08 / 0.09 | −0.04 / 0.09 | +0.17 / 0.10 | +0.26 / 0.18 |

- **Global shift (not context):** C raises accelerometer noise a little above B (σ ×1.09 x, ×1.14 y), where B's anchor penalty was binding. It lowers the measurement σ slightly (2–4%).
- **Context:** the within-chunk variation grew steadily through training, to ~0.2 on accelerometer y and ~0.1 on wheel and lateral. So the network modulates the noise with the driving situation, within a moderate range (σ factor about ×0.9–1.1).
- **Outage awareness:** C sets GPS u around −0.12 when fixes are present and about 0 in outage chunks, where GPS has no effect. That shows it recognises outages from the GPS-recency features.
- **Training quality:** the 5-dof output d² stays at 8–10, like B's, so C doesn't change overall honesty during training.

## By the agreed rule

### 22 training days, both modes

| Mode | Method | Median m | p95 m | RMSE m | NEES | Coverage | Longest excursion | Checks |
|---|---|---|---|---|---|---|---|---|
| GPS | A v1 | 2.78 | 6.22 | 3.53 | 1.92 | 0.945 | 0 s | all pass |
| | B | 2.60 | 5.85 | 3.33 | 1.73 | 0.960 | 0 s | all pass |
| | **C** | **2.47** | **5.73** | **3.25** | 1.71 | 0.963 | 3.6 s | all pass |
| Outages | A v1 | 2.81 | 6.24 | 3.58 | 1.91 | 0.945 | 0 s | all pass |
| | B | 2.63 | 5.94 | 3.38 | 1.74 | 0.959 | 0 s | all pass |
| | **C** | **2.53** | **5.83** | **3.30** | 1.72 | 0.961 | 10.8 s | all pass |

| Comparison | GPS: J, days better, rule | Outages: J (track / outage), days better, rule |
|---|---|---|
| C vs A | **0.900**, 19/22, pass | **0.910** (0.908 / 0.911), 20/22, pass |
| C vs B (value of context) | **0.964**, 18/22, pass | **0.971** (0.968 / 0.974), 18/22, pass |

- **Context adds a further 3–4% in J over B.** Median −4.9% (GPS) and −3.7% (outages), on 18 of 22 days in each mode, and C passes the tuning rule against B.
- **Honesty is unchanged:** NEES and coverage are as B's.
- **A first short excursion appears** (3.6 s and 10.8 s, far inside the D22 limit).
- **Caveat:** 9 of the 22 days are C's (and B's) training days, and the network has ~5k parameters. The validation days, and Phase 7's test days, check whether the context gain generalises.

### No-GPS dead-reckoning band (D1: every z within 0.7–1.5; 22 days × 4 starts)

| | Score | In band | z min | z max |
|---|---|---|---|---|
| A v1 | 0.114 | yes | 0.83 | 1.33 |
| B | 0.128 | yes | 0.72 | 1.15 |
| C | 0.136 | **no (by 0.0004)** | **0.6996** | 1.15 |

C's cross-track z at the 10 s horizon is 0.6996, just under the 0.7 floor. It errs on the conservative side (B: 0.727). By the agreed rule it is a fail, though a marginal one, in the safe direction.

### Validation days (never used for fitting or selection)

| Day | Mode | Median A / B / C (m) | p95 A / B / C (m) | 120 s outage error A / B / C (m) | NEES A / B / C | Checks |
|---|---|---|---|---|---|---|
| 2013-01-10 | GPS | 1.94 / 1.96 / **2.24** | 5.05 / 4.82 / 5.02 | – | 1.18 / 1.06 / 1.24 | all pass (A, B, C) |
| 2013-01-10 | Outages | 1.48 / 1.43 / 1.44 | 3.65 / 3.37 / 3.63 | 2.47 / 2.23 / **2.14** | 0.93 / 0.77 / 0.91 | all pass |
| 2013-02-23 | GPS | 2.99 / 3.03 / 3.06 | 5.57 / 5.53 / **5.41** | – | 1.58 / 1.81 / 1.98 | all pass |
| 2013-02-23 | Outages | 2.75 / 2.86 / 2.93 | 5.45 / 5.47 / 5.45 | 3.59 / 3.95 / 3.97 | 1.37 / 1.57 / 1.73 | all pass |

- **Robustness holds:** C passes every consistency and GPS-robustness check on both days.
- **The training-day gain doesn't carry over:**
  - C has the highest median on 3 of 4 rows, by +15% against A in GPS mode on the clean day.
  - It is best on a few tails: p95 on 2013-02-23 in GPS mode, and the 120 s outage error on the clean day.
  - Its NEES creeps up on the GPS-failure day (1.98).

## Verdict: not accepted (beta)

- **Training days:** C beats A (J 0.90) and B (J 0.96) by the rule.
- **But the rest of the rule isn't met:**
  - it misses the no-GPS band by 0.0004 (conservative);
  - the validation days show no gain, with a worse median than A and B.
- **Most likely reading:** the context mapping fits the training days' situations and doesn't transfer to the 2013 validation days. Overfitting with ~5k parameters on 9 days and one seed, or a seasonal shift (all training days are from 2012), would both give this.
- **Answer to the central question at beta scope:** *on held-out days, context adaptation did not beat the best fixed settings.* Phase 7's test days are the final word, and two of them are from 2012.

### RTS smoother check (development days, GPS mode; ideal ~1)

| State | A | B | C |
|---|---|---|---|
| Velocity north / east | 1.86 / 1.91 | 0.89 / 0.89 | 0.77 / 0.77 |
| Roll / pitch | 1.47 / 2.07 | 0.78 / 0.94 | 0.71 / 0.83 |
| Accelerometer bias x / y | 2.43 / 2.42 | 1.27 / 1.11 | **1.17 / 0.99** |
| Grade north / east | 2.20 / 1.54 | 1.69 / 1.56 | 1.72 / 1.58 |
| Gyro-z bias | 4.89 | 2.78 | 2.55 |
| **Position down / velocity down** | 1.31 / 1.21 | 2.53 / 1.70 | **4.73** / 1.25 |

- **Horizontal and pitch states:** C keeps B's honest pitch block, slightly more conservative.
- **Accelerometer biases:** closest to 1 of the three.
- **Vertical position:** much more overconfident than B (z 4.7). Raising horizontal accelerometer noise further, with no learnable vertical-constraint σ, leaves the vertical channel starved of honest uncertainty.

Outage mode is in `summary.md`.
