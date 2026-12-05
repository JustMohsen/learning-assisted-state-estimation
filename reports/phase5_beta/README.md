# Phase 5 beta: a context GRU on top of B (method C)

*5 December 2026. Plan: [plans/PHASE_5_BETA.md](../../plans/PHASE_5_BETA.md). Code: `src/lase/learning/cnet.py`, `src/lase/training/c_beta.py`, `scripts/phase5_beta.py`. Judged against A v1 and the Phase 4 beta B by the agreed rule.*

> **Status:** draft (09:45). Training is done; the evaluation is running (`reports/phase5_beta/chain.sh`).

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

*Evaluation pending (22 days, band, validation; then Phase 7).*
