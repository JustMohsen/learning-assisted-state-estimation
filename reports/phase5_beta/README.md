# Phase 5 beta: a context GRU on top of B (method C)

*5 December 2026. Plan: [plans/PHASE_5_BETA.md](../../plans/PHASE_5_BETA.md). Code: `src/lase/learning/cnet.py`, `src/lase/training/c_beta.py`, `scripts/phase5_beta.py`. Judged against A v1 and the Phase 4 beta B by the agreed rule.*

> **Status:** draft (06:45). Training is running; the evaluation follows automatically (`reports/phase5_beta/chain.sh`).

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
- **Evaluation:** `filter.learned_model` names the saved model, so every Phase 3 tool scores C unchanged. About 3,400 parameters; the network adds ~2–3 s per 80 min session.

## Training

- **Setup:** B's 9 days and B's objective, plus a per-step output penalty Σ_k mean_t (u_k/1.4)².
  - AdamW at 3e-3 with cosine decay, gradient clip 1.0.
  - Up to 300 steps or 3.5 h.
- **Memory:** the training autograd graph needs 1.8–3.2 GB per worker, so 9 workers page on 16 GB at ~65 s per step, as B did.

*Results pending.*
