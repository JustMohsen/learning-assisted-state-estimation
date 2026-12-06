# Phase 5 v2: method C retrained with validation (five variants)

*5 December 2026. Plan and log: [PHASE_5_V2.md](../../plans/PHASE_5_V2.md). Starting point: the [Phase 5 beta](../phase5_beta/README.md). The test days and the official 2013 validation days were not run; they wait for the user's choice of a final model.*

## The question

Does context-dependent noise (a GRU reading the driving situation) beat the best *fixed* settings on held-out days, when both are trained under the same fair recipe?

The beta couldn't answer this:
- it had no validation set and no checkpoint choice;
- its learning-rate schedule was cut off by the time cap;
- it had no control that separates context from a plain global re-tuning of B.

## Design

**Split of the 22 training-phase days** (the test and official validation days are untouched):

| Set | Days | Use |
|---|---|---|
| Training (14) | 2012-01-08, 02-02, 02-04, 02-05, 02-18, 02-19, 03-25, 04-29, 05-11, 08-04, 09-28, 10-28, 11-17, 12-01 | Fitting |
| Validation (4) | 2012-01-15, 03-31, 05-26, 08-20 | Checkpoint choice |
| Development test (4) | 2012-01-22, 02-12, 03-17, 06-15 | Comparing models |

Neither A's tuning nor B's fitting touched the validation and development-test days, so A, B and the beta C are fair comparators there, from their stored runs.

**Five variants, one recipe:**

| Name | Network | Parameters | Question |
|---|---|---|---|
| `c0` | Constant: 5 learned multipliers | 5 | What do fixed settings reach on the same 14 days? (the fair baseline for C) |
| `c1s` | GRU 1×8 | 669 | Does a small network transfer better? |
| `c1` | GRU 1×32 | 4,965 | The beta's network under the new recipe |
| `c2` | GRU 2×32 | 11,301 | Does more capacity help? |
| `c1t` | GRU 1×32, output penalty σ 0.35 (4× stronger) | 4,965 | Does a stronger pull toward B transfer better? |

- **Shared with the beta:**
  - B as the base filter, and the 16 sensor-only features;
  - 40 s chunks with a 10 s lead-in, and every 2nd chunk an outage chunk;
  - objective v2 (Huber task loss, robust NLL) plus the output penalty;
  - outputs bounded to [¼, 4].
- **New:**
  - all 14 training days in every step, one stream per day;
  - AdamW with weight decay 0.01;
  - a cosine schedule on elapsed time, so it always finishes within the 3-hour budget;
  - a checkpoint every 25 steps.
- **Cloud (Modal, CPU):**
  - Training: one 16-core container per variant, all five in parallel, 3 hours each. A step took 75–80 s, so each variant ran 135–144 steps.
  - Evaluation: fanned out to 8-core containers, and 4-core containers for the band.
  - Data: only the 22 training-phase days were uploaded.
  - Code: [`cloud/`](../../cloud/), [`scripts/phase5_v2.py`](../../scripts/phase5_v2.py).

## Training and validation loss

![Loss curves and checkpoint choice](loss_curves.png)

**How to read the figure:**
- **Top row:** the online training loss as logged. Each step sees different windows, so its level moves with the data, not just with learning.
- **Middle row:** each checkpoint replayed on fixed chunks, with no gradient. The chunks are the first 60 of each validation day and the first 30 of every 2nd training day. Values are the paired change against step 0 (= B), as a mean over days ± 1 SE.
- **Bottom row:** J against A on the 4 validation days, as full sessions in both modes, with B's level dashed.

**Findings:**
- **The GRUs overfit; the constant control doesn't.** For the GRUs, training-day loss keeps falling while validation loss flattens, so the gap widens with steps. For c0, the two curves move together.
- **The validation-day J of the GRUs is best at step 50, then drifts back toward B.** c0 and c1t stay flat at the best level.
- **Short windows and whole sessions disagree.** On the 40 s replay windows, the GRUs cut position error more than c0 does. Over whole sessions, c0 is better. That's why checkpoints are chosen by full-session J.

| Variant | Step | Training windows: Δ loss / Δ position error | Validation windows: Δ loss / Δ position error | Validation J (sessions) |
|---|---|---|---|---|
| `c0` | 144 (final, chosen) | −0.113 / −4.2 cm | −0.097 / −2.5 cm | **0.959** |
| `c1s` | 50 (chosen) | −0.134 / −5.9 cm | −0.103 / −2.7 cm | 0.963 |
| | 135 (final) | −0.172 / −7.9 cm | −0.120 / −3.3 cm | 0.966 |
| `c1` | 50 (chosen) | −0.199 / −10.0 cm | −0.134 / −4.2 cm | 0.963 |
| | 138 (final) | −0.282 / −14.8 cm | −0.164 / −5.4 cm | 0.965 |
| `c2` | 50 (chosen) | −0.185 / −9.4 cm | −0.124 / −3.9 cm | 0.964 |
| | 135 (final) | −0.275 / −14.1 cm | −0.163 / −5.1 cm | 0.965 |
| `c1t` | 138 (final, chosen) | −0.123 / −6.1 cm | −0.065 / −2.9 cm | 0.961 |

Most of the loss drop is in the NLL term, which measures how honest the uncertainty is, rather than the task term. The full table, including the task/NLL/penalty split, is in [loss_curves.csv](loss_curves.csv).

## Checkpoint choice (validation days)

J against A, as the mean of the GPS and outage modes, over the 4 validation days. Every checkpoint passes every D1/D22 check.

| Variant | Step 50 | Step 100 | Final step | Chosen |
|---|---|---|---|---|
| `c0` | 0.960 | 0.960 | 0.959 (144) | **144** |
| `c1s` | 0.963 | 0.968 | 0.966 (135) | **50** |
| `c1` | 0.963 | 0.966 | 0.965 (138) | **50** |
| `c2` | 0.964 | 0.964 | 0.965 (135) | **50** |
| `c1t` | 0.961 | 0.961 | 0.961 (138) | **138** |
| B (stored) | | | | 0.966 |
| beta C (stored) | | | | 0.972 |

**Reading the table:**
- **Every variant beats B and the beta C on the validation days.**
- **The spread among the variants is small:** 0.959–0.964 at the chosen checkpoints, with 4 days per number.
- **Full table:** [selection.csv](selection.csv), including J per mode, days better and medians.

## What the variants learned

Each entry is the log-variance multiplier u relative to B (variance × e^u, σ × e^{u/2}), as the mean over chunks / the spread within a chunk (context). Values are averaged over the 10 steps up to the chosen checkpoint.

| Variant | GPS | Wheel | Lateral | Accelerometer x | Accelerometer y |
|---|---|---|---|---|---|
| `c0` | −0.05 / 0 | −0.07 / 0 | −0.01 / 0 | +0.20 / 0 | +0.22 / 0 |
| `c1s` | −0.03 / 0.02 | −0.08 / 0.02 | −0.03 / 0.02 | +0.23 / 0.01 | +0.27 / 0.02 |
| `c1` | −0.05 / 0.01 | −0.11 / 0.07 | −0.05 / 0.05 | +0.26 / 0.04 | +0.25 / 0.07 |
| `c2` | −0.05 / 0.02 | −0.12 / 0.07 | −0.05 / 0.04 | +0.25 / 0.03 | +0.23 / 0.07 |
| `c1t` | −0.02 / 0.01 | −0.02 / 0.02 | −0.01 / 0.03 | +0.06 / 0.04 | +0.06 / 0.06 |

- **One global shift does most of the work.**
  - Every variant raises accelerometer noise (c0: σ ×1.10 in x, ×1.12 in y). This is where B's anchor penalty was binding, and the beta C learned the same shift.
  - Every variant lowers GPS and wheel σ by 2–4%.
- **Context modulation is small:** a within-chunk spread of 0.02–0.07, so σ varies by about ±1–3% around the shift.
- **c1t reaches nearly c0's J with a quarter of the shift.**

## Development-test days (4 days, never used for fitting or checkpoint choice)

Each model at its chosen checkpoint, compared with A, B and the beta C from their stored runs. J is against A (lower is better), followed by the number of days better.

| Model | GPS: median / p95 m | NEES | J vs A | Outages: median / p95 m | NEES | J vs A |
|---|---|---|---|---|---|---|
| A | 2.46 / 6.60 | 1.96 | 1 | 2.53 / 6.80 | 2.05 | 1 |
| B | 2.26 / 5.92 | 1.65 | 0.920 (4/4) | 2.36 / 6.11 | 1.74 | 0.917 (4/4) |
| beta C | **2.18 / 5.73** | 1.59 | **0.891** (3/4) | **2.33 / 5.87** | 1.70 | **0.898** (4/4) |
| `c0` step 144 | 2.23 / 5.88 | 1.66 | 0.910 (3/4) | 2.34 / 6.08 | 1.75 | 0.912 (4/4) |
| `c1s` step 50 | 2.22 / 5.84 | 1.64 | 0.906 (3/4) | 2.33 / 6.04 | 1.74 | 0.910 (4/4) |
| `c1` step 50 | 2.21 / 5.81 | 1.63 | 0.900 (4/4) | 2.33 / 5.98 | 1.73 | 0.905 (4/4) |
| `c2` step 50 | 2.21 / 5.81 | 1.62 | 0.901 (3/4) | 2.33 / 5.99 | 1.72 | 0.910 (4/4) |
| `c1t` step 138 | 2.23 / 5.86 | 1.63 | 0.908 (4/4) | 2.34 / 6.03 | 1.72 | 0.909 (4/4) |

- **Robustness:** every model passes every D1/D22 consistency and GPS-robustness check in both modes. The only excursion is the beta C's 11 s in outage mode.
- **Against B, by the rule (J more than 1% better on at least 75% of the days):**
  - `c1` passes in both modes: 0.978 (3/4) and 0.987 (4/4);
  - `c1s` and `c1t` pass in GPS mode only;
  - `c0` and `c2` fail in both modes.
- **Against the constant control `c0`:** only `c1` in GPS mode passes (0.988, 3/4).
- **The ranking reverses.** On these days the GRUs beat `c0` and the beta C is best of all. On the validation days `c0` was best and the beta C worst.
- **No-GPS band:** on these 4 days no model is inside the D1 band, A included. At the 600 s horizon every z is 0.60–0.67, on the conservative side, and the band scores are alike (A 0.204, the others 0.250–0.260). With only 16 runs per horizon this doesn't separate the models; on all 22 days, A and B were in the band.
- **Full report:** [devtest/report.md](devtest/report.md), with per-day J, split halves and the band per horizon.

## All 8 held-out days together

The validation days also chose the checkpoints, so this view slightly favours the v2 variants. Its purpose is to show how stable each model is across both 4-day sets. Source: [scripts/phase5_v2_heldout.py](../../scripts/phase5_v2_heldout.py), writing [heldout.csv](heldout.csv) and the per-day J in [heldout_days.csv](heldout_days.csv).

| Model | J vs A: GPS / outages | J vs B: GPS / outages (days better) | J vs `c0`: GPS / outages |
|---|---|---|---|
| B | 0.943 / 0.946 | | 1.009 / 1.006 |
| beta C | 0.930 / 0.937 | 0.986 (4/8) / 0.990 (5/8) | 0.995 / 0.996 |
| `c0` step 144 | 0.935 / 0.941 | 0.991 (6/8) / 0.994 (6/8) | |
| `c1s` step 50 | 0.932 / 0.945 | 0.988 (5/8) / 0.998 (5/8) | 0.997 / 1.004 |
| `c1` step 50 | **0.929** / 0.941 | 0.986 (5/8) / 0.994 (6/8) | 0.994 / 1.000 |
| `c2` step 50 | 0.931 / 0.943 | 0.987 (4/8) / 0.996 (5/8) | 0.996 / 1.002 |
| `c1t` step 138 | 0.935 / 0.941 | 0.991 (6/8) / 0.994 (6/8) | 1.000 / 1.000 |

- **Against A:** every learned model passes the rule (J 0.93–0.95).
- **Against B:** none passes.
- **Against `c0`:** no GRU passes.
- **Day-to-day noise dominates.**
  - Per-day J against A has a standard deviation of 0.06–0.10. That is more than ten times the pooled gaps between the learned models (at most 0.6%).
  - The beta C has the widest spread: per-day J from 0.82 to 1.09.

## Verdict

- **Answer:** *under a fair recipe with validation and a constant control, context adaptation does not beat fixed settings on held-out days.*
- **Learning the noise works:** on held-out days, B, `c0` and every C beat A by 5–7% in J.
- **Context adds nothing measurable beyond fixed settings:** at most 0.6%, inconsistent between the two day sets, and failing the rule.
- **The GRUs overfit.**
  - Between step 50 and the end, their training-window gain keeps growing while the validation-window gain levels off. For `c1`, position error on training windows goes from −10.0 to −14.8 cm, and on validation windows from −4.2 to −5.4 cm.
  - Their validation J peaks at step 50.
  - `c0`'s two curves stay together.
- **No architecture change transfers better than `c0`:**
  - more capacity (`c2`) doesn't help;
  - neither does a smaller network (`c1s`) or a stronger pull toward B (`c1t`).
- **The beta C's development-test lead is not evidence for context.** It was the worst model on the validation days, and over all 8 days it is within 0.5% of `c0`.

## Recommendation for the final model (the user decides)

- **Method B:** keep B. `c0` (B re-fitted with 5 multipliers on 14 days) doesn't beat it by the rule, so it doesn't justify a change.
- **Method C:** if the final comparison includes a C, use **`c1` at step 50**.
  - It wins the pre-agreed comparison on the development-test days: best v2 J, and the only variant that passes against B in both modes.
  - It is also the best v2 C over all 8 held-out days.
  - Expect it to tie with B on the test days.
- **Final run:** the official validation days and the test days, run once for the chosen C, with A and B from Phase 7's stored runs.
  - Run it locally: the test days never went to the cloud.
  - `c0` can run alongside as the context control, at little extra cost.

## Cost

Modal, CPU only: **$35.17 metered**, of which Modal's $30 monthly credit covered $30, leaving **$5.17 billed**. The user's limit was $40.

- **Training: about $18.**
  - Five 16-core containers for 3 hours each.
  - I reserved 56 GiB of memory per container; 32 GiB would have done, and would have saved about $3.
- **Evaluation: about $16.**
  - Three select stages: 505 jobs (385 replays and 120 full-session scorings), about $5 each.
  - The development-test stage: 40 scorings and 20 band jobs, about $2.
- **Data fetch, smoke run and probe:** under $1.

**Wall time:**
- 3 hours of training, with checkpoint evaluation running alongside it;
- 1 hour for the last select stage;
- 40 minutes for the development-test stage.

## Reproduce

```bash
modal deploy cloud/modal_app.py
uvx --from modal==1.7.0 python cloud/ctl.py fetch          # 22 training-phase days to the data volume
uvx --from modal==1.7.0 python cloud/ctl.py train          # five variants, 3 h each, detached
uvx --from modal==1.7.0 python cloud/ctl.py stage select   # replays + validation-day scoring (rerun: skips finished jobs)
uvx --from modal==1.7.0 python cloud/ctl.py pull
uv run python scripts/phase5_v2.py select                  # selection.csv, selected.json, loss curves
uvx --from modal==1.7.0 python cloud/ctl.py stage devtest  # chosen checkpoints on the development-test days
uvx --from modal==1.7.0 python cloud/ctl.py pull
uv run python scripts/phase5_v2.py report                  # devtest/report.md
```

- **Committed:** the chosen checkpoints and their training logs, in [models/](models/). For the final run, point `filter.learned_model` at `reports/phase5_v2/models/c1_step0050.pt` on top of B's override.
- **Not committed:** every checkpoint, the replays and the per-session outputs, in `runs/phase5_v2/` and the `lase-runs` volume. The `override.yaml` files under `devtest/` name the `runs/` copies.
