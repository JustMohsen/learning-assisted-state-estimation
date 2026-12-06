# Phase 5 v2: retraining method C with validation, five variants, in the cloud

*Started 5 December 2026, 15:40. The user approved the design and is away for a few hours; I use judgement on details and commit and push after each work item. The Phase 5 beta ([PHASE_5_BETA.md](./PHASE_5_BETA.md), [report](../reports/phase5_beta/README.md)) is the starting point.*

## 1. Why

The beta's C beat A and B on its training days but not on held-out days. It had:
- no validation set and no checkpoint selection;
- a learning-rate schedule that never finished;
- no control separating context from a global shift.

v2 answers whether context-dependent noise helps on held-out days, under a fair recipe.

## 2. Rules (user decisions, 5 December)

- **Test days:** the test days (2012-11-04, 2012-11-16, 2013-04-05) are **not run** until the user approves a final model.
- **Official validation days:** the 2013 validation days stay closed too; they go with the final model.
- **Split of the 22 training days:**

  | Set | Days | Use |
  |---|---|---|
  | Training (14) | 2012-01-08, 02-02, 02-04, 02-05, 02-18, 02-19, 03-25, 04-29, 05-11, 08-04, 09-28, 10-28, 11-17, 12-01 | Fitting |
  | Validation (4) | 2012-01-15, 03-31, 05-26, 08-20 | Early stopping, checkpoint choice |
  | Development test (4) | 2012-01-22, 02-12, 03-17, 06-15 | Comparing models in this phase |

  Validation and development test are the 8 days neither A's tuning nor B's fitting touched. B and the beta C were fitted only on training days, so A, B and the beta C are fair comparators on the development-test days from their stored runs.

## 3. Variants (one shared recipe)

| Name | Network | Parameters | Question |
|---|---|---|---|
| `c0` | Constant: 5 learned multipliers | 5 | What do fixed settings reach on the same 14 days? (the fair baseline for C) |
| `c1s` | GRU 1×8 | 669 | Does a small network transfer better? (overfitting) |
| `c1` | GRU 1×32 | 4,965 | The beta's network under the new recipe |
| `c2` | GRU 2×32 | 11,301 | Does more capacity help? |
| `c1t` | GRU 1×32, output penalty σ 0.35 (4× stronger) | 4,965 | Does stronger pull toward B transfer better? |

**Shared recipe:** as the beta (B as base, 40 s chunks with 10 s lead-in, every 2nd chunk an outage chunk, objective v2, output penalty, 16 features, bound [¼, 4]), plus:
- all 14 training days in every step (batch 14, one stream per day);
- AdamW with weight decay 0.01;
- a cosine schedule on elapsed time, so it always finishes within the time budget;
- checkpoints every 25 steps;
- selection on the validation days.

## 4. Selection and evaluation

1. **Loss curves:** each checkpoint replayed on fixed chunks (no gradient):
   - first 60 chunks of each validation day: the validation loss;
   - first 30 chunks of each training day: the training loss on fixed chunks.
2. **Checkpoint choice:** J against A on the 4 validation days, both modes, for checkpoints every 50 steps plus the final one. The lowest mean J over the two modes wins, provided every D1/D22 check passes.
3. **Development-test days:** the chosen checkpoint of each variant, both modes, plus the no-GPS band. Compared with A, B and the beta C (stored runs) by the agreed rule: J, days better, checks.
4. **Report:** `reports/phase5_v2/`.
5. **Final model:** a recommendation only. The user decides, then the official validation days and the test days run once.

## 5. Cloud (Modal)

- **Hardware:** CPU containers; a GPU doesn't help this filter (see the discussion of 5 December).
- **Code:** `cloud/modal_app.py`, deployed as app `lase-p5v2`.
- **Volumes:**
  - `lase-nclt`: data, the 22 training-phase days only, from the NCLT S3 bucket with our checksums;
  - `lase-runs`: models, logs and evaluation outputs, mirrored to `runs/phase5_v2/`.
- **Training:** 16 cores and 48 GiB per variant, all five in parallel.
- **Evaluation:** 1-core containers fanned out per session.
- **Probe (15:20):** 16-core containers allowed; a cloud core is 1.6× slower than the laptop's; NCLT downloads at 13.9 MB/s.
- **Budget:** user's limit $40; estimate ~$20–25.

## 6. Checklist

- [x] Plan (this file)
- [x] Code: parameters (`training.c_v2`), CNet layers and constant kind, shared chunk worker, `scripts/phase5_v2.py` (train, replay, select, report), tests
- [x] Local smoke run (2 days × 2 steps per kind; one short replay and one short scored session)
- [x] Commit and push
- [x] Modal app: image, volumes, data fetch, cloud smoke run
- [x] Commit and push
- [x] Launch the five trainings
- [x] Replay losses and validation-day scoring of checkpoints (cloud)
- [x] Pull results; select checkpoints; loss curves
- [x] Development-test scoring and no-GPS band (cloud)
- [x] Report, README pointer, commit and push
- [x] Delete the hourly cron job

## 7. Log

- 15:30: plan written; hourly resume job da6aa5d1 set.
- 15:55: code done. Parameters `training.c_v2` (variants as a named tuple, so `Parameters` stays hashable for the session cache); `CSpec.layers` and `kind="const"`; the chunk worker shared by the beta and v2 (`stream_chunk_spec`); `scripts/phase5_v2.py`. Local smoke run passed (c0 and c2 trained 2 days × 2 steps, one replay, one 3-minute scored session; 65 s). 184 unit tests pass, among them untrained C = B for the GRU, 2-layer GRU and constant kinds, and the beta model still loading.
- 16:20: Modal app `lase-p5v2` deployed; the 22 training-phase days fetched into `lase-nclt` with our checksums (7.8 min, about 22 s per day). Cloud smoke run started.
- 16:25: cloud smoke run passed (5.6 min): c2 trained 2 days × 2 steps, then one replay, one 2-minute scored session and one band job, all written to the runs volume and pulled back. A training step takes 31–36 s in the cloud, so the 3-hour budget gives about 300 steps (12 checkpoints) per variant.
- 16:28: the five trainings launched, all running at once (5 containers × 16 cores, none queued); each stops at 3 hours, about 19:30. Call ids in `runs/phase5_v2/calls.json`.
- 16:35: dry run of selection, loss curves and the development-test report on fake cloud outputs built from stored runs (beta C and B sessions standing in for checkpoints): runs end to end. Fixed the report's day labels (the WP5 template said "training days") and dropped its empty second band table; the J panel now shows B's level as a dashed line.
- 16:40: with 14 streams a step takes 55–70 s (the slowest of 14 chunks; contention and more varied days), not the smoke run's 31–36 s, so 3 hours give about 180 steps (7 checkpoints) per variant, like the beta's 190. Kept the agreed budget; the schedule now finishes. Plan: start replays and scoring of early checkpoints while training runs (finished jobs are skipped later), to shorten the wait after 19:30.
- 17:45: steps now take 75–80 s, so about 140 steps per variant in 3 hours. Checkpoints 0, 25 and 50 saved for all five. First select stage launched on them while training runs: 205 jobs (165 replays, 40 validation-day scorings of step 50) in 26 batch containers, all started at once beside the trainings.
- 18:45: first select stage done (205 jobs, none failed, 55 min; the full-session scorings set the pace). Second stage launched on checkpoints 75 and 100. Interim, step 50, validation days, J vs A (mean of both modes): B 0.966, beta C 0.972; c0 0.960, c1s 0.963, c1 0.963, c2 0.964, c1t 0.961. All five beat B and the beta C; the constant control leads. Replay loss vs step 0: the GRUs drop more on training days than on validation days (c1 −0.20 vs −0.13), c0 drops alike on both (−0.10 vs −0.09). Figure: y-axes now shared per row; J panel without the A = 1 line, so the gap to B is visible.
- 19:45: trainings done (c0 144 steps, c1s 135, c1 138, c2 135, c1t 138; 3 hours each). Second select stage done (150 jobs, none failed, 51 min); third launched (checkpoint 125 and the final ones: 150 jobs). Interim, step 100, validation days, J: c0 0.960, c1s 0.968, c1 0.966, c2 0.964, c1t 0.961; the GRUs got worse from step 50 to 100 while their validation replay loss kept falling (c1 −0.134 → −0.162). Split of the replay change at step 100 (validation days): position error on the 40 s windows c0 −2.4 cm, c1 −5.2 cm, c2 −4.6 cm, c1s −3.2 cm, c1t −2.9 cm; most of the loss drop is NLL. So the GRUs win on short windows and lose on whole sessions, which is why checkpoints are chosen by full-session J.
- 20:45: third select stage done (150 jobs, none failed, 57 min). Checkpoints chosen by validation-day J (mean of both modes; every check passes): c0 step 144 (J 0.959), c1t 138 (0.961), c1s 50 (0.963), c1 50 (0.963), c2 50 (0.964); B 0.966, beta C 0.972. The GRUs peak at step 50 and drift back toward B; their training-day replay loss keeps falling while validation flattens (overfitting). c0 and c1t stay flat at the best level. Spend: $33.1 metered ($30 free credit, $3.1 billed). Development-test stage launched: 40 full-session scorings and 20 band jobs on the 4 development-test days.
- 21:20: development-test stage done (60 jobs, none failed, 39 min). On those 4 days the ranking reverses: J vs A (GPS / outages) beta C 0.891 / 0.898, c1 0.900 / 0.905, c2 0.901 / 0.910, c1s 0.906 / 0.910, c1t 0.908 / 0.909, c0 0.910 / 0.912, B 0.920 / 0.917. Only c1 passes the rule against B in both modes; against c0 only c1 in GPS mode. All 8 held-out days pooled (`scripts/phase5_v2_heldout.py`): every learned model passes against A (J 0.93–0.95), none against B, no GRU against c0 (J 0.994–1.004); per-day J spread 0.06–0.10 dwarfs the gaps between models. Verdict: context adds nothing measurable beyond fixed settings on held-out days; the GRUs overfit. Recommendation (the user decides): keep B; for C use c1 at step 50; run the official validation days and the test days once, locally. Report `reports/phase5_v2/README.md`; chosen models in `reports/phase5_v2/models/`. Spend: $35.17 metered, $5.17 billed after the $30 credit. The deployed app is idle (no cost); volumes kept for now.
- 21:25: hourly resume job da6aa5d1 deleted; Phase 5 v2 done. Waiting for the user's choice of a final model.
