# Final sprint: Phase 4 beta → Phase 5 beta → Phase 7 (5–6 December 2026)

*Started 5 December 2026, 02:30. Any agent resuming work reads this file first, then continues with the first unchecked item.*

## The user's instructions (5 December, ~02:15, before an 8–10 h absence)

- **Goal:** finish the project's work within ~18 h, by about 20:00 on 5 December. The day after, the user documents it as a complete project: what we did, and how the approaches compare. Later improvements to Phases 4 and 5 are possible, but not now.
- **Order:**
  1. Finish the Phase 4 beta, document it, commit and push.
  2. Phase 5, expedited as a Phase 5 beta.
  3. **Skip Phase 6.**
  4. Phase 7: the comparison.
- **Approach:**
  - Highest-ROI items only; minimise work.
  - Work at my discretion.
  - Full laptop resources: no other apps, use as many workers as needed (10).
- **Commits:** commit and push without approval *for this session*. Use explicit paths, never `src/lase/learning/context_net.py`, and run the full pre-commit before every push.
- **Test days:** deferred to Phase 7. A, B and C run on the test days together, once all are frozen (user decision, 02:15). Nothing reads test-day data before then.
- **Wake-up:** a session cron (`ccadf95c`, hourly at :17) resumes work if a usage-limit pause stopped it. Delete it when everything is done (CronList / CronDelete).
- **On return:** the user asks for a Phase 4 update and a Phase 5 update.

## Checklist

### Phase 4 beta
- [x] Training: 211 steps at the 4.5 h cap (00:18).
- [x] Night pipeline (`reports/phase4_beta/beta.sh`, running since 01:45 at full priority with 10 workers): selection → 22 days → band → validation → RTS → summary. The test step is a no-op without `--phase7`.
- [x] Phase 4 beta report, `reports/phase4_beta/README.md`:
  - learned values;
  - B vs A by the §1b rule;
  - validation days;
  - pitch-block RTS z;
  - learnings;
  - keep/change list.
- [x] Update the plans (PHASE_4_BETA, PHASE_4_TRAINING status) and the README status. Commit and push.

### Phase 5 beta (method C), highest ROI
- [x] Plan, `plans/PHASE_5_BETA.md`: a short version of DEVELOPMENT_PLAN §9.
- [x] Code and tests (branch `phase5-beta`, e4472f5; 180 unit tests pass).
- [x] Smoke run: 1 day x 3 steps, ~18 s per step, 3.9 GB peak per worker.
- [x] Training: 190 steps in 3.5 h (cap), ~66 s per step.
- [x] Evaluation by the same rule as B.
- [x] Report. Commit and push.

### Phase 7: final comparison
- [x] Run A, B and C once on the 3 test days, both modes plus the no-GPS band. Script: `scripts/phase7_final.py` (protocol of PHASE_4_BETA §4b, with the literature table (Song et al.) and the Phase 2 baselines).
- [x] Phase 7 report: the A/B/C comparison on training, validation and test days, plus cost (`reports/phase7_final/README.md`).
- [x] README and REVIEW_PHASES status. Commit and push. Delete the cron job.

## Log

- 02:30: sprint started. The Phase 4 night pipeline is at selection checkpoint 100. The test step is deferred to Phase 7.
- 02:55: Phase 4 work in progress committed and pushed (3043ecd).
- 02:57: Phase 5 code pushed as branch `phase5-beta` (e4472f5). It can't enter main's working tree while the night pipeline runs: the running process would reject the new parameter keys.
- 02:58: `reports/phase5_beta/chain.sh` started (from the worktree). It waits for the Phase 4 pipeline, merges `phase5-beta` into main, then runs:
  1. C training, evaluation and report;
  2. Phase 7 (test days, final report);
  3. C's RTS check.
  Log: runs/final_sprint.log.
- **User (02:55):** commit and push after each work item; don't leave changes uncommitted for long.
- 03:14: Phase 4 selection done. All 4 checkpoints pass every check on the 8 development days. Chosen: **step 100**, J 0.946 (GPS mode 0.946, 7/8 days, median −5.1%; outage mode 0.947, 6/8 days). B's 22-day evaluation started.
- 04:35: B on all 22 training days passes the rule in both modes: J 0.934 in GPS mode (20/22 days, median −6.7%, NEES 1.92 → 1.73) and 0.937 in outage mode (19/22), with all D1/D22 checks passing. Committed (1845d3d). The no-GPS band and validation days follow.
- 05:39: Phase 4 pipeline done. The no-GPS band is in band; the validation days pass every check (accuracy ≈ A); RTS shows the pitch block honest (velocity 1.9 → 0.9, pitch 2.1 → 0.9, accelerometer bias 2.4 → 1.1–1.3), with the vertical channel worse (down position 1.3 → 2.5).
- 05:40: the chain merged `phase5-beta` into main (c2e1b51, pushed). C training started (9 streams, ~25 s per step).
- 05:50: Phase 4 beta report completed; README and plan statuses updated.
- 05:55: C training at ~70 s per step. Swap traced to the training autograd graph (1.8–3.2 GB per 40 s chunk × 9 workers on 16 GB; B had the same). Freed ~3 GB by stopping 9 orphaned workers from 15 November. Training continues unchanged (same protocol as B).
- 09:11: C training done (190 steps). Mean shift over B: accelerometer σ ×1.09–1.14, measurement σ −2–4%. Context std of u is ~0.1–0.2. Evaluation started (22 days × 2 modes, ~85 min).
- 10:33: C on 22 days passes the rule against A (J 0.900 GPS / 0.910 outages) and against B (0.964 / 0.971, 18/22 days each), with all checks passing. The no-GPS band and validation days follow.
- 11:00: C's no-GPS band misses by 0.0004 (cross-track z 0.6996 at 10 s, conservative). The validation days pass every check, but the median is worse than A and B (GPS on 2013-01-10: 2.24 vs 1.94 / 1.96 m). Verdict: C not accepted at beta scope; the training-day gain doesn't transfer. Phase 7 started (11:00).
- 11:37: Phase 7 done.
  - On the test days, all three pass every D1/D22 check, and accuracy is tied: GPS median 2.21 / 2.19 / 2.31 m; J B vs A 0.992 / 0.977, C vs B 1.016 / 1.021. No method passes the rule against another.
  - No-GPS band on the test days: out for all three (heading on 2012-11-16).
  - Literature: 2.8 m RMSE vs Song et al.'s 9.4–13.3 m (not like-for-like).
- 12:12: C's RTS check done: the pitch block stays honest, the vertical channel is worse (down position z 4.7). The chain finished.
- 12:20: **Sprint complete.** Phases 4 and 5 (betas) and 7 are done and pushed. The cron job is deleted and the worktree removed.
