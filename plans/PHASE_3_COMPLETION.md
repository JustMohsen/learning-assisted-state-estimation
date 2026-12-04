# Phase 3 Completion Plan: the Best Classical ESKF

*Drafted 29 November 2026, after a review of the rushed 14–15 November work. Extends [PHASE_3_BASELINE.md](./PHASE_3_BASELINE.md) (original plan, items 1–8 done) and replaces its items 9–10 (R8, R9) with the work packages below. Decisions and progress go in the [worklog](./PHASE_3_WORKLOG.md). **Status (4 December 2026): all work packages done (WP0–WP7); Phase 3 complete and accepted by the user (D30).** Frozen configuration `configs/parameters.yaml` (D29), tag `baseline-a-v1`; report: [reports/phase3_baseline/README.md](../reports/phase3_baseline/README.md).*

## 1. Goal

A classical error-state Kalman filter that is as accurate as we can make it **and honest about its uncertainty**. Accuracy and consistency should improve together because the model structure is right, not because one noise level is inflated to cover another error.

Phases 4–5 are not started again until this is done. The pilots showed why (Phase 4 learnings L4–L5): learning on top of an overconfident baseline mostly learns to undo its compensating inflation.

## 2. Where we stand (evidence)

Frozen pilot baseline, tag `baseline-a-pilot`, scored on the validation days 2013-01-10 / 2013-02-23:

| # | Problem | Evidence | Likely cause |
|---|---|---|---|
| P1 | **Overconfident state** | Position NEES 46 / 263 (2 dof, ideal 2). Realistic simulation: NEES 10.5. | Time-correlated GPS error treated as white; dead-reckoning (DR) errors missing from the model |
| P2 | **Under-confident innovations at the same time** | Wheel NIS 0.39 (ideal 1), lateral NIS 0.11–0.18 | σ inflated to compensate for correlated errors. Low NIS together with high NEES is the signature of a wrong error *structure*, not a wrong error *size*. |
| P3 | **DR consistency never measured** | `scripts/dr_consistency.py` exists but has never been run | – |
| P4 | **GPS re-acquisition failure** | 2013-02-23 p95 66 m. Persists with the R3 consistency rule. | Not yet diagnosed under R3 |
| P5 | **FOG bias unobservable without GPS** | No GPS, 2013-02-23: heading RMSE 39°. Per-session FOG offsets up to ±25°/h. | Nothing observes the FOG bias except GPS course |
| P6 | **Tuning on an old model, short horizons** | 25 configurations on 30-min segments of 6 sessions, before R1–R7. Many values are `[design]`, never tested. | Time pressure |
| P7 | **Missing validation checks** (development plan §7) | No RTS smoother cross-check, no stationary-period check, no innovation whiteness test | Time pressure |
| P8 | **Stale or inaccurate documentation** | Report: Earth rate "off" (now on), NEES "ideal 3" (2 dof → 2), 17 error states (now up to 21). Worklog: R7b and the pilot freeze unchecked although done. NEES computed on the dense reference, not graph nodes. | Time pressure |

What is solid, and is not redone: frames, timing, exact-time updates, FOG handling, Jacobians (= autograd), update algebra (= weighted least squares), Monte Carlo covariance, and matched-noise simulation consistency (NEES 2.4). **The filter's mathematics is right. Its noise model is not.**

## 3. Principles for this phase

1. **Structure before knobs.** Each error source gets a model of its actual statistics (white, correlated, heavy-tailed) before any σ is tuned.
2. **Dead reckoning first, GPS second** (user decision, R8). An overconfident DR lets correlated GPS-error states absorb drift (R7a failure).
3. **Full-session replays** for every decision. Short windows hide the cost of overconfidence.
4. **Training days decide; validation days confirm.** 2013-02-23 has already been inspected closely. Fixes for its failure mode are developed on similar **training-day** events, then confirmed on it.
5. **Every comparison reports accuracy and consistency together** (the scorecard, WP0).
6. Negative results are kept in the worklog.

## 4. Work packages

Packages run in order. WP4 can run in parallel with WP1–WP2.

### WP0. Measurement foundation (small, first)

- **Scorecard script:** one configuration → full replays → one table, the single tool used for every later decision. It reports:
  - **Accuracy at graph nodes:** median, p95 and RMSE; heading; velocity; drift between graph nodes (RPE); injected and natural outage errors.
  - **Consistency:** position NEES at **graph nodes**, reported as mean, median and 95% coverage; NEES against time since the last accepted GPS fix; heading NEES; per-sensor NIS; **innovation autocorrelation** (whiteness: the direct measure of an unmodelled correlation); acceptance and rejection counts.
- **Development set:** a fixed set of 8 training sessions spread over the year (the tuning grids' 6 plus 2), as full sessions. Confirmation runs on all 22 training days.
- **Compute:** measure the full-session wall time on the development set; at about 3–4 min per session with 8 workers, that is ~4–8 min per configuration. Optional: run several configurations as one batch (the batch dimension exists) if grids become the bottleneck (decision D6).
- **Fix the P8 documentation drift.** Done 29 November: report, review notes, worklog checkboxes, README, overview and development-plan status.
- **Exit:** scorecard of `baseline-a-pilot` on the development set and on all 22 training days. This is the reference every change must beat.
- **Done 30 November** (reports/phase3_baseline/scorecard/baseline-a-pilot_{dev,all}/; worklog). Development set / all 22 days: position median 3.26 / 3.09 m, p95 8.78 / 7.71 m; NEES mean 52 / 49, 95% coverage 0.14 / 0.14. The development set is representative. Overconfidence is present on every day, and already right after accepted fixes.

### WP1. Honest dead reckoning (R8 step 1)

1. **Run `dr_consistency.py`** on the baseline: GPS-free runs from reference starts, normalised along-track and cross-track errors and heading NEES at 10–600 s.
2. **Error budget against the reference** (training days):
   - *Along-track:* wheel-speed residual against the reference forward speed. Measure its white part, its correlated part (autocorrelation, correlation time) and its slip tails. Check the consider-state scale σ (0.0044) against the per-session scale scatter.
   - *Cross-track:* heading error growth against what the FOG bias prior and random walk predict; lateral-constraint residuals and their correlation.
   - *Vertical/attitude:* roll and pitch error coupling into horizontal position through gravity (accelerometer noise, grade mode).
3. **Model structure, per the budget:**
   - a correlated wheel-speed error (Gauss–Markov state or correlation-aware σ) where the residual is correlated;
   - lateral-constraint noise matched to its measured statistics;
   - the FOG and IMU bias random walks from the observed drift.
4. **Zero-velocity and zero-yaw-rate updates at standstill (new; decision D5).** Every session has 3–17 stops (1–11 min in total; Phase 1 audit).
   - At rest, the FOG reads its bias plus the Earth rate. One minute at rest pins the FOG bias to ≈ 0.5°/h, compared with offsets of up to 25°/h.
   - Directly targets P5, and gives an independent test of the Earth-rate decision: across sessions, the estimated bias should average ≈ 0 when compensation is right.
   - **Risk:** Segway balancing jitter. First check, on the data, that yaw rate and horizontal velocity at rest are actually zero.
   - **Pre-check result (29 November; worklog):** zero velocity holds (jitter 0.03 m/s, displacement ~2 cm). Zero yaw rate does **not** give the FOG bias: stop FOG rates are uncorrelated (r = 0.01) with the independent node-based bias, and their error (21–34°/h) exceeds the bias variation (10.6°/h). Zero-yaw-rate updates dropped; zero-velocity updates kept. P5 is then a sensor limitation (to be reported).
5. **Progress (30 November; worklog).** The DR overconfidence was structural, not a noise-level problem. GPS-free, the baseline's heading was 2–3× worse than raw FOG and its position 4× worse than wheel+FOG odometry. Three causes, each fixed as an option (bundled in `configs/experiments/velocity_consider.yaml` for the comparison; adopted as defaults (D8) and the file deleted on 2 December):
   - wheel/constraint updates faked heading information (`heading_consider`);
   - they moved position directly through cross-covariances (`position_consider`);
   - the wheel gate locked out a runaway INS velocity (no wheel gate).

   Result on the development set:
   - GPS-free at 600 s: normalised errors 0.72 / 0.81, NEES 1.4, errors 4.6 m (was 8.9 / 7.9, 165, 19 m);
   - GPS mode: accuracy better on every metric, NEES 52 → 37.
   - Confirmed on all 22 training days: median 3.09 → 2.82 m, injected outage at 120 s 4.60 → 3.42 m, NEES 49 → 36 (lower on every session).

   Decided and set (D7–D11): the fixes adopted; FOG-bias prior centred on the filter's effective drift (+8.5°/h, σ 7.8°/h, 22 training days); wheel gate kept with a 0.25 s rejection-run limit; ZUPT deferred to WP6.

   **Exit check (1 December; worklog):** GPS-free from 300 s on, all normalised errors inside the D1 band (600 s: 0.87 / 0.99, position NEES 1.85, errors 4.2 / 3.7 m); heading honest at every horizon (NEES 0.67–1.58). Short horizons (10–120 s) slightly under-confident (0.44–0.69), set by the start priors: on the safe side, moved to WP5. GPS mode: median 2.86 m, p95 8.35 m, heading 1.64° (D2 holds); NEES 37, which is WP2's problem. **WP1 done** (accepted by the user on 2 December, with the short-horizon note; D12).
6. **Exit:**
   - normalised along/cross-track RMS within the agreed band (D1) and heading NEES ≈ 1 at every horizon from 10 to 600 s;
   - DR accuracy no worse than the baseline;
   - no-GPS heading on the development set clearly better, if WP1.4 is adopted.

### WP2. GPS error model (R8 step 2)

*Detailed plan drafted and agreed 2 December 2026 (D13–D15).*

**Starting point** (WP1 exit, development set, GPS mode):
- position NEES 37, already 36 within 2 s of an accepted fix; heading NEES 15;
- GPS NIS 0.75 (ideal 2);
- GPS innovation autocorrelation 0.98 at 1 s, 0.69 at 10 s, ≈ 0 at 60 s.

Low NIS together with high NEES is P2's signature of a wrong error structure. The filter applies a white σ of 5 m at 1 Hz, as if every fix were independent. With a correlation time near 55 s they are not: by the AR(1) variance of a mean, N consecutive fixes carry the information of N(1−ρ)/(1+ρ) independent ones, with ρ = e^(−1/55). That is about N/110, roughly one independent fix every 2 minutes. With honest dead reckoning (small process noise), the filter averages the fixes down to a covariance far below the actual, correlated GPS error.

1. **Characterise the GPS error** on the 22 training days: analysis only, a few minutes, with no filter in the loop.
   - Tooling: `scripts/gps_error_budget.py` writes reports/phase3_baseline/gps_error_budget_*.csv.
   - Error definition: the fix minus the reference antenna position (dense reference plus the lever arm, spot-checked at graph nodes). The analysis covers:
     - **Latency** (new): along-track error against speed. A time-tag offset shows up as a bias proportional to speed; if present, it is corrected first, as a measured calibration value.
     - **Correlation structure:** autocorrelation and Allan deviation of the inlier error, north/east and along/cross-track. One Gauss–Markov process plus white noise (Phase 2: 1.44 m white + 2.53 m, τ = 55 s) is compared with two time scales. The per-session spread of σ and τ is reported.
     - **Tails:** the distribution of fixes that pass the 0.999 gate (Student-t fit), and the outlier episodes.
     - **Dependence** on satellite count, speed and time since an outage. Fix mode was already ruled out in Phase 2 (2.94 vs 2.78 m).
     - **Context:** raw GPS accuracy at graph nodes, compared with the filter's.
   - WP4 step 1 (GPS speed and course against the reference) uses the same data and runs alongside.
   - **Result (2 December; worklog):**
     - the GPS fixes are reported **~1.15 s late** (forward error proportional to speed, zero at rest, the same on every day);
     - with the delay undone, the error is **two Gauss–Markov processes with almost no white noise**: fast 2.55 m, τ ≈ 23 s; slow 1.39 m, τ ≈ 16 min, including per-session offsets of ~1 m;
     - 60 s of 1 Hz fixes are worth only 1.7 independent fixes;
     - no satellite count in the data;
     - outliers are a separate population, tied to outages, low speed and fix mode 2 (WP3).
   - Consequences agreed: D16–D18.
2. **Candidates**, on top of the WP1 exit configuration. GPS-free dead reckoning is unaffected and is not rerun.
   - **A. White σ (control):** the current 5 m, plus a short σ sweep. It documents that no white σ at 1 Hz reaches consistency without losing accuracy. Config only.
   - **A2. Decimation (new):** one fix every Δ ≈ τ to 2τ, with σ = √(σ_w² + σ_c²). The simplest honest option. Config only (`min_interval_s`).
   - **B. Correlation-aware σ per fix** (user proposal): `σ² = σ_w² + σ_c²(1+ρ)/(1−ρ)`, with ρ = exp(−Δt/τ) and Δt the time since the last accepted fix.
     - The gate and the NIS use the single-fix covariance HPHᵀ + σ_w² + σ_c²; the inflated R only weights the update (D14). At 1 Hz the inflated σ is ≈ 27 m, which would open the gate to about 100 m.
     - New code, small.
   - **C. Gauss–Markov error states:** a retest of R7a, using the values from step 1. The code exists.
     - Extra diagnostic: the estimated GPS-error state against the actual GPS error from the reference. This shows directly whether the state absorbs dead-reckoning drift, the R7a failure.
   - **D. Robust update** (Student-t, 2–3 reweighting iterations), combined with the best of A–C. Only if step 1 shows heavy tails inside the gate, or the NEES tail comes from accepted bad fixes. New code.
   - **E. Per-fix σ by satellite count:** only if step 1 shows a clear dependence.
3. **Protocol:**
   - Screen each candidate on the development set in GPS mode, about 15 min each.
   - Run up to three finalists with injected outages, about 15 min each.
   - Decide the structure with the user.
   - Run the winner on all 22 training days, about 70 min.
   - Re-acquisition settings stay fixed (WP3 retunes them). Gate rejections and lock-outs are watched, because the meaning of the gates changes with P.
   - **Screening result (2 December; worklog):** the regression check passed (delay off reproduces the WP1 exit exactly).
     - **B passes every exit criterion at the first attempt:** position NEES 36.8 → 1.73, cov95 0.18 → 0.97, √(median NEES / 1.39) 3.81 → 0.96, heading NEES 14.8 → 1.08. Accuracy: median +2.3% (inside D2), p95 −24%, RPE over 60 s −45%, accepted gross fixes 93 → 22. Single-fix NIS 1.42: below 2, as expected when the prediction and the fix share the correlated error.
     - **C1** (fast GM state) is the most accurate (median −14%) and whitens the innovations, but stays over-confident (NEES 9.2, cov95 0.61) and locks out 7× longer.
     - **C2** (fast + slow states) reproduces R7a's failure: the slow state absorbs dead-reckoning drift (estimate 5.7 m against its own σ of 1.3 m), and the median doubles. Out.
     - **A** (white σ 5–20 m) buys consistency with robustness: at 20 m NEES 6.0 and cov95 0.68 (still short), with the gate opened by the same R (NIS 0.14, 8× the accepted gross fixes). It keeps a better median than B (2.62 vs 2.93 m), so B's weighting leaves some accuracy to recover in WP5.
     - **A2** is consistent but 2.5× less accurate.
     - **D19 agreed: B adopted** (default since 2 December). Training loop carries B's clock.
   - **Confirmation on all 22 training days (3 December; worklog):** B meets the exit. Against the WP1 exit on the same days:
     - cov95 0.20 → 0.95; √(median NEES / 1.39) 3.90 → 0.96; mean NEES 36 → 2.45 (already ≤ 4);
     - heading NEES 17 → 1.31;
     - median 2.81 → 2.87 m (+2.4%), p95 7.40 → 6.56 m (−11%); GPS NIS 1.50.
     - One day, 2012-01-15 (an accepted fix 67 m off, then a 298 s confident-wrong excursion and a 287 s lock-out), drives the whole NEES tail. Without it the NEES is ≈ 2 at every GPS age.
     - Handed to WP3: that event, a new 170 s lock-out on 2012-12-01, and cov95 0.70 on 2012-03-25.
     - Injected outages (development days): B starts each outage ~0.45 m further off but drifts half as much, equal at 120 s.
4. **Expected outcome** (a prediction to test):
   - the claimed position σ rises to about 1.5–2.5 m per axis, and accuracy stays roughly unchanged, since the estimate already follows GPS;
   - C may gain a little where dead reckoning bridges multipath;
   - only C can whiten the innovations.
5. **Exit** (revised by D15):
   - bulk consistency: position NEES 95% coverage ≥ 0.85, and √(median NEES / 1.39) inside the D1 band 0.7–1.5 (1.39 is the χ²₂ median);
   - GPS NIS ≈ 2 on the single-fix covariance;
   - innovation whiteness required only for state models (C), since A2 and B do not model the correlation;
   - heading NEES in GPS mode reported (currently 15);
   - accuracy: D2 against the WP1 exit (median 2.86 m, p95 8.35 m);
   - the D1 mean-NEES limit (≤ 4) is checked at the WP3 exit, not here. The mean is a tail statistic, driven by accepted gross fixes, which are WP3's problem.

### WP3. GPS failures and re-acquisition (open problem 1)

1. **Catalogue GPS failure events on all 22 training days:** gross offsets, the first fixes after outages, accepted fixes more than 20 m off, long rejection runs (R9 asks for this anyway).
2. **Diagnose why R3 did not fix 2013-02-23**, using traces of innovations, gate, covariance and re-acquisition state. This is diagnosis only; no tuning on that day.
3. **Candidates, developed on the training-day events:**
   - a check of GPS displacement against DR displacement across the gap;
   - the robust update from WP2;
   - re-acquisition thresholds rescaled now that the covariance is honest (gates only mean something when P is right).
4. **Exit:** the GPS robustness criterion (D1a) is met on training days, then confirmed on 2013-02-23.
5. **Results (3 December; worklog):**
   - The catalogue found four event types: (a) the time-based recovery accepting a bad fix, (b) bad fixes in the first 20–30 s after an outage, (c) slow multipath drag in normal tracking, (d) bad-fix episodes correctly rejected (which the scorecard's lock-out metric miscounts).
   - Type (a) is the dominant failure. Of 9 recoveries, 6 were harmful, 2 only undid an earlier one, 1 was neutral and none helped. It is also the mechanism on 2013-02-23 (diagnosis only).
   - Candidates (WP3 labels, not the November review items R1–R3): **R1**, no time-based recovery (the honest gate decides); **R2**, a settling time (fixes in the first N s after a GPS gap are not used for re-acquisition).
   - R1 + R2 removes every confident-wrong excursion on the 22 training days and is more accurate than B on the catalogue grid. R1 alone is not enough.
   - Residual: a consistent bias after a gap (2012-03-17). **Not pursued (D26):** one event on one training day (maximum error 11 → 16 m, no excursion, filter honest); every D1 and D22 check passes without a fix. It is recorded as a known limitation; item 3c (covariance-scaled re-acquisition) stays a possible later improvement.
   - The 22-day scorecard confirms it: median −1.0% and p95 −16% against the WP1 exit, mean NEES 1.88, no excursion with or without injected outages.
   - The scorecard's time-based lock-out metric counts natural gaps and the settling window, so D22 counts rejected good fixes instead.
   - The D1a numbers are agreed in D22, the adoption (15 s settling) in D23.
   - **Confirmed on 2013-02-23 (3 December, with the user):** p95 65.3 → 5.6 m, mean NEES 18.7 → 1.57, no excursion, at most 8 good fixes rejected in one run; all D1 and D22 checks pass. The day was used for diagnosis, so this confirms rather than tests blind (D4).
   - **22-day exit record (3 December; `wp3-exit_all`, the defaults with the D22 checks):** identical to the 15-s screen (`wp3-r1r2-15_all`) on every metric in both modes. All D1 and D22 checks pass: mean NEES 1.88, cov95 0.948, no excursion, at most 14 good fixes rejected in one run (2012-02-02). The exit (item 4) is met on the training days and on 2013-02-23. The run predates the WP5 tracking/outage columns (D24), so it is not the WP5 reference.
   - **WP3 signed off by the user (3 December; D26).**

### WP4. GPS speed and course (investigation; decision D5)

- The `track` and `speed` fields of the consumer GPS are loaded but unused ("semantics/units unverified").
- If they are Doppler-derived, a GPS velocity update would observe heading at speed, independently of position fixes.
- **Steps:**
  1. Check them against the reference (units, sign, lag, noise, correlation with the position error).
  2. Adopt a velocity update only if the measurement is informative and not just differenced positions.
- Scope note: still the consumer GPS, no new sensor.
- **Results (3 December; worklog):**
  - `speed` is in m/s and not differenced positions (likely Doppler), but it was set aside: the wheels measure speed better.
  - `track` is the course in degrees (robust σ 6.5° at 1.2–1.6 m/s, AR(1) τ ≈ 3.5 s, ~2.5° per minute of readings; lag 1.2–1.4 s, so it shares the 1.15 s position delay).
  - The course update, screened on the development set (off by default), is worse on every headline: median +9%, p95 +16%, heading NEES 1.08 → 2.19 with no gain in heading accuracy, and injected outages ~0.6 m worse.
  - **D21 (agreed):** not adopted; the code stays, off by default.

### WP5. Re-tune on full sessions

- After WP1–WP4 fix the structure, tune the remaining scalars by coordinate search on the development set. Tuning objective: accuracy, with consistency within the D1 band as a constraint (D2). **Design agreed 3 December (D24, D25; details below).**
- **Check stability:** repeat the selection on two halves of the training days. A good optimum is flat and agrees between halves.
- **Re-confirm the earlier decisions under the new model:** Earth rate on/off, vertical mode, encoder pitch coefficient, gate probabilities. The GPS rate stays at 1 Hz (D25).
- **Carried in from WP1 (worklog):**
  - the start priors (position 0.5 m, velocity 0.3 m/s), behind the short-horizon under-confidence (D12);
  - repeated wheel values: 51% of consecutive readings repeat the previous value (duplicates, or real?);
  - the INS velocity runaway on 2012-10-28 (accelerometer-bias estimate −0.38 m/s², pitch dynamics), shared with WP6.
- **Carried in from WP2 (worklog):**
  - B's weighting: A at 20 m keeps a 10% better median than B (2.62 vs 2.93 m); tune B's correlated-σ terms for accuracy inside the consistency band;
  - B's single-fix NIS is 1.42, not 2 (shared correlated error): check the gate probability;
  - the C2 diagnosis suggests dead reckoning drifts on minute time scales in GPS mode in a way the model does not contain.
- **Carried in from WP3 (worklog):**
  - `gnss.reacq_settle_s`: stays at 15 s, not tuned (D25);
  - re-acquisition of a consistent bias after a gap (2012-03-17): **skipped (D26)**, a known limitation.
- **Exit:** configuration frozen; scorecard on all 22 training days.

**WP5 design (agreed 3 December 2026; D24, D25):**

*Objective (D24; `lase.evaluation.objective`, `scripts/tuning_objective.py`, `evaluation.objective` in parameters.yaml).*
- Each run splits into two parts:
  - **tracking:** everything outside the injected outages;
  - **outage:** each injected outage plus the 30 s after it (`evaluation.scorecard.outage_after_s`), i.e. dead reckoning plus re-acquisition.
- For each part, the graph-node position error is summarised as median, mean and p90, each **relative to a reference run on the same sessions**:

  J_part = 0.4 · median/median_ref + 0.4 · mean/mean_ref + 0.2 · p90/p90_ref

  and J = 0.5 · J_track + 0.5 · J_outage. J = 1 is the reference; lower is better.
- **Adoption rule for knobs (tuning rule):** pooled J better by more than 1% **and** per-day J better on at least 75% of the sessions (6 of 8). Day-to-day noise is ~1–2%, so smaller or one-day gains keep the current value.
- **Adoption rule for structural changes aimed at specific events (targeted-fix rule, D27; `scripts/tuning_objective.py --targeted DATE ...`):** pooled J better, no session worse by more than 1% (`max_day_loss_frac`), and every target session better; the analyst also checks the target event on its own metric. Such a change leaves most sessions exactly unchanged (J = 1), so the tuning rule could never pass it. A targeted fix is judged on all 22 days when its event is not on a development day.
- **Constraints, not traded against J (D2):** the D1 bands (mean NEES ≤ 4, cov95 ≥ 0.85) and the D22 limits on the candidate's run. The no-GPS dead-reckoning band is checked on the finalists. The D2 exit check uses p95; p90 is used for selection because it is steadier.

*Protocol (D25).*
- **Screening:** the 8 development days (D3), injected-outage mode only. One run holds both parts of J, which halves the cost.
- **Packing:** several configurations per batch, so all 10 cores stay busy (~4 configurations per hour).
- **First run:** the reference, i.e. the current configuration with the current scorecard (older runs lack the tracking/outage columns).
- **Search:** one knob at a time on a log scale. Bracket ×0.5 / ×2 around the current value; step further only in the winning direction; stop when the adoption rule fails. Measured groups move together under one multiplier, so the measured values are not refitted one by one. A second pass revisits the knobs that moved.
- **Finalists:** both modes on all 22 training days, the split-half stability check (select on one half, check on the other, both ways), and the no-GPS band.

*Knobs (D25):*

| Knob | Current | Test | Runs |
|---|---|---|---|
| Earth rate | on | off | 1 |
| Vertical constraint mode | grade | level (off and body were clearly worse in R7b) | 1 |
| GPS gate probability | 0.999 | 0.99, 0.9999 | 2 |
| GPS error σ multiplier (fast / slow / white terms as measured in WP2.1) | 1.0 | bracketing | 2–4 |
| Start priors (position, velocity) | 0.5 m, 0.3 m/s | short runs (first 10 min of each session), scored on the short-horizon dead-reckoning band (D12) | 2–4 short |
| Process noise: accelerometer noise, FOG-bias random walk, accelerometer-bias random walk, gyro-bias random walk | 0.05, 1e-6, 1e-4, 1e-5 | ×0.5 / ×2 bracketing | 6–10 |
| Lateral-constraint σ, wheel σ | 0.2, 0.15 m/s | ×0.5 / ×2 | 4 |
| Encoder pitch coefficient | 0.24 m | 0.20 (measured range 0.17–0.24) | 1–2 |

- Not tuned: the GPS rate (1 Hz) and the settling time (15 s).
- **Budget:**
  - first pass, 17–24 evaluations plus the reference: one overnight batch;
  - second pass, ~5 evaluations;
  - finalists on 22 days, ~1.5 h.

*Sequence and search order (D28).*

Before the first batch:
1. **Trace the failing simulation test** (`test_clean_scenario_tracks_truth`, ≤ 1 h; WP6 item pulled forward). **Done 3 December:** a simulator/filter wheel-model mismatch, not a filter bug (worklog). The simulation runs the filter's built-in class defaults, not `parameters.yaml`, so the cause is either in code every configuration shares, which would affect WP5, or in a path we no longer use. Switching the simulation to the real configuration stays in WP6 (new thresholds).
2. **Write the WP5 driver.** Coordinate search is sequential: each stage's winner is the base of the next. The driver runs it unattended:
   - each stage's tests in parallel, packed with the other configurations;
   - applies the tuning rule and the constraints itself;
   - steps further when the edge of a bracket wins;
   - starts the next stage from the winner;
   - logs every run and decision.

   **Done 3 December:** `scripts/wp5_search.py` (stages and knobs below), on `lase.evaluation.search` (the engine) and `run_scorecards` (several configurations in one worker pool).
   - **Resume:** each run is a folder under `reports/phase3_baseline/wp5/` with its override file. A restart reuses finished runs, and a folder can never stand for a different configuration.
   - **Logs:** `decisions.md` and `search_log.json` are rewritten after every decision; `final_overrides.yaml` holds the result. Adopting it into `parameters.yaml` is the user's decision.
   - **Second pass (s6):** finer factors (GPS σ ×0.8 / ×1.25; moved knobs ×0.7 / ×1.4), one extra step at most.
   - **Start priors:** grid position 0.05–1.0 m × velocity 0.15–0.6 m/s, short runs to 120 s. Adopted if the band score (mean |ln z| of the along-track, cross-track and heading normalised errors at 10–120 s) improves by more than 0.02 and the band status does not get worse.
   - **Batches with a decision window (user request, 3 December):** `scripts/wp5_runner.py` runs the driver one batch at a time (`--max-batches 1`). After each batch the user can, within 10 minutes, continue, pause, change the number of workers or the priority, or stop. Without a decision, the next batch starts with the same settings. Decisions go into `reports/phase3_baseline/wp5/logs/control.txt` and apply at the next batch boundary. Background priority (`taskpolicy -b nice -n 10`, 5 workers) leaves the performance cores free while the laptop is in use.
   - **Tested:** 9 unit tests on a synthetic evaluator (bracketing and stepping to a known optimum, grouped multipliers, constraints, the 6-of-8-days rule, combination checks, resume without re-runs, failed runs), plus an end-to-end smoke test (2 days × 12 min).

Stages (development days, injected-outage mode; each compared with the current base):
- **Stage 0, reference:** the current configuration. In the same batch, the start priors in short runs (first 10 min of each session, no GPS), scored on the short-horizon dead-reckoning band with `scripts/dr_consistency.py` (D12). They have their own metric, so they do not wait for the other stages.
- **Stage 1, cheap single runs, in parallel:** Earth rate off; vertical mode `level`; encoder pitch coefficient 0.20 m. If more than one is adopted, their combination is verified in one more run. They go first because they are cheap and move the optimum for everything after.
- **Stage 2, GPS error σ multiplier:** bracket ×0.7 / ×1.4, step further if an edge wins. GPS dominates the tracking error.
- **Stage 3, GPS gate probability:** 0.99 / 0.9999. After stage 2, because the gate's width scales with σ.
- **Stage 4, process noise**, one knob at a time (×0.5 / ×2): accelerometer noise, FOG-bias random walk, accelerometer-bias random walk, gyro-bias random walk.
- **Stage 5, lateral-constraint σ and wheel σ** (×0.5 / ×2).
- **Stage 6, second pass on the coupled groups**, plus any knob that moved:
  - GPS σ with process noise: the balance between prediction and GPS depends on their ratio, so tuning them one after the other only walks along a ridge;
  - the dead-reckoning group: accelerometer noise, lateral-constraint σ, wheel σ.

Then the finalists: both modes on all 22 training days, the split-half stability check, and the no-GPS band (`scripts/dr_consistency.py`).

*Results (3–4 December; worklog; `reports/phase3_baseline/wp5/`):*
- **Search** (17 batches, 27 candidates): start priors 0.1 m / 0.15 m/s adopted (no-GPS band score 0.32 → 0.17); Earth rate off 13% worse (D7 confirmed); vertical mode `level`, encoder pitch 0.20 m, gate 0.99 / 0.9999, the bias random walks, lateral and wheel σ not adopted; GPS error σ ×0.7 and accelerometer noise ×5.6 adopted by the tuning rule.
- **Finalists on 22 days:** the reference passes every D1 / D22 check and the no-GPS band; the search optimum is 13–14% better in median but has 200–227 s confident-wrong excursions on 2012-01-15 and 2012-03-17 and leaves the band.
- **D29 (user):** the noise values stay physical (GPS σ as measured, accelerometer noise 0.05); the optimum is left to Phase 4. Configuration frozen.

### WP6. Remaining validation checks (development plan §7)

- **RTS smoother** on the same data (segments; stored F, Q and P). It should do at least as well as the filter, and its residuals show which states the filter estimates poorly. Optional GTSAM cross-check.
- **Stationary-period check:** no motion beyond what bias explains (shares data analysis with WP1.4).
- **Simulation re-run** of the final configuration on all scenarios. The realistic-scenario NEES should come down from 10.5.
- **Pre-existing failure, resolved 3 December (WP5 pre-step):** `test_clean_scenario_tracks_truth` had failed since 15 November. Cause: the 15 November wheel-model change (R2, commit 0ff1ba5) updated the filter (pitch-independent rolling speed) but not the simulator, which kept body-x velocity (v cos(pitch)). Fixed in the simulator, which now also simulates the encoder pitch-rate term (chassis rocking, R_w × pitch rate, 0.24 m), with a test that ties the simulator to the filter's wheel update. Still to do here: refit the realistic scenario's wheel noise (fitted to real residuals that contain the rocking term, so it now partly double-counts it); re-run the Phase 3 report's simulation numbers, which predate the fix.
- **Results (3–4 December; worklog; `reports/phase3_baseline/wp6/`):**
  - simulation on the frozen configuration: realistic-scenario NEES 10.5 → 0.69; the realistic wheel noise does not double-count the rocking term (no refit);
  - stationary periods: heading at rest honest (z RMS 0.41); position creeps ~0.3 m per minute of standstill; no zero-velocity update (D10, user);
  - RTS smoother: 8–11% more accurate than the filter and consistent; its corrections place the remaining overconfidence in the pitch / vertical channel (velocity, pitch, accelerometer biases, terrain gradient, ~2×), while position and heading are honest.

### WP7. Final evaluation and acceptance (R9, scope locked)

- Both validation days in all modes: all sensors, no GPS, injected outages, without the lateral constraint, plus the comparison methods.
- All 22 training days as full sessions (how often GPS failures occur).
- Phase 3 report rewritten, REVIEW_PHASES section 5 and the README updated, new tag **`baseline-a-v1`**, user acceptance.
- `baseline-a-pilot` stays as the record of what the pilots used.
- **Results (4 December; worklog; `reports/phase3_baseline/wp7/`):** all sensors 1.94 / 5.05 m (2013-01-10) and 2.99 / 5.57 m (2013-02-23; pilot p95 65.9 m), NEES 1.51, cov95 0.99, every D1 / D22 check passes on both days; injected outages pass too (3.5 m median 120 s into an outage); no GPS 1.6 m median on 2013-01-10 and 43 m on 2013-02-23 (FOG offset outside its prior). The WP5 optimum is worse than the baseline on these days. All 22 training days as full sessions: the WP5 finalists' `reference` run (no confident-wrong excursion; at most 14 good fixes locked out).

## 5. Order and rough cost

| WP | Depends on | Compute | Notes |
|---|---|---|---|
| WP0 | – | ~1 h (22-session scorecard) | Small code; mostly reuse of `evaluate_estimate` and `run_many` |
| WP1 | WP0 | several 1–2 h grids | Largest analysis package; ZUPT/ZARU is new code with tests (Jacobians vs autograd, simulation) |
| WP2 | WP1 | ~4–5 h: about 10 screening runs of ~15 min, finalists' outages ~45 min, 22-day confirmation ~70 min | Characterisation takes minutes. A, A2 and C exist; B (and D, if justified) are new code |
| WP3 | WP2 | ~1 h | Diagnosis plus one rule change |
| WP4 | WP0 | < 1 h | Data check first; code only if adopted |
| WP5 | WP1–WP4 | ~half a day of grids | Coordinate search |
| WP6 | WP5 | ~1–2 h | RTS memory: segment-wise |
| WP7 | WP5–WP6 | ~1 h | Report writing |

## 6. Decisions (user, 29 November 2026)

All bands are parameters in `configs/parameters.yaml` (`evaluation.acceptance`, `evaluation.dev_sessions`), so they can be adjusted.

| # | Question | Decision |
|---|---|---|
| D1 | **Acceptance bands** | **Agreed:** position NEES at graph nodes, mean ≤ 4 and 95% coverage ≥ 0.85, on training days with GPS; DR normalised RMS 0.7–1.5 at all horizons. **Open:** the GPS robustness criterion. The user is sceptical of "no accepted fix > 20 m off"; a replacement is proposed in D1a. |
| D1a | **GPS robustness criterion** (numbers agreed in D22) | Replace the absolute fix limit with two outcome-based checks: (1) **confident-wrong excursions**: time with position NEES above the 99.9% χ² bound, short and rare; (2) **lock-out**: longest run of rejected fixes that were in fact good. Accepted fixes > 20 m off are reported as a diagnostic only. Numbers set from the WP3 catalogue. |
| D2 | **When accuracy and consistency conflict** | **Agreed:** a structure change may worsen median or p95 accuracy by at most 5%; within that, consistency decides. |
| D3 | **Development set** | **Agreed:** 8 fixed training sessions (the 6 tuning-grid days, plus 2012-02-18 for the longest natural outage and 2012-10-28 for autumn), all 22 for each confirmation |
| D4 | **Validation-day hygiene** | **Agreed:** treat 2013-02-23 as seen. Diagnose on it, fix on training-day events, confirm on it. Validation days are used only at the WP3 confirmation and in WP7. |
| D5 | **New measurements in the classical filter** | **Agreed:** (a) zero-velocity and zero-yaw-rate updates at standstill, after the jitter check; (b) GPS speed/course investigated (WP4), adopted only if informative |
| D6 | **Speed work** (several configurations per batched run) | **Agreed:** not now; revisit if WP5 grids take more than a day |
| D7 | **Earth rate vs FOG drift** (30 November; worklog) | **Agreed:** keep the Earth-rate compensation (physics; also right for the MEMS gyros) and centre the FOG-bias prior on the mean drift measured on the training days, with a data-driven σ (heading NEES ≈ 1). Measured as the filter's effective drift without GPS (1 December): mean +8.5°/h, σ 7.8°/h (the raw FOG taken as yaw gives +14.3°/h, which over-corrects). Correct whether the offset is a double removal upstream or a true unit bias (indistinguishable at one latitude). New parameter: FOG-bias prior mean. |
| D8 | **WP1 structure fixes** (30 November) | **Agreed:** `heading_consider` and `position_consider` are on by default (wheel and constraint updates leave world yaw, the FOG bias and position unchanged). |
| D9 | **Wheel gate** (30 November) | **Agreed:** keep the chi-square gate, with a rejection-run limit `wheel.gate_max_reject_s`: after that long of consecutive gate failures, readings are accepted until one passes again (0 = no gate, null = classic gate). Value 0.25 s from the rejection-run statistics (1 December; worklog). |
| D10 | **Zero-velocity updates** (30 November; decided 4 December) | **Agreed:** deferred to the WP6 stationary-period check. **Decided 4 December (user):** no zero-velocity updates and no change to the standstill behaviour in Phase 3, even if the estimate drifts at stops; the stationary check is reported as it is (a known limitation, for Phase 4). |
| D11 | **WP5 tuning method** (30 November) | **Agreed:** coordinate search, guided by the scorecard's whiteness diagnostics; autocovariance least-squares not added. |
| D12 | **WP1 acceptance** (2 December) | **Agreed:** WP1 done. The slight under-confidence at 10–120 s (start priors) is tuned in WP5. |
| D13 | **WP2 candidates** (2 December) | **Agreed:** always run A (white, control), A2 (decimation), B (correlation-aware σ) and C (Gauss–Markov states). D (robust) and E (σ by satellite count) run only if the WP2.1 data justify them. |
| D14 | **Gating in candidate B** (2 December) | **Agreed:** the gate and the NIS use the single-fix covariance; the inflated R only weights the update. |
| D15 | **WP2 exit** (2 December) | **Agreed:** bulk consistency at the WP2 exit (cov95 ≥ 0.85, median NEES inside the D1 band); the mean NEES ≤ 4 at the WP3 exit. NIS on the single-fix covariance. Whiteness required only for state models. D2 accuracy against the WP1 exit. |
| D16 | **GPS reporting delay** (2 December) | **Agreed:** model the measured ~1.15 s delay in the GPS measurement for every candidate: predicted fix = antenna position − L × antenna velocity (Jacobian −L on velocity; causal). Screen A with and without it. |
| D17 | **GPS error structure** (2 December) | **Agreed:** all four candidates are still screened, each built from the measured structure. Fast GM 2.55 m / 23 s, slow GM 1.39 m / ~950 s, white ~0.1 m (with a small numerical floor). C becomes two GM processes per axis (+2 error states). B uses the two-term formula. A2 decimates at ~2τ_fast. |
| D18 | **Candidates D and E** (2 December) | **Agreed:** D (robust update) deferred to WP3: the outliers are a separate population tied to outages, low speed and fix mode 2, not a heavy-tailed core. E dropped: no satellite count in the data. |
| D19 | **WP2 structure** (2 December) | **Agreed:** adopt B (correlation-aware σ per fix, gate on the single-fix covariance) with the 1.15 s delay. The only candidate that meets the WP2 exit; C2 dropped (R7a failure reproduced), C1 kept as the accuracy reference. Next: B with injected outages, then all 22 training days. |
| D20 | **WP2 acceptance** (3 December) | **Agreed:** WP2 done. B meets the D15 exit on all 22 training days (cov95 0.95, median-normalised NEES 0.96, mean NEES 2.45; D2 holds: median +2.4%, p95 −11%). The remaining failures are WP3 events (2012-01-15, 2012-12-01, 2012-03-25); B's median lag is a WP5 tuning item. |
| D21 | **GPS course update (D5b)** (3 December) | **Agreed:** not adopted; the code stays, off by default. On the development set it is worse on every headline (median +9%, p95 +16%, injected outages ~0.6 m worse), and the heading NEES doubles (1.08 → 2.19) with no gain in heading accuracy, although its innovations look healthy. (`gnss.course_enabled: false`). |
| D22 | **D1a numbers** (3 December) | **Agreed**, on every training day: (1) confident-wrong excursions (1-Hz position NEES > 13.8): longest ≤ 60 s and ≤ 1% of the session; (2) lock-out: ≤ 30 good fixes (true error ≤ 9 m) rejected in one run without an acceptance, outside the settling window, which is reported separately; (3) accepted fixes > 20 m off: diagnostic only. B fails on 2012-01-15 and 2012-03-25. R1 + R2 passes on all 22 days. |
| D23 | **WP3 structure** (3 December) | **Agreed:** adopt R1 + R2 at 15 s (the user values robustness during outages over a 1% accuracy gain): `gnss.recovery_enabled: false` (the time-based recovery accepted a bad fix in 6 of 9 cases and never helped) and `gnss.reacq_settle_s: 15`. 22-day scorecard against the WP1 exit: median −1.0%, p95 −16% (D2 holds); NEES mean 1.88, ~2 at every GPS age; no excursion in GPS or outage mode; largest accepted fix 24.6 m (was 66.7 m). 30 s is a near-tie (GPS mode 1–2% better, outage mode p95 worse, twice the lock-out cost), so the value goes into the WP5 search (15–30 s). Then the WP3 exit: the D22 checks in the scorecard and the confirmation on 2013-02-23 with the user (D4). |
| D24 | **WP5 objective** (3 December) | **Agreed:** tracking and injected-outage errors scored separately (the outage part = each outage + 30 s), each as 0.4 median + 0.4 mean + 0.2 p90 relative to a reference run, combined 50/50. Adopt a change only if the pooled J improves by > 1% and on ≥ 75% of the sessions. D1 and D22 are constraints (D2). |
| D25 | **WP5 protocol and knobs** (3 December) | **Agreed:** screen on the 8 development days in injected-outage mode only, several configurations per batch; one knob at a time, log-scale bracketing, measured groups under one multiplier. Knobs: Earth rate, vertical mode, GPS gate probability, GPS error σ multiplier (2–4 runs), start priors (short runs, own metric), process noise, lateral-constraint and wheel σ, encoder pitch coefficient. GPS rate stays at 1 Hz, settling time at 15 s. |
| D26 | **WP3 acceptance** (3 December) | **Agreed:** WP3 done. All D1 and D22 checks pass on the 22 training days (mean NEES 1.88, cov95 0.95, no excursion, at most 14 good fixes rejected in one run) and on 2013-02-23 (p95 65.3 → 5.6 m). The consistent-bias re-acquisition (item 3c, 2012-03-17) is not pursued and is recorded as a known limitation. |
| D27 | **Targeted-fix rule** (3 December) | **Agreed:** a structural change aimed at specific events is adopted if the pooled J improves, no session worsens by more than 1%, and every target session improves, with the D1 and D22 constraints; the tuning rule (D24) stays for knobs. |
| D28 | **WP5 sequence and search order** (3 December) | **Agreed:** trace the failing simulation test, then a driver that runs the coordinate search unattended. Stages: reference (+ start priors, short runs) → Earth rate, vertical mode, encoder pitch → GPS σ multiplier → GPS gate → process noise → lateral-constraint and wheel σ → second pass on the coupled groups (GPS σ with process noise; the dead-reckoning group). |
| D29 | **WP5 result: honest noise values** (4 December) | **Agreed:** the Phase 3 baseline keeps the measured GPS error model (WP2.1, multiplier 1.0) and the accelerometer noise density 0.05, even though the search's optimum (GPS sigma x0.7, accelerometer noise x5.6 = 0.28) is ~15% more accurate on the development days: the noise values are not tuned for accuracy, and the learned part of the project (Phase 4) is to learn this. The sensor's own accelerometer white noise (2-5e-4 m/s^2/sqrt(Hz) at rest) is far below 0.05, but the process noise also covers unmodelled motion (Segway balancing, 50 Hz sampling); x0.5 already failed the lock-out check. Start priors 0.1 m / 0.15 m/s (chosen on the no-GPS consistency band) adopted. Frozen configuration = `configs/parameters.yaml` (the WP5 `reference` finalist). |
| D30 | **Phase 3 acceptance** (4 December) | **Agreed:** Phase 3 is complete and closed; Baseline A (`baseline-a-v1`, `configs/parameters.yaml`) is the trusted reference for Phases 4–5. The judgment calls of the final runs were accepted as made (WP5 optimum shown in the validation pass as a Phase 4 reference; 6 frozen-reference stops left out of the stationary summary; the validation-day no-GPS band reported as is; per-node arrays kept out of git). Phase 4 pilot re-based on `baseline-a-v1`; evaluation rule for learned changes agreed (PHASE_4_TRAINING.md section 1b). |
