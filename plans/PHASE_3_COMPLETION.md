# Phase 3 Completion Plan: the Best Classical ESKF

*Drafted 29 November 2026, after a review of the rushed 14–15 November work. Extends [PHASE_3_BASELINE.md](./PHASE_3_BASELINE.md) (original plan, items 1–8 done) and replaces its items 9–10 (R8, R9) with the work packages below. Decisions and progress go in the [worklog](./PHASE_3_WORKLOG.md). **Status: agreed (29 November 2026); D1a open; starting WP0.***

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

   **Exit check (1 December; worklog):** GPS-free from 300 s on, all normalised errors inside the D1 band (600 s: 0.87 / 0.99, position NEES 1.85, errors 4.2 / 3.7 m); heading honest at every horizon (NEES 0.67–1.58). Short horizons (10–120 s) slightly under-confident (0.44–0.69), set by the start priors: on the safe side, moved to WP5. GPS mode: median 2.86 m, p95 8.35 m, heading 1.64° (D2 holds); NEES 37, which is WP2's problem. **WP1 done**, pending the user's acceptance of the short-horizon note.
6. **Exit:**
   - normalised along/cross-track RMS within the agreed band (D1) and heading NEES ≈ 1 at every horizon from 10 to 600 s;
   - DR accuracy no worse than the baseline;
   - no-GPS heading on the development set clearly better, if WP1.4 is adopted.

### WP2. GPS error model (R8 step 2)

1. **Characterise the GPS error** against the reference on training days:
   - white and correlated parts (Phase 2 fit: 1.44 m white, plus 2.53 m with τ = 55 s);
   - tails and outliers;
   - dependence on fix mode, speed and time since an outage;
   - per-session variability.
2. **Compare structures on full replays, now on top of honest DR:**
   - (a) inflated white σ (current);
   - (b) correlation-aware σ per fix, `σ² = σ_w² + σ_c²(1+ρ)/(1−ρ)` with ρ = exp(−Δt/τ) (user proposal);
   - (c) Gauss–Markov error states (retest R7a, whose failure was blamed on overconfident DR);
   - (d) a heavy-tailed robust update (Student-t / Huber, via iterated reweighting) for the outliers, combinable with (a)–(c).
3. **Exit:**
   - position NEES at graph nodes within the D1 band;
   - GPS NIS ≈ 2, with innovation autocorrelation clearly reduced;
   - accuracy (median, p95) no worse than the WP0 reference.

### WP3. GPS failures and re-acquisition (open problem 1)

1. **Catalogue GPS failure events on all 22 training days:** gross offsets, the first fixes after outages, accepted fixes more than 20 m off, long rejection runs (R9 asks for this anyway).
2. **Diagnose why R3 did not fix 2013-02-23**, using traces of innovations, gate, covariance and re-acquisition state. This is diagnosis only; no tuning on that day.
3. **Candidates, developed on the training-day events:**
   - a check of GPS displacement against DR displacement across the gap;
   - the robust update from WP2;
   - re-acquisition thresholds rescaled now that the covariance is honest (gates only mean something when P is right).
4. **Exit:** the GPS robustness criterion (D1a) is met on training days, then confirmed on 2013-02-23.

### WP4. GPS speed and course (investigation; decision D5)

- The `track` and `speed` fields of the consumer GPS are loaded but unused ("semantics/units unverified").
- If they are Doppler-derived, a GPS velocity update would observe heading at speed, independently of position fixes.
- **Steps:**
  1. Check them against the reference (units, sign, lag, noise, correlation with the position error).
  2. Adopt a velocity update only if the measurement is informative and not just differenced positions.
- Scope note: still the consumer GPS, no new sensor.

### WP5. Re-tune on full sessions

- After WP1–WP4 fix the structure, tune the remaining scalars by coordinate search on the development set. Tuning objective: accuracy, with consistency within the D1 band as a constraint (D2).
- **Check stability:** repeat the selection on two halves of the training days. A good optimum is flat and agrees between halves.
- **Re-confirm the earlier decisions under the new model:** Earth rate on/off, vertical mode, encoder pitch coefficient, GPS rate, gate probabilities.
- **Exit:** configuration frozen; scorecard on all 22 training days.

### WP6. Remaining validation checks (development plan §7)

- **RTS smoother** on the same data (segments; stored F, Q and P). It should do at least as well as the filter, and its residuals show which states the filter estimates poorly. Optional GTSAM cross-check.
- **Stationary-period check:** no motion beyond what bias explains (shares data analysis with WP1.4).
- **Simulation re-run** of the final configuration on all scenarios. The realistic-scenario NEES should come down from 10.5.

### WP7. Final evaluation and acceptance (R9, scope locked)

- Both validation days in all modes: all sensors, no GPS, injected outages, without the lateral constraint, plus the comparison methods.
- All 22 training days as full sessions (how often GPS failures occur).
- Phase 3 report rewritten, REVIEW_PHASES section 5 and the README updated, new tag **`baseline-a-v1`**, user acceptance.
- `baseline-a-pilot` stays as the record of what the pilots used.

## 5. Order and rough cost

| WP | Depends on | Compute | Notes |
|---|---|---|---|
| WP0 | – | ~1 h (22-session scorecard) | Small code; mostly reuse of `evaluate_estimate` and `run_many` |
| WP1 | WP0 | several 1–2 h grids | Largest analysis package; ZUPT/ZARU is new code with tests (Jacobians vs autograd, simulation) |
| WP2 | WP1 | several 1–2 h grids | Structures (a) and (c) exist; (b) and (d) are new code |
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
| D1a | **GPS robustness criterion** (open) | Replace the absolute fix limit with two outcome-based checks: (1) **confident-wrong excursions**: time with position NEES above the 99.9% χ² bound, short and rare; (2) **lock-out**: longest run of rejected fixes that were in fact good. Accepted fixes > 20 m off are reported as a diagnostic only. Numbers set from the WP3 catalogue. |
| D2 | **When accuracy and consistency conflict** | **Agreed:** a structure change may worsen median or p95 accuracy by at most 5%; within that, consistency decides. |
| D3 | **Development set** | **Agreed:** 8 fixed training sessions (the 6 tuning-grid days, plus 2012-02-18 for the longest natural outage and 2012-10-28 for autumn), all 22 for each confirmation |
| D4 | **Validation-day hygiene** | **Agreed:** treat 2013-02-23 as seen. Diagnose on it, fix on training-day events, confirm on it. Validation days are used only at the WP3 confirmation and in WP7. |
| D5 | **New measurements in the classical filter** | **Agreed:** (a) zero-velocity and zero-yaw-rate updates at standstill, after the jitter check; (b) GPS speed/course investigated (WP4), adopted only if informative |
| D6 | **Speed work** (several configurations per batched run) | **Agreed:** not now; revisit if WP5 grids take more than a day |
| D7 | **Earth rate vs FOG drift** (30 November; worklog) | **Agreed:** keep the Earth-rate compensation (physics; also right for the MEMS gyros) and centre the FOG-bias prior on the mean drift measured on the training days, with a data-driven σ (heading NEES ≈ 1). Measured as the filter's effective drift without GPS (1 December): mean +8.5°/h, σ 7.8°/h (the raw FOG taken as yaw gives +14.3°/h, which over-corrects). Correct whether the offset is a double removal upstream or a true unit bias (indistinguishable at one latitude). New parameter: FOG-bias prior mean. |
| D8 | **WP1 structure fixes** (30 November) | **Agreed:** `heading_consider` and `position_consider` are on by default (wheel and constraint updates leave world yaw, the FOG bias and position unchanged). |
| D9 | **Wheel gate** (30 November) | **Agreed:** keep the chi-square gate, with a rejection-run limit `wheel.gate_max_reject_s`: after that long of consecutive gate failures, readings are accepted until one passes again (0 = no gate, null = classic gate). Value 0.25 s from the rejection-run statistics (1 December; worklog). |
| D10 | **Zero-velocity updates** (30 November) | **Agreed:** deferred; the WP6 stationary-period check decides whether they are needed. |
| D11 | **WP5 tuning method** (30 November) | **Agreed:** coordinate search, guided by the scorecard's whiteness diagnostics; autocovariance least-squares not added. |
