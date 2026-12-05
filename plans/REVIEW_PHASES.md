# Review: Phases 1, 2 and 3

*Prepared 15 November 2026 (overnight, autonomous; Phase 3 finished at the user's later request). Everything below was decided by the agent and is open to change. Items marked **[needs you]** are decisions only you should make. Agreed review order: Phases 1–2 first (sections 2–4), then Phase 3 (section 5).*

## 1. Where things are

| What | Where |
|---|---|
| Phase 1 plan, log, report | [PHASE_1_DATA_FOUNDATION.md](./PHASE_1_DATA_FOUNDATION.md), [PHASE_1_WORKLOG.md](./PHASE_1_WORKLOG.md), [reports/phase1_audit/README.md](../reports/phase1_audit/README.md) |
| Phase 2 plan, log, report | [PHASE_2_SIM_EVAL.md](./PHASE_2_SIM_EVAL.md), [PHASE_2_WORKLOG.md](./PHASE_2_WORKLOG.md), [reports/phase2_eval/README.md](../reports/phase2_eval/README.md) |
| Phase 3 plan, log, report | [PHASE_3_BASELINE.md](./PHASE_3_BASELINE.md), [PHASE_3_COMPLETION.md](./PHASE_3_COMPLETION.md), [PHASE_3_WORKLOG.md](./PHASE_3_WORKLOG.md), [reports/phase3_baseline/README.md](../reports/phase3_baseline/README.md) |
| Code | `src/lase/data` (Phase 1), `src/lase/sim` and `src/lase/evaluation` (Phase 2), `src/lase/filter` (Phase 3) |
| Tests | 156 unit tests (CI) and 34 validation tests (`uv run pytest tests/validation`), all passing (4 December 2026) |

## 2. Phase 1: data foundation (complete)

**Built:**
- All 27 NCLT sessions downloaded and checksummed into `local_data/` (36.3 h; 5.5 GB raw + 6.9 GB extracted).
- Loaders that flag bad rows instead of dropping them.
- A sourced calibration config.
- GPS → local frame conversion.
- The reference trajectory (dense poses + graph nodes).
- Role-separated data access and a causal event stream.
- An all-session audit and cross-sensor validation (V1–V5, all pass).

**Key decisions:**
1. **Frame origin:** the dataset paper's fixed origin and linearised conversion (Sec. 3, Table 3), which *define* the reference frame. (The official GPS reader re-centres per file; my first assumption, that it held the anchor, was wrong.)
2. **Mounting:** from paper Table 4. IMU and FOG are aligned with the body; lever arms are published.
3. **FOG sign:** NED yaw = −1 × released FOG angle. Measured in all 27 sessions (scale −0.988…−1.000).
4. **Wheel geometry:** physical track width 0.560 m (estimated). The wheel speed scale is 1.054 (training median) and **drifts from 1.044 to 1.085 over the year**.
5. **Truncated releases** (2012-04-29, 2012-06-15) stay in training; nodes past the released ground truth are masked.
6. **Parquet cache deferred:** a session parses in ~0.1 s.

**Findings that matter later:**
- **GPS has extreme outliers flagged as valid:** 1.4% of samples are over 100 m off, 0.4% over 1 km. This makes robust gating mandatory.
- **IMU and FOG timing agree with the reference to ~2 ms.**
- **The Segway self-balances:** wheels jitter at rest, and pitch reaches ±20°.
- **The reference is odometry-interpolated** between graph nodes about 5 m / 3.6 s apart.

## 3. Phase 2: simulator and evaluation harness (complete + hardened)

**Simulator:**
- Real reference trajectories → smooth truth → sensors at the real timestamps, with known injected errors.
- Same output types as real data.
- Six scenarios: `clean`, `biased`, `nominal`, `slip`, `gps_degraded` and **`realistic`** (fitted to the training days).
- Validated:
  - second-order strapdown convergence;
  - the Phase 1 checks recover the injected values;
  - noise statistics match;
  - checked on 3 sessions.

**Harness:**
- `NavEstimate` with causal association.
- Graph-node and dense metrics, RPE.
- Injected and natural GPS-outage curves, NEES/NIS.
- Plots and a single `evaluate_estimate` entry point.
- Matches `evo` exactly.
- Baselines: raw GPS, NCLT odometry, GPS-hold and oracle-anchored odometry.

**Key decisions:**
1. Simulated sensors use the real timestamps, and real GPS gaps are kept.
2. Causal association: the latest estimate at or before each reference time (≤ 200 ms old).
3. Injected outages of 30/60/120 s, placed only where GPS was healthy, with seeded positions.
4. Medians and p95 are reported alongside RMSE, because GPS outliers dominate RMSE.
5. The `realistic` scenario's truth-trajectory smoothing is a **trade-off**: position/roll/pitch at 1 Hz, yaw at 5 Hz. It matches the real accelerometer and yaw content but loses real roll dynamics.

**Reference points for Phase 3** (all sessions):

| Situation | Number |
|---|---|
| Raw GPS, median / p95 | ~3.7–4.5 m / 15–43 m |
| NCLT odometry without GPS (whole session), RMSE | 54–111 m |
| Injected outages, oracle-anchored wheels + FOG, median | 1.0 m at 60 s, 2.0 m at 120 s |
| Natural outages (84; median 122 s, max 837 s), oracle-anchored odometry, median | 2.6 m at 120 s, 4.6 m at 300 s |
| Holding the last GPS fix at the start of a natural outage | already 46 m off: last fixes before going indoors are corrupted |

## 4. Decisions on Phases 1–2 (all resolved in the review; details in 4a)

| # | Question | Outcome |
|---|---|---|
| 1 | Wheel speed scale | **Decided:** estimate it as a slow state in the baseline. Initialise from the previous session's final estimate by date; the first session starts at 1.0 (implemented in Phase 3). |
| 2 | Validation volume | **Decided:** keep the agreed 22/2/3 split |
| 3 | Headline metric | **Decided:** position RMSE at graph nodes as the headline, always with median and p95 alongside |
| 4 | Simulator trajectory trade-off | **Decided:** reproduce the real accelerations (position/roll/pitch 1 Hz, yaw 5 Hz). The simulator is mainly a sanity-check and testing tool. |
| 5 | Outage test design | **Decided:** report both injected (30/60/120 s) and natural outages; no extra injected durations |
| 6 | Separate noise for GPS mode-2 fixes | Answered by data: not needed |

## 4a. Decisions from the review discussion

### Phase 1 (15 November 2026)

| # | Topic | User decision / outcome |
|---|---|---|
| 1 | Wheel speed scale | **Estimate it as a slow state** in the baseline (Phase 3). Initialise each session from the **final estimate of the previous session by date**; the first session (2012-01-08) starts at 1.0. To settle in Phase 3: initial uncertainty (larger for the first session, growing with time since the last run), a stored per-date chain usable by Phase 4, and diagnosis of why the prototype's wheel-scale state drifted to 1.08–1.14. |
| 2 | Validation volume | **Keep the agreed 22/2/3 split.** |
| 3 | Headline metric | Decided in the Phase 2 discussion (below). |
| – | GPS gating | Robust gating agreed. |
| – | Reference trust | Clarified: graph nodes (~5 m apart) come from multi-session LiDAR scan matching + RTK + odometry (mostly independent of our sensors; ~8 cm σ). Dense poses between nodes are interpolated with NCLT's wheel+FOG odometry (our sensor family). Primary scoring stays at graph nodes; dense-reference metrics (short-window drift, velocity) are treated as indicative. Node-anchored drift (RPE) approved and implemented in the Phase 3 review. |

**Phase 1: accepted by the user as complete (15 November 2026).**

### Phase 2 (15 November 2026)

| # | Topic | User decision / outcome |
|---|---|---|
| 3 | Headline metric | **Position RMSE at graph nodes is the headline, always reported with median and p95** (GPS outliers dominate RMSE) |
| 4 | Simulator trajectory trade-off | **Reproduce the real accelerations** (`realistic`: position/roll/pitch 1 Hz, yaw 5 Hz; roll dynamics are under-represented). The simulator is mainly a sanity-check and testing tool, not a claim of full realism. |
| 5 | Outage test design | **Report both** injected (30/60/120 s) and natural outages |

**Phase 2: accepted by the user as complete (15 November 2026).**

### Phase 3 review (15 November 2026, in progress)

| # | Topic | User decision / outcome |
|---|---|---|
| 7 | Non-holonomic constraint | **In baseline A.** Implemented lateral-only, because the vertical part is wrong under pitch; vertical is optional and off. Its noise is a learned constant in B and a learned trust multiplier in C (`nhc_var_mult`). Lateral skids are handled like forward slip. |
| 8 | Wheel scale | Test the chained slow state (previous session's estimate; first 1.0) against fixed 1.054 on the corrected wheel model; if it doesn't beat fixed, adjust it (slower, minimal updates) until it does |
| 9 | GPS re-acquisition | Require several mutually consistent fixes after an outage; the count and consistency threshold are parameters |
| 10 | Overconfidence | Proposed: GPS error states for the time-correlated GPS error; a realistic FOG bias random walk; context-dependent effects left to learning |
| 11 | FOG drift | Investigate (done so far: confirmed in the FOG via GPS course; bias −23…+37°/h, varying within sessions) |
| 12 | Compute | Batching/compilation, noted for Phase 4 planning |
| – | Parameters | **Every decided value is a named, commented parameter** in `configs/parameters.yaml` (user request; done, R0) |
| – | Wheel/pitch model | Encoder measures wheel rotation relative to the chassis: `w_enc = V/R + w_body_pitch`, so reported speed = `s·V + R_w·q_gyro_y` (data: coefficient 0.17–0.24 m ≈ wheel radius) |
| – | Earth rate | **Compensate it** with the physically correct sign (~10.1°/h on the local vertical); per-session FOG/gyro offsets left to the bias states and later the network. The earlier "data argues against it" conclusion was confounded by the too-tight FOG-bias prior. An "off" control is included in R7. |
| – | Lateral skid | Agreed: handled like forward slip (variance inflation, rejection, suspected-skid diagnostic) in the learned stages; baseline A gates only. |
| – | Reference roll limitation | Documented (scope §4.3, FOG investigation report); no action. |
| – | Graph-node-only drift | **Yes (user decision):** drift (relative pose error) is computed between graph nodes, LiDAR/RTK-anchored, as the primary metric; the dense-reference version is kept as a sensitivity check. Implemented. |

Revision steps R0–R7 are tracked in [PHASE_3_WORKLOG.md](./PHASE_3_WORKLOG.md).

## 5. Phase 3: the classical ESKF (complete and accepted, 4 December 2026)

The November pilot (tag `baseline-a-pilot`) was accurate-ish but overconfident (position NEES 46 / 263 on the validation days) and failed GPS re-acquisition on 2013-02-23 (p95 66 m). The completion plan ([PHASE_3_COMPLETION.md](./PHASE_3_COMPLETION.md), WP0–WP7, decisions D1–D29) rebuilt the noise model structure first and tuned last. Full report: [reports/phase3_baseline/README.md](../reports/phase3_baseline/README.md).

**Headline (Baseline A, tag `baseline-a-v1`, frozen `configs/parameters.yaml`):**
- 22 training days, all sensors: median / p95 2.78 / 6.22 m (pilot 3.09 / 7.71), position NEES 1.92 (pilot 49), 95% coverage 0.945 (pilot 0.14), heading NEES 1.30 (pilot 25), no confident-wrong excursion; the no-GPS band holds at every horizon from 10 to 600 s.
- Validation days, all sensors: 1.94 / 5.05 m on 2013-01-10 and 2.99 / 5.57 m on 2013-02-23 (pilot 3.98 / 6.32 and 4.30 / 65.9); every D1 / D22 check passes; 3.5 m median error 120 s into an injected outage (pilot 6.1 m).
- Without GPS: 1.6 m median on 2013-01-10; 43 m on 2013-02-23 (pilot 136 m), from a FOG offset outside its prior that only GPS observes.

**The earlier questions 7–12 are resolved:**
- 7, the lateral constraint: in A. Without it the validation days fail every check.
- 9, GPS re-acquisition: no time-based recovery and a 15 s settling time (WP3, D23).
- 10, overconfidence: the measured GPS error model with correlation-aware σ (WP2, D19), plus the dead-reckoning structure fixes (WP1, D8).
- 11, FOG drift: the bias prior is centred on the measured drift (D7). Without GPS it remains a sensor limitation.
- 12, compute: goes into Phase 4 planning.

**Decided on 4 December:**
- **D29:** the noise values stay physical. The WP5 accuracy optimum (−14% median on training days) is left to the learned part. It also failed the excursion check on two training days and was worse on the validation days.
- **D10:** no zero-velocity updates.

**For you:**
1. ~~Accept Phase 3~~ **Accepted (4 December 2026):** Baseline A (`baseline-a-v1`) is the reference for Phases 4–5.
2. **Phase 4 planning.** The report's section 5 lists the targets the learned part should address. The main one is the Segway's pitch dynamics: the filter is ~2× overconfident in velocity, pitch and accelerometer biases (RTS check), and a constant noise inflation that covers this buys ~14% on training days but breaks consistency on bad-GPS days.

## 5a. Phases 4, 5 and 7: one-day betas and the final comparison (5 December 2026)

- **Phase 4 beta (method B), accepted.** 10 noise constants were learned with objective v2.
  - It passes the rule on 22 days (J 0.934 / 0.937) and stays in the no-GPS band.
  - On the validation days it passes every check, with accuracy about A's.
  - The pitch block becomes honest by the RTS check.

  Report: [reports/phase4_beta/README.md](../reports/phase4_beta/README.md).
- **Phase 5 beta (method C), not accepted.** It is a context GRU on top of B.
  - It passes the rule on the training days against A and B.
  - It misses the no-GPS band by 0.0004, and the validation days show no gain.

  Report: [reports/phase5_beta/README.md](../reports/phase5_beta/README.md).
- **Phase 6:** skipped (user decision).
- **Phase 7, final comparison.** A, B and C ran once on the test days.
  - All pass every check, and accuracy is tied.
  - Learned gains don't transfer to held-out days.

  Report: [reports/phase7_final/README.md](../reports/phase7_final/README.md). Sprint log: [FINAL_SPRINT.md](./FINAL_SPRINT.md).

## 6. Suggested order for the discussion

1. ~~Phases 1–2: questions 1–5 and the two reports' headline tables.~~ Done; both accepted (section 4a).
2. ~~Phase 3: questions 7, 9–12.~~ Resolved in the completion work (section 5).
3. ~~Phase 3 acceptance~~ (accepted 4 December 2026), then plan Phase 4 together: [PHASE_4_TRAINING.md](./PHASE_4_TRAINING.md) section 1b.
