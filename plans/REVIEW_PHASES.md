# Review: Phases 1, 2 and 3

*Prepared 15 November 2026 (overnight, autonomous; Phase 3 finished at the user's later request). Everything below was decided by the agent and is open to change. Items marked **[needs you]** are decisions only you should make. Agreed review order: Phases 1–2 first (sections 2–4), then Phase 3 (section 5).*

## 1. Where things are

| What | Where |
|---|---|
| Phase 1 plan, log, report | [PHASE_1_DATA_FOUNDATION.md](./PHASE_1_DATA_FOUNDATION.md), [PHASE_1_WORKLOG.md](./PHASE_1_WORKLOG.md), [reports/phase1_audit/README.md](../reports/phase1_audit/README.md) |
| Phase 2 plan, log, report | [PHASE_2_SIM_EVAL.md](./PHASE_2_SIM_EVAL.md), [PHASE_2_WORKLOG.md](./PHASE_2_WORKLOG.md), [reports/phase2_eval/README.md](../reports/phase2_eval/README.md) |
| Phase 3 plan, log, report | [PHASE_3_BASELINE.md](./PHASE_3_BASELINE.md), [PHASE_3_WORKLOG.md](./PHASE_3_WORKLOG.md), [reports/phase3_baseline/README.md](../reports/phase3_baseline/README.md) |
| Code | `src/lase/data` (Phase 1), `src/lase/sim` and `src/lase/evaluation` (Phase 2), `src/lase/filter` (Phase 3) |
| Tests | 83 unit tests (CI) and 31 validation tests (`uv run pytest tests/validation`), all passing |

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

## 5. Phase 3: analytical baseline (complete; under review)

**What exists:**
- An error-state Kalman filter in PyTorch, verified against independent references:
  - the strapdown integrator (1e-9);
  - autograd Jacobians (1e-8 / 1e-10);
  - batch least squares (1e-10);
  - Monte Carlo covariance;
  - simulation consistency (NEES 2.4 with a matched noise model).
- Tuned on training days only (25 configurations, 156 runs) and scored on the validation days.
- Full report: [reports/phase3_baseline/README.md](../reports/phase3_baseline/README.md).

**Headline (validation days, all sensors; frozen pilot baseline, tag `baseline-a-pilot`):**
- position median 4.0–4.3 m, heading 1.4° / 2.2°, velocity 0.14–0.17 m/s;
- p95 6.3 m on 2013-01-10, but **66 m on 2013-02-23** (a GPS re-acquisition failure, open problem 1);
- position NEES 46 / 263 (2 dof, ideal 2): still overconfident (R8 pending);
- during injected outages, median error grows from 4.0 m to 6.1 m over 120 s, less than NCLT's own wheel+FOG odometry started from a perfect pose (4.4 m).

*The baseline before the review revisions had a 4.7–5.3 m median; those numbers are in the git history.*

**Important things that changed while building it** (details in the report, section 4):
1. **Updates applied at their exact timestamps.** Without this, the 0.71 m lever arm on a pitching Segway caused 50° heading drift.
2. **Two FOG handling bugs found and fixed** (telescoping, extrapolation across 0.1 ms gaps).
3. **FOG noise taken from the datasheet.**
4. **Earth-rate compensation:** first off (the data appeared already compensated), then **on** by user decision once the too-tight FOG-bias prior was found to confound that test (section 4a).

**Decisions needed from you:**

| # | Question | Evidence | My recommendation |
|---|---|---|---|
| 7 | **[needs you] Soft non-holonomic constraint in baseline A.** The scope has the lateral no-slip constraint as stage 3 and starts the baseline without it. | Without it: p95 210–240 m, drift ~85 m per 60 s, one training session diverged to km. With it: p95 8.5 m (most days), drift 2–3 m per 60 s. | Include it in A (analytically, fixed sigma), and keep stage 3 as *learned trust* in it |
| 8 | Wheel scale: **decided in the Phase 1 review** (slow state, chained initialisation from the previous session; first session 1.0) | The prototype state (init 1.054, prior 0.02) drifted to 1.08–1.14 and doubled errors | Implement the chained initialisation, then diagnose the drift (what error it absorbs) before relying on it |
| 9 | GPS re-acquisition after outages (open problem 1) | 2013-02-23: 64 m jump, then ~6 min rejecting good GPS | Require several mutually consistent fixes after an outage before accepting; consider robust GPS updates |
| 10 | Correlated GPS error / overconfidence (NEES ≫ 2) | 1 Hz + 5 m helps accuracy but not consistency | Leave to the learned GPS multipliers (Phase 5), or add a 2-state GPS error model to A. Discuss. |
| 11 | Unexplained FOG drift (+2–4° per 10 min; 27° on 2013-02-23) | Not Earth rate (wrong sign); wider bias prior hurt | Investigate together (FOG documentation, pitch geometry, reference) before Phase 4 |
| 12 | Compute for Phase 4 | ~2 ms per IMU step per process, ~3–4 min per session | Batch many chunks (B > 1) and/or `torch.compile`; measure in Phase 4 planning |

## 6. Suggested order for the discussion

1. ~~Phases 1–2: questions 1–5 and the two reports' headline tables.~~ Done; both accepted (section 4a).
2. Phase 3: questions 7, 9–12 (8 decided), using the Phase 3 report.
3. Then plan Phase 4 together (not started).
