# Future work and publication prospects

*6 December 2026. Where the project stands, what a reviewer would challenge, and the work that would turn it into a paper.*

## 1. Where the project stands

Three estimators, all evaluated once on the three locked test days (2012-11-04, 2012-11-16, 2013-04-05), starting from the reference pose. Position RMSE is horizontal, scored at SLAM graph nodes, and averaged over the three days. [Results](../reports/phase7_final/README.md)

| Method | What is learned | GPS on | 9 injected GPS cuts per drive |
|---|---|---|---|
| A: error-state Kalman filter (23 states) | nothing; hand-tuned | 2.79 m | 3.03 m |
| B: A with learned noise constants | 10 constants, trained through the filter | 2.78 m | 2.97 m |
| C: B with a GRU context network | per-step trust multipliers (4,965 parameters) | 2.76 m | 3.00 m |

- **Learning the constants helps on new days:** B beats A on 8 held-out days (J 0.943 with GPS on and 0.946 with GPS cuts, better on 7 of 8). On the test days the gain is smaller and not significant. [Held-out days](../reports/phase5_v2/README.md)
- **Learned context does not transfer:** C fits its training days (J 0.971 vs B) but ties B on new days (test J 0.998 / 1.006).
- **Uncertainty is conservative:** position NEES 0.93–1.17 against an ideal of 2. About 99.6% of nodes fall inside the 95% ellipses. [Review](../reports/NCLT_REVIEW.md)

## 2. Why this may be publishable

1. **Same test days as the main published results.** The split is Song et al.'s ([split](../configs/data/split.yaml)). Their best learned filter averages 9.37 m and their EKF 13.33 m on those three days, against 2.79 m for A. [Literature](../reports/phase7_final/LITERATURE_GAP.md)
2. **Generalisation across days.** Most learned-filter results on NCLT train and test on parts of the same drive. FlowEKF's own numbers show the gap that hides: 1.61 m on the same day, 19.69 m when moving to another day.
3. **Protocol.** A pre-registered success rule, a checkpoint chosen on validation days, test days run once, and negative results reported as they came.
4. **The only matched-sensor study is far behind.** Wang et al. (*Measurement* 291, 123023, 2026) list IMU/FOG, wheels and consumer GPS, but their motion models take heading and yaw rate from the IMU.
   - **Their best:** 74.9 m RMS on one drive, which they don't name. Its length and two GPS gaps identify it as 2012-08-04.
   - **Their baselines:** EKF and ESKF score 108.3 m, the same as raw GPS (108.4 m).
   - **A on that drive, same scoring window:** 2.80 m. That drive was one of A's tuning days; A's held-out test mean is a similar 2.79 m.

## 3. What a reviewer will challenge, and the fix

| Challenge | Fix | Status |
|---|---|---|
| **Novelty.** A well-built classical filter plus small learned gains is not a new method. | Choose a framing (section 4). | open |
| **Sensor confound.** A uses the fibre-optic gyro (FOG); Song et al. use the IMU's built-in heading output, off by 10.7–12.4° RMS. | Matched-input benchmark: A on Song's exact inputs; A retuned without the FOG; Song's public code re-run on the same days. | open; probe in section 5 |
| **Known bug.** The heading row of the output Jacobian is wrong; it affects heading and velocity covariance and the loss B and C were trained on. | Fix it, check all five rows by finite differences at tilted poses, retrain B and C on training and validation days only. | open ([review](../reports/NCLT_REVIEW.md#L23)) |
| **Statistical power.** Three test days; A, B and C tie. | Report per-day results; add leave-days-out resampling on the 24 non-test days. | partly done (8 held-out days) |
| **Shared information with the reference.** The SLAM ground truth includes wheel/FOG/IMU odometry links. | Check against quality-screened RTK GPS; report coverage by GPS age and reference quality. | open |
| **Claim wording.** Calibration and literature claims need narrowing. | Use the 2D NEES ideal of 2 (LITERATURE_GAP.md says 1); state the sensor differences next to every literature comparison. | open |

## 4. Two paper framings

**A. Benchmark paper (closest to done).** Under honest cross-day evaluation on Song et al.'s split:
- careful engineering (FOG bias states, GPS delay modelling, outlier gating) beats the published filters by 3.4–3.9× (learned) and 4.8× (classical EKF);
- learning noise constants through the filter adds about 5% on new days;
- learned per-step context adds nothing on new days.

The matched-input benchmark (section 3) is what makes this paper. Candidate venues: IEEE Signal Processing Letters (where Song et al. published), IEEE Sensors Journal, *Measurement*.

**B. Method paper (more work, more impact): learning without the FOG.** Most robots carry no FOG, and the literature's sensor set has none. The idea:
- train with the FOG as a teacher, test without it;
- its yaw increments (about 94.5 Hz) give a dense, near-perfect heading-rate label, while reference nodes come only every 4–5 s;
- learn a correction for the MEMS gyro, or its bias, under that supervision ("learning using privileged information").

Check FoGNet (Zhao et al., IEEE IV 2020) first for overlap. Candidate venue if it works: IEEE RA-L.

## 5. What dropping the FOG would cost: first probe

GPS-free wheel dead reckoning on the 22 training days (1,729 windows of up to 10 minutes). Each window starts at the reference pose. Each gyro's bias, and the wheel scale, are fitted on the preceding 5 minutes, as a GPS-aided filter would have learned them. Medians, with p90 in brackets. [Script](../scripts/nofog_dr_probe.py)

| GPS off for | FOG | MEMS gyro | MEMS penalty | Wheels + true heading |
|---|---|---|---|---|
| 30 s | 0.41 m (0.99) | 0.43 m (1.03) | +5% | 0.27 m |
| 60 s | 0.78 m (1.99) | 0.84 m (2.12) | +8% | 0.41 m |
| 2 min | 1.47 m (3.84) | 1.71 m (4.60) | +16% | 0.65 m |
| 5 min | 3.37 m (9.45) | 4.73 m (13.30) | +40% | 1.10 m |
| 10 min | 6.83 m (20.05) | 11.10 m (31.91) | +63% | 1.51 m |

Median heading error at 10 min: FOG 2.8°, MEMS 4.9°.

**Expectation (an estimate, not a measurement):** a properly retuned no-FOG filter A would score about 2.9–3.1 m with GPS on and 3.2–3.5 m with GPS cuts. Most of the loss would come from the real indoor GPS gaps of 4–12 minutes.

**Caveats:**
- The untuned dropout (A with `use_fog: false`) reached 985 m. Gating, bias states and start-up need re-engineering.
- The bias here is fitted against the reference heading. A GPS-aided filter learns it more slowly, and the MEMS bias wanders more than the FOG's.
- The dataset says the IMU file values "use the Microstrain's internal filter". The gyro rates may already be partly corrected.
- The reference heading has a floor of about 0.8°, which compresses the differences at short horizons.

**Implication:** the FOG is not the main source of the gap to Song et al. Integrating the MEMS gyro with a learned bias stays under 5° of heading error for 10 minutes, which is better than the IMU's built-in heading output.

## 6. Further directions

- **Gyro bias at standstill:** zero-angular-rate updates at start-up and at stops (stops are already detected: [standstill_stops.csv](../reports/phase3_baseline/standstill_stops.csv)). This is likely essential without the FOG.
- **Gap-stratified evaluation:** report errors separately for real indoor GPS gaps (4–12 min on several days) and for injected cuts. This is where no-FOG methods win or lose.
- **Verified coverage:** coverage of the uncertainty by GPS age and reference quality. This also answers set-membership papers that claim enclosures without checking them.

## 7. Protocol rules for the next round

- The test days are spent for A, B and the final C. Any new model is developed on the 22 training-split days and the 2 validation days only, then gets one pre-registered test run.
- Keep Song et al.'s split so the comparison stays exact.

## 8. Before submission

- [ ] Output Jacobian fixed; B and C retrained; results regenerated.
- [ ] Matched-input benchmark, including a retuned no-FOG A and Song et al.'s code re-run.
- [ ] Per-day and leave-days-out results; RTK-screened reference check.
- [ ] Claims narrowed (sections 3 and 5).
- [ ] Code, configs and estimated trajectories released; NCLT and Song et al.'s split cited.
- [ ] AI assistance disclosed as the venue requires (the git history records it).
