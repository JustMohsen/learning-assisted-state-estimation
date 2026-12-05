# WP5 finalists

Generated 2026-12-05 03:14. 8 training days, modes gps, outages. J is relative to `reference` (1 = reference, lower is better; D24). The tuning rule: J more than 1% better and better on at least 75% of the days.

- `reference`: `{"filter": {"prior": {"pos_m": 0.1, "vel_mps": 0.15}}}`
- `step0050`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.4937967407794916, "error_gm_slow_sigma_m": 1.35936371360137, "error_white_sigma_m": 0.2933878518564108}, "noise": {"process_var_mult": [4.058505209048199, 4.796089902280414, 1.0515272032538232, 1.0063448925945957, 1.051800058448163, 1.0, 1.0, 0.9990975841208258, 1.0, 1.0, 0.994115165805078]}, "nonholonomic": {"sigma_lateral_mps": 0.20300659901254164}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.13254685562701984}}}`
- `step0100`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.3808085976239557, "error_gm_slow_sigma_m": 1.297774098312666, "error_white_sigma_m": 0.2800951291322301}, "noise": {"process_var_mult": [5.100175273222285, 5.514841330160028, 1.0568308366282395, 1.004397402110212, 1.012589376703017, 1.0, 1.0, 1.0001064068628644, 1.0, 1.0, 1.0069690732033965]}, "nonholonomic": {"sigma_lateral_mps": 0.19465141612472667}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.14618718045297585}}}`
- `step0150`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.4576917820794173, "error_gm_slow_sigma_m": 1.339682971407996, "error_white_sigma_m": 0.289140209656402}, "noise": {"process_var_mult": [4.47354861309074, 5.8653898410627585, 1.072002970136819, 1.0337665513179535, 1.0060857512295638, 1.0, 1.0, 1.0000029792575944, 1.0, 1.0, 1.0040552405119432]}, "nonholonomic": {"sigma_lateral_mps": 0.20113839491218669}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.14043167407498228}}}`
- `step0211`: `{"filter": {"gnss": {"error_gm_sigma_m": 2.3723233606231733, "error_gm_slow_sigma_m": 1.2931488122612593, "error_white_sigma_m": 0.27909686595566746}, "noise": {"process_var_mult": [4.635843149329916, 5.3298818093796525, 1.0370227613944687, 1.0304462345661611, 1.0111127363842927, 1.0, 1.0, 1.0000228509596127, 1.0, 1.0, 0.9967715864889596]}, "nonholonomic": {"sigma_lateral_mps": 0.20663842885714298}, "prior": {"pos_m": 0.1, "vel_mps": 0.15}, "wheel": {"sigma_mps": 0.15186310439567982}}}`

## Mode: gps

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.799 | 2.972 | 5.180 | 6.023 | 1.71 | 0.974 | 0 | 10 | 0 | all pass |
| `step0050` | 2.698 | 2.844 | 4.990 | 5.804 | 1.55 | 0.986 | 0 | 10 | 0 | all pass |
| `step0100` | 2.656 | 2.794 | 4.939 | 5.692 | 1.56 | 0.985 | 0 | 10 | 0 | all pass |
| `step0150` | 2.675 | 2.822 | 4.973 | 5.782 | 1.53 | 0.986 | 0 | 10 | 0 | all pass |
| `step0211` | 2.666 | 2.796 | 4.912 | 5.668 | 1.54 | 0.986 | 0 | 10 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `step0050` | 0.9610 | 0.9610 | - | 7/8 | pass | -3.6% | -3.6% | ok |
| `step0100` | 0.9461 | 0.9461 | - | 7/8 | pass | -5.1% | -5.5% | ok |
| `step0150` | 0.9540 | 0.9540 | - | 7/8 | pass | -4.4% | -4.0% | ok |
| `step0211` | 0.9469 | 0.9469 | - | 7/8 | pass | -4.8% | -5.9% | ok |

Per-day J:

| day | step0050 | step0100 | step0150 | step0211 |
|---|---|---|---|---|
| 2012-01-08 (dev) | 0.9860 | 0.9763 | 0.9837 | 0.9677 |
| 2012-02-04 (dev) | 0.9603 | 0.9341 | 0.9525 | 0.9323 |
| 2012-02-18 (dev) | 0.9398 | 0.9024 | 0.9186 | 0.9040 |
| 2012-02-19 (dev) | 0.9500 | 0.9193 | 0.9406 | 0.9255 |
| 2012-04-29 (dev) | 0.8761 | 0.8573 | 0.8617 | 0.8649 |
| 2012-08-04 (dev) | 0.8934 | 0.8953 | 0.8889 | 0.9041 |
| 2012-10-28 (dev) | 1.0408 | 1.0397 | 1.0391 | 1.0397 |
| 2012-11-17 (dev) | 0.9388 | 0.9464 | 0.9406 | 0.9571 |

Split-half (A: 4 days, B: 4 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `step0050` | 0.9626 | 3/4 | pass |
| A | `step0100` | 0.9493 | 3/4 | pass |
| A | `step0150` | 0.9553 | 3/4 | pass |
| A | `step0211` | 0.9477 | 3/4 | pass |
| B | `step0050` | 0.9470 | 4/4 | pass |
| B | `step0100` | 0.9283 | 4/4 | pass |
| B | `step0150` | 0.9413 | 4/4 | pass |
| B | `step0211` | 0.9324 | 4/4 | pass |

## Mode: outages

| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | lock-out good fixes max | failed | checks |
|---|---|---|---|---|---|---|---|---|---|---|
| `reference` | 2.720 | 2.886 | 5.154 | 5.731 | 1.57 | 0.982 | 0 | 10 | 0 | all pass |
| `step0050` | 2.626 | 2.763 | 4.968 | 5.665 | 1.43 | 0.996 | 0 | 10 | 0 | all pass |
| `step0100` | 2.589 | 2.738 | 4.882 | 5.649 | 1.47 | 0.993 | 0 | 10 | 0 | all pass |
| `step0150` | 2.594 | 2.733 | 4.917 | 5.614 | 1.41 | 0.997 | 0 | 10 | 0 | all pass |
| `step0211` | 2.592 | 2.740 | 4.861 | 5.608 | 1.45 | 0.994 | 0 | 10 | 0 | all pass |

| finalist | J | J_track | J_outage | days better | rule | median change | p95 change | D2 (≤ 5% worse) |
|---|---|---|---|---|---|---|---|---|
| `step0050` | 0.9591 | 0.9645 | 0.9536 | 6/8 | pass | -3.5% | -1.2% | ok |
| `step0100` | 0.9468 | 0.9523 | 0.9413 | 6/8 | pass | -4.8% | -1.4% | ok |
| `step0150` | 0.9502 | 0.9538 | 0.9467 | 6/8 | pass | -4.7% | -2.0% | ok |
| `step0211` | 0.9478 | 0.9519 | 0.9437 | 6/8 | pass | -4.7% | -2.2% | ok |

Per-day J:

| day | step0050 | step0100 | step0150 | step0211 |
|---|---|---|---|---|
| 2012-01-08 (dev) | 1.0061 | 1.0377 | 1.0046 | 1.0245 |
| 2012-02-04 (dev) | 0.9822 | 0.9557 | 0.9734 | 0.9507 |
| 2012-02-18 (dev) | 0.9287 | 0.8936 | 0.9117 | 0.8951 |
| 2012-02-19 (dev) | 0.9601 | 0.9395 | 0.9447 | 0.9476 |
| 2012-04-29 (dev) | 0.8716 | 0.8580 | 0.8546 | 0.8671 |
| 2012-08-04 (dev) | 0.8956 | 0.8895 | 0.8905 | 0.9001 |
| 2012-10-28 (dev) | 1.0210 | 1.0146 | 1.0194 | 1.0196 |
| 2012-11-17 (dev) | 0.9280 | 0.9400 | 0.9392 | 0.9487 |

Split-half (A: 4 days, B: 4 days; alternate days in date order):

| half | finalist | J | days better | rule |
|---|---|---|---|---|
| A | `step0050` | 0.9682 | 2/4 | fail |
| A | `step0100` | 0.9615 | 2/4 | fail |
| A | `step0150` | 0.9612 | 2/4 | fail |
| A | `step0211` | 0.9607 | 2/4 | fail |
| B | `step0050` | 0.9439 | 4/4 | pass |
| B | `step0100` | 0.9322 | 4/4 | pass |
| B | `step0150` | 0.9343 | 4/4 | pass |
| B | `step0211` | 0.9370 | 4/4 | pass |

## Split-half selection (outages mode)

- select on A: `step0211` (J 0.9607); on B: J 0.9370, rule pass; best on B: `step0100`
- select on B: `step0100` (J 0.9322); on A: J 0.9615, rule fail; best on A: `step0211`
- **not stable**: the halves select different finalists
