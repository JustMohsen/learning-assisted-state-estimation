# WP5 search decisions

Base now: `s6-acc_noise-x5.6`

Reference checks: {'pass_nees_pos_mean': True, 'pass_nees_pos_cov95': True, 'pass_gps_excursions': True, 'pass_gps_lockout': True}

| stage | knob | compared with | candidate | J | J_track | J_outage | days | rule | constraints | adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| s1 | parallel | s0-reference | s1-earth_rate-False | 1.1301 | 1.1103 | 1.1498 | 2/8 | False | ok |  |
| s1 | parallel | s0-reference | s1-vertical_mode-level | 1.0352 | 1.0243 | 1.0461 | 2/8 | False | ok |  |
| s1 | parallel | s0-reference | s1-encoder_pitch-0.2 | 0.9983 | 0.9996 | 0.9971 | 5/8 | False | ok |  |
| s2 | gps_sigma | s0-reference | s2-gps_sigma-x0.7 | 0.9483 | 0.9333 | 0.9632 | 6/8 | True | ok | **yes** |
| s2 | gps_sigma | s0-reference | s2-gps_sigma-x1.4 | 1.1653 | 1.1414 | 1.1892 | 0/8 | False | ['pass_gps_excursions'] |  |
| s2 | gps_sigma (step 1) | s2-gps_sigma-x0.7 | s2-gps_sigma-x0.49 | 0.9800 | 0.9879 | 0.9720 | 4/8 | False | ['pass_gps_lockout'] |  |
| s3 | gps_gate | s2-gps_sigma-x0.7 | s3-gps_gate-0.99 | 1.0225 | 1.0286 | 1.0164 | 2/8 | False | ['pass_gps_lockout'] |  |
| s3 | gps_gate | s2-gps_sigma-x0.7 | s3-gps_gate-0.9999 | 0.9900 | 1.0023 | 0.9776 | 4/8 | False | ok |  |
| s4 | acc_noise | s2-gps_sigma-x0.7 | s4-acc_noise-x0.5 | 1.0535 | 1.0506 | 1.0563 | 0/8 | False | ['pass_gps_lockout'] |  |
| s4 | acc_noise | s2-gps_sigma-x0.7 | s4-acc_noise-x2 | 0.9554 | 0.9580 | 0.9527 | 6/8 | True | ok | **yes** |
| s4 | acc_noise (step 1) | s4-acc_noise-x2 | s4-acc_noise-x4 | 0.9715 | 0.9814 | 0.9615 | 6/8 | True | ok | **yes** |
| s4 | acc_noise (step 2) | s4-acc_noise-x4 | s4-acc_noise-x8 | 0.9765 | 0.9734 | 0.9796 | 5/8 | False | ok |  |
| s4 | fog_bias_rw | s4-acc_noise-x4 | s4-fog_bias_rw-x0.5 | 1.0370 | 1.0519 | 1.0221 | 3/8 | False | ok |  |
| s4 | fog_bias_rw | s4-acc_noise-x4 | s4-fog_bias_rw-x2 | 0.9844 | 0.9967 | 0.9721 | 2/8 | False | ok |  |
| s4 | acc_bias_rw | s4-acc_noise-x4 | s4-acc_bias_rw-x0.5 | 1.0001 | 1.0001 | 1.0001 | 2/8 | False | ok |  |
| s4 | acc_bias_rw | s4-acc_noise-x4 | s4-acc_bias_rw-x2 | 0.9998 | 0.9999 | 0.9997 | 6/8 | False | ok |  |
| s4 | gyr_bias_rw | s4-acc_noise-x4 | s4-gyr_bias_rw-x0.5 | 0.9913 | 1.0016 | 0.9810 | 5/8 | False | ok |  |
| s4 | gyr_bias_rw | s4-acc_noise-x4 | s4-gyr_bias_rw-x2 | 0.9991 | 1.0013 | 0.9968 | 4/8 | False | ok |  |
| s5 | lateral_sigma | s4-acc_noise-x4 | s5-lateral_sigma-x0.5 | 0.9656 | 0.9779 | 0.9532 | 5/8 | False | ok |  |
| s5 | lateral_sigma | s4-acc_noise-x4 | s5-lateral_sigma-x2 | 1.0142 | 1.0175 | 1.0109 | 2/8 | False | ok |  |
| s5 | wheel_sigma | s4-acc_noise-x4 | s5-wheel_sigma-x0.5 | 0.9932 | 0.9979 | 0.9886 | 5/8 | False | ok |  |
| s5 | wheel_sigma | s4-acc_noise-x4 | s5-wheel_sigma-x2 | 0.9768 | 0.9925 | 0.9612 | 4/8 | False | ok |  |
| s6 | gps_sigma | s4-acc_noise-x4 | s6-gps_sigma-x0.56 | 0.9996 | 0.9987 | 1.0005 | 4/8 | False | ['pass_gps_lockout'] |  |
| s6 | gps_sigma | s4-acc_noise-x4 | s6-gps_sigma-x0.875 | 1.0239 | 1.0342 | 1.0135 | 4/8 | False | ok |  |
| s6 | acc_noise | s4-acc_noise-x4 | s6-acc_noise-x2.8 | 1.0133 | 1.0116 | 1.0150 | 2/8 | False | ok |  |
| s6 | acc_noise | s4-acc_noise-x4 | s6-acc_noise-x5.6 | 0.9851 | 0.9870 | 0.9832 | 6/8 | True | ok | **yes** |
| s6 | acc_noise (step 1) | s6-acc_noise-x5.6 | s6-acc_noise-x7.84 | 0.9911 | 0.9860 | 0.9962 | 5/8 | False | ok |  |

Final overrides (on top of configs/parameters.yaml):

```yaml
filter:
  gnss:
    error_gm_sigma_m: 1.7849999999999997
    error_gm_slow_sigma_m: 0.9729999999999999
    error_white_sigma_m: 0.21
  noise:
    acc_noise_density: 0.27999999999999997
  prior:
    pos_m: 0.1
    vel_mps: 0.15
```
