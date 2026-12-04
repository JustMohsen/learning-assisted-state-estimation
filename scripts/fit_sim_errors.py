"""Fit simulator error models to real training-day data (for configs/sim/realistic.yaml).

uv run python scripts/fit_sim_errors.py                # -> reports/phase2_eval/sim_fit.json
uv run python scripts/fit_sim_errors.py --wheels-only  # -> reports/phase3_baseline/sim_fit_wheels.json

The wheel residuals are reported with and without the encoder pitch-rate term
(``filter.wheel.encoder_pitch_coef_m`` x body pitch rate; WP6): the simulator models that term
on its own, so its wheel noise follows the residual without it.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.sim.fit import (
    GpsStats,
    WheelStats,
    accumulate_gps,
    accumulate_wheels,
    at_rest_imu_std,
    fit_gauss_markov,
)
from lase.utils.paths import repo_root


def _robust_std(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def wheels_only(cal, scale: float, coef: float) -> int:  # type: ignore[no-untyped-def]
    ws = WheelStats()
    for d in load_split().dates(Split.TRAIN):
        s, ref = load_inputs(d), load_reference_for(d)
        accumulate_wheels(ws, s, ref, scale, coef, cal.sensors.imu.C_bs)
        print(d, flush=True)
    raw, nr = np.concatenate(ws.resid), np.concatenate(ws.resid_no_rocking)
    out = {
        "moving_minutes": ws.moving_min,
        "encoder_pitch_coef_m": coef,
        "mean_speed_residual_robust_std_mps": _robust_std(raw),
        "mean_speed_residual_robust_std_no_rocking_mps": _robust_std(nr),
        "mean_speed_residual_std_mps": float(raw.std()),
        "mean_speed_residual_std_no_rocking_mps": float(nr.std()),
        # the mean of two independent wheels has sigma / sqrt(2)
        "per_wheel_noise_mps": float(np.sqrt(2) * _robust_std(nr)),
        "per_wheel_noise_with_rocking_mps": float(np.sqrt(2) * _robust_std(raw)),
    }
    path = repo_root() / "reports" / "phase3_baseline" / "sim_fit_wheels.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    from lase.parameters import load_parameters

    cal = load_calibration()
    scale = cal.wheels.speed_scale or 1.0
    coef = load_parameters().filter.wheel.encoder_pitch_coef_m
    if "--wheels-only" in sys.argv[1:]:
        return wheels_only(cal, scale, coef)
    gs, ws = GpsStats(), WheelStats()
    rest_a, rest_g = [], []
    for d in load_split().dates(Split.TRAIN):
        s, ref = load_inputs(d), load_reference_for(d)
        accumulate_gps(gs, s, ref, cal)
        accumulate_wheels(ws, s, ref, scale, coef, cal.sensors.imu.C_bs)
        a, g, n = at_rest_imu_std(s)
        if n:
            rest_a.append(a)
            rest_g.append(g)
        print(d, flush=True)
    sw, sgm, tau = fit_gauss_markov(gs.acf_num, gs.acf_den)
    mod = np.array(gs.moderate)
    ep = np.array(gs.episodes) if gs.episodes else np.zeros((0, 2))
    res = np.concatenate(ws.resid)
    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    ev = np.array(ws.events) if ws.events else np.zeros((0, 2))
    out = {
        "gps": {
            "hours": gs.hours,
            "fixes": gs.n_fixes,
            "inlier_sigma_per_axis_m": float(np.sqrt(np.median(gs.inlier_var_ne))),
            "white_sigma_m": sw,
            "gm_sigma_m": sgm,
            "gm_tau_s": tau,
            "acf_1hz_lags_0_10_60_120_300": [
                float(gs.acf_num[k] / max(gs.acf_den[k], 1)) for k in (0, 10, 60, 120, 300)
            ],
            "sigma_mode2_m": float(np.sqrt(np.median(gs.var_by_mode[2])))
            if gs.var_by_mode[2]
            else None,
            "sigma_mode3_m": float(np.sqrt(np.median(gs.var_by_mode[3])))
            if gs.var_by_mode[3]
            else None,
            "moderate_outlier_prob_10_50m": len(mod) / gs.n_fixes,
            "moderate_outlier_rms_m": float(np.sqrt((mod**2).mean())) if len(mod) else 0.0,
            "gross_episodes": len(ep),
            "gross_episode_rate_per_hour": len(ep) / gs.hours,
            "gross_episode_duration_s_median_p90": [
                float(np.median(ep[:, 0])),
                float(np.percentile(ep[:, 0], 90)),
            ]
            if len(ep)
            else None,
            "gross_episode_offset_m_median_p90_max": [
                float(np.median(ep[:, 1])),
                float(np.percentile(ep[:, 1], 90)),
                float(ep[:, 1].max()),
            ]
            if len(ep)
            else None,
            "mode2_frac": gs.mode2_fixes / gs.n_fixes,
            "mode2_dwell_s_mean": float(np.mean(gs.mode2_runs_s)),
            "mode3_dwell_s_mean": float(np.mean(gs.mode3_runs_s)),
            "held_frac": gs.held / gs.n_fixes,
        },
        "wheels": {
            "moving_minutes": ws.moving_min,
            "residual_std_mps": float(res.std()),
            "residual_robust_std_mps": float(mad),
            "residual_mean_mps": float(res.mean()),
            "residual_robust_std_no_rocking_mps": _robust_std(np.concatenate(ws.resid_no_rocking)),
            "excursion_rate_per_moving_min": len(ev) / ws.moving_min,
            "excursion_duration_s_median_p90": [
                float(np.median(ev[:, 0])),
                float(np.percentile(ev[:, 0], 90)),
            ]
            if len(ev)
            else None,
            "excursion_relative_magnitude_median_p90": [
                float(np.median(ev[:, 1])),
                float(np.percentile(ev[:, 1], 90)),
            ]
            if len(ev)
            else None,
        },
        "imu_at_rest": {
            "n_sessions": len(rest_a),
            "acc_std_mps2": np.median(np.array(rest_a), 0).tolist(),
            "gyr_std_radps": np.median(np.array(rest_g), 0).tolist(),
        },
    }
    path = repo_root() / "reports" / "phase2_eval" / "sim_fit.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
