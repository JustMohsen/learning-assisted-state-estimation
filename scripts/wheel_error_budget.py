"""WP1.2 wheel error budget against graph nodes (plans/PHASE_3_COMPLETION.md).

    uv run python scripts/wheel_error_budget.py [--all]

The dense reference velocity is interpolated with NCLT's wheel+FOG odometry, so it is not
independent of our wheels. Here the reference is the **graph nodes** only (LiDAR/RTK-
anchored, ~8 cm): consecutive spans of K nodes (~20 m), nearly straight (FOG heading change
small, so chord ~ path). Per span:
    wheel distance = integral of (reported speed - R_w * pitch rate) / s(date) dt
    residual       = wheel distance / node chord - 1   (relative distance error)
Statistics per session: mean (scale error left after the date trend), white-like spread,
autocorrelation across successive spans (correlated error: slip, pressure, terrain), and
dependence on speed. Writes reports/phase3_baseline/wheel_error_budget_{spans,summary}.csv.
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from lase.data.calibration import NcltCalibration, load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root

NODES_PER_SPAN = 4  # ~20 m: node noise (~11 cm per chord) below 1% of the span
MAX_TURN_DEG = 5.0  # FOG heading change over the span: chord within ~0.03% of the arc
MIN_CHORD_M = 8.0  # skip slow or stopped spans


def spans_for(date: dt.date, P: Parameters, cal: NcltCalibration) -> list[dict[str, Any]]:
    cfg = P.filter.for_date(date)
    assert cfg.wheel.speed_scale is not None  # set by the date trend
    s = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    nv = ref.nodes.valid
    tn, pn = ref.nodes.t_us[nv], ref.node_p_w[nv, :2]
    w, imu = s.wheels, s.imu
    v = 0.5 * (w.left + w.right)
    q = np.interp(w.t_us, imu.t_us, imu.gyr[:, 1])  # pitch rate (IMU y ~ body y)
    v_roll = (v - cfg.wheel.encoder_pitch_coef_m * q) / cfg.wheel.speed_scale
    dist = np.r_[0.0, np.cumsum(0.5 * (v_roll[1:] + v_roll[:-1]) * np.diff(w.t_us) * 1e-6)]
    yaw = -s.fog_angle  # NED yaw from the FOG (relative)
    rows = []
    for i in range(0, len(tn) - NODES_PER_SPAN, NODES_PER_SPAN):
        a, b = tn[i], tn[i + NODES_PER_SPAN]
        chord = float(np.linalg.norm(pn[i + NODES_PER_SPAN] - pn[i]))
        turn = np.degrees(abs(np.interp(b, s.fog.t_us, yaw) - np.interp(a, s.fog.t_us, yaw)))
        if chord < MIN_CHORD_M or turn > MAX_TURN_DEG:
            continue
        wd = float(np.interp(b, w.t_us, dist) - np.interp(a, w.t_us, dist))
        dur = (b - a) * 1e-6
        rows.append(
            {
                "date": date.isoformat(),
                "t_min": (a - tn[0]) / 60e6,
                "dur_s": dur,
                "chord_m": chord,
                "speed_mps": chord / dur,
                "turn_deg": turn,
                "rel_err": wd / chord - 1.0,
            }
        )
    return rows


def lag_corr(t_min: np.ndarray, x: np.ndarray, lag_min: float, tol_min: float) -> float:
    """Correlation of residuals ~``lag_min`` apart (nearest span, within ``tol_min``)."""
    j = np.searchsorted(t_min, t_min + lag_min)
    j = np.clip(j, 0, len(t_min) - 1)
    ok = (np.abs(t_min[j] - (t_min + lag_min)) <= tol_min) & (j > np.arange(len(t_min)))
    return float(np.corrcoef(x[ok], x[j[ok]])[0, 1]) if ok.sum() > 10 else np.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 22 training days")
    a = ap.parse_args()
    P, cal = load_parameters(), load_calibration()
    dates = sorted(load_split().dates(Split.TRAIN)) if a.all else list(P.evaluation.dev_sessions)
    rows = [r for d in dates for r in spans_for(d, P, cal)]
    df = pd.DataFrame(rows)
    out = repo_root() / "reports" / "phase3_baseline"
    df.to_csv(out / "wheel_error_budget_spans.csv", index=False, float_format="%.5g")
    summ = []
    for d, g in df.groupby("date"):
        x = g.rel_err.to_numpy()
        t = g.t_min.to_numpy()
        xd = x - np.median(x)
        summ.append(
            {
                "date": d,
                "spans": len(g),
                "median_rel_err_pct": 100 * np.median(x),  # scale left after the date trend
                "robust_std_pct": 100 * 1.4826 * np.median(np.abs(xd)),
                "p99_abs_pct": 100 * np.percentile(np.abs(xd), 99),
                "acf_0.5min": lag_corr(t, xd, 0.5, 0.25),
                "acf_2min": lag_corr(t, xd, 2.0, 0.5),
                "acf_10min": lag_corr(t, xd, 10.0, 1.0),
                "corr_speed": float(np.corrcoef(g.speed_mps, x)[0, 1]),
            }
        )
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "wheel_error_budget_summary.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(sm.round(3).to_string(index=False))
    print(f"\nnode-noise floor: ~{100 * 0.08 * np.sqrt(2) / df.chord_m.median():.2f}% per span")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
