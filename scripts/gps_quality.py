"""How good is NCLT's consumer GPS against the ground truth? (read-only; training-phase days)

A sanity check on the gap to published NCLT results (reports/phase7_final/LITERATURE_GAP.md):
if raw GPS has a ~2 m core and rare gross errors that dominate its RMSE, then a filter that
rejects them lands near 2-3 m and one that follows them lands near 10 m.

Per day, for the Garmin fixes a naive filter would accept (valid, not held, fix mode >= 3):
- horizontal error of each fix against the ground-truth antenna position, at the fix time
  and with the measured 1.15 s reporting delay removed;
- a "GPS follower": the latest such fix at every ground-truth graph node, scored like our
  filters (RMSE over nodes), i.e. what trusting every fix gives;
- the RTK-vs-ground-truth error the dataset ships (gps_rtk_err.csv): how good the reference is;
- A's stored node RMSE on the same day.

No filter runs, nothing tuned, test days not read. Writes reports/phase7_final/literature_gap/
gps_quality.csv.

    uv run python scripts/gps_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lase.data.calibration import load_calibration
from lase.data.geodesy import LocalProjection
from lase.data.raw import RowFlag
from lase.data.session import extracted_dir, load_diagnostics, load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.utils.paths import repo_root

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # A's stored runs

OUT = repo_root() / "reports" / "phase7_final" / "literature_gap"
LATENCY_S = 1.15  # configs/parameters.yaml (gnss.latency_s)


def _rot(rpy: np.ndarray) -> np.ndarray:
    """Body-to-NED rotation matrices (N, 3, 3) from roll, pitch, yaw (ZYX)."""
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack(
        [
            np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
            np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
            np.stack([-sp, cp * sr, cp * cr], -1),
        ],
        -2,
    )


def _stats(e: np.ndarray, tag: str) -> dict[str, float]:
    return {
        f"{tag}_median_m": float(np.median(e)),
        f"{tag}_p95_m": float(np.percentile(e, 95)),
        f"{tag}_rmse_m": float(np.sqrt(np.mean(e**2))),
        f"{tag}_max_m": float(e.max()),
        f"{tag}_frac_gt10m": float(np.mean(e > 10)),
        f"{tag}_frac_gt30m": float(np.mean(e > 30)),
        f"{tag}_rmse_without_gt10m_m": float(np.sqrt(np.mean(e[e <= 10] ** 2))),
    }


def day_row(date, a_rmse: dict[str, float]) -> dict[str, object]:
    lever = np.array(load_calibration().sensors.gps.xyz_m)
    s = load_inputs(date)
    ref = load_reference_for(date)
    g = ref.gt
    v = g.valid
    tg, pg, rg = g.t_us[v], g.p_w[v], g.rpy[v]
    ant = pg + np.einsum("nij,j->ni", _rot(rg), lever)  # ground-truth antenna position

    gps = s.gps
    held = (gps.flags & np.uint16(RowFlag.GPS_HELD)) != 0
    ok = gps.valid & ~held & (gps.mode >= 3)
    tf, pf = gps.t_us[ok], s.gnss_ned[ok, :2]
    inside = (tf >= tg[0] + LATENCY_S * 1e6) & (tf <= tg[-1])
    tf, pf = tf[inside], pf[inside]

    def at(t: np.ndarray) -> np.ndarray:
        return np.c_[np.interp(t, tg, ant[:, 0]), np.interp(t, tg, ant[:, 1])]

    e_now = np.linalg.norm(pf - at(tf.astype(float)), axis=1)
    e_lag = np.linalg.norm(pf - at(tf - LATENCY_S * 1e6), axis=1)

    # GPS follower: latest accepted fix at each graph node (body origin vs antenna fix)
    tn = g.t_us[ref.nodes.gt_index]
    pn = ref.node_p_w[:, :2]
    j = np.searchsorted(tf, tn, side="right") - 1
    has = j >= 0
    e_fol = np.linalg.norm(pf[np.clip(j, 0, None)][has] - pn[has], axis=1)

    # our own RTK check: horizontal, RTK antenna lever arm applied, at the fix time
    cal = load_calibration()
    rk = load_diagnostics(date).rtk
    rok = rk.valid & (rk.t_us >= tg[0]) & (rk.t_us <= tg[-1])
    proj = LocalProjection.from_config(cal.local_frame)
    rned = np.asarray(proj.to_local(rk.lat[rok], rk.lon[rok], rk.alt[rok]))[:, :2]
    rant = pg + np.einsum("nij,j->ni", _rot(rg), np.array(cal.sensors.rtk.xyz_m))
    tr = rk.t_us[rok].astype(float)
    e_rtk = np.linalg.norm(
        rned - np.c_[np.interp(tr, tg, rant[:, 0]), np.interp(tr, tg, rant[:, 1])], axis=1
    )
    rtk = pd.read_csv(extracted_dir(date) / "gps_rtk_err.csv", header=None, names=["t", "err"])
    rtk["err"] = pd.to_numeric(rtk.err, errors="coerce")  # the file has "NaN" rows
    row: dict[str, object] = {
        "date": date.isoformat(),
        "fixes": len(tf),
        "fix_rate_hz": float(len(tf) / ((tf[-1] - tf[0]) * 1e-6)),
    }
    row |= _stats(e_now, "gps_at_fix_time")
    row |= _stats(e_lag, "gps_delay_removed")
    row |= _stats(e_fol, "gps_follower")
    row |= {
        "rtk_vs_gt_median_m": float(rtk.err.median()),
        "rtk_vs_gt_p95_m": float(rtk.err.quantile(0.95)),
        "rtk_h_median_m": float(np.median(e_rtk)),
        "rtk_h_p25_m": float(np.percentile(e_rtk, 25)),
        "rtk_h_frac_lt_0p5m": float(np.mean(e_rtk < 0.5)),
        "A_node_rmse_m": a_rmse.get(date.isoformat(), np.nan),
    }
    return row


def main() -> None:
    a = pd.read_csv(pp.A_RUNS / "sessions.csv")
    a = a[a["mode"] == "gps"]
    a_rmse = dict(zip(a.date.astype(str), a.nodes_pos_rmse_m, strict=True))
    days = sorted(load_split().dates(Split.TRAIN))
    tab = pd.DataFrame([day_row(d, a_rmse) for d in days])
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "gps_quality.csv", index=False, float_format="%.4g")
    cols = [
        "date",
        "gps_delay_removed_median_m",
        "gps_delay_removed_p95_m",
        "gps_delay_removed_rmse_m",
        "gps_delay_removed_max_m",
        "gps_delay_removed_frac_gt10m",
        "gps_delay_removed_rmse_without_gt10m_m",
        "gps_follower_rmse_m",
        "rtk_vs_gt_median_m",
        "rtk_h_median_m",
        "rtk_h_frac_lt_0p5m",
        "A_node_rmse_m",
    ]
    print(tab[cols].round(3).to_string(index=False))
    num = tab.drop(columns=["date"])
    print("\nmean over days:")
    print(num.mean().round(3).to_string())


if __name__ == "__main__":
    main()
