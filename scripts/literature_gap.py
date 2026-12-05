"""Phase 7 follow-up: why our filters beat the published NCLT KalmanNet numbers (Song et al.).

Read-only diagnostics on saved Phase 7 outputs and raw inputs: no filter runs, nothing is tuned,
and the test days are only measured. Write-up: reports/phase7_final/LITERATURE_GAP.md.

1. ``measures``: extra test-day measures for A, B and C from the Phase 7 run (error inside the
   injected outages, drift without GPS, velocity, relative drift), mean over the 3 days.
2. ``heading``: the vendor heading (``ms25_euler``) that Song et al. feed their filter, against
   ground truth, after removing the best constant offset (generous to the vendor heading).
3. ``frame``: Song et al.'s hand-set GPS frame offsets, against the NCLT paper's projection.

Song et al.'s preprocessing: https://github.com/SongJgit/KalmanNet4SensorFusion
(``data/NCLT/preprocess.py``, read 5 December 2026).

Usage: ``uv run python scripts/literature_gap.py`` (writes reports/phase7_final/literature_gap/).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from lase.data.calibration import load_calibration
from lase.data.geodesy import LocalProjection
from lase.data.session import load_diagnostics, load_reference_for
from lase.data.splits import Split, load_split
from lase.utils.paths import repo_root

P7 = repo_root() / "reports" / "phase7_final"
OUT = P7 / "literature_gap"
METHODS = {"reference": "A", "beta-b": "B", "c-beta": "C"}

# Song et al., data/NCLT/preprocess.py: linearisation origin (rad) and the offsets they add to
# match the ground-truth frame (m, north / east).
SONG_LAT0_RAD = 0.738167915410646
SONG_LON0_RAD = -1.46098650670922
SONG_OFFSET_NE_M = (76.50582406697139, 108.31373031919006)

MEASURES = {
    "nodes_pos_median_m": "median position error (m)",
    "nodes_pos_p95_m": "p95 position error (m)",
    "nodes_pos_rmse_m": "position RMSE, mean of days (m)",
    "nodes_heading_rmse_deg": "heading RMSE (deg)",
    "nodes_vel_rmse_mps": "velocity RMSE (m/s)",
    "rpe10s_nodes_trans_rmse_m": "drift over 10 s windows (m)",
    "rpe60s_nodes_trans_rmse_m": "drift over 60 s windows (m)",
    "inj_outage_med_at_30s_m": "error 30 s into an outage (m)",
    "inj_outage_med_at_60s_m": "error 60 s into an outage (m)",
    "inj_outage_med_at_120s_m": "error 120 s into an outage (m)",
    "outage_pos_median_m": "median error while GPS is out (m)",
    "nodes_nees_pos_mean": "position NEES (ideal ~1)",
}


def measures() -> pd.DataFrame:
    """Per method and mode: the mean over the test days of each per-day measure, plus the RMS
    horizontal error after each horizon without GPS (no-GPS band runs)."""
    rows = []
    for tag, name in METHODS.items():
        s = pd.read_csv(P7 / "test" / tag / "sessions.csv")
        for mode, g in s.groupby("mode"):
            for col, label in MEASURES.items():
                if col in g and g[col].notna().any():
                    rows.append({"measure": label, "mode": mode, name: g[col].mean()})
    dr = pd.read_csv(P7 / "test" / "dr" / "summary.csv")
    for _, r in dr.iterrows():
        rows.append(
            {
                "measure": f"RMS error {int(r.horizon_s)} s after GPS is cut (m)",
                "mode": "nogps",
                METHODS[r.variant]: float(np.hypot(r.err_along_rms_m, r.err_cross_rms_m)),
            }
        )
    df = pd.DataFrame(rows).groupby(["measure", "mode"], sort=False).first().reset_index()
    return df[["measure", "mode", *METHODS.values()]]


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def heading() -> pd.DataFrame:
    """Vendor yaw minus ground-truth yaw at the ground-truth times (latest vendor sample at or
    before each time, as in Song et al.), after removing the best constant offset."""
    rows = []
    for date in sorted(load_split().dates(Split.TEST)):
        e = load_diagnostics(date).euler
        g = load_reference_for(date, 0.05).gt
        t, yaw_gt = g.t_us[g.valid], g.rpy[g.valid, 2]
        i = np.clip(np.searchsorted(e.t_us, t, side="right") - 1, 0, len(e.t_us) - 1)
        err = _wrap(e.rpy[i, 2] - yaw_gt)
        off = float(np.angle(np.mean(np.exp(1j * err))))
        r = np.degrees(np.abs(_wrap(err - off)))
        rows.append(
            {
                "date": date.isoformat(),
                "offset_removed_deg": np.degrees(off),
                "rms_deg": float(np.sqrt(np.mean(r**2))),
                "median_deg": float(np.median(r)),
                "p95_deg": float(np.percentile(r, 95)),
                "max_deg": float(r.max()),
            }
        )
    return pd.DataFrame(rows)


def frame() -> pd.DataFrame:
    """Song et al.'s origin projected into the NCLT frame, against the offsets they add."""
    proj = LocalProjection.from_config(load_calibration().local_frame)
    ne = np.asarray(
        proj.to_local(np.array([SONG_LAT0_RAD]), np.array([SONG_LON0_RAD]), np.array([270.0]))
    ).ravel()[:2]
    d = np.array(SONG_OFFSET_NE_M) - ne
    return pd.DataFrame(
        [
            {
                "origin_north_m": ne[0],
                "origin_east_m": ne[1],
                "offset_north_m": SONG_OFFSET_NE_M[0],
                "offset_east_m": SONG_OFFSET_NE_M[1],
                "bias_north_m": d[0],
                "bias_east_m": d[1],
                "bias_horizontal_m": float(np.hypot(*d)),
            }
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("measures", measures), ("heading", heading), ("frame", frame)):
        df = fn()
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4g")
        print(f"\n## {name}\n")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\n{dt.datetime.now():%H:%M} wrote {OUT.relative_to(repo_root())}/")


if __name__ == "__main__":
    main()
