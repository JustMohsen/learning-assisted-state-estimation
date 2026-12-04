"""WP6 stationary-period check (plans/PHASE_3_COMPLETION.md WP6; D10): does the filter stay
still when the Segway stops, beyond what its biases explain?

    uv run python scripts/stationary_check.py OUT_DIR [--override FILE ...] [--all] [--workers N]
    uv run python scripts/stationary_check.py OUT_DIR --resummarize   # summary from stops.csv

Stops as in ``scripts/standstill_check.py`` (WP1.4): the mean wheel speed, smoothed over 1 s,
below 0.05 m/s for at least 20 s, trimmed by 2 s at each end. Each session runs twice with the
configuration (``configs/parameters.yaml`` plus the overrides): with GPS (the operating mode)
and without GPS (pure dead reckoning, where only the wheels and the lateral constraint hold
the filter still). Per stop (``stops.csv``):

- estimated horizontal speed, RMS and max over the stop, and its claimed sigma;
- displacement of the estimate over the stop, against the reference displacement (WP1.4:
  median 1.7 cm, max 22 cm on the development days);
- path length of the estimate (integrated speed), which also shows motion that cancels out;
- heading change of the estimate against the reference, with the growth of the claimed
  heading sigma over the stop (``z_heading``), and the implied drift rate in deg/h.

D10: zero-velocity updates are worth adding only if the estimate moves at stops clearly more
than the reference does, i.e. if the wheels and the lateral constraint do not already hold it.
``summary.md`` gives the per-mode medians and tails, without the stops where the reference has
no samples or does not move at all (``ref_frozen``): there the reference is a held pose, not a
measurement (2012-08-04: the Segway pivots 33 deg in place by the FOG and the wheels while the
reference pose stays bit-identical; the mean wheel speed stays below the stop threshold).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lase.data.audit import spans_where
from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.filter.experiment import run_session
from lase.parameters import Parameters, load_parameters
from lase.utils.provenance import git_state

STOP_SPEED_MPS = 0.05
STOP_MIN_S = 20.0
TRIM_S = 2.0
MODES = ("gps", "nogps")


def find_stops(t_us: np.ndarray, left: np.ndarray, right: np.ndarray) -> list[tuple[int, int]]:
    """Stops: smoothed mean wheel speed below STOP_SPEED_MPS for STOP_MIN_S, trimmed."""
    v = 0.5 * (left + right)
    k = max(1, round(1e6 / np.median(np.diff(t_us))))
    vs = np.convolve(v, np.ones(k) / k, mode="same")
    trim = int(TRIM_S * 1e6)
    return [
        (a + trim, b - trim)
        for a, b in spans_where(t_us, np.abs(vs) < STOP_SPEED_MPS, STOP_MIN_S)
        if b - a > 2 * trim
    ]


def _wrap(a: np.ndarray | float) -> Any:
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def reference_frozen(tg: np.ndarray, pg: np.ndarray, yaw_g: np.ndarray, a: int, b: int) -> bool:
    """True if the reference has fewer than 2 samples in [a, b] or does not move at all."""
    m = (tg >= a) & (tg <= b)
    if m.sum() < 2:
        return True
    return bool(np.ptp(pg[m], axis=0).max() == 0.0 and np.ptp(yaw_g[m]) == 0.0)


def stop_rows(
    date: dt.date, mode: str, est: Any, ref: Any, stops: list[tuple[int, int]]
) -> list[dict[str, Any]]:
    gt = ref.gt
    ok = gt.valid
    tg, pg = gt.t_us[ok], gt.p_w[ok, :2]
    yaw_g = np.unwrap(gt.rpy[ok, 2])
    rows = []
    for a, b in stops:
        m = (est.t_us >= a) & (est.t_us <= b)
        if m.sum() < 10:
            continue
        t = est.t_us[m]
        p, v, h, cov = est.pos_ne[m], est.vel_ne[m], est.heading[m], est.cov[m]
        speed = np.linalg.norm(v, axis=1)
        dts = np.diff(t) * 1e-6
        dur = (t[-1] - t[0]) * 1e-6
        p_ref = np.c_[
            np.interp([t[0], t[-1]], tg, pg[:, 0]), np.interp([t[0], t[-1]], tg, pg[:, 1])
        ]
        dyaw_ref = float(np.diff(np.interp([t[0], t[-1]], tg, yaw_g))[0])
        dyaw_est = float(np.unwrap(h)[-1] - np.unwrap(h)[0])
        dh_err = float(_wrap(dyaw_est - dyaw_ref))
        var_growth = float(cov[-1, 4, 4] - cov[0, 4, 4])
        rows.append(
            {
                "date": date.isoformat(),
                "mode": mode,
                "start_us": int(t[0]),
                "duration_s": dur,
                "speed_rms_mps": float(np.sqrt(np.mean(speed**2))),
                "speed_max_mps": float(speed.max()),
                "speed_sigma_mps": float(np.sqrt(np.mean(cov[:, 2, 2] + cov[:, 3, 3]))),
                "disp_est_m": float(np.linalg.norm(p[-1] - p[0])),
                "disp_ref_m": float(np.linalg.norm(p_ref[1] - p_ref[0])),
                "path_est_m": float(np.sum(0.5 * (speed[1:] + speed[:-1]) * dts)),
                "dheading_est_deg": float(np.degrees(dyaw_est)),
                "dheading_ref_deg": float(np.degrees(dyaw_ref)),
                "dheading_err_deg": float(np.degrees(dh_err)),
                "heading_drift_degph": float(np.degrees(dh_err) / dur * 3600),
                "heading_sigma_growth_deg": float(np.degrees(np.sqrt(max(var_growth, 0.0)))),
                "z_heading": float(dh_err / np.sqrt(var_growth)) if var_growth > 0 else np.nan,
                "ref_frozen": reference_frozen(tg, pg, yaw_g, int(t[0]), int(t[-1])),
            }
        )
    return rows


def _worker(args: tuple[dt.date, str, Parameters]) -> list[dict[str, Any]]:
    import torch

    torch.set_num_threads(1)
    date, mode, P = args
    cal = load_calibration()
    s = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    stops = find_stops(s.wheels.t_us, s.wheels.left, s.wheels.right)
    _, _, est, _, _ = run_session(date, P.filter, mode, return_details=True, params=P)  # type: ignore[arg-type]
    return stop_rows(date, mode, est, ref, stops)


def add_frozen_flags(df: pd.DataFrame) -> pd.DataFrame:
    """``ref_frozen`` for a stops table written before the flag existed."""
    flags = np.zeros(len(df), dtype=bool)
    for date, idx in df.groupby("date").groups.items():
        gt = load_reference_for(dt.date.fromisoformat(str(date))).gt
        ok = gt.valid
        tg, pg, yaw_g = gt.t_us[ok], gt.p_w[ok, :2], np.unwrap(gt.rpy[ok, 2])
        for i in idx:
            r = df.loc[i]
            a = int(r["start_us"])
            flags[df.index.get_loc(i)] = reference_frozen(
                tg, pg, yaw_g, a, a + int(r["duration_s"] * 1e6)
            )
    return df.assign(ref_frozen=flags)


def summarize(df: pd.DataFrame) -> str:
    n_all = len(df[df["mode"] == MODES[0]])
    frozen = df[df["ref_frozen"].astype(bool)] if "ref_frozen" in df else df.iloc[:0]
    df = df[~df["ref_frozen"].astype(bool)] if "ref_frozen" in df else df
    lines = [
        "# Stationary-period check (WP6, D10)",
        "",
        f"{df['date'].nunique()} sessions, {len(df[df['mode'] == MODES[0]])} stops "
        f"(>= {STOP_MIN_S:g} s at < {STOP_SPEED_MPS} m/s, trimmed {TRIM_S:g} s), "
        f"{df[df['mode'] == MODES[0]]['duration_s'].sum() / 60:.0f} min in total; "
        f"{n_all - len(df[df['mode'] == MODES[0]])} more stops left out, where the reference "
        "has no samples or does not move at all (a held pose: "
        + ", ".join(
            f"{r['date']} {r['duration_s']:.0f} s"
            for _, r in frozen[frozen["mode"] == MODES[0]].iterrows()
        )
        + ").",
        "",
        "| mode | quantity | median | p90 | max |",
        "|---|---|---|---|---|",
    ]
    for mode in MODES:
        sub = df[df["mode"] == mode]
        for col in (
            "speed_rms_mps",
            "speed_max_mps",
            "speed_sigma_mps",
            "disp_est_m",
            "disp_ref_m",
            "path_est_m",
            "dheading_err_deg",
            "heading_drift_degph",
            "z_heading",
        ):
            x = sub[col].to_numpy()
            if col in ("dheading_err_deg", "heading_drift_degph", "z_heading"):
                x = np.abs(x)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                continue
            lines.append(
                f"| {mode} | {col}{' (abs)' if col.startswith(('dheading', 'heading', 'z_')) else ''} | "
                f"{np.median(x):.4g} | {np.percentile(x, 90):.4g} | {x.max():.4g} |"
            )
    z = df[df["mode"] == "nogps"]["z_heading"].to_numpy()
    z = z[np.isfinite(z)]
    if len(z):
        lines += [
            "",
            f"Heading change at stops without GPS: RMS z = {np.sqrt(np.mean(z**2)):.2f} "
            "(1 = the claimed heading uncertainty explains it).",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="all 22 training days")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dates", default=None, help="comma-separated dates (smoke tests)")
    ap.add_argument(
        "--resummarize", action="store_true", help="rewrite summary.md from OUT/stops.csv"
    )
    a = ap.parse_args()
    if a.resummarize:
        out = Path(a.out)
        df = pd.read_csv(out / "stops.csv")
        if "ref_frozen" not in df:
            df = add_frozen_flags(df)
            df.to_csv(out / "stops.csv", index=False, float_format="%.6g")
        (out / "summary.md").write_text(summarize(df))
        print((out / "summary.md").read_text())
        return 0
    P = load_parameters(overrides=a.override)
    dates = sorted(load_split().dates(Split.TRAIN)) if a.all else list(P.evaluation.dev_sessions)
    if a.dates:
        dates = [dt.date.fromisoformat(x) for x in a.dates.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(d, m, P) for d in dates for m in MODES]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(_worker, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "stops.csv", index=False, float_format="%.6g")
    (out / "summary.md").write_text(summarize(df))
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "overrides": a.override,
                "dates": [d.isoformat() for d in dates],
                "modes": list(MODES),
                "git": git_state(),
                "minutes": round((time.time() - t0) / 60, 1),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=1,
        )
        + "\n"
    )
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
