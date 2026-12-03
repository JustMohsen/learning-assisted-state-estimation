"""WP3.1 GPS failure catalogue (plans/PHASE_3_COMPLETION.md, WP3).

    uv run python scripts/gps_failure_catalogue.py TAG [--override NAME ...] [--extra DATE ...]

Runs the current filter (GPS mode, full sessions) on all 22 training days, plus any
``--extra`` dates (e.g. 2013-02-23 for diagnosis only, D4), and catalogues GPS failure
events against the reference:

- outage ends (gap > 5 s): the first 15 s of fixes after each, their true errors, whether
  they were accepted, and the filter error 0-60 s later;
- accepted fixes more than 10 / 20 m from the reference antenna (at t - latency);
- lock-outs: runs of rejected *good* fixes (true error <= gps_good_fix_m), start and length;
- confident-wrong excursions: 1-Hz position NEES above the 99.9% chi-square bound (13.8),
  start, length and worst error (the D1a candidate check);
- per session: position error and NEES summaries on the same 1-Hz grid.

Writes reports/phase3_baseline/gps_failures/TAG/{sessions,outage_ends,gross,lockouts,
excursions}.csv and the per-fix and 1-Hz tables to local_data/derived/gps_failures/TAG/
(large, not in git).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from lase.data.calibration import load_calibration
from lase.data.raw import RowFlag
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.evaluation.report import natural_outage_spans
from lase.filter.params import FilterParams
from lase.filter.runner import initial_condition_from_reference, run_filter
from lase.geometry.euler import euler_zyx_to_matrix
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import data_dir, repo_root
from lase.utils.provenance import git_state

OUTAGE_S = 5.0  # gap that counts as an outage (= reacq_trigger_s, natural-outage threshold)
AFTER_S = 15.0  # window after an outage end examined fix by fix
EXCURSION = float(chi2.ppf(0.999, 2))  # 13.8


def _runs(t: np.ndarray, flag: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of consecutive True runs."""
    out, start = [], None
    for i, f in enumerate(flag):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flag) - 1))
    return out


def _err_at(trace: pd.DataFrame, t_us: int, after_s: float) -> float:
    """Filter error interpolated on the 1-Hz trace, ``after_s`` after ``t_us``."""
    return float(np.interp(t_us + after_s * 1e6, trace.t_us, trace.err))


def one_session(job: tuple[dt.date, list[str], float | None]) -> dict[str, Any]:
    date, overrides, max_minutes = job
    P: Parameters = load_parameters(overrides=overrides)
    cfg = P.filter.for_date(date)
    cal = load_calibration()
    streams = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    t0 = int(ref.gt.t_us[ref.gt.valid][0])
    ic = initial_condition_from_reference(ref, t0 + int(cfg.init.start_offset_s * 1e6))
    t_end = None if max_minutes is None else ic.t_us + int(max_minutes * 60e6)
    res = run_filter(streams, ic, cfg, FilterParams.build(cal, cfg), t_end_us=t_end)
    e, g = res.estimate, res.gnss
    lat_us = round(cfg.gnss.latency_s * 1e6)
    lever = np.asarray(cal.sensors.gps.l_b, dtype=float)
    score_from = ic.t_us + int(P.evaluation.score_start_after_init_s * 1e6)

    # 1-Hz grid: filter error and NEES (causal estimate: last output at or before t)
    grid = np.arange(score_from, int(e.t_us[-1]), 1_000_000, dtype=np.int64)
    p_ref, _ = ref.pose_at(grid)
    k = np.clip(np.searchsorted(e.t_us, grid, side="right") - 1, 0, len(e.t_us) - 1)
    err = e.pos_ne[k] - p_ref[:, :2]
    cov = e.cov[k][:, :2, :2]
    ok = np.isfinite(err).all(1)
    nees = np.full(len(grid), np.nan)
    nees[ok] = np.einsum("ni,nij,nj->n", err[ok], np.linalg.inv(cov[ok]), err[ok])
    trace = pd.DataFrame(
        {
            "t_us": grid,
            "errN": err[:, 0],
            "errE": err[:, 1],
            "err": np.linalg.norm(err, axis=1),
            "sigma": np.sqrt(np.trace(cov, axis1=1, axis2=2) / 2),
            "nees": nees,
        }
    )

    # per-fix table: true fix error at t - latency, gap before the fix, speed, mode
    t = g["t_us"]
    gps = streams.gps
    row = np.searchsorted(gps.t_us, t)
    pb, rpy = ref.pose_at(t - lat_us)
    fix_err = np.full(len(t), np.nan)
    fin = np.isfinite(pb).all(1) & np.isfinite(rpy).all(1)
    C = euler_zyx_to_matrix(rpy[fin, 0], rpy[fin, 1], rpy[fin, 2])
    fix_err[fin] = np.linalg.norm(
        streams.gnss_ned[row[fin], :2] - (pb[fin] + C @ lever)[:, :2], axis=1
    )
    tv = gps.t_us[gps.valid & ((gps.flags & np.uint16(RowFlag.GPS_HELD)) == 0)]
    j = np.clip(np.searchsorted(tv, t) - 1, 0, None)
    gap_before = np.where(np.searchsorted(tv, t) > 0, (t - tv[j]) * 1e-6, np.nan)
    v, vok = ref.velocity_w(t - lat_us, half_window_us=500_000)
    kf = np.clip(np.searchsorted(e.t_us, t, side="right") - 1, 0, len(e.t_us) - 1)
    fe = e.pos_ne[kf] - ref.pose_at(t)[0][:, :2]
    fixes = pd.DataFrame(
        {
            "t_us": t,
            "accepted": g["accepted"],
            "nis": g["nis"],
            "innN": g["innovation"][:, 0],
            "innE": g["innovation"][:, 1],
            "sqrtS": np.sqrt((g["S"][:, 0, 0] + g["S"][:, 1, 1]) / 2),
            "fix_err": fix_err,
            "gap_before_s": gap_before,
            "speed": np.where(vok, np.hypot(v[:, 0], v[:, 1]), np.nan),
            "mode": gps.mode[row],
            "filter_err": np.linalg.norm(fe, axis=1),
        }
    )
    fixes = fixes[fixes.t_us >= score_from].reset_index(drop=True)
    good = fixes.fix_err <= P.evaluation.scorecard.gps_good_fix_m

    # events
    spans = [(a, b) for a, b in natural_outage_spans(streams, OUTAGE_S) if a >= score_from]
    oe = []
    for a, b in spans:
        w = fixes[(fixes.t_us >= b) & (fixes.t_us < b + int(AFTER_S * 1e6))]
        after = trace[(trace.t_us >= b) & (trace.t_us <= b + 60_000_000)]
        oe.append(
            {
                "date": date.isoformat(),
                "t_end_us": b,
                "gap_s": (b - a) * 1e-6,
                "fixes_15s": len(w),
                "accepted_15s": int(w.accepted.sum()),
                "fix_err_max_15s": float(w.fix_err.max()) if len(w) else np.nan,
                "bad_fix_frac_15s": float((w.fix_err > 10).mean()) if len(w) else np.nan,
                "accepted_bad_15s": int((w.accepted & (w.fix_err > 10)).sum()),
                "filter_err_at_end": _err_at(trace, b, 0),
                "filter_err_15s": _err_at(trace, b, 15),
                "filter_err_60s": _err_at(trace, b, 60),
                "filter_err_max_60s": float(after.err.max()) if len(after) else np.nan,
                "nees_max_60s": float(after.nees.max()) if len(after) else np.nan,
            }
        )
    gross = fixes[fixes.accepted & (fixes.fix_err > 10)].assign(date=date.isoformat())
    lock = []
    rej_good = (~fixes.accepted) & good
    # lock-out as in the scorecard: from the first rejected good fix after an accepted fix
    # until the next accepted fix
    start = None
    for i, (acc, rg) in enumerate(zip(fixes.accepted, rej_good, strict=True)):
        if acc and start is not None:
            lock.append((start, i))
            start = None
        elif rg and start is None:
            start = i
    lockouts = [
        {
            "date": date.isoformat(),
            "t_start_us": int(fixes.t_us[a]),
            "length_s": (fixes.t_us[b] - fixes.t_us[a]) * 1e-6,
            "rejected_good": int(rej_good[a:b].sum()),
            "filter_err_max": float(fixes.filter_err[a : b + 1].max()),
        }
        for a, b in lock
    ]
    exc = [
        {
            "date": date.isoformat(),
            "t_start_us": int(trace.t_us[a]),
            "length_s": (trace.t_us[b] - trace.t_us[a]) * 1e-6 + 1.0,
            "err_max": float(trace.err[a : b + 1].max()),
            "nees_max": float(trace.nees[a : b + 1].max()),
            "since_outage_end_s": float(
                min(
                    [(trace.t_us[a] - x) * 1e-6 for _, x in spans if x <= trace.t_us[a]],
                    default=np.nan,
                )
            ),
        }
        for a, b in _runs(trace.t_us.values, (trace.nees > EXCURSION).values)
    ]
    hours = len(trace) / 3600
    ses = {
        "date": date.isoformat(),
        "hours": hours,
        "err_median": float(trace.err.median()),
        "err_p95": float(trace.err.quantile(0.95)),
        "err_max": float(trace.err.max()),
        "nees_mean": float(trace.nees.mean()),
        "nees_cov95": float((trace.nees <= chi2.ppf(0.95, 2)).mean()),
        "excursion_frac": float((trace.nees > EXCURSION).mean()),
        "excursion_longest_s": max([x["length_s"] for x in exc], default=0.0),
        "excursion_n": len(exc),
        "lockout_longest_s": max([x["length_s"] for x in lockouts], default=0.0),
        "lockout_total_s": sum(x["length_s"] for x in lockouts),
        "accepted_gt10m": int((fixes.accepted & (fixes.fix_err > 10)).sum()),
        "accepted_gt20m": int((fixes.accepted & (fixes.fix_err > 20)).sum()),
        "outage_ends": len(spans),
        "recoveries": res.gnss_recoveries,
        "reacquisitions": res.gnss_reacquisitions,
    }
    return {
        "session": ses,
        "outage_ends": oe,
        "gross": gross,
        "lockouts": lockouts,
        "excursions": exc,
        "fixes": fixes.assign(date=date.isoformat()),
        "trace": trace.assign(date=date.isoformat()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--extra", action="append", default=[], help="extra dates (diagnosis only)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=None, help="smoke test only")
    ap.add_argument("--dates", nargs="*", default=None, help="subset (default: all 22)")
    a = ap.parse_args()
    train = sorted(load_split().dates(Split.TRAIN))
    if a.dates:
        train = [d for d in train if d.isoformat() in a.dates]
    dates = train + [dt.date.fromisoformat(d) for d in a.extra]
    out = repo_root() / "reports" / "phase3_baseline" / "gps_failures" / a.tag
    big = data_dir() / "derived" / "gps_failures" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "tag": a.tag,
                "overrides": a.override,
                "dates": [d.isoformat() for d in dates],
                "git": git_state(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "parameters": load_parameters(overrides=a.override).model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one_session, [(d, a.override, a.max_minutes) for d in dates]))
    pd.DataFrame([r["session"] for r in res]).to_csv(
        out / "sessions.csv", index=False, float_format="%.4g"
    )
    for key in ("outage_ends", "lockouts", "excursions"):
        pd.DataFrame([x for r in res for x in r[key]]).to_csv(
            out / f"{key}.csv", index=False, float_format="%.4g"
        )
    pd.concat([r["gross"] for r in res]).to_csv(out / "gross.csv", index=False, float_format="%.4g")
    pd.concat([r["fixes"] for r in res]).to_pickle(big / "fixes.pkl")
    pd.concat([r["trace"] for r in res]).to_pickle(big / "trace.pkl")
    print(f"{len(dates)} sessions in {(time.time() - t0) / 60:.1f} min -> {out}")
    print(pd.DataFrame([r["session"] for r in res]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
