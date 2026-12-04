"""WP7 final evaluation on the validation days (plans/PHASE_3_COMPLETION.md WP7; D4, D29).

    uv run python scripts/wp7_validation.py [--out DIR] [--workers 10]
    uv run python scripts/wp7_validation.py --smoke --out DIR   # a training day, 12 min

One pass over both validation days (D4: used at the WP3 confirmation and here; never for
tuning). Configurations:

- ``baseline``: the frozen configuration (``configs/parameters.yaml``, D29) in three modes:
  all sensors (``gps``), injected GPS outages (``outages``), no GPS (``nogps``);
- ``baseline-no-nhc``: the same without the lateral (non-holonomic) constraint
  (``configs/experiments/no_nhc.yaml``), three modes;
- ``wp5-tuned``: the WP5 search optimum (``reports/phase3_baseline/wp5/final_overrides.yaml``;
  **not adopted**, D29) in ``gps`` and ``outages`` modes. It shows whether the search's gain
  holds on unseen days: a reference for Phase 4, not a candidate.

Comparison methods (the Phase 2 reference points, same scoring window): raw GPS and NCLT wheel
odometry; in the injected outages, NCLT odometry re-anchored on the true pose at each outage
start (diagnostic, non-causal). The no-GPS dead-reckoning band (D1) for ``baseline``, 4
reference starts per day. The D1 and D22 checks per configuration and mode, pooled and per day.

Outputs (``--out``, default reports/phase3_baseline/wp7/): ``sessions.csv``, ``summary.csv``,
``summary_by_day.csv``, ``comparisons.csv``, ``outage_curves.json``, ``dr_runs.csv``,
``dr_summary.csv``, figures, ``summary.md``, ``provenance.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lase.data.calibration import load_calibration
from lase.data.session import load_diagnostics, load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.evaluation.baselines import gps_baseline, odometry_baseline, odometry_reanchored
from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.estimate import reference_samples
from lase.evaluation.outages import OutageCurves
from lase.evaluation.plots import plot_errors_vs_time, plot_outage_growth, plot_trajectories
from lase.evaluation.report import evaluate_estimate
from lase.filter.experiment import Mode, run_dr_consistency, run_session, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

ALL_MODES: tuple[Mode, ...] = ("gps", "outages", "nogps")
DR_STARTS_MIN = (5.0, 15.0, 25.0, 35.0)  # as scripts/dr_consistency.py
TUNED = repo_root() / "reports" / "phase3_baseline" / "wp5" / "final_overrides.yaml"


def configurations() -> dict[str, tuple[Parameters, tuple[Mode, ...]]]:
    return {
        "baseline": (load_parameters(), ALL_MODES),
        "baseline-no-nhc": (load_parameters(overrides=["no_nhc"]), ALL_MODES),
        "wp5-tuned": (load_parameters(overrides=[TUNED]), ("gps", "outages")),
    }


def _job(args: tuple[Any, ...]) -> tuple[Any, ...]:
    import torch

    torch.set_num_threads(1)
    tag, date, mode, P, max_minutes = args
    try:
        row, nodes, rep, est, spans, _nat = run_session(
            date,
            P.filter,
            mode,
            max_minutes=max_minutes,
            return_details=True,
            params=P,
            with_scorecard=True,
        )
        return tag, row, nodes, rep, est, spans
    except Exception as exc:  # keep the other runs; the failure shows in the tables
        return (
            tag,
            {"date": date.isoformat(), "mode": mode, "error": repr(exc)},
            None,
            None,
            None,
            [],
        )


def _merge(curves: list[OutageCurves | None]) -> OutageCurves | None:
    cs = [c for c in curves if c is not None and len(c.errors_m)]
    if not cs:
        return None
    return OutageCurves(
        offsets_s=cs[0].offsets_s,
        errors_m=np.concatenate([c.errors_m for c in cs]),
        durations_s=np.concatenate([c.durations_s for c in cs]),
        final_error_m=np.concatenate([c.final_error_m for c in cs]),
    )


def _f(x: Any, nd: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "-" if not math.isfinite(v) else f"{v:.{nd}f}"


def _checks(r: pd.Series) -> str:
    """D1 / D22 verdict of a pooled row; without GPS only the no-GPS band applies (D1)."""
    if r.get("mode") == "nogps":
        return "n/a (no-GPS band)"
    checks = {str(k): bool(v) for k, v in r.items() if str(k).startswith("pass_")}
    failed = [k.removeprefix("pass_") for k, ok in checks.items() if not ok]
    return "all pass" if checks and not failed else "FAIL " + ", ".join(failed)


def comparisons(
    dates: list[dt.date],
    P: Parameters,
    spans_by_day: dict[str, list[tuple[int, int]]],
    max_min: float | None,
) -> tuple[list[dict[str, Any]], OutageCurves | None]:
    """Raw GPS and NCLT odometry on the filter's scoring window; re-anchored odometry curves."""
    cal = load_calibration()
    rows, curves = [], []
    for d in dates:
        s, ref, diag = (
            load_inputs(d, cal, P.data.limits),
            load_reference_for(d),
            load_diagnostics(d),
        )
        t_ref0 = int(ref.gt.t_us[ref.gt.valid][0])
        t_ic = t_ref0 + int(P.filter.init.start_offset_s * 1e6)
        t_end = int(s.imu.t_us[-1])
        if max_min is not None:
            t_end = min(t_end, t_ic + int(max_min * 60e6))
        win = (t_ic + int(P.evaluation.score_start_after_init_s * 1e6), t_end)
        for est in (gps_baseline(s, cal), odometry_baseline(diag.odometry_100hz, ref)):
            rows.append(
                {
                    "config": est.name,
                    "date": d.isoformat(),
                    "mode": "comparison",
                    **evaluate_estimate(est, ref, t_window=win).row(),
                }
            )
        spans = spans_by_day.get(d.isoformat(), [])
        if spans:
            reanch = odometry_reanchored(diag.odometry_100hz, ref, spans)
            rep = evaluate_estimate(reanch, ref, t_window=win, injected_spans=spans)
            curves.append(rep.injected_outages)
    return rows, _merge(curves)


def write_summary(
    out: Path,
    sessions: pd.DataFrame,
    summary: pd.DataFrame,
    by_day: pd.DataFrame,
    comp: pd.DataFrame,
    curves: dict[str, OutageCurves],
    dr: dict[str, Any] | None,
    dr_summ: pd.DataFrame | None,
    pilot: pd.DataFrame | None,
) -> None:
    L = [
        "# WP7: final evaluation on the validation days",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}. `baseline` is the frozen configuration "
        "(D29); `wp5-tuned` is the WP5 search optimum, not adopted, shown as the Phase 4 "
        "reference. Graph-node horizontal error; NEES ideal 2, cov95 ideal 0.95.",
        "",
        "## Pooled over both days (D1 / D22 checks)",
        "",
        "| configuration | mode | median m | mean m | p95 m | max m | heading RMSE deg | NEES mean | "
        "cov95 | excursion longest s | good fixes locked out | checks |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        m = (sessions["config"] == r["config"]) & (sessions["mode"] == r["mode"])
        r["nodes_pos_max_m"] = sessions.loc[m, "nodes_pos_max_m"].max() if m.any() else np.nan
        L.append(
            f"| `{r['config']}` | {r['mode']} | {_f(r.get('nodes_pos_median_m'))} | "
            f"{_f(r.get('nodes_pos_mean_m'))} | {_f(r.get('nodes_pos_p95_m'))} | "
            f"{_f(r.get('nodes_pos_max_m'))} | {_f(r.get('nodes_heading_rmse_deg'))} | "
            f"{_f(r.get('nodes_nees_pos_mean'))} | {_f(r.get('nodes_nees_pos_cov95'), 3)} | "
            f"{_f(r.get('nodes_nees_pos_excursion_longest_s'), 0)} | "
            f"{_f(r.get('gps_lockout_good_fixes_max'), 0)} | {_checks(r)} |"
        )
    L += [
        "",
        "(Without GPS the D1 / D22 GPS-mode checks do not apply; that mode is judged by the no-GPS band below.)",
        "",
        "## Per day",
        "",
        "| configuration | day | mode | median m | p95 m | max m | heading RMSE deg | NEES mean | "
        "cov95 | inj. outage median at 60 / 120 s m | checks |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in by_day.iterrows():
        s = sessions[
            (sessions["config"] == r["config"])
            & (sessions["date"] == r["date"])
            & (sessions["mode"] == r["mode"])
        ]
        o60 = (
            s["inj_outage_med_at_60s_m"].iloc[0]
            if "inj_outage_med_at_60s_m" in s and len(s)
            else np.nan
        )
        o120 = (
            s["inj_outage_med_at_120s_m"].iloc[0]
            if "inj_outage_med_at_120s_m" in s and len(s)
            else np.nan
        )
        mx = s["nodes_pos_max_m"].iloc[0] if "nodes_pos_max_m" in s and len(s) else np.nan
        L.append(
            f"| `{r['config']}` | {r['date']} | {r['mode']} | {_f(r.get('nodes_pos_median_m'))} | "
            f"{_f(r.get('nodes_pos_p95_m'))} | {_f(mx)} | "
            f"{_f(r.get('nodes_heading_rmse_deg'))} | {_f(r.get('nodes_nees_pos_mean'))} | "
            f"{_f(r.get('nodes_nees_pos_cov95'), 3)} | "
            f"{_f(o60)} / {_f(o120)} | {_checks(r)} |"
        )
    L += [
        "",
        "## Comparison methods (same scoring window)",
        "",
        "| method | day | median m | p95 m | max m | heading RMSE deg |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in comp.iterrows():
        L.append(
            f"| {r['config']} | {r['date']} | {_f(r.get('nodes_pos_median_m'))} | "
            f"{_f(r.get('nodes_pos_p95_m'))} | {_f(r.get('nodes_pos_max_m'))} | "
            f"{_f(r.get('nodes_heading_rmse_deg'))} |"
        )
    if pilot is not None and len(pilot):
        L += [
            "",
            "## Against the Phase 3 pilot baseline (15 November, `baseline-a-pilot`)",
            "",
            "| day | mode | pilot median / p95 m | now median / p95 m | pilot heading deg | now heading deg |",
            "|---|---|---|---|---|---|",
        ]
        for _, p in pilot.iterrows():
            n = sessions[
                (sessions["config"] == "baseline")
                & (sessions["date"] == p["date"])
                & (sessions["mode"] == p["mode"])
            ]
            if not len(n):
                continue
            n = n.iloc[0]
            L.append(
                f"| {p['date']} | {p['mode']} | {_f(p['nodes_pos_median_m'])} / {_f(p['nodes_pos_p95_m'])} | "
                f"{_f(n.get('nodes_pos_median_m'))} / {_f(n.get('nodes_pos_p95_m'))} | "
                f"{_f(p['nodes_heading_rmse_deg'])} | {_f(n.get('nodes_heading_rmse_deg'))} |"
            )
    L += [
        "",
        "## Injected outages: error since the outage start (both days pooled)",
        "",
        "| method | n | median at 10 / 30 / 60 / 120 s m | p90 at 60 / 120 s m |",
        "|---|---|---|---|",
    ]
    for name, c in curves.items():
        off = list(c.offsets_s)
        med, p90 = c.percentile(50), c.percentile(90)

        def at(arr: np.ndarray, s: float, off: list[float] = off) -> float:
            return float(arr[off.index(s)]) if s in off else math.nan

        L.append(
            f"| {name} | {len(c.errors_m)} | {_f(at(med, 10))} / {_f(at(med, 30))} / "
            f"{_f(at(med, 60))} / {_f(at(med, 120))} | {_f(at(p90, 60))} / {_f(at(p90, 120))} |"
        )
    if dr is not None and dr_summ is not None:
        L += [
            "",
            "## No-GPS dead-reckoning band (`baseline`; D1: normalised RMS 0.7-1.5 at every horizon)",
            "",
            f"Score (mean abs ln z) {_f(dr['score'], 3)}, in band: {'yes' if dr['in_band'] else 'no'}, "
            f"z from {_f(dr['z_min'])} to {_f(dr['z_max'])}.",
            "",
            "| horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in dr_summ.iterrows():
            L.append(
                f"| {r['horizon_s']:g} | {int(r['n'])} | {_f(r['z_along_rms'])} | "
                f"{_f(r['z_cross_rms'])} | {_f(math.sqrt(r['nees_head_mean']))} | "
                f"{_f(r['err_along_rms_m'])} | {_f(r['err_cross_rms_m'])} |"
            )
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "phase3_baseline" / "wp7"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument(
        "--smoke", action="store_true", help="one training day, 12 min (no validation data)"
    )
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = configurations()
    P = runs["baseline"][0]
    if a.smoke:
        dates, max_min = [next(iter(P.evaluation.dev_sessions))], 12.0
    else:
        dates, max_min = sorted(load_split().dates(Split.VALIDATION)), None
    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"{time.strftime('%H:%M')} wp7: {[d.isoformat() for d in dates]}, {list(runs)}", flush=True
    )

    jobs = [
        (tag, d, m, Pc, max_min) for tag, (Pc, modes) in runs.items() for d in dates for m in modes
    ]
    results: dict[tuple[str, str, str], tuple[Any, ...]] = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            tag, row, nodes, rep, est, spans = f.result()
            results[(tag, row["date"], row["mode"])] = (row, nodes, rep, est, spans)
            status = row.get("error", f"{row.get('wall_s', 0):.0f} s")
            print(
                f"[{time.time() - t0:6.0f} s] {k}/{len(jobs)} {tag} {row['date']} {row['mode']} ({status})",
                flush=True,
            )

    # sessions and pooled / per-day summaries with the D1 / D22 checks
    sess_rows, summ_rows, day_rows = [], [], []
    for tag, (Pc, modes) in runs.items():
        res = [
            (results[(tag, d.isoformat(), m)][0], results[(tag, d.isoformat(), m)][1])
            for d in dates
            for m in modes
        ]
        sess_rows += [{"config": tag, **r} for r, _ in res]
        summ_rows += [{"config": tag, **s} for s in summarize_scorecard(res, list(modes), Pc)]
        for d in dates:
            sub = [(r, n) for r, n in res if r["date"] == d.isoformat()]
            day_rows += [
                {"config": tag, "date": d.isoformat(), **s}
                for s in summarize_scorecard(sub, list(modes), Pc)
            ]

    def plain(rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(
            [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]
        )

    sessions, summary, by_day = plain(sess_rows), plain(summ_rows), plain(day_rows)
    sessions.to_csv(out / "sessions.csv", index=False, float_format="%.6g")
    summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    by_day.to_csv(out / "summary_by_day.csv", index=False, float_format="%.6g")

    # comparison methods
    spans_by_day = {
        d.isoformat(): results[("baseline", d.isoformat(), "outages")][4] for d in dates
    }
    comp_rows, oracle = comparisons(dates, P, spans_by_day, max_min)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "comparisons.csv", index=False, float_format="%.6g")

    # injected-outage curves
    curves: dict[str, OutageCurves] = {}
    for tag in runs:
        reps = [results[(tag, d.isoformat(), "outages")][2] for d in dates]
        merged = _merge([r.injected_outages if r is not None else None for r in reps])
        if merged is not None:
            curves[tag] = merged
    if oracle is not None:
        curves["NCLT odometry re-anchored (diagnostic)"] = oracle
    if curves:
        plot_outage_growth(
            curves, out / "outage_growth.png", "Injected GPS outages, validation days"
        )
    (out / "outage_curves.json").write_text(
        json.dumps(
            {
                k: {
                    "n": len(c.errors_m),
                    "offsets_s": np.asarray(c.offsets_s).tolist(),
                    "median_m": np.round(c.percentile(50), 3).tolist(),
                    "p90_m": np.round(c.percentile(90), 3).tolist(),
                }
                for k, c in curves.items()
            },
            indent=1,
        )
        + "\n"
    )

    # figures per day (baseline)
    for d in dates:
        day = d.isoformat()
        ref = load_reference_for(d)
        nodes = reference_samples(ref, "nodes")
        r = {m: results[("baseline", day, m)] for m in ALL_MODES}
        if all(v[3] is not None for v in r.values()):
            plot_trajectories(
                nodes,
                [r["gps"][3], r["nogps"][3]],
                out / f"trajectories_{day}.png",
                f"Baseline, {day}",
            )
            plot_errors_vs_time(
                {
                    "all sensors": r["gps"][2].dense_errors,
                    "injected outages": r["outages"][2].dense_errors,
                    "no GPS": r["nogps"][2].dense_errors,
                },
                out / f"errors_{day}.png",
                spans=r["outages"][4],
                title=f"Horizontal error, {day} (shaded: injected outages)",
            )

    # no-GPS band (baseline)
    horizons = P.evaluation.acceptance.dr_horizons_s
    starts: tuple[float, ...] = DR_STARTS_MIN
    if a.smoke:
        horizons, starts = tuple(h for h in horizons if h <= 60.0), DR_STARTS_MIN[:1]
    dr_rows = run_dr_consistency({"baseline": P.filter}, dates, horizons, starts, P, a.workers)
    dr_df = pd.DataFrame(dr_rows)
    dr_df.to_csv(out / "dr_runs.csv", index=False, float_format="%.6g")
    dr_summ = summarize_dr(dr_df) if len(dr_df) else None
    dr = None
    if dr_summ is not None:
        dr_summ.to_csv(out / "dr_summary.csv", index=False, float_format="%.5g")
        dr = band_score(dr_summ, "baseline")

    pilot_path = repo_root() / "reports" / "phase3_baseline" / "validation_runs.csv"
    pilot = None
    if pilot_path.exists() and not a.smoke:
        pilot = pd.read_csv(pilot_path)
        pilot = pilot[pilot["config"] == "eskf-baseline"]
    write_summary(out, sessions, summary, by_day, comp, curves, dr, dr_summ, pilot)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "dates": [d.isoformat() for d in dates],
                "configurations": {
                    t: {"modes": list(m), "filter": Pc.filter.model_dump(mode="json")}
                    for t, (Pc, m) in runs.items()
                },
                "tuned_overrides": str(TUNED.relative_to(repo_root())),
                "smoke": a.smoke,
                "git": git_state(),
                "started": started,
                "minutes": round((time.time() - t0) / 60, 1),
            },
            indent=1,
        )
        + "\n"
    )
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
