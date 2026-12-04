"""WP5 finalists (plans/PHASE_3_COMPLETION.md, WP5 "Finalists"; D1, D2, D22, D24, D25).

    uv run python scripts/wp5_finalists.py [--out DIR] [--workers N] [--steps scorecard,dr,report]
        [--only reference,final]
    uv run python scripts/wp5_finalists.py --smoke --out DIR   # 2 days x 12 min, end to end

Runs after the coordinate search (``scripts/wp5_search.py``), on its output folder:

1. **scorecard**: every finalist on all 22 training days in both modes (GPS, injected outages):
   - ``reference``: the search's starting configuration (``s0-reference``);
   - ``final``: the search result (``final_overrides.yaml``);
   - ``first-pass``: the base after stage s5, only when the second pass (s6) changed it.
   One worker pool per finalist, so a finished finalist is never rerun. The graph-node arrays
   are kept (``nodes/``), so any subset of days can be pooled again exactly.
2. **dr**: the no-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon of
   ``evaluation.acceptance.dr_horizons_s``) for every finalist, 4 reference starts per
   training day (as ``scripts/dr_consistency.py``).
3. **report**: ``finalists/report.md`` and ``finalists/report.json``:
   - J of each finalist against the reference in both modes (the WP5 objective, D24), with
     the per-day tuning rule;
   - median and p95 changes (D2: at most 5% worse);
   - the D1 and D22 checks on all 22 days;
   - the split-half stability check: the days in date order, alternately into halves A and
     B; select the best finalist on one half (J in outage mode, the screening objective) and
     check it on the other, both ways;
   - the no-GPS band, on all training days and on the development days alone.

Adopting the final configuration into ``configs/parameters.yaml`` is the user's decision.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.objective import ObjectiveSettings, verdict
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

MODES = ("gps", "outages")
SELECT_MODE = "outages"  # the screening objective (D25)
DR_STARTS_MIN = (5.0, 15.0, 25.0, 35.0)  # as scripts/dr_consistency.py
FIRST_PASS_STAGES = ("s1", "s2", "s3", "s4", "s5")
D2_MAX_LOSS = 0.05  # D2: median or p95 at most 5% worse
STEPS = ("scorecard", "dr", "report")

Results = list[tuple[dict[str, Any], dict[str, np.ndarray] | None]]


def nest(flat: dict[str, Any]) -> dict[str, Any]:
    """Dotted overrides -> nested dictionary (as ``scripts/wp5_search.py``)."""
    out: dict[str, Any] = {}
    for path, v in sorted(flat.items()):
        node = out
        *head, last = path.split(".")
        for k in head:
            node = node.setdefault(k, {})
        node[last] = v
    return out


def _yaml(p: Path) -> dict[str, Any]:
    return yaml.safe_load(p.read_text()) or {}


def finalists(out: Path) -> dict[str, dict[str, Any]]:
    """Finalist name -> nested overrides, from the search folder."""
    fin = out / "final_overrides.yaml"
    if not fin.exists():
        raise SystemExit(f"{fin} missing: the search has not finished")
    ref, final = _yaml(out / "s0-reference" / "override.yaml"), _yaml(fin)
    res = {"reference": ref}
    if final != ref:
        res["final"] = final
    log = json.loads((out / "search_log.json").read_text())
    first = [d for d in log["decisions"] if d["stage"] in FIRST_PASS_STAGES]
    if first:
        fp = nest(first[-1]["base_overrides"])
        if fp not in (ref, final):
            res["first-pass"] = fp
    return res


def objective_settings(P: Parameters) -> ObjectiveSettings:
    o = P.evaluation.objective
    return ObjectiveSettings(
        o.w_median,
        o.w_mean,
        o.w_p90,
        o.outage_weight,
        o.min_gain_frac,
        o.min_days_frac,
        o.max_day_loss_frac,
    )


# --------------------------------------------------------------------------- scorecards


def run_finalist(
    d: Path,
    name: str,
    overrides: dict[str, Any],
    dates: list[dt.date],
    workers: int,
    max_minutes: float | None,
) -> None:
    if (d / "summary.csv").exists():
        if _yaml(d / "override.yaml") != overrides:
            raise SystemExit(f"{d}: finished run has a different configuration; move it away")
        print(f"{time.strftime('%H:%M')} {name}: cached", flush=True)
        return
    (d / "nodes").mkdir(parents=True, exist_ok=True)
    (d / "override.yaml").write_text(yaml.safe_dump(overrides, sort_keys=True))
    P = load_parameters(overrides=[d / "override.yaml"])
    print(f"{time.strftime('%H:%M')} {name}: {len(dates)} days x {len(MODES)} modes", flush=True)
    t0 = time.time()
    res = run_scorecards({name: P}, dates, list(MODES), workers, max_minutes)[name]
    for row, nodes in res:
        if nodes is not None:
            np.savez_compressed(d / "nodes" / f"{row['mode']}_{row['date']}.npz", **nodes)
    pd.DataFrame([r for r, _ in res]).to_csv(d / "sessions.csv", index=False, float_format="%.6g")
    summary = summarize_scorecard(res, list(MODES), P)
    pd.DataFrame(summary).to_csv(d / "summary.csv", index=False, float_format="%.6g")
    (d / "provenance.json").write_text(
        json.dumps(
            {
                "finalist": name,
                "overrides": overrides,
                "dates": [x.isoformat() for x in dates],
                "modes": list(MODES),
                "max_minutes": max_minutes,
                "minutes": round((time.time() - t0) / 60, 1),
                "git": git_state(),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "parameters": P.model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{time.strftime('%H:%M')} {name}: done in {(time.time() - t0) / 60:.0f} min", flush=True)


def load_results(d: Path) -> Results:
    sess = pd.read_csv(d / "sessions.csv")
    out: Results = []
    for _, r in sess.iterrows():
        row = r.to_dict()
        row["date"] = str(row["date"])
        f = d / "nodes" / f"{row['mode']}_{row['date']}.npz"
        out.append((row, dict(np.load(f)) if f.exists() else None))
    return out


def pooled(
    res: Results, mode: str, days: list[str], P: Parameters
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Pooled row and per-session rows of one mode over ``days``."""
    sub = [(r, n) for r, n in res if r["date"] in days and r["mode"] == mode]
    row = summarize_scorecard(sub, [mode], P)[0]  # type: ignore[arg-type]
    return row, {r["date"]: r for r, n in sub if n is not None}


# --------------------------------------------------------------------------- dr band


def run_dr(
    d: Path,
    fdirs: dict[str, Path],
    dates: list[dt.date],
    P: Parameters,
    workers: int,
    smoke: bool,
) -> None:
    if (d / "summary.csv").exists() and set(pd.read_csv(d / "summary.csv")["variant"]) == set(
        fdirs
    ):
        print(f"{time.strftime('%H:%M')} dr: cached", flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    cfgs = {n: load_parameters(overrides=[f / "override.yaml"]).filter for n, f in fdirs.items()}
    horizons = P.evaluation.acceptance.dr_horizons_s
    starts = DR_STARTS_MIN
    if smoke:
        horizons, starts = tuple(h for h in horizons if h <= 60.0), DR_STARTS_MIN[:1]
    print(
        f"{time.strftime('%H:%M')} dr: {len(cfgs)} finalists x {len(dates)} days x "
        f"{len(starts)} starts",
        flush=True,
    )
    rows = run_dr_consistency(cfgs, dates, horizons, starts, P, workers, run_margin_min=0.5)
    df = pd.DataFrame(rows)
    df.to_csv(d / "runs.csv", index=False, float_format="%.6g")
    summarize_dr(df).to_csv(d / "summary.csv", index=False, float_format="%.5g")
    print(f"{time.strftime('%H:%M')} dr: done", flush=True)


# --------------------------------------------------------------------------- report


def _pct(c: float, r: float) -> float:
    return 100.0 * (c / r - 1.0) if r else math.nan


def _f(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "-" if not math.isfinite(v) else f"{v:.{nd}f}"


def report(
    fdir: Path, names: list[str], dates: list[dt.date], dev: list[str], P: Parameters
) -> None:
    s = objective_settings(P)
    days = [x.isoformat() for x in sorted(dates)]
    halves = {"A": days[0::2], "B": days[1::2]}
    res = {n: load_results(fdir / n) for n in names}
    cands = [n for n in names if n != "reference"]
    rep: dict[str, Any] = {"finalists": names, "days": days, "halves": halves, "modes": {}}
    lines = [
        "# WP5 finalists",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}. {len(days)} training days, modes "
        f"{', '.join(MODES)}. J is relative to `reference` (1 = reference, lower is better; "
        "D24). The tuning rule: J more than 1% better and better on at least 75% of the days.",
        "",
    ]
    for n in names:
        lines += [f"- `{n}`: `{json.dumps(_yaml(fdir / n / 'override.yaml'), sort_keys=True)}`"]
    lines.append("")

    for mode in MODES:
        ref_row, ref_sess = pooled(res["reference"], mode, days, P)
        mrep: dict[str, Any] = {}
        lines += [
            f"## Mode: {mode}",
            "",
            "| finalist | median m | mean m | p90 m | p95 m | NEES mean | cov95 | excursion longest s | "
            "lock-out good fixes max | failed | checks |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        rows = {}
        for n in names:
            row, sess = pooled(res[n], mode, days, P)
            rows[n] = (row, sess)
            checks = {k: bool(v) for k, v in row.items() if str(k).startswith("pass_")}
            failed = [k for k, ok in checks.items() if not ok]
            lines.append(
                f"| `{n}` | {_f(row.get('nodes_pos_median_m'))} | {_f(row.get('nodes_pos_mean_m'))} | "
                f"{_f(row.get('nodes_pos_p90_m'))} | {_f(row.get('nodes_pos_p95_m'))} | "
                f"{_f(row.get('nodes_nees_pos_mean'), 2)} | {_f(row.get('nodes_nees_pos_cov95'), 3)} | "
                f"{_f(row.get('nodes_nees_pos_excursion_longest_s'), 0)} | "
                f"{_f(row.get('gps_lockout_good_fixes_max'), 0)} | {int(row.get('failed_sessions', 0))} | "
                f"{'all pass' if checks and not failed else 'FAIL ' + ', '.join(failed)} |"
            )
            mrep[n] = {
                "pooled": {k: v for k, v in row.items() if not isinstance(v, np.ndarray)},
                "checks": checks,
            }
        lines.append("")
        if cands:
            lines += [
                "| finalist | J | J_track | J_outage | days better | rule | median change | "
                "p95 change | D2 (≤ 5% worse) |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        for n in cands:
            row, sess = rows[n]
            v = verdict(row, ref_row, sess, ref_sess, s)
            dm = _pct(row["nodes_pos_median_m"], ref_row["nodes_pos_median_m"])
            d95 = _pct(row["nodes_pos_p95_m"], ref_row["nodes_pos_p95_m"])
            d2 = dm <= 100 * D2_MAX_LOSS and d95 <= 100 * D2_MAX_LOSS
            lines.append(
                f"| `{n}` | {_f(v['J'], 4)} | {_f(v['J_track'], 4)} | {_f(v['J_outage'], 4)} | "
                f"{v['days_improved']}/{v['days']} | {'pass' if v['better'] else 'fail'} | "
                f"{dm:+.1f}% | {d95:+.1f}% | {'ok' if d2 else 'FAIL'} |"
            )
            mrep[n].update(
                {
                    "J": v["J"],
                    "J_track": v["J_track"],
                    "J_outage": v["J_outage"],
                    "days_improved": v["days_improved"],
                    "days": v["days"],
                    "rule": v["better"],
                    "per_day": v["per_day"],
                    "median_change_pct": dm,
                    "p95_change_pct": d95,
                    "d2_ok": d2,
                }
            )
        if cands:
            lines += ["", "Per-day J:", "", "| day | " + " | ".join(cands) + " |"]
            lines.append("|---|" + "---|" * len(cands))
            for day in days:
                lines.append(
                    f"| {day}{' (dev)' if day in dev else ''} | "
                    + " | ".join(_f(mrep[n]["per_day"].get(day, math.nan), 4) for n in cands)
                    + " |"
                )
        lines.append("")

        # split-half: J of every candidate on each half; select on one, check on the other
        half_rows = []
        hrep: dict[str, Any] = {}
        for h, hdays in halves.items():
            r_row, r_sess = pooled(res["reference"], mode, hdays, P)
            hrep[h] = {"reference": {"J": 1.0}}
            for n in cands:
                c_row, c_sess = pooled(res[n], mode, hdays, P)
                v = verdict(c_row, r_row, c_sess, r_sess, s)
                hrep[h][n] = {
                    "J": v["J"],
                    "days_improved": v["days_improved"],
                    "days": v["days"],
                    "rule": v["better"],
                }
                half_rows.append(
                    f"| {h} | `{n}` | {_f(v['J'], 4)} | {v['days_improved']}/{v['days']} | "
                    f"{'pass' if v['better'] else 'fail'} |"
                )
        mrep["split_half"] = hrep
        if cands:
            lines += [
                f"Split-half (A: {len(halves['A'])} days, B: {len(halves['B'])} days; alternate "
                "days in date order):",
                "",
                "| half | finalist | J | days better | rule |",
                "|---|---|---|---|---|",
                *half_rows,
                "",
            ]
        rep["modes"][mode] = mrep

    # selection on one half, check on the other (screening mode)
    if cands:
        sh = rep["modes"][SELECT_MODE]["split_half"]
        sel_lines, sel = [], {}
        for a, b in (("A", "B"), ("B", "A")):
            best = min(sh[a], key=lambda n: sh[a][n]["J"])
            chk = sh[b][best]
            best_b = min(sh[b], key=lambda n: sh[b][n]["J"])
            sel[f"{a}->{b}"] = {"selected": best, "check": chk, "best_on_other": best_b}
            check = (
                "keep the reference"
                if best == "reference"
                else f"J {_f(chk['J'], 4)}, rule {'pass' if chk.get('rule', False) else 'fail'}"
            )
            sel_lines.append(
                f"- select on {a}: `{best}` (J {_f(sh[a][best]['J'], 4)}); on {b}: {check}; "
                f"best on {b}: `{best_b}`"
            )
        agree = sel["A->B"]["selected"] == sel["B->A"]["selected"]
        rep["selection"] = {**sel, "agree": agree}
        lines += [
            f"## Split-half selection ({SELECT_MODE} mode)",
            "",
            *sel_lines,
            f"- **{'stable' if agree else 'not stable'}**: "
            f"{'both halves select the same finalist' if agree else 'the halves select different finalists'}",
            "",
        ]

    dr = fdir / "dr" / "summary.csv"
    if dr.exists():
        runs = pd.read_csv(fdir / "dr" / "runs.csv")
        runs["date"] = runs["date"].astype(str)
        lines += [
            "## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)",
            "",
        ]
        rep["dr"] = {}
        for label, sub in (
            ("all training days", runs),
            ("development days", runs[runs["date"].isin(dev)]),
        ):
            summ = summarize_dr(sub)
            lines += [
                f"{label}:",
                "",
                "| finalist | score (mean abs ln z) | in band | z min | z max |",
                "|---|---|---|---|---|",
            ]
            rep["dr"][label] = {}
            for n in names:
                b = band_score(summ, n)
                rep["dr"][label][n] = b
                lines.append(
                    f"| `{n}` | {_f(b['score'])} | {'yes' if b['in_band'] else 'no'} | "
                    f"{_f(b['z_min'], 2)} | {_f(b['z_max'], 2)} |"
                )
            lines += [
                "",
                "| finalist | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |",
            ]
            lines.append("|---|---|---|---|---|---|---|---|")
            for _, r in summ.iterrows():
                lines.append(
                    f"| `{r['variant']}` | {r['horizon_s']:g} | {int(r['n'])} | {_f(r['z_along_rms'], 2)} | "
                    f"{_f(r['z_cross_rms'], 2)} | {_f(math.sqrt(r['nees_head_mean']), 2)} | "
                    f"{_f(r['err_along_rms_m'], 2)} | {_f(r['err_cross_rms_m'], 2)} |"
                )
            lines.append("")
    (fdir / "report.md").write_text("\n".join(lines) + "\n")
    (fdir / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(f"{time.strftime('%H:%M')} report: {fdir / 'report.md'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "phase3_baseline" / "wp5"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--smoke", action="store_true", help="2 development days x 12 min")
    ap.add_argument("--only", default=None, help="comma-separated finalist names to keep")
    a = ap.parse_args()

    out = Path(a.out)
    fdir = out / "finalists"
    fdir.mkdir(parents=True, exist_ok=True)
    P = load_parameters()
    train = sorted(load_split().dates(Split.TRAIN))
    dev = [d.isoformat() for d in P.evaluation.dev_sessions]
    dates, max_minutes = train, None
    if a.smoke:
        dates, max_minutes = list(P.evaluation.dev_sessions)[:2], 12.0
    steps = [x.strip() for x in a.steps.split(",")]
    fins = finalists(out)
    if a.only:
        keep = [x.strip() for x in a.only.split(",")]
        if "reference" not in keep or not set(keep) <= set(fins):
            raise SystemExit(f"--only must name the reference and finalists from {list(fins)}")
        fins = {n: o for n, o in fins.items() if n in keep}
    print(f"{time.strftime('%H:%M')} finalists: {list(fins)}", flush=True)
    if "scorecard" in steps:
        for name, o in fins.items():
            run_finalist(fdir / name, name, o, dates, a.workers, max_minutes)
    if "dr" in steps:
        ref_P = load_parameters(overrides=[fdir / "reference" / "override.yaml"])
        run_dr(fdir / "dr", {n: fdir / n for n in fins}, dates, ref_P, a.workers, a.smoke)
    if "report" in steps:
        report(fdir, list(fins), dates, dev, P)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
