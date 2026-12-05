"""Phase 7: the final comparison of A (Phase 3), B (Phase 4 beta) and C (Phase 5 beta).

    uv run python scripts/phase7_final.py STEP [--workers N]
    STEP: test | report | all

Plan: plans/FINAL_SPRINT.md and plans/PHASE_4_BETA.md section 4b (test-day protocol).

- test: the three frozen methods, **once**, on the 3 held-out test days in both modes, plus the
  no-GPS band. ``preregistration.json`` (configurations, model hash, git state) is written
  before any run; a finished run is never rerun, and a resumed one refuses changed
  configurations.
- report: reports/phase7_final/report.md:
  - test days: pooled table per mode, J of B and C against A and of C against B, per-day J,
    the no-GPS band, and the literature context (Song et al.'s published RMSE on the same days,
    Phase 2's fixed baselines);
  - every split side by side (22 training days, 2 validation days, 3 test days);
  - compute cost per method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.objective import verdict
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # A's stored runs and validation table
import wp5_finalists as wf  # the Phase 3 finalist scorecard

OUT = repo_root() / "reports" / "phase7_final"
FDIR = OUT / "test"
B_OUT = repo_root() / "reports" / "phase4_beta"
C_OUT = repo_root() / "reports" / "phase5_beta"
METHODS = {  # tag: (label, override file)
    "reference": ("A: analytical ESKF (Phase 3)", pp.A_RUNS / "override.yaml"),
    "beta-b": (
        "B: learned constants (Phase 4 beta)",
        B_OUT / "finalists" / "beta-b" / "override.yaml",
    ),
    "c-beta": (
        "C: context GRU on B (Phase 5 beta)",
        C_OUT / "finalists" / "c-beta" / "override.yaml",
    ),
}
SHORT = {"reference": "A", "beta-b": "B", "c-beta": "C"}
MODES = pp.MODES
# Published position RMSE (m) of Song et al.'s NCLT fusion code on the same three test days
# (github.com/SongJgit/filternet, "RMSE in Meters for Different Methods on Test Dataset", read
# 5 December 2026). Their protocol differs: 1 Hz, gated GPS, vendor IMU heading, start at the
# reference pose; a literature context, not a like-for-like comparison.
SONG_RMSE = {
    "GPS only (gated)": (46.141, 19.500, 34.538),
    "wheel+GPS EKF": (18.76, 12.29, 8.94),
    "wheel+GPS KalmanNet arch. 1": (15.520, 7.806, 7.087),
    "wheel+GPS KalmanNet arch. 2": (14.899, 8.916, 8.490),
    "wheel+GPS Split-KalmanNet": (16.105, 10.037, 6.532),
    "wheel+GPS SIKNet (their best)": (14.434, 7.687, 5.999),
}
SONG_DAYS = ("2012-11-04", "2012-11-16", "2013-04-05")
PHASE2_BASELINES = repo_root() / "reports" / "phase2_eval" / "baselines_by_session.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen() -> dict[str, Any]:
    missing = [str(f) for _, f in METHODS.values() if not f.exists()]
    if missing:
        raise SystemExit(f"not every method is frozen yet: {missing}")
    cfgs = {tag: wf._yaml(f) for tag, (_, f) in METHODS.items()}
    model = cfgs["c-beta"]["filter"]["learned_model"]
    return {"overrides": cfgs, "c_model_sha256": _sha256(repo_root() / model)}


def test(p: Parameters, workers: int) -> None:
    """The three methods once on the test days (both modes) and the no-GPS band."""
    dates = sorted(load_split().dates(Split.TEST))
    if (FDIR / "done.json").exists():
        print(f"{time.strftime('%H:%M')} test: finished (run once, not rerun)", flush=True)
        return
    FDIR.mkdir(parents=True, exist_ok=True)
    fz = frozen()
    reg = OUT / "preregistration.json"
    if reg.exists():
        old = json.loads(reg.read_text())
        if old["overrides"] != json.loads(json.dumps(fz["overrides"])) or (
            old["c_model_sha256"] != fz["c_model_sha256"]
        ):
            raise SystemExit(f"{reg}: the frozen methods changed; the test run is once only")
    else:
        reg.write_text(
            json.dumps(
                {
                    "plan": "plans/PHASE_4_BETA.md section 4b; plans/FINAL_SPRINT.md (Phase 7)",
                    "decision": "user, 5 December 2026 02:15: A, B and C on the test days "
                    "together, once, after all are frozen",
                    "test_days": [x.isoformat() for x in dates],
                    "modes": list(MODES),
                    "dr_starts_min": list(wf.DR_STARTS_MIN),
                    **fz,
                    "git": git_state(),
                    "frozen": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=1,
            )
            + "\n"
        )
    todo = {t: f for t, (_, f) in METHODS.items() if not (FDIR / t / "summary.csv").exists()}
    if todo:
        runs = {t: load_parameters(overrides=[f]) for t, f in todo.items()}
        print(f"{time.strftime('%H:%M')} test: {list(todo)} x {len(dates)} days x 2", flush=True)
        res = run_scorecards(runs, dates, list(MODES), workers)
        for tag, rr in res.items():
            d = FDIR / tag
            (d / "nodes").mkdir(parents=True, exist_ok=True)
            for row, nodes in rr:
                if nodes is not None:
                    np.savez_compressed(d / "nodes" / f"{row['mode']}_{row['date']}.npz", **nodes)
            pd.DataFrame([r for r, _ in rr]).to_csv(
                d / "sessions.csv", index=False, float_format="%.6g"
            )
            summ = summarize_scorecard(rr, list(MODES), runs[tag])
            pd.DataFrame(summ).to_csv(d / "summary.csv", index=False, float_format="%.6g")
    dr = FDIR / "dr"
    if not (dr / "summary.csv").exists():
        dr.mkdir(parents=True, exist_ok=True)
        cfgs = {t: load_parameters(overrides=[f]).filter for t, (_, f) in METHODS.items()}
        print(f"{time.strftime('%H:%M')} test dr: 3 methods x {len(dates)} days", flush=True)
        rows = run_dr_consistency(
            cfgs,
            dates,
            p.evaluation.acceptance.dr_horizons_s,
            wf.DR_STARTS_MIN,
            p,
            workers,
            run_margin_min=0.5,
        )
        df = pd.DataFrame(rows)
        df.to_csv(dr / "runs.csv", index=False, float_format="%.6g")
        summarize_dr(df).to_csv(dr / "summary.csv", index=False, float_format="%.5g")
    (FDIR / "done.json").write_text(
        json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"
    )


# --------------------------------------------------------------------------- report


def _checks(row: dict[str, Any]) -> str:
    checks = {k: bool(v) for k, v in row.items() if str(k).startswith("pass_")}
    failed = [k.removeprefix("pass_") for k, ok in checks.items() if not ok]
    return "all pass" if checks and not failed else "FAIL " + ", ".join(failed)


def _row_cells(row: dict[str, Any]) -> str:
    return (
        f"{wf._f(row.get('nodes_pos_median_m'), 2)} | {wf._f(row.get('nodes_pos_p95_m'), 2)} | "
        f"{wf._f(row.get('nodes_pos_rmse_m'), 2)} | {wf._f(row.get('nodes_heading_rmse_deg'), 2)} | "
        f"{wf._f(row.get('nodes_nees_pos_mean'), 2)} | {wf._f(row.get('nodes_nees_pos_cov95'), 3)} | "
        f"{wf._f(row.get('nodes_nees_pos_excursion_longest_s'), 0)} | "
        f"{wf._f(row.get('gps_lockout_good_fixes_max'), 0)}"
    )


HEAD = (
    "| method | median m | p95 m | RMSE m | heading RMSE deg | NEES | cov95 | excursion s | "
    "lock-out fixes | checks |"
)
SEP = "|---|---|---|---|---|---|---|---|---|---|"


def test_lines(p: Parameters) -> list[str]:
    s = wf.objective_settings(p)
    days = [x.isoformat() for x in sorted(load_split().dates(Split.TEST))]
    res = {t: wf.load_results(FDIR / t) for t in METHODS}
    lines = [
        "## Test days (held out; run once, " + days[0] + ", " + days[1] + ", " + days[2] + ")",
        "",
    ]
    for mode in MODES:
        pooled = {t: wf.pooled(res[t], mode, days, p) for t in METHODS}
        lines += [f"### Mode: {mode}", "", HEAD, SEP]
        for t, (label, _) in METHODS.items():
            row = pooled[t][0]
            lines.append(f"| {label} | {_row_cells(row)} | {_checks(row)} |")
        lines += [
            "",
            "| comparison | J | J_track | J_outage | days better | rule | median change | "
            "p95 change |",
            "|---|---|---|---|---|---|---|---|",
        ]
        per_day: dict[str, dict[str, float]] = {}
        for cand, ref in (("beta-b", "reference"), ("c-beta", "reference"), ("c-beta", "beta-b")):
            (rc, sc_), (rr, sr) = pooled[cand], pooled[ref]
            v = verdict(rc, rr, sc_, sr, s)
            per_day[f"{SHORT[cand]} vs {SHORT[ref]}"] = v["per_day"]
            lines.append(
                f"| {SHORT[cand]} vs {SHORT[ref]} | {wf._f(v['J'], 4)} | "
                f"{wf._f(v['J_track'], 4)} | {wf._f(v['J_outage'], 4)} | "
                f"{v['days_improved']}/{v['days']} | {'pass' if v['better'] else 'fail'} | "
                f"{wf._pct(rc['nodes_pos_median_m'], rr['nodes_pos_median_m']):+.1f}% | "
                f"{wf._pct(rc['nodes_pos_p95_m'], rr['nodes_pos_p95_m']):+.1f}% |"
            )
        lines += [
            "",
            "| day | A median m | B median m | C median m | J B vs A | J C vs A | J C vs B |",
            "|---|---|---|---|---|---|---|",
        ]
        for day in days:
            med = [pooled[t][1].get(day, {}).get("nodes_pos_median_m", math.nan) for t in METHODS]
            js = [per_day[k].get(day, math.nan) for k in per_day]
            lines.append(
                f"| {day} | "
                + " | ".join(wf._f(m, 2) for m in med)
                + " | "
                + " | ".join(wf._f(j, 4) for j in js)
                + " |"
            )
        lines.append("")
    runs = pd.read_csv(FDIR / "dr" / "runs.csv")
    summ = summarize_dr(runs)
    lines += [
        "### No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)",
        "",
        "| method | score (mean abs ln z) | in band | z min | z max |",
        "|---|---|---|---|---|",
    ]
    for t, (label, _) in METHODS.items():
        b = band_score(summ, t)
        lines.append(
            f"| {label} | {wf._f(b['score'])} | {'yes' if b['in_band'] else 'no'} | "
            f"{wf._f(b['z_min'], 2)} | {wf._f(b['z_max'], 2)} |"
        )
    return [*lines, "", *literature_lines(res, days)]


def literature_lines(res: dict[str, Any], days: list[str]) -> list[str]:
    cols = [d for d in SONG_DAYS if d in days]
    lines = [
        "### Literature context: position RMSE per test day (m)",
        "",
        "Same days and whole sessions as Song et al. (their trajectory lengths match ours to the "
        "second). Not like-for-like: they filter at 1 Hz with gated GPS, the IMU's vendor heading "
        "and a start at the reference pose; we run at sensor rate with the FOG and raw GPS. Ours: "
        "GPS mode, RMSE over the reference graph nodes.",
        "",
        "| method | " + " | ".join(cols) + " | avg |",
        "|---|" + "---|" * (len(cols) + 1),
    ]

    def row(label: str, vals: list[float]) -> str:
        avg = float(np.mean(vals)) if vals and all(np.isfinite(vals)) else math.nan
        return f"| {label} | " + " | ".join(wf._f(v, 2) for v in vals) + f" | {wf._f(avg, 2)} |"

    for t, (label, _) in METHODS.items():
        by_day = {r["date"]: r for r, n in res[t] if r["mode"] == "gps" and n is not None}
        vals = [float(by_day.get(d, {}).get("nodes_pos_rmse_m", math.nan)) for d in cols]
        lines.append(row(f"**{label}**", vals))
    if PHASE2_BASELINES.exists():
        p2 = pd.read_csv(PHASE2_BASELINES)
        p2["date"] = p2["date"].astype(str)
        for method in ("raw GPS", "NCLT odometry"):
            sub = p2[p2["method"] == method].set_index("date")
            vals = [float(sub["nodes_pos_rmse_m"].get(d, math.nan)) for d in cols]
            lines.append(row(f"{method} (Phase 2 baseline, ours)", vals))
    for label, vals in SONG_RMSE.items():
        lines.append(row(f"Song et al.: {label}", [vals[SONG_DAYS.index(d)] for d in cols]))
    return [*lines, ""]


def splits_lines(p: Parameters) -> list[str]:
    """Every split side by side: pooled per mode for each method."""
    train = [x.isoformat() for x in sorted(load_split().dates(Split.TRAIN))]
    val = [x.isoformat() for x in sorted(load_split().dates(Split.VALIDATION))]
    test_days = [x.isoformat() for x in sorted(load_split().dates(Split.TEST))]
    dirs = {
        "train": {
            "reference": pp.A_RUNS,
            "beta-b": B_OUT / "finalists" / "beta-b",
            "c-beta": C_OUT / "finalists" / "c-beta",
        },
        "test": {t: FDIR / t for t in METHODS},
    }
    lines = [
        "## All splits side by side (pooled over the days of each split)",
        "",
        "Training: the 22 training days (B and C were fitted on 9 of them). Validation: 2 days, "
        "never used for fitting or selection. Test: 3 days, run once.",
        "",
    ]
    for mode in MODES:
        lines += [
            f"### Mode: {mode}",
            "",
            "| split | " + HEAD.removeprefix("| ").replace("method", "method", 1),
            "|---" + SEP,
        ]
        for split, days in (("train", train), ("validation", val), ("test", test_days)):
            for t, (label, _) in METHODS.items():
                row = _split_row(p, split, t, mode, days, dirs)
                if row is None:
                    continue
                lines.append(f"| {split} | {label} | {_row_cells(row)} | {_checks(row)} |")
        lines.append("")
    return lines


def _split_row(
    p: Parameters, split: str, tag: str, mode: str, days: list[str], dirs: dict[str, Any]
) -> dict[str, Any] | None:
    if split in dirs:
        d = dirs[split][tag]
        if not (d / "sessions.csv").exists():
            return None
        return wf.pooled(wf.load_results(d), mode, days, p)[0]
    # validation: pool the per-day rows' node errors is not possible from the by-day tables, so
    # rerun the pooling from stored per-day scorecard summaries (one row per day): report the
    # mean of the per-day medians and the worst checks instead
    src = {
        "reference": (pp.A_VAL, pp.A_VAL_CONFIG),
        "beta-b": (B_OUT / "validation_by_day.csv", None),
        "c-beta": (C_OUT / "validation_by_day.csv", None),
    }[tag]
    if not src[0].exists():
        return None
    df = pd.read_csv(src[0])
    if src[1] is not None:
        df = df[df["config"] == src[1]]
    df = df[df["mode"] == mode]
    if df.empty:
        return None
    out: dict[str, Any] = {}
    for c in df.columns:
        if str(c).startswith("pass_"):
            out[c] = bool(df[c].astype(bool).all())
        elif pd.api.types.is_numeric_dtype(df[c]):
            if "excursion" in str(c) or "lockout" in str(c) or str(c).endswith("_max_m"):
                out[c] = float(df[c].max())
            else:
                out[c] = float(df[c].mean())
    return out


def cost_lines() -> list[str]:
    lines = [
        "## Compute cost (test days, GPS mode, one CPU core per session)",
        "",
        "| method | filter us per IMU step | network s per session | session wall s | "
        "real-time factor |",
        "|---|---|---|---|---|",
    ]
    for t, (label, _) in METHODS.items():
        f = FDIR / t / "sessions.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        s = s[s["mode"] == "gps"]
        net = s["learned_s"].mean() if "learned_s" in s.columns else 0.0
        wall = s["wall_s"].mean() + net
        rt = (s["minutes"].mean() * 60) / wall if wall > 0 else math.nan
        lines.append(
            f"| {label} | {s['us_per_step'].mean():.0f} | {net:.1f} | {wall:.0f} | {rt:.0f}x |"
        )
    return [*lines, ""]


def report(p: Parameters) -> None:
    lines = [
        "# Phase 7: final comparison of A, B and C",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "- **A**: the analytical error-state Kalman filter (Phase 3, `baseline-a-v1`).",
        "- **B**: A with 10 noise constants learned by gradient descent through the filter "
        "(Phase 4 beta, objective v2).",
        "- **C**: B with a causal GRU that modulates 5 noise terms per step from sensor context "
        "(Phase 5 beta).",
        "",
        "J is relative to the named reference (1 = equal, lower is better; D24). The tuning rule: "
        "J more than 1% better and better on at least 75% of the days. Checks: D1 consistency "
        "(NEES mean, 95% coverage) and D22 GPS robustness (excursions, lock-out).",
        "",
    ]
    lines += test_lines(p) + splits_lines(p) + cost_lines()
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{time.strftime('%H:%M')} report: {OUT / 'report.md'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    p = load_parameters()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step in ("test", "all"):
        test(p, a.workers)
    if a.step in ("report", "all"):
        report(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
