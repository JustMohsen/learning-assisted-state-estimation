"""Phase 7, C v2: the final C (Phase 5 v2's c1 at step 50) on the official validation and test days.

    uv run python scripts/phase7_c_v2.py STEP [--workers N]
    STEP: run | report | all

Phase 7 ran A, B and the beta C on the test days once (scripts/phase7_final.py). Phase 5 v2 then
retrained C with validation and chose c1 at step 50 without touching the test days. This
script runs that one model with the same protocol, once (user decision, 5 December 2026):

- run, in two pools (outputs under reports/phase7_final/c_v2/):
  - the 3 test days and the 2 official validation days in both modes, then the no-GPS band
    on the test days (``test/``, ``validation/``);
  - the 14 days c1 was trained on in both modes (``train14/``): a training vs held-out view.
  ``preregistration.json`` (override, model hash, git state, days) is written before any run.
  A resumed run refuses a changed configuration. Every expected (day, mode) session must
  come back without an error; otherwise nothing is summarised and the step stops. A, B and
  the beta C are not rerun: their stored results are the comparison.
- report: reports/phase7_final/c_v2/report.md, with A, B, the beta C and the final C side by
  side on every split (test, official validation, c1's training days, Phase 5 v2's held-out
  days).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.objective import verdict
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # A's stored runs and validation table
import phase5_v2 as m  # Phase 5 v2 (day sets, c1's stored held-out scores)
import phase7_final as p7  # Phase 7 (stored test runs of A, B, beta C; table helpers)
import wp5_finalists as wf

OUT = repo_root() / "reports" / "phase7_final" / "c_v2"
NAME, STEP = "c1", 50
TAG = "c1-s0050"
MODEL = repo_root() / "reports" / "phase5_v2" / "models" / f"{NAME}_step{STEP:04d}.pt"
MODES = p7.MODES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def override() -> dict[str, Any]:
    """B's frozen override with c1's model: Phase 5 v2's configuration, model path in reports/."""
    o = m.overrides_for(NAME, STEP)
    o["filter"]["learned_model"] = str(MODEL.relative_to(repo_root()))
    return o


def params() -> Parameters:
    f = OUT / "override.yaml"
    if not f.exists():
        f.write_text(yaml.safe_dump(override(), sort_keys=True))
    if yaml.safe_load(f.read_text()) != override():
        raise SystemExit(f"{f}: differs from the frozen c1 override")
    return load_parameters(overrides=[f])


def day_sets(p: Parameters) -> dict[str, list[dt.date]]:
    return {
        "test": sorted(load_split().dates(Split.TEST)),
        "validation": sorted(load_split().dates(Split.VALIDATION)),
        "train14": m.day_sets(m.c_params())["train"],
    }


def preregister(p: Parameters) -> None:
    trained = m.model_path(NAME, STEP)
    sha = _sha256(MODEL)
    if trained.exists() and _sha256(trained) != sha:
        raise SystemExit(f"{MODEL} is not the trained checkpoint {trained}")
    days = {k: [d.isoformat() for d in v] for k, v in day_sets(p).items()}
    reg_now = {
        "override": override(),
        "model": str(MODEL.relative_to(repo_root())),
        "model_sha256": sha,
        "days": days,
        "modes": list(MODES),
        "dr_starts_min": list(wf.DR_STARTS_MIN),
    }
    f = OUT / "preregistration.json"
    if f.exists():
        old = json.loads(f.read_text())
        if {k: old[k] for k in reg_now} != json.loads(json.dumps(reg_now)):
            raise SystemExit(f"{f}: the frozen configuration changed; this run is once only")
        return
    f.write_text(
        json.dumps(
            {
                "plan": "Phase 7 test-day protocol (scripts/phase7_final.py) for the final C",
                "decision": "user, 5 December 2026 (evening): run the final C (Phase 5 v2's c1 "
                "at step 50) once on the 2 official validation days and the 3 test days, both "
                "modes plus the no-GPS band; also score it on its 14 training days. A, B and "
                "the beta C are not rerun",
                "how_chosen": "Phase 5 v2: checkpoint by J on 4 validation days (training-split "
                "days), verdict on 4 development-test days; no test or official validation day "
                "was read",
                **reg_now,
                "git": git_state(),
                "frozen": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=1,
        )
        + "\n"
    )


def _check_complete(rr: wf.Results, days: list[dt.date], where: str) -> None:
    want = {(d.isoformat(), mo) for d in days for mo in MODES}
    got = {(str(r["date"]), r["mode"]) for r, n in rr if n is not None and "error" not in r}
    bad = [r for r, n in rr if n is None or "error" in r]
    if got != want or bad:
        OUT.joinpath(f"{where}_failed_rows.json").write_text(
            json.dumps([{k: str(v) for k, v in r.items()} for r in bad], indent=1) + "\n"
        )
        raise SystemExit(
            f"{where}: missing {sorted(want - got)}; failed rows: {len(bad)} "
            f"(see {where}_failed_rows.json); nothing summarised"
        )


def _save(rr: wf.Results, days: list[dt.date], d: Path, p: Parameters) -> None:
    """sessions.csv, nodes, summary.csv (pooled per mode) and by_day.csv for one day set."""
    keep = {x.isoformat() for x in days}
    sub = [(r, n) for r, n in rr if str(r["date"]) in keep]
    _check_complete(sub, days, d.name)
    (d / "nodes").mkdir(parents=True, exist_ok=True)
    for row, nodes in sub:
        np.savez_compressed(d / "nodes" / f"{row['mode']}_{row['date']}.npz", **nodes)
    pd.DataFrame([r for r, _ in sub]).to_csv(d / "sessions.csv", index=False, float_format="%.6g")
    by_day = []
    for r, n in sub:
        row = summarize_scorecard([(r, n)], [r["mode"]], p)[0]
        by_day.append({"config": TAG, "date": str(r["date"]), **row})
    pd.DataFrame(
        [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in by_day]
    ).to_csv(d / "by_day.csv", index=False, float_format="%.6g")
    summ = summarize_scorecard(sub, list(MODES), p)
    pd.DataFrame(summ).to_csv(d / "summary.csv", index=False, float_format="%.6g")


def run(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = params()
    preregister(p)
    days = day_sets(p)
    held = days["test"] + days["validation"]
    if not all((OUT / k / "summary.csv").exists() for k in ("test", "validation")):
        if any((OUT / k / "summary.csv").exists() for k in ("test", "validation")):
            raise SystemExit("test/validation half finished: inspect before going on")
        print(f"{time.strftime('%H:%M')} test + validation: {len(held)} days x 2", flush=True)
        rr = run_scorecards({TAG: p}, held, list(MODES), workers)[TAG]
        _check_complete(rr, held, "test_validation")
        for k in ("test", "validation"):
            _save(rr, days[k], OUT / k, p)
    dr = OUT / "test" / "dr"
    if not (dr / "summary.csv").exists():
        dr.mkdir(parents=True, exist_ok=True)
        print(f"{time.strftime('%H:%M')} test dr: {len(days['test'])} days", flush=True)
        rows = run_dr_consistency(
            {TAG: p.filter},
            days["test"],
            p.evaluation.acceptance.dr_horizons_s,
            wf.DR_STARTS_MIN,
            p,
            workers,
            run_margin_min=0.5,
        )
        bad = [r for r in rows if "error" in r]
        if bad:
            raise SystemExit(f"test dr: {len(bad)} failed rows: {bad[:2]}")
        df = pd.DataFrame(rows)
        df.to_csv(dr / "runs.csv", index=False, float_format="%.6g")
        summarize_dr(df).to_csv(dr / "summary.csv", index=False, float_format="%.5g")
    if not (OUT / "train14" / "summary.csv").exists():
        print(f"{time.strftime('%H:%M')} train14: {len(days['train14'])} days x 2", flush=True)
        rr = run_scorecards({TAG: p}, days["train14"], list(MODES), workers)[TAG]
        _save(rr, days["train14"], OUT / "train14", p)
    (OUT / "done.json").write_text(
        json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"
    )
    print(f"{time.strftime('%H:%M')} done", flush=True)


# --------------------------------------------------------------------------- report

LABELS = {
    "A": "A: analytical ESKF",
    "B": "B: learned constants",
    "C beta": "C beta: context GRU (Phase 5 beta)",
    "C final": "C final: c1 step 50 (Phase 5 v2)",
}


def _verdict_row(cand: str, ref: str, rc: Any, sc: Any, rr: Any, sr: Any, s: Any) -> str:
    v = verdict(rc, rr, sc, sr, s)
    return (
        f"| {cand} vs {ref} | {wf._f(v['J'], 4)} | {wf._f(v['J_track'], 4)} | "
        f"{wf._f(v['J_outage'], 4)} | {v['days_improved']}/{v['days']} | "
        f"{'pass' if v['better'] else 'fail'} | "
        f"{wf._pct(rc['nodes_pos_median_m'], rr['nodes_pos_median_m']):+.1f}% | "
        f"{wf._pct(rc['nodes_pos_p95_m'], rr['nodes_pos_p95_m']):+.1f}% |"
    )


VHEAD = [
    "| comparison | J | J_track | J_outage | days better | rule | median change | p95 change |",
    "|---|---|---|---|---|---|---|---|",
]
PAIRS = (("B", "A"), ("C beta", "A"), ("C final", "A"), ("C final", "B"), ("C final", "C beta"))


def pooled_lines(
    title: str, note: str, res: dict[str, wf.Results], days: list[str], p: Parameters
) -> list[str]:
    s = wf.objective_settings(p)
    lines = [f"## {title}", "", note, ""]
    for mode in MODES:
        pooled = {t: wf.pooled(r, mode, days, p) for t, r in res.items()}
        lines += [f"### Mode: {mode}", "", p7.HEAD, p7.SEP]
        for t, (row, _) in pooled.items():
            lines.append(f"| {LABELS[t]} | {p7._row_cells(row)} | {p7._checks(row)} |")
        lines += ["", *VHEAD]
        per_day: dict[str, dict[str, float]] = {}
        for cand, ref in PAIRS:
            if cand in pooled and ref in pooled:
                (rc, sc), (rr, sr) = pooled[cand], pooled[ref]
                lines.append(_verdict_row(cand, ref, rc, sc, rr, sr, s))
                per_day[f"J {cand} vs {ref}"] = verdict(rc, rr, sc, sr, s)["per_day"]
        lines += [
            "",
            "| day | "
            + " | ".join(f"{t} median m" for t in pooled)
            + " | "
            + " | ".join(per_day)
            + " |",
            "|---|" + "---|" * (len(pooled) + len(per_day)),
        ]
        for day in days:
            med = [pooled[t][1].get(day, {}).get("nodes_pos_median_m", math.nan) for t in pooled]
            js = [per_day[k].get(day, math.nan) for k in per_day]
            lines.append(
                f"| {day} | "
                + " | ".join(wf._f(x, 2) for x in med)
                + " | "
                + " | ".join(wf._f(j, 4) for j in js)
                + " |"
            )
        lines.append("")
    return lines


def band_lines() -> list[str]:
    old = pd.read_csv(p7.FDIR / "dr" / "runs.csv")
    new = pd.read_csv(OUT / "test" / "dr" / "runs.csv")
    summ = summarize_dr(pd.concat([old, new], ignore_index=True))
    lines = [
        "### No-GPS dead-reckoning band on the test days (D1: normalised RMS 0.7-1.5)",
        "",
        "| method | score (mean abs ln z) | in band | z min | z max |",
        "|---|---|---|---|---|",
    ]
    for t, label in (
        ("reference", LABELS["A"]),
        ("beta-b", LABELS["B"]),
        ("c-beta", LABELS["C beta"]),
        (TAG, LABELS["C final"]),
    ):
        b = band_score(summ, t)
        lines.append(
            f"| {label} | {wf._f(b['score'])} | {'yes' if b['in_band'] else 'no'} | "
            f"{wf._f(b['z_min'], 2)} | {wf._f(b['z_max'], 2)} |"
        )
    return [*lines, ""]


def validation_lines(p: Parameters) -> list[str]:
    """Official validation days: per-day rows (A, B and the beta C kept per-day summaries
    only, so J is per day; the mean of the two days' J is shown, not a pooled J)."""
    s = wf.objective_settings(p)
    a = pd.read_csv(pp.A_VAL)
    a = a[(a["config"] == pp.A_VAL_CONFIG) & a["mode"].isin(MODES)].assign(config="A")
    parts = {
        "A": a,
        "B": pd.read_csv(p7.B_OUT / "validation_by_day.csv").assign(config="B"),
        "C beta": pd.read_csv(p7.C_OUT / "validation_by_day.csv").assign(config="C beta"),
        "C final": pd.read_csv(OUT / "validation" / "by_day.csv").assign(config="C final"),
    }
    for t in parts:
        parts[t]["date"] = parts[t]["date"].astype(str)
    lines = [
        "## Official validation days (2 days; never used for fitting or selection by any method)",
        "",
        "A, B and the beta C stored one summary row per day, so J here is per day and the "
        "last column is the mean over the two days.",
        "",
    ]
    for mode in MODES:
        rows = {t: df[df["mode"] == mode].set_index("date") for t, df in parts.items()}
        days = sorted(rows["C final"].index)
        lines += [
            f"### Mode: {mode}",
            "",
            "| day | method | median m | p95 m | RMSE m | NEES | cov95 | checks | J vs A | J vs B |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        mean_j: dict[str, list[float]] = {t: [] for t in rows}
        for day in days:
            for t, df in rows.items():
                if day not in df.index:
                    continue
                r = df.loc[day].to_dict()
                ja = verdict(r, rows["A"].loc[day].to_dict(), {}, {}, s)["J"]
                jb = verdict(r, rows["B"].loc[day].to_dict(), {}, {}, s)["J"]
                mean_j[t].append(ja)
                lines.append(
                    f"| {day} | {LABELS[t]} | {wf._f(r.get('nodes_pos_median_m'), 2)} | "
                    f"{wf._f(r.get('nodes_pos_p95_m'), 2)} | {wf._f(r.get('nodes_pos_rmse_m'), 2)} | "
                    f"{wf._f(r.get('nodes_nees_pos_mean'), 2)} | "
                    f"{wf._f(r.get('nodes_nees_pos_cov95'), 3)} | {p7._checks(r)} | "
                    f"{wf._f(ja, 4)} | {wf._f(jb, 4)} |"
                )
        lines += [
            "",
            "Mean J vs A over the two days: "
            + ", ".join(f"{t} {wf._f(float(np.mean(v)), 4)}" for t, v in mean_j.items() if v),
            "",
        ]
    return lines


def heldout8_lines(p: Parameters, res_ref: dict[str, wf.Results]) -> list[str]:
    days = m.day_sets(m.c_params())
    every = days["val"] + days["devtest"]
    res = dict(res_ref)
    res["C final"] = m.load_scored(NAME, STEP, every)
    return pooled_lines(
        "Phase 5 v2 held-out days (8 training-split days c1 never trained on)",
        "4 validation days (they chose step 50, so they slightly favour C final) and 4 "
        "development-test days. Stored scores; nothing rerun.",
        res,
        [d.isoformat() for d in every],
        p,
    )


def report() -> None:
    p = params()
    days = {k: [d.isoformat() for d in v] for k, v in day_sets(p).items()}
    test_res = {
        "A": wf.load_results(p7.FDIR / "reference"),
        "B": wf.load_results(p7.FDIR / "beta-b"),
        "C beta": wf.load_results(p7.FDIR / "c-beta"),
        "C final": wf.load_results(OUT / "test"),
    }
    train_ref = {
        "A": wf.load_results(pp.A_RUNS),
        "B": wf.load_results(m.B_RUNS),
        "C beta": wf.load_results(m.CBETA_RUNS),
    }
    reg = json.loads((OUT / "preregistration.json").read_text())
    lines = [
        "# Phase 7, C v2: the final C on the official validation and test days",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Pre-registered {reg['frozen']} "
        f"(model sha256 {reg['model_sha256'][:12]}..., commit {reg['git']['commit'][:7]}"
        f"{', untracked files present' if reg['git'].get('dirty') else ''}).",
        "",
        "- **A**: the analytical error-state Kalman filter (Phase 3).",
        "- **B**: A with 10 noise constants learned through the filter (Phase 4 beta).",
        "- **C beta**: B with a context GRU (Phase 5 beta; trained without validation).",
        "- **C final**: B with Phase 5 v2's c1 GRU (32 units) at step 50, chosen on validation "
        "days; the final C. Run once here; A, B and C beta are their stored Phase 7 runs.",
        "",
        "J is relative to the named reference (1 = equal, lower is better). The rule: J more "
        "than 1% better and better on at least 75% of the days.",
        "",
    ]
    lines += pooled_lines(
        f"Test days (held out; run once: {', '.join(days['test'])})",
        "",
        test_res,
        days["test"],
        p,
    )
    lines += band_lines()
    lines += validation_lines(p)
    lines += pooled_lines(
        "C final's 14 training days (training vs held-out)",
        "The days c1 was fitted on (B and C beta were fitted on 9 of the 22 training days; A "
        "was tuned on the training split). Compare with the held-out sections.",
        {**train_ref, "C final": wf.load_results(OUT / "train14")},
        days["train14"],
        p,
    )
    lines += heldout8_lines(p, train_ref)
    (OUT / "report.md").write_text("\n".join(lines).rstrip() + "\n")
    print(f"{time.strftime('%H:%M')} report: {OUT / 'report.md'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=("run", "report", "all"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.step in ("run", "all"):
        run(a.workers)
    if a.step in ("report", "all"):
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
