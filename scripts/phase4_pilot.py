"""Phase 4 pilot: train method B (GPS, wheel, lateral sigma) and judge it against baseline A.

    uv run python scripts/phase4_pilot.py [all|cache|train|eval|report] [--tag v1] [--workers N]

Re-based on baseline A v1 (tag ``baseline-a-v1``, 4 December 2026): same method as the
first pilot (15 November, against ``baseline-a-pilot``; its results stay in
``reports/phase4_pilot/`` and its script in git history, commit e91d8e5), new A and the
agreed evaluation rule (plans/PHASE_4_TRAINING.md, section 1b).

1. cache: run baseline A over the pilot training days, saving state/covariance snapshots
   every ``training.pilot.snapshot_every_s`` (chunk starts).
2. train: AdamW on the three deltas; each step averages chunk gradients from every
   session (one process per session); anchor penalty / number of chunks.
3. eval: B = baseline A with the three learned sigmas (``lase.training.pilot.config_with``:
   the run equals training's multipliers), judged like a Phase 3 finalist:
   - all 22 training days in GPS and injected-outage modes, J against A with the tuning rule
     (D24), the D1/D22 checks, the no-GPS dead-reckoning band (D1);
   - then the validation days (D4), against the WP7 baseline runs.
   A's 22-day runs are the WP5 ``reference`` finalist (= v1; linked, not rerun).
4. report: rebuild the reports from the saved runs.

Outputs in runs/phase4_pilot/<tag>/ (cache, training log) and reports/phase4_pilot/<tag>/.
Test days are not touched. ``configs/parameters.yaml`` is read once at start.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import summarize_dr
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.training.pilot import (
    LEARNED,
    anchor_sigmas,
    anchors,
    cache_snapshots,
    chunk_grad,
    learned_overrides,
)
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp5_finalists as wf  # the Phase 3 finalist scorecard, reused unchanged

PHASE3 = repo_root() / "reports" / "phase3_baseline"
A_RUNS = PHASE3 / "wp5" / "finalists" / "reference"  # baseline A v1 on all 22 training days
A_DR = PHASE3 / "wp5" / "finalists" / "dr" / "runs.csv"
A_VAL = PHASE3 / "wp7" / "summary_by_day.csv"
A_VAL_CONFIG = "baseline"
B_NAME = "pilot-b"
MODES = ("gps", "outages")


class Paths:
    def __init__(self, tag: str, root: str = "phase4_pilot") -> None:
        self.runs = repo_root() / "runs" / root / tag
        self.out = repo_root() / "reports" / root / tag
        self.fdir = self.out / "finalists"


def pilot_dates(p: Parameters) -> list[Any]:
    train = sorted(load_split().dates(Split.TRAIN))
    n = min(p.training.pilot.n_sessions, len(train))
    idx = np.unique(np.linspace(0, len(train) - 1, n).round().astype(int))
    return [train[i] for i in idx]


def cache(p: Parameters, d: Paths) -> None:
    dates = pilot_dates(p)
    d.runs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(dates), p.training.pilot.workers)) as ex:
        for day, snaps in zip(dates, ex.map(cache_snapshots, dates, [p] * len(dates)), strict=True):
            with (d.runs / f"snapshots_{day.isoformat()}.pkl").open("wb") as f:
                pickle.dump(snaps, f)
            print(f"cache {day}: {len(snaps)} snapshots ({time.time() - t0:.0f}s)", flush=True)


def lr_at(step: int, p: Parameters) -> float:
    pl = p.training.pilot
    lo = p.training.optimizer.lr_final
    if step < pl.warmup_steps:
        return pl.lr * (step + 1) / pl.warmup_steps
    frac = (step - pl.warmup_steps) / max(pl.steps - pl.warmup_steps, 1)
    return lo + 0.5 * (pl.lr - lo) * (1 + math.cos(math.pi * frac))


def train(p: Parameters, d: Paths) -> np.ndarray:
    pl, w = p.training.pilot, p.training.windows
    chunk_s = w.burn_in_s + w.loss_window_s
    snaps: dict[Any, list[Any]] = {}
    for day in pilot_dates(p):
        with (d.runs / f"snapshots_{day.isoformat()}.pkl").open("rb") as f:
            all_s = pickle.load(f)
        # a chunk needs its full length before the last snapshot (end of the session)
        t_last = all_s[-1].t_us
        snaps[day] = [s for s in all_s if s.t_us + chunk_s * 1e6 < t_last]
    n_chunks = sum(len(v) for v in snaps.values())
    per = max(1, pl.chunks_per_step // len(snaps))
    rng = np.random.default_rng(0)
    delta = torch.zeros(len(LEARNED), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=pl.lr, weight_decay=p.training.optimizer.weight_decay)
    sig = anchor_sigmas(p)
    wpen = p.training.loss.anchor_penalty_weight
    pools = {day: ProcessPoolExecutor(max_workers=1) for day in snaps}
    log = []
    print(
        f"train: {len(snaps)} sessions, {n_chunks} chunks, {per} per session per step", flush=True
    )
    try:
        for step in range(pl.steps):
            t0 = time.time()
            futs = []
            for day, ss in snaps.items():
                for i in rng.choice(len(ss), size=per, replace=False):
                    args = (day, ss[i], delta.detach().tolist(), p)
                    futs.append(pools[day].submit(chunk_grad, args))
            res = [f.result() for f in futs]
            ok = [r for r in res if r["n"] > 0]
            task = float(np.mean([r["loss"] for r in ok]))
            g_task = np.mean([r["grad"] for r in ok], axis=0)
            opt.zero_grad()
            pen = wpen * ((delta / sig) ** 2).sum() / n_chunks
            pen.backward()  # type: ignore[no-untyped-call]
            assert delta.grad is not None
            delta.grad += torch.as_tensor(g_task)
            gnorm = float(
                torch.nn.utils.clip_grad_norm_([delta], p.training.optimizer.grad_clip_norm)
            )
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, p)
            opt.step()
            row = {
                "step": step,
                "task_loss": task,
                "penalty": float(pen.detach()),
                "grad_norm": gnorm,
                "lr": lr_at(step, p),
                "wall_s": time.time() - t0,
                **{f"delta_{k}": float(v) for k, v in zip(LEARNED, delta.detach(), strict=True)},
                **{f"grad_{k}": float(v) for k, v in zip(LEARNED, g_task, strict=True)},
            }
            log.append(row)
            pd.DataFrame(log).to_csv(d.runs / "train_log.csv", index=False)
            print(
                f"step {step:3d} loss {task:.4f} |g| {gnorm:.3f} delta "
                f"{np.round(delta.detach().numpy(), 4)} ({row['wall_s']:.0f}s)",
                flush=True,
            )
    finally:
        for ex in pools.values():
            ex.shutdown()
    out: np.ndarray = delta.detach().numpy()
    return out


# --------------------------------------------------------------------------- evaluation


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def b_overrides(p: Parameters, delta: np.ndarray) -> dict[str, Any]:
    """A's finalist overrides plus the learned sigmas (nested, as the finalist runs)."""
    ref = wf._yaml(A_RUNS / "override.yaml")
    return _merge(ref, {"filter": learned_overrides(p.filter, delta.tolist())})


def write_learned(p: Parameters, d: Paths, delta: np.ndarray) -> None:
    a = anchors(p.filter)
    learned = {
        k: {"anchor": a[k], "delta": float(v), "factor": math.exp(v), "value": a[k] * math.exp(v)}
        for k, v in zip(LEARNED, delta, strict=True)
    }
    learned["gnss_sigma"]["note"] = (
        "per-axis single-fix sigma of the correlation-aware GPS model (white + both GM parts); "
        "the factor scales every part"
        if p.filter.gnss.corr_sigma
        else "white GPS sigma_m"
    )
    (d.out / "learned.json").write_text(json.dumps(learned, indent=1) + "\n")
    print(json.dumps(learned, indent=1), flush=True)


def link_reference(d: Paths) -> None:
    ref = d.fdir / "reference"
    if not ref.exists():
        ref.symlink_to(os.path.relpath(A_RUNS, d.fdir), target_is_directory=True)


def run_dr(p: Parameters, d: Paths, dates: list[Any], workers: int, name: str = B_NAME) -> None:
    out = d.fdir / "dr"
    if (out / "summary.csv").exists():
        print(f"{time.strftime('%H:%M')} dr: cached", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    pb = load_parameters(overrides=[d.fdir / name / "override.yaml"])
    horizons = p.evaluation.acceptance.dr_horizons_s
    print(f"{time.strftime('%H:%M')} dr: {len(dates)} days x {len(wf.DR_STARTS_MIN)}", flush=True)
    rows = run_dr_consistency(
        {name: pb.filter}, dates, horizons, wf.DR_STARTS_MIN, p, workers, run_margin_min=0.5
    )
    a = pd.read_csv(A_DR)
    df = pd.concat([a[a["variant"] == "reference"], pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(out / "runs.csv", index=False, float_format="%.6g")
    summarize_dr(df).to_csv(out / "summary.csv", index=False, float_format="%.5g")
    print(f"{time.strftime('%H:%M')} dr: done", flush=True)


def run_validation(d: Paths, workers: int, name: str = B_NAME) -> None:
    f = d.out / "validation_by_day.csv"
    if f.exists():
        print(f"{time.strftime('%H:%M')} validation: cached", flush=True)
        return
    pb = load_parameters(overrides=[d.fdir / name / "override.yaml"])
    dates = sorted(load_split().dates(Split.VALIDATION))
    print(f"{time.strftime('%H:%M')} validation: {len(dates)} days x {len(MODES)}", flush=True)
    res = run_scorecards({name: pb}, dates, list(MODES), workers)[name]
    plain = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r, _ in res]
    pd.DataFrame(plain).to_csv(d.out / "validation_sessions.csv", index=False, float_format="%.6g")
    rows = []
    for r, n in res:
        row = summarize_scorecard([(r, n)], [r["mode"]], pb)[0]
        rows.append({"config": name, "date": str(r["date"]), "mode": r["mode"], **row})
    by_day = pd.DataFrame(
        [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]
    )
    by_day.to_csv(f, index=False, float_format="%.6g")


VAL_COLS = {
    "nodes_pos_median_m": "median m",
    "nodes_pos_p95_m": "p95 m",
    "nodes_heading_rmse_deg": "heading RMSE deg",
    "nodes_nees_pos_mean": "NEES",
    "nodes_nees_pos_cov95": "cov95",
    "nodes_nees_pos_excursion_longest_s": "excursion s",
    "gps_lockout_good_fixes_max": "lock-out fixes",
    "mean_inj_outage_med_at_120s_m": "outage 120 s m",
}


def validation_report(d: Paths, label: str = "B pilot") -> list[str]:
    b = pd.read_csv(d.out / "validation_by_day.csv")
    a = pd.read_csv(A_VAL)
    a = a[(a["config"] == A_VAL_CONFIG) & a["mode"].isin(MODES)].assign(config="A (v1)")
    both = pd.concat([a, b.assign(config=label)], ignore_index=True)
    both["date"] = both["date"].astype(str)
    lines = [
        "## Validation days (D4; WP7 baseline runs as A)",
        "",
        "| day | mode | method | " + " | ".join(VAL_COLS.values()) + " | checks |",
        "|---|---|---|" + "---|" * (len(VAL_COLS) + 1),
    ]
    for (day, mode), g in both.groupby(["date", "mode"], sort=True):
        for _, r in g.iterrows():
            failed = [c for c in r.index if str(c).startswith("pass_") and r[c] is not None]
            failed = [c for c in failed if not bool(r[c])]
            vals = " | ".join(wf._f(r.get(c), 2) for c in VAL_COLS)
            chk = "all pass" if not failed else "FAIL " + ", ".join(failed)
            lines.append(f"| {day} | {mode} | {r['config']} | {vals} | {chk} |")
    return [*lines, ""]


def evaluate(p: Parameters, d: Paths, delta: np.ndarray, workers: int) -> None:
    d.fdir.mkdir(parents=True, exist_ok=True)
    write_learned(p, d, delta)
    link_reference(d)
    train_days = sorted(load_split().dates(Split.TRAIN))
    wf.run_finalist(d.fdir / B_NAME, B_NAME, b_overrides(p, delta), train_days, workers, None)
    run_dr(p, d, train_days, workers)
    run_validation(d, workers)


def finalist_report(
    p: Parameters,
    d: Paths,
    name: str = B_NAME,
    title: str = "Phase 4 pilot (B)",
    label: str = "B pilot",
) -> Path:
    """The WP5 finalist report of ``name`` against A v1 on 22 days, plus the validation days."""
    train_days = sorted(load_split().dates(Split.TRAIN))
    dev = [x.isoformat() for x in p.evaluation.dev_sessions]
    wf.report(d.fdir, ["reference", name], train_days, dev, p)
    md = d.fdir / "report.md"
    text = md.read_text().replace("# WP5 finalists", f"# {title} vs baseline A v1", 1)
    md.write_text(text.rstrip("\n") + "\n\n" + "\n".join(validation_report(d, label)))
    return md


def report(p: Parameters, d: Paths) -> None:
    md = finalist_report(p, d)
    (d.out / "provenance.json").write_text(
        json.dumps(
            {
                "baseline": "baseline-a-v1",
                "a_runs": str(A_RUNS.relative_to(repo_root())),
                "a_validation": str(A_VAL.relative_to(repo_root())),
                "pilot_days": [x.isoformat() for x in pilot_dates(p)],
                "git": git_state(),
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "training": p.training.model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{time.strftime('%H:%M')} report: {md}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", nargs="?", default="all")
    ap.add_argument("--tag", default="v1", help="output subfolder (runs/ and reports/)")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    p = load_parameters()  # snapshot once
    d = Paths(a.tag)
    d.out.mkdir(parents=True, exist_ok=True)
    if a.step in ("all", "cache"):
        cache(p, d)
    if a.step in ("all", "train"):
        delta = train(p, d)
        np.save(d.runs / "delta.npy", delta)
        pd.read_csv(d.runs / "train_log.csv").to_csv(d.out / "train_log.csv", index=False)
    if a.step in ("all", "eval"):
        evaluate(p, d, np.load(d.runs / "delta.npy"), a.workers)
    if a.step in ("all", "eval", "report"):
        report(p, d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
