"""Phase 5 beta: train method C (a GRU on top of the frozen B) and judge it against A and B.

    uv run python scripts/phase5_beta.py STEP [--workers N]
    STEP: smoke | train | eval | report | rts | all (= train, eval, report, rts, report)

Plan: plans/PHASE_5_BETA.md. Settings: ``training.c_beta`` (and B's ``training.beta`` streams
and objective) in configs/parameters.yaml.

- smoke: 2 training days x 3 steps; step time and peak worker memory -> runs/phase5_beta/smoke/.
- train: AdamW on the network, one chronological stream per training day (B's 9 days), B as the
  session configuration, checkpoints every ``checkpoint_every`` steps.
- eval: the final model (no checkpoint selection, plan section 4) by the agreed rule: 22
  training days in both modes, the no-GPS band, the validation days. A and B come from their
  stored runs (Phase 3 WP5 reference, Phase 4 beta).
- report: reports/phase5_beta/finalists/report.md (J of B and C against A, C against B, the
  band, the validation days) and reports/phase5_beta/summary.md.
- rts: the RTS smoother check of C on the development days.

No step touches the test days (Phase 7 runs A, B and C there together).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import summarize_dr
from lase.evaluation.objective import verdict
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.learning.cnet import TERMS, save_model
from lase.parameters import Parameters, load_parameters
from lase.training.beta import warm_session
from lase.training.c_beta import spec_from, stream_chunk_c
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # the re-based pilot's helpers (A's stored runs, validation table)
import wp5_finalists as wf  # the Phase 3 finalist scorecard

RUNS = repo_root() / "runs" / "phase5_beta"
OUT = repo_root() / "reports" / "phase5_beta"
B_OUT = repo_root() / "reports" / "phase4_beta"
B_NAME, C_NAME = "beta-b", "c-beta"
MODEL = OUT / "model.pt"  # the evaluated C (copied from the training run)
A_RTS = repo_root() / "reports" / "phase3_baseline" / "wp6" / "rts" / "states.csv"


def train_dates(p: Parameters) -> list[Any]:
    train = sorted(load_split().dates(Split.TRAIN))
    n = min(p.training.beta.n_sessions, len(train))
    idx = np.unique(np.linspace(0, len(train) - 1, n).round().astype(int))
    return [train[i] for i in idx]  # B's 9 days


def b_params(base_arg: str | None = None) -> Parameters:
    """Parameters with B's frozen overrides: C's session configuration (``--base`` for smoke
    runs only)."""
    base = (
        Path(base_arg)
        if base_arg
        else repo_root() / load_parameters().training.c_beta.base_override
    )
    if not base.exists():
        raise SystemExit(f"B is not frozen yet: {base} missing (Phase 4 beta eval)")
    return load_parameters(overrides=[base])


def lr_at(step: int, steps: int, p: Parameters) -> float:
    c = p.training.c_beta
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    frac = (step - c.warmup_steps) / max(steps - c.warmup_steps, 1)
    return c.lr_final + 0.5 * (c.lr - c.lr_final) * (1 + math.cos(math.pi * frac))


def train(p: Parameters, out: Path, dates: list[Any], steps: int, max_hours: float) -> Path:
    from lase.learning.cnet import make_net

    out.mkdir(parents=True, exist_ok=True)
    c = p.training.c_beta
    net = make_net(spec_from(p), c.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=0.0)
    snaps: dict[Any, Any] = dict.fromkeys(dates)
    ks = dict.fromkeys(dates, 0)
    pools = {d: ProcessPoolExecutor(max_workers=1) for d in dates}
    log: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    t_start = time.time()
    meta = {"base_override": c.base_override, "days": [d.isoformat() for d in dates]}
    print(f"train C: {len(dates)} day streams, {steps} steps at most, {max_hours} h", flush=True)
    try:
        for i in range(0, len(dates), 3):  # session loading is the memory peak: 3 at a time
            for f in [pools[d].submit(warm_session, (d, p)) for d in dates[i : i + 3]]:
                f.result()
        print(f"{time.strftime('%H:%M')} sessions loaded", flush=True)
        for step in range(steps):
            t0 = time.time()
            state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
            futs = {
                d: pools[d].submit(stream_chunk_c, (d, snaps[d], ks[d], state, p)) for d in dates
            }
            res = {d: f.result() for d, f in futs.items()}
            for d, r in res.items():
                snaps[d], ks[d] = r.pop("next"), r.pop("k_next")
                chunks.append({"step": step, **{k: v for k, v in r.items() if k != "grads"}})
            ok = [r for r in res.values() if r["n"] > 0]
            opt.zero_grad()
            for name, prm in net.named_parameters():
                prm.grad = torch.as_tensor(np.mean([r["grads"][name] for r in ok], axis=0))
            gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            lr = lr_at(step, steps, p)
            for gr in opt.param_groups:
                gr["lr"] = lr
            opt.step()

            def mean(key: str, rows: list[dict[str, Any]] = ok) -> float:
                return float(np.mean([r.get(key, np.nan) for r in rows]))

            row = {
                "step": step,
                "loss": mean("loss"),
                "task": mean("task"),
                "nll": mean("nll"),
                "d2": mean("d2"),
                "penalty": mean("penalty"),
                "grad_norm": gnorm,
                "lr": lr,
                "wall_s": time.time() - t0,
                "chunk_wall_max_s": max(r["wall_s"] for r in res.values()),
                "outage_chunks": sum(r["outage"] for r in res.values()),
                **{f"u_mean_{t}": mean(f"u_mean_{t}") for t in TERMS},
                **{f"u_std_{t}": mean(f"u_std_{t}") for t in TERMS},
            }
            log.append(row)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False, float_format="%.6g")
            pd.DataFrame(chunks).to_csv(out / "chunks.csv", index=False, float_format="%.6g")
            if (step + 1) % c.checkpoint_every == 0:
                save_model(out / f"model_step{step + 1:04d}.pt", net, {**meta, "step": step + 1})
            um = " ".join(f"{t} {row[f'u_mean_{t}']:+.2f}/{row[f'u_std_{t}']:.2f}" for t in TERMS)
            print(
                f"{time.strftime('%H:%M')} step {step:3d} loss {row['loss']:.3f} "
                f"(task {row['task']:.3f} nll {row['nll']:.3f} d2 {row['d2']:.1f} pen "
                f"{row['penalty']:.3f}) |g| {gnorm:.3f} u mean/std: {um} ({row['wall_s']:.0f}s)",
                flush=True,
            )
            if time.time() - t_start > max_hours * 3600:
                print(f"train: stopped after {max_hours} h at step {step + 1}", flush=True)
                break
    finally:
        for ex in pools.values():
            ex.shutdown()
    final = out / "model_final.pt"
    save_model(final, net, {**meta, "step": len(log)})
    return final


def smoke(p: Parameters, n_days: int = 2) -> None:
    out = RUNS / "smoke"
    dates = train_dates(p)[:n_days]
    t0 = time.time()
    train(p, out, dates, steps=3, max_hours=1.0)
    log = pd.read_csv(out / "train_log.csv")
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9  # bytes on macOS
    text = [
        f"smoke C: {len(dates)} days x {len(log)} steps in {(time.time() - t0) / 60:.1f} min",
        f"step wall time: median {log['wall_s'].median():.0f} s, max {log['wall_s'].max():.0f} s",
        f"peak worker memory: {peak_gb:.2f} GB",
        log.to_string(index=False, float_format=lambda x: f"{x:.3g}"),
    ]
    (out / "smoke.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


# --------------------------------------------------------------------------- evaluation


def c_overrides() -> dict[str, Any]:
    base = repo_root() / load_parameters().training.c_beta.base_override
    return pp._merge(
        wf._yaml(base), {"filter": {"learned_model": str(MODEL.relative_to(repo_root()))}}
    )


def link(fdir: Path, name: str, target: Path) -> None:
    dst = fdir / name
    if not dst.exists():
        dst.symlink_to(os.path.relpath(target, fdir), target_is_directory=True)


def evaluate(p: Parameters, workers: int) -> None:
    fdir = OUT / "finalists"
    fdir.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists():
        shutil.copy2(RUNS / "train" / "model_final.pt", MODEL)
    link(fdir, "reference", pp.A_RUNS)
    link(fdir, B_NAME, B_OUT / "finalists" / B_NAME)
    train_days = sorted(load_split().dates(Split.TRAIN))
    wf.run_finalist(fdir / C_NAME, C_NAME, c_overrides(), train_days, workers, None)
    # no-GPS band: C's runs next to A's and B's stored ones
    dr = fdir / "dr"
    if not (dr / "summary.csv").exists():
        dr.mkdir(parents=True, exist_ok=True)
        pc = load_parameters(overrides=[fdir / C_NAME / "override.yaml"])
        print(f"{time.strftime('%H:%M')} dr: C on {len(train_days)} days", flush=True)
        rows = run_dr_consistency(
            {C_NAME: pc.filter},
            train_days,
            p.evaluation.acceptance.dr_horizons_s,
            wf.DR_STARTS_MIN,
            p,
            workers,
            run_margin_min=0.5,
        )
        ab = pd.read_csv(B_OUT / "finalists" / "dr" / "runs.csv")
        df = pd.concat([ab, pd.DataFrame(rows)], ignore_index=True)
        df.to_csv(dr / "runs.csv", index=False, float_format="%.6g")
        summarize_dr(df).to_csv(dr / "summary.csv", index=False, float_format="%.5g")
    # validation days
    f = OUT / "validation_by_day.csv"
    if not f.exists():
        pc = load_parameters(overrides=[fdir / C_NAME / "override.yaml"])
        dates = sorted(load_split().dates(Split.VALIDATION))
        print(f"{time.strftime('%H:%M')} validation: {len(dates)} days", flush=True)
        res = run_scorecards({C_NAME: pc}, dates, list(pp.MODES), workers)[C_NAME]
        rows = []
        for r, n in res:
            row = summarize_scorecard([(r, n)], [r["mode"]], pc)[0]
            rows.append({"config": C_NAME, "date": str(r["date"]), "mode": r["mode"], **row})
        pd.DataFrame(
            [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]
        ).to_csv(f, index=False, float_format="%.6g")


def c_vs_b_lines(p: Parameters, fdir: Path) -> list[str]:
    s = wf.objective_settings(p)
    days = [x.isoformat() for x in sorted(load_split().dates(Split.TRAIN))]
    res_b, res_c = wf.load_results(fdir / B_NAME), wf.load_results(fdir / C_NAME)
    lines = [
        "## C against B (the value of context; J relative to B)",
        "",
        "| mode | J | J_track | J_outage | days better | rule | median change | p95 change |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in pp.MODES:
        rb, sb = wf.pooled(res_b, mode, days, p)
        rc, sc_ = wf.pooled(res_c, mode, days, p)
        v = verdict(rc, rb, sc_, sb, s)
        lines.append(
            f"| {mode} | {wf._f(v['J'], 4)} | {wf._f(v['J_track'], 4)} | "
            f"{wf._f(v['J_outage'], 4)} | {v['days_improved']}/{v['days']} | "
            f"{'pass' if v['better'] else 'fail'} | "
            f"{wf._pct(rc['nodes_pos_median_m'], rb['nodes_pos_median_m']):+.1f}% | "
            f"{wf._pct(rc['nodes_pos_p95_m'], rb['nodes_pos_p95_m']):+.1f}% |"
        )
    return [*lines, ""]


def validation_lines() -> list[str]:
    a = pd.read_csv(pp.A_VAL)
    a = a[(a["config"] == pp.A_VAL_CONFIG) & a["mode"].isin(pp.MODES)].assign(config="A v1")
    parts = [a]
    fb = B_OUT / "validation_by_day.csv"
    if fb.exists():
        parts.append(pd.read_csv(fb).assign(config="B beta"))
    parts.append(pd.read_csv(OUT / "validation_by_day.csv").assign(config="C beta"))
    both = pd.concat(parts, ignore_index=True)
    both["date"] = both["date"].astype(str)
    cols = pp.VAL_COLS
    lines = [
        "## Validation days (A: WP7 baseline runs; B: Phase 4 beta)",
        "",
        "| day | mode | method | " + " | ".join(cols.values()) + " | checks |",
        "|---|---|---|" + "---|" * (len(cols) + 1),
    ]
    for (day, mode), g in both.groupby(["date", "mode"], sort=True):
        for _, r in g.iterrows():
            failed = [
                c for c in r.index if str(c).startswith("pass_") and pd.notna(r[c]) and not r[c]
            ]
            vals = " | ".join(wf._f(r.get(c), 2) for c in cols)
            chk = "all pass" if not failed else "FAIL " + ", ".join(failed)
            lines.append(f"| {day} | {mode} | {r['config']} | {vals} | {chk} |")
    return [*lines, ""]


def report(p: Parameters) -> None:
    fdir = OUT / "finalists"
    train_days = sorted(load_split().dates(Split.TRAIN))
    dev = [x.isoformat() for x in p.evaluation.dev_sessions]
    wf.report(fdir, ["reference", B_NAME, C_NAME], train_days, dev, p)
    md = fdir / "report.md"
    text = md.read_text().replace(
        "# WP5 finalists", "# Phase 5 beta (C) and Phase 4 beta (B) vs A", 1
    )
    extra = [*c_vs_b_lines(p, fdir), *validation_lines()]
    md.write_text(text.rstrip("\n") + "\n\n" + "\n".join(extra))
    summary(p)
    print(f"{time.strftime('%H:%M')} report: {md}", flush=True)


def summary(p: Parameters) -> None:
    lines = [f"# Phase 5 beta: summary ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    tl = RUNS / "train" / "train_log.csv"
    if tl.exists():
        log = pd.read_csv(tl)
        last = log.tail(10)
        lines += [
            f"Training: {len(log)} steps. Mean over the last 10 steps of the log variance "
            "multipliers u (multiplier exp(u)) and their within-chunk std (context):",
            "",
            "| term | mean u | exp(mean u) | within-chunk std of u |",
            "|---|---|---|---|",
        ]
        for t in TERMS:
            mu, sd = last[f"u_mean_{t}"].mean(), last[f"u_std_{t}"].mean()
            lines.append(f"| {t} | {mu:+.3f} | x{math.exp(mu):.3f} | {sd:.3f} |")
        lines.append("")
    rep = OUT / "finalists" / "report.md"
    if rep.exists():
        lines += [f"Full tables: [{rep.relative_to(OUT)}]({rep.relative_to(OUT)})", ""]
    st = OUT / "rts" / "states.csv"
    if st.exists() and A_RTS.exists():
        a, c = pd.read_csv(A_RTS), pd.read_csv(st)
        b_st = B_OUT / "rts" / "states.csv"
        key = [k for k in ("mode", "state") if k in a.columns and k in c.columns]
        zc = next((k for k in a.columns if k.startswith("z") and "rms" in k), None)
        if key and zc:
            m = a[[*key, zc]].rename(columns={zc: "z A"})
            if b_st.exists():
                m = m.merge(pd.read_csv(b_st)[[*key, zc]].rename(columns={zc: "z B"}), on=key)
            m = m.merge(c[[*key, zc]].rename(columns={zc: "z C"}), on=key)
            lines += ["## RTS check: per-state z (ideal ~1)", ""]
            lines += ["| " + " | ".join(m.columns) + " |", "|" + "---|" * len(m.columns)]
            for _, r in m.iterrows():
                vals = [f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k]) for k in m.columns]
                lines.append("| " + " | ".join(vals) + " |")
            lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "base": load_parameters().training.c_beta.base_override,
                "model": str(MODEL.relative_to(repo_root())),
                "train_days": [x.isoformat() for x in train_dates(p)],
                "git": git_state(),
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "c_beta": p.training.c_beta.model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )


def rts(workers: int) -> None:
    out = OUT / "rts"
    if (out / "states.csv").exists():
        return
    ov = OUT / "finalists" / C_NAME / "override.yaml"
    cmd = [sys.executable, str(Path(__file__).parent / "rts_check.py"), str(out)]
    subprocess.run([*cmd, "--override", str(ov), "--workers", str(workers)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--base", help="smoke only: another B override file")
    ap.add_argument("--days", type=int, default=2, help="smoke only: number of days")
    a = ap.parse_args()
    if a.base and a.step != "smoke":
        raise SystemExit("--base is for smoke runs only")
    p = b_params(a.base) if a.step in ("smoke", "train", "all") else load_parameters()
    RUNS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (RUNS / "parameters_snapshot.yaml").write_text(yaml.safe_dump(p.model_dump(mode="json")))
    c = p.training.c_beta
    if a.step == "smoke":
        smoke(p, a.days)
    if a.step in ("train", "all") and not (RUNS / "train" / "model_final.pt").exists():
        train(p, RUNS / "train", train_dates(p), c.steps, c.max_train_hours)
    pe = load_parameters()
    if a.step in ("eval", "all"):
        evaluate(pe, a.workers)
    if a.step in ("report", "all"):
        report(pe)
    if a.step in ("rts", "all"):
        rts(a.workers)
        summary(pe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
