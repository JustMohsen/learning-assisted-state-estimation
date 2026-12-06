"""Phase 5 v2: retrain method C with validation, five variants (plans/PHASE_5_V2.md).

    uv run python scripts/phase5_v2.py STEP [options]

STEP:
- smoke: local check. c0 and c2 each train 2 days x 2 steps; one replay; one short scored session.
- train: train one variant (``--variant``); the cloud runs this, it also runs locally.
- select: (local, after pulling the cloud outputs) J against A on the validation days for each
  scored checkpoint, the chosen checkpoint per variant, loss curves -> reports/phase5_v2/.
- report: (local) the development-test comparison of A, B, the beta C and the chosen
  checkpoints -> reports/phase5_v2/.

The cloud (cloud/modal_app.py) calls :func:`train`, :func:`replay_job`, :func:`score_job` and
:func:`dr_job`. Outputs go to runs/phase5_v2/<variant>/ (a Modal volume in the cloud, pulled to
the same path locally), so overrides and model paths agree everywhere.

No step touches the test days or the official validation days (user decision, 5 December).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from lase.data.splits import Split, load_split
from lase.evaluation.dead_reckoning import summarize_dr
from lase.evaluation.objective import verdict
from lase.evaluation.outages import withhold_gps
from lase.filter.experiment import _scorecard_worker, run_dr_consistency, summarize_scorecard
from lase.learning.cnet import TERMS, CNet, CSpec, chunk_outputs, heads_fn, load_model, save_model
from lase.parameters import CV2Params, Parameters, load_parameters
from lase.training.beta import chunk_loss, warm_session
from lase.training.c_beta import stream_chunk_spec
from lase.training.loop import Snapshot, _detach_state, run_segment
from lase.training.pilot import load_session, session_start
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # A's stored runs
import wp5_finalists as wf  # finalist scorecards, pooled rows, report

RUNS = repo_root() / "runs" / "phase5_v2"
OUT = repo_root() / "reports" / "phase5_v2"
B_RUNS = repo_root() / "reports" / "phase4_beta" / "finalists" / "beta-b"
CBETA_RUNS = repo_root() / "reports" / "phase5_beta" / "finalists" / "c-beta"
DR_AB = repo_root() / "reports" / "phase4_beta" / "finalists" / "dr" / "runs.csv"
DR_CBETA = repo_root() / "reports" / "phase5_beta" / "finalists" / "dr" / "runs.csv"
MODES = ("gps", "outages")


# --------------------------------------------------------------------------- settings


def c_params() -> Parameters:
    """Parameters with B's frozen overrides: every variant's session configuration."""
    base = repo_root() / load_parameters().training.c_v2.base_override
    return load_parameters(overrides=[base])


def v2(p: Parameters) -> CV2Params:
    return p.training.c_v2


def day_sets(p: Parameters) -> dict[str, list[dt.date]]:
    c = v2(p)
    held = set(c.val_days) | set(c.devtest_days)
    train = [d for d in sorted(load_split().dates(Split.TRAIN)) if d not in held]
    return {"train": train, "val": sorted(c.val_days), "devtest": sorted(c.devtest_days)}


def spec_for(name: str, p: Parameters) -> CSpec:
    c, var = v2(p), v2(p).variant(name)
    return CSpec(
        hidden=var.hidden,
        bound=c.mult_bound,
        grid_hz=c.grid_hz,
        warmup_s=c.gru_warmup_s,
        block_s=p.training.beta.chunk_s,
        layers=var.layers,
        kind=var.kind,
    )


def model_path(name: str, step: int) -> Path:
    return RUNS / name / f"model_step{step:04d}.pt"


def rel(path: Path) -> str:
    return str(path.relative_to(repo_root()))


def steps_saved(name: str) -> list[int]:
    return sorted(int(f.stem[-4:]) for f in (RUNS / name).glob("model_step*.pt"))


def final_step(name: str) -> int:
    meta = RUNS / name / "train_meta.json"
    return int(json.loads(meta.read_text())["final_step"]) if meta.exists() else -1


def select_steps(name: str, p: Parameters) -> list[int]:
    """Checkpoints scored on the validation days: every ``select_every`` steps and the last."""
    every, last = v2(p).select_every, final_step(name)
    return sorted({s for s in steps_saved(name) if s > 0 and (s % every == 0 or s == last)})


def overrides_for(name: str, step: int) -> dict[str, Any]:
    base = repo_root() / load_parameters().training.c_v2.base_override
    return pp._merge(wf._yaml(base), {"filter": {"learned_model": rel(model_path(name, step))}})


def params_for(name: str, step: int) -> Parameters:
    """Parameters of one checkpoint. The override file goes to a private temp folder: cloud
    jobs run in parallel on a shared volume and must not write the same file."""
    f = Path(tempfile.mkdtemp(prefix="p5v2_")) / "override.yaml"
    f.write_text(yaml.safe_dump(overrides_for(name, step), sort_keys=True))
    return load_parameters(overrides=[f])


# --------------------------------------------------------------------------- training


def lr_at(step: int, frac: float, c: CV2Params) -> float:
    """Linear warm-up over steps, then a cosine on the elapsed fraction of the time budget."""
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    return c.lr_final + 0.5 * (c.lr - c.lr_final) * (1 + math.cos(math.pi * min(frac, 1.0)))


def train(
    name: str,
    p: Parameters,
    hours: float | None = None,
    n_days: int | None = None,
    max_steps: int | None = None,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Train one variant on all training days per step (one stream per day, carried state)."""
    c, var = v2(p), v2(p).variant(name)
    budget_s = 3600.0 * (c.train_hours if hours is None else hours)
    cap = c.max_steps if max_steps is None else max_steps
    dates = day_sets(p)["train"][: n_days or None]
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    spec = spec_for(name, p)
    torch.manual_seed(c.seed)
    net = CNet(spec)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    meta: dict[str, Any] = {
        "variant": name,
        "config": var.model_dump(mode="json"),
        "spec": asdict(spec),
        "days": [d.isoformat() for d in dates],
        "params": sum(int(x.numel()) for x in net.parameters()),
    }
    save_model(model_path(name, 0), net, {**meta, "step": 0})
    snaps: dict[Any, Any] = dict.fromkeys(dates)
    ks = dict.fromkeys(dates, 0)
    pools = {d: ProcessPoolExecutor(max_workers=1) for d in dates}
    log: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    sigma, weight = var.output_sigma, c.output_penalty_weight
    print(
        f"{time.strftime('%H:%M')} train {name}: {meta['params']} parameters, {len(dates)} day "
        f"streams, {budget_s / 3600:.2f} h or {cap} steps",
        flush=True,
    )
    step = 0
    try:
        for f in [pools[d].submit(warm_session, (d, p)) for d in dates]:
            f.result()
        t_start = time.time()
        while step < cap and time.time() - t_start < budget_s:
            t0 = time.time()
            state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
            futs = {
                d: pools[d].submit(
                    stream_chunk_spec,
                    (d, snaps[d], ks[d], state, asdict(spec), sigma, weight, p),
                )
                for d in dates
            }
            res = {d: f.result() for d, f in futs.items()}
            for d, r in res.items():
                snaps[d], ks[d] = r.pop("next"), r.pop("k_next")
                chunks.append({"step": step, **{k: v for k, v in r.items() if k != "grads"}})
            ok = [r for r in res.values() if r["n"] > 0]
            opt.zero_grad()
            for pname, prm in net.named_parameters():
                prm.grad = torch.as_tensor(np.mean([r["grads"][pname] for r in ok], axis=0))
            gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            lr = lr_at(step, (time.time() - t_start) / budget_s, c)
            for gr in opt.param_groups:
                gr["lr"] = lr
            opt.step()

            def mean(key: str, rows: list[dict[str, Any]] = ok) -> float:
                return float(np.mean([r.get(key, np.nan) for r in rows]))

            log.append(
                {
                    "step": step,
                    "loss": mean("loss"),
                    "task": mean("task"),
                    "nll": mean("nll"),
                    "d2": mean("d2"),
                    "penalty": mean("penalty"),
                    "grad_norm": gnorm,
                    "lr": lr,
                    "wall_s": time.time() - t0,
                    "elapsed_h": (time.time() - t_start) / 3600,
                    "chunk_wall_max_s": max(r["wall_s"] for r in res.values()),
                    "outage_chunks": sum(r["outage"] for r in res.values()),
                    **{f"u_mean_{t}": mean(f"u_mean_{t}") for t in TERMS},
                    **{f"u_std_{t}": mean(f"u_std_{t}") for t in TERMS},
                }
            )
            step += 1
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False, float_format="%.6g")
            if step % c.checkpoint_every == 0:
                pd.DataFrame(chunks).to_csv(out / "chunks.csv", index=False, float_format="%.6g")
                save_model(model_path(name, step), net, {**meta, "step": step})
                if on_checkpoint:
                    on_checkpoint()
                print(
                    f"{time.strftime('%H:%M')} {name} step {step}: loss {log[-1]['loss']:.3f}, "
                    f"lr {lr:.2e}, {log[-1]['wall_s']:.0f} s/step",
                    flush=True,
                )
    finally:
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
    if not model_path(name, step).exists():
        save_model(model_path(name, step), net, {**meta, "step": step})
    pd.DataFrame(chunks).to_csv(out / "chunks.csv", index=False, float_format="%.6g")
    meta.update(
        {
            "final_step": step,
            "hours": (time.time() - t_start) / 3600 if step else 0.0,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git": git_state(),
        }
    )
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if on_checkpoint:
        on_checkpoint()
    print(f"{time.strftime('%H:%M')} train {name}: done, {step} steps", flush=True)
    return meta


# --------------------------------------------------------------------------- cloud jobs


def replay_job(name: str, step: int, date: dt.date, dset: str, n_chunks: int) -> Path:
    """One checkpoint over the first ``n_chunks`` training-style chunks of one day (no
    gradient): chronological stream from the session start, carried state, outage chunks."""
    f = RUNS / name / "replay" / f"{dset}_{date.isoformat()}_s{step:04d}.csv"
    if f.exists():
        return f
    torch.set_num_threads(1)
    p = c_params()
    sess = load_session(date, p)
    b, c = p.training.beta, v2(p)
    sigma = c.variant(name).output_sigma
    chunk_us, lead_us = round(b.chunk_s * 1e6), round(b.lead_in_s * 1e6)
    t_last = int(sess.streams.imu.t_us[-1]) - 1_000_000
    net = load_model(model_path(name, step))
    snap: Snapshot = session_start(sess)
    rows = []
    with torch.no_grad():
        for k in range(n_chunks):
            t0 = snap.t_us
            if t0 + chunk_us > t_last:
                break
            t_end = t0 + chunk_us
            outage = k % b.outage_every == b.outage_every - 1
            streams = withhold_gps(sess.streams, [(t0, t_end)]) if outage else sess.streams
            u, tg = chunk_outputs(net, streams, t0, t_end)
            res = run_segment(
                streams,
                sess.cfg,
                sess.params,
                snap,
                t_end,
                heads_fn(u, tg),
                t_out_us=t0 + lead_us,
                with_cov=True,
            )
            loss, n, parts = chunk_loss(sess, res, p)
            pen = c.output_penalty_weight * ((u / (2.0 * sigma)) ** 2).sum(1).mean()
            rows.append(
                {
                    "variant": name,
                    "set": dset,
                    "date": date.isoformat(),
                    "step": step,
                    "k": k,
                    "outage": outage,
                    "n": n,
                    "loss": float(loss),
                    "penalty": float(pen),
                    **parts,
                }
            )
            assert res.t_last_us is not None
            assert res.book is not None
            snap = Snapshot(res.t_last_us, _detach_state(res.state), res.P.clone(), res.book)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f, index=False, float_format="%.6g")
    return f


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in row.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, (dt.date, dt.datetime)):
            v = v.isoformat()
        out[k] = v
    return out


def score_job(
    name: str, step: int, date: dt.date, mode: str, max_minutes: float | None = None
) -> Path:
    """One scorecard session (the run_finalist form) of one checkpoint."""
    d = RUNS / name / "score" / f"s{step:04d}"
    f = d / f"{mode}_{date.isoformat()}.json"
    if f.exists():
        return f
    torch.set_num_threads(1)
    P = params_for(name, step)
    row, nodes = _scorecard_worker((date, P.filter, mode, P, max_minutes))
    if "error" in row:  # the worker keeps failures as rows; a job must fail instead
        raise RuntimeError(f"{name} s{step} {mode} {date}: {row['error']}")
    d.mkdir(parents=True, exist_ok=True)
    if nodes is not None:
        np.savez_compressed(d / f"{mode}_{date.isoformat()}.npz", **nodes)
    f.write_text(json.dumps(_jsonable(row), default=str) + "\n")
    return f


def dr_job(name: str, step: int, date: dt.date, workers: int = 4) -> Path:
    """No-GPS band runs (4 reference starts) of one checkpoint on one day."""
    f = RUNS / name / "dr" / f"s{step:04d}_{date.isoformat()}.csv"
    if f.exists():
        return f
    P = params_for(name, step)
    rows = run_dr_consistency(
        {f"{name}-s{step:04d}": P.filter},
        [date],
        P.evaluation.acceptance.dr_horizons_s,
        wf.DR_STARTS_MIN,
        P,
        workers,
        run_margin_min=0.5,
    )
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f, index=False, float_format="%.6g")
    return f


def cloud_jobs(
    stage: str, p: Parameters, chosen: dict[str, int] | None = None
) -> list[tuple[str, tuple[Any, ...]]]:
    """The fan-out jobs of a stage, as (kind, args), skipping finished ones: ``select`` =
    replays (every checkpoint; validation days and every 2nd training day) and scoring
    (selection checkpoints, validation days); ``devtest`` = scoring and the band of each
    variant's chosen checkpoint (``chosen``)."""
    c, days = v2(p), day_sets(p)
    jobs: list[tuple[str, tuple[Any, ...]]] = []
    if stage == "select":
        for name in c.names():
            for s in steps_saved(name):
                jobs += [("replay", (name, s, d, "val", c.replay_val_chunks)) for d in days["val"]]
                jobs += [
                    ("replay", (name, s, d, "train", c.replay_train_chunks))
                    for d in days["train"][::2]
                ]
            for s in select_steps(name, p):
                jobs += [("score", (name, s, d, m)) for d in days["val"] for m in MODES]
    elif stage == "devtest":
        for name, s in (chosen or {}).items():
            jobs += [("score", (name, int(s), d, m)) for d in days["devtest"] for m in MODES]
            jobs += [("dr", (name, int(s), d)) for d in days["devtest"]]
    else:
        raise ValueError(stage)
    return [j for j in jobs if not _job_file(*j).exists()]


def _job_file(kind: str, args: tuple[Any, ...]) -> Path:
    name, step, date = args[0], int(args[1]), args[2]
    if kind == "replay":
        return RUNS / name / "replay" / f"{args[3]}_{date.isoformat()}_s{step:04d}.csv"
    if kind == "score":
        return RUNS / name / "score" / f"s{step:04d}" / f"{args[3]}_{date.isoformat()}.json"
    return RUNS / name / "dr" / f"s{step:04d}_{date.isoformat()}.csv"


def run_job(kind: str, args: tuple[Any, ...]) -> str:
    """Run one fan-out job (the cloud calls this)."""
    if kind == "replay":
        return str(replay_job(*args))
    if kind == "score":
        return str(score_job(*args))
    if kind == "dr":
        return str(dr_job(*args))
    raise ValueError(kind)


# --------------------------------------------------------------------------- selection


def load_scored(name: str, step: int, days: list[dt.date]) -> wf.Results:
    d = RUNS / name / "score" / f"s{step:04d}"
    out: wf.Results = []
    for day in days:
        for m in MODES:
            f = d / f"{m}_{day.isoformat()}.json"
            if not f.exists():
                continue
            row = json.loads(f.read_text())
            row["date"] = str(row["date"])
            npz = f.with_suffix(".npz")
            out.append((row, dict(np.load(npz)) if npz.exists() else None))
    return out


def j_on(res: wf.Results, ref: wf.Results, days: list[str], p: Parameters) -> dict[str, Any]:
    """J against ``ref`` and the D1/D22 checks, per mode, pooled over ``days``."""
    s = wf.objective_settings(p)
    out: dict[str, Any] = {}
    for m in MODES:
        row, sess = wf.pooled(res, m, days, p)
        rrow, rsess = wf.pooled(ref, m, days, p)
        v = verdict(row, rrow, sess, rsess, s)
        checks = {k: bool(x) for k, x in row.items() if str(k).startswith("pass_")}
        out[m] = {
            "J": v["J"],
            "days_better": f"{v['days_improved']}/{v['days']}",
            "median_m": row.get("nodes_pos_median_m"),
            "checks_ok": bool(checks) and all(checks.values()),
            "failed": [k for k, ok in checks.items() if not ok],
            "sessions": len(sess),
        }
    out["J_mean"] = float(np.mean([out[m]["J"] for m in MODES]))
    out["checks_ok"] = all(out[m]["checks_ok"] for m in MODES)
    return out


def select(p: Parameters) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = day_sets(p)
    val = [d.isoformat() for d in days["val"]]
    ref = wf.load_results(pp.A_RUNS)
    rows = []
    for tag, d in (("B (beta)", B_RUNS), ("C beta", CBETA_RUNS)):
        r = j_on(wf.load_results(d), ref, val, p)
        rows.append({"variant": tag, "step": np.nan, **_flat(r)})
    chosen: dict[str, int] = {}
    for name in v2(p).names():
        best: tuple[float, int] | None = None
        for s in select_steps(name, p):
            res = load_scored(name, s, days["val"])
            if len(res) < len(val) * len(MODES):
                print(f"{name} step {s}: {len(res)} sessions scored, skipped", flush=True)
                continue
            r = j_on(res, ref, val, p)
            rows.append({"variant": name, "step": s, **_flat(r)})
            if r["checks_ok"] and (best is None or r["J_mean"] < best[0]):
                best = (r["J_mean"], s)
        if best is not None:
            chosen[name] = best[1]
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "selection.csv", index=False, float_format="%.5g")
    (OUT / "selected.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print(tab.to_string(index=False), flush=True)
    print(f"chosen: {chosen}", flush=True)
    curves(p)


def _flat(r: dict[str, Any]) -> dict[str, Any]:
    out = {"J_mean": r["J_mean"], "checks_ok": r["checks_ok"]}
    for m in MODES:
        out.update(
            {
                f"J_{m}": r[m]["J"],
                f"days_better_{m}": r[m]["days_better"],
                f"median_{m}": r[m]["median_m"],
                f"failed_{m}": ",".join(r[m]["failed"]),
            }
        )
    return out


def replay_table(p: Parameters) -> pd.DataFrame:
    """Per variant, set and step: mean loss over chunks and days, and the paired change
    against step 0 (same chunks), as a mean over days with its standard error; also the
    change of each part (task, NLL, penalty) and of the position error on the windows."""
    parts = [pd.read_csv(f) for f in RUNS.glob("*/replay/*.csv") if f.stat().st_size > 0]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df[df.n > 0].copy()
    df["total"] = df.loss + df.penalty
    cols = ["total", "task", "nll", "penalty", "pos_err_m"]
    key = ["variant", "set", "date", "k"]
    base = df[df.step == 0].set_index(key)[cols]
    j = df.join(base.add_suffix("_0"), on=key)
    for c in cols:
        j[f"d_{c}"] = j[c] - j[f"{c}_0"]
    keep = ["total", *[f"d_{c}" for c in cols]]
    per_day = j.groupby(["variant", "set", "step", "date"])[keep].mean()
    g = per_day.groupby(["variant", "set", "step"])
    out = g.mean()
    out["se"] = g["d_total"].std() / np.sqrt(g["d_total"].count())
    out["days"] = g["d_total"].count()
    return out.reset_index()


def curves(p: Parameters) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    rt = replay_table(p)
    if not rt.empty:
        rt.to_csv(OUT / "loss_curves.csv", index=False, float_format="%.6g")
    sel = pd.read_csv(OUT / "selection.csv") if (OUT / "selection.csv").exists() else None
    chosen = json.loads((OUT / "selected.json").read_text()) if sel is not None else {}
    names = v2(p).names()
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    col = {"train": "#257de0", "val": "#f47230"}
    lab = {"train": "training days (fixed chunks)", "val": "validation days"}
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": grid,
            "axes.labelcolor": ink2,
            "xtick.color": ink2,
            "ytick.color": ink2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(
        3,
        len(names),
        figsize=(3.3 * len(names), 8.6),
        sharex="col",
        sharey="row",  # same scale across variants
        constrained_layout=True,
    )
    for i, name in enumerate(names):
        a0, a1, a2 = ax[0, i], ax[1, i], ax[2, i]
        title = f"{name}: " + _describe(name, p)
        a0.set_title(title, color=ink, fontsize=9.5, loc="left")
        tl = RUNS / name / "train_log.csv"
        if tl.exists():
            log = pd.read_csv(tl)
            tot = log.loss + log.penalty
            a0.plot(log.step, tot, color=col["train"], lw=0.7, alpha=0.3)
            a0.plot(
                log.step,
                tot.rolling(15, center=True, min_periods=5).mean(),
                color=col["train"],
                lw=1.8,
            )
        a1.axhline(0, color=ink2, lw=0.8)
        if not rt.empty:
            for dset in ("train", "val"):
                r = rt[(rt.variant == name) & (rt["set"] == dset)].sort_values("step")
                if len(r):
                    a1.errorbar(
                        r.step,
                        r.d_total,
                        yerr=r.se,
                        color=col[dset],
                        lw=1.8,
                        marker="o",
                        ms=3.5,
                        capsize=2,
                        label=lab[dset],
                    )
        if sel is not None:
            r = sel[sel.variant == name].sort_values("step")
            b = sel[sel.variant == "B (beta)"].J_mean
            if len(r):
                a2.plot(r.step, r.J_mean, color=ink, lw=1.8, marker="o", ms=4)
                if len(b):
                    a2.axhline(float(b.iloc[0]), color=ink2, lw=1.0, ls="--")
                    a2.annotate(
                        f"B {float(b.iloc[0]):.3f}",
                        (0, float(b.iloc[0])),
                        xytext=(2, -11),
                        textcoords="offset points",
                        fontsize=8,
                        color=ink2,
                    )
                if name in chosen:
                    s = chosen[name]
                    jm = float(r[r.step == s].J_mean.iloc[0])
                    a2.plot([s], [jm], marker="o", ms=9, mfc="none", mec=ink, mew=1.5)
                    right = s > 0.6 * float(r.step.max())  # keep the label inside the panel
                    a2.annotate(
                        f"chosen: step {s}\nJ {jm:.3f}",
                        (s, jm),
                        xytext=(-8 if right else 6, 6),
                        textcoords="offset points",
                        ha="right" if right else "left",
                        fontsize=8,
                        color=ink,
                    )
        for a in (a0, a1, a2):
            a.grid(axis="y", color=grid, lw=0.7)
        a2.set_xlabel("step")
    ax[0, 0].set_ylabel("online training loss\n(as logged; windows move)")
    ax[1, 0].set_ylabel("loss change vs step 0 (= B)\nfixed chunks, lower is better")
    ax[2, 0].set_ylabel("J vs A on validation days\n(mean of both modes)")
    ax[1, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(
        "Phase 5 v2: training and validation loss, and checkpoint choice (mean over days ± 1 SE)",
        color=ink,
        fontsize=11,
        x=0.005,
        ha="left",
    )
    fig.savefig(OUT / "loss_curves.png", dpi=140, facecolor="white")
    plt.close(fig)
    print(f"wrote {rel(OUT / 'loss_curves.png')}", flush=True)


def _describe(name: str, p: Parameters) -> str:
    var = v2(p).variant(name)
    if var.kind == "const":
        return "constant"
    s = f"GRU {var.layers}x{var.hidden}"
    return s + (f", sigma {var.output_sigma}" if var.output_sigma != 0.7 else "")


# --------------------------------------------------------------------------- report


def assemble(name: str, step: int, days: list[dt.date], fdir: Path) -> str:
    """A finalist-style folder (sessions.csv, nodes/, override.yaml, summary.csv) from the
    per-session cloud outputs, for wf.report."""
    tag = f"{name}-s{step:04d}"
    d = fdir / tag
    (d / "nodes").mkdir(parents=True, exist_ok=True)
    res = load_scored(name, step, days)
    for row, nodes in res:
        if nodes is not None:
            np.savez_compressed(d / "nodes" / f"{row['mode']}_{row['date']}.npz", **nodes)
    pd.DataFrame([r for r, _ in res]).to_csv(d / "sessions.csv", index=False, float_format="%.6g")
    P = params_for(name, step)
    pd.DataFrame(summarize_scorecard(res, list(MODES), P)).to_csv(
        d / "summary.csv", index=False, float_format="%.6g"
    )
    (d / "override.yaml").write_text(yaml.safe_dump(overrides_for(name, step), sort_keys=True))
    return tag


def report(p: Parameters) -> None:
    days = day_sets(p)
    dev = days["devtest"]
    fdir = OUT / "devtest"
    fdir.mkdir(parents=True, exist_ok=True)
    for tag, target in (("reference", pp.A_RUNS), ("beta-b", B_RUNS), ("c-beta", CBETA_RUNS)):
        if not (fdir / tag).exists():
            (fdir / tag).symlink_to(os.path.relpath(target, fdir), target_is_directory=True)
    chosen = json.loads((OUT / "selected.json").read_text())
    tags = [assemble(n, int(s), dev, fdir) for n, s in chosen.items()]
    dev_iso = [d.isoformat() for d in dev]
    parts = [pd.read_csv(DR_AB), pd.read_csv(DR_CBETA)]
    parts += [pd.read_csv(f) for f in RUNS.glob("*/dr/*.csv")]
    runs = pd.concat(parts, ignore_index=True).drop_duplicates()
    runs["date"] = runs["date"].astype(str)
    keep = {"reference", "beta-b", "c-beta", *tags}
    runs = runs[runs["date"].isin(dev_iso) & runs["variant"].isin(keep)]
    (fdir / "dr").mkdir(exist_ok=True)
    runs.to_csv(fdir / "dr" / "runs.csv", index=False, float_format="%.6g")
    summarize_dr(runs).to_csv(fdir / "dr" / "summary.csv", index=False, float_format="%.5g")
    wf.report(fdir, ["reference", "beta-b", "c-beta", *tags], dev, [], p)
    md = fdir / "report.md"
    extra = context_lines(p, fdir, tags, dev_iso)
    md.write_text(_retitle(md.read_text(), len(dev)).rstrip("\n") + "\n\n" + "\n".join(extra))
    print(f"{time.strftime('%H:%M')} report: {rel(md)}", flush=True)


def _retitle(text: str, n_days: int) -> str:
    """The WP5 report template speaks of training and development days; here every day is a
    development-test day, so rename them and drop the template's empty second band table."""
    text = text.replace("# WP5 finalists", "# Phase 5 v2: development-test days (A = reference)", 1)
    text = text.replace(f"{n_days} training days, modes", f"{n_days} development-test days, modes")
    text = text.replace("\nall training days:\n", "\ndevelopment-test days:\n")
    i = text.find("\ndevelopment days:\n")
    if i >= 0:
        j = text.find("\n## ", i)
        text = text[:i] + (text[j:] if j >= 0 else "\n")
    return text


def context_lines(p: Parameters, fdir: Path, tags: list[str], days: list[str]) -> list[str]:
    """J of every chosen variant against the constant control (the value of context) and
    against B, on the development-test days."""
    s = wf.objective_settings(p)
    res = {t: wf.load_results(fdir / t) for t in ["beta-b", *tags]}
    lines = []
    refs = [("beta-b", "B")]
    refs += [(t, "the constant control c0") for t in tags if t.startswith("c0-")]
    for ref_tag, label in refs:
        lines += [
            f"## Against {label} (J relative to `{ref_tag}`)",
            "",
            "| variant | mode | J | J_track | J_outage | days better | rule |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in tags:
            if t == ref_tag:
                continue
            for m in MODES:
                rr, rs = wf.pooled(res[ref_tag], m, days, p)
                cr, cs = wf.pooled(res[t], m, days, p)
                v = verdict(cr, rr, cs, rs, s)
                lines.append(
                    f"| `{t}` | {m} | {wf._f(v['J'], 4)} | {wf._f(v['J_track'], 4)} | "
                    f"{wf._f(v['J_outage'], 4)} | {v['days_improved']}/{v['days']} | "
                    f"{'pass' if v['better'] else 'fail'} |"
                )
        lines.append("")
    return lines


# --------------------------------------------------------------------------- smoke


def smoke() -> None:
    global RUNS
    RUNS = repo_root() / "runs" / "phase5_v2_smoke"  # never the real run folder
    p = c_params()
    days = day_sets(p)
    assert len(days["train"]) == 14, days
    assert not set(days["train"]) & (set(days["val"]) | set(days["devtest"]))
    for name in ("c0", "c2"):
        meta = train(name, p, hours=1.0, n_days=2, max_steps=2)
        assert meta["final_step"] == 2
    f = replay_job("c2", 2, days["val"][0], "val", 2)
    print(pd.read_csv(f)[["step", "k", "outage", "loss", "penalty"]], flush=True)
    g = score_job("c2", 2, days["val"][0], "gps", max_minutes=3.0)
    print({k: v for k, v in json.loads(g.read_text()).items() if "median" in k}, flush=True)
    print("smoke: ok", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["smoke", "train", "select", "report"])
    ap.add_argument("--variant")
    ap.add_argument("--hours", type=float)
    a = ap.parse_args()
    if a.step == "smoke":
        smoke()
    elif a.step == "train":
        train(a.variant, c_params(), hours=a.hours)
    elif a.step == "select":
        select(c_params())
    else:
        report(c_params())


if __name__ == "__main__":
    main()
