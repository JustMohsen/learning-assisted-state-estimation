"""Phase 4 beta: train method B with objective v2 and judge it against baseline A v1.

    uv run python scripts/phase4_beta.py STEP [--workers N]
    STEP: smoke | sim | train | select | eval | rts | report | night (= select, eval, rts, report)
          | test (after night; once)

Plan: plans/PHASE_4_BETA.md. Settings: ``training.beta`` in configs/parameters.yaml.

- smoke: 2 training days x 5 steps; step time, peak worker memory, and the gradient balance
  (data gradient vs anchor penalty) -> runs/phase4_beta/smoke/.
- sim: gradient-direction check on simulated data whose IMU, wheel and GPS noise match the
  filter's model: from a wrong accelerometer noise (delta -1 / +1), does the objective-v2
  gradient point back, and does the task-only gradient?
- train: AdamW on the 10 deltas (``lase.training.beta``), one chronological stream per training
  day, checkpoints every ``checkpoint_every`` steps.
- select: checkpoints at ``select_fracs`` of the run on the 8 development days (both modes),
  J against A with the tuning rule and the D1/D22 checks; picks the best passing one.
- eval: the chosen B by the agreed rule: 22 training days in both modes, the no-GPS band, the
  validation days (as the re-based pilot; A = the WP5 reference run, linked).
- rts: the RTS smoother check of B on the development days (scripts/rts_check.py), next to A's.
- report: reports/phase4_beta/summary.md.

- test: the held-out test days, run once for A v1 and the frozen B, both modes and the no-GPS
  band (plan section 4b, added at the user's request) -> reports/phase4_beta/test/.

No other step touches the test days. Every step reuses saved outputs, so the pipeline can resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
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
from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.objective import verdict
from lase.parameters import Parameters, load_parameters
from lase.training.beta import (
    TERMS,
    anchor_sigmas,
    anchors,
    filter_overrides,
    stream_chunk,
    warm_session,
)
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # the re-based pilot's evaluation (22 days, band, validation)
import wp5_finalists as wf  # the Phase 3 finalist scorecard

RUNS = repo_root() / "runs" / "phase4_beta"
OUT = repo_root() / "reports" / "phase4_beta"
B_NAME = "beta-b"
A_RTS = repo_root() / "reports" / "phase3_baseline" / "wp6" / "rts" / "states.csv"


def train_dates(p: Parameters) -> list[Any]:
    train = sorted(load_split().dates(Split.TRAIN))
    n = min(p.training.beta.n_sessions, len(train))
    idx = np.unique(np.linspace(0, len(train) - 1, n).round().astype(int))
    return [train[i] for i in idx]


def lr_at(step: int, steps: int, p: Parameters) -> float:
    b = p.training.beta
    if step < b.warmup_steps:
        return b.lr * (step + 1) / b.warmup_steps
    frac = (step - b.warmup_steps) / max(steps - b.warmup_steps, 1)
    return b.lr_final + 0.5 * (b.lr - b.lr_final) * (1 + math.cos(math.pi * frac))


# --------------------------------------------------------------------------- training


def train(p: Parameters, out: Path, dates: list[Any], steps: int, max_hours: float) -> np.ndarray:
    out.mkdir(parents=True, exist_ok=True)
    b = p.training.beta
    delta = torch.zeros(len(TERMS), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=b.lr, weight_decay=0.0)
    sig = anchor_sigmas(p)
    snaps: dict[Any, Any] = dict.fromkeys(dates)
    ks = dict.fromkeys(dates, 0)
    pools = {d: ProcessPoolExecutor(max_workers=1) for d in dates}
    log: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    t_start = time.time()
    print(f"train: {len(dates)} day streams, {steps} steps at most, {max_hours} h", flush=True)
    try:
        for i in range(0, len(dates), 3):  # session loading is the memory peak: 3 at a time
            batch = dates[i : i + 3]
            for f in [pools[d].submit(warm_session, (d, p)) for d in batch]:
                f.result()
        print(f"{time.strftime('%H:%M')} sessions loaded", flush=True)
        for step in range(steps):
            t0 = time.time()
            futs = {
                d: pools[d].submit(stream_chunk, (d, snaps[d], ks[d], delta.detach().tolist(), p))
                for d in dates
            }
            res = {d: f.result() for d, f in futs.items()}
            for d, r in res.items():
                snaps[d], ks[d] = r.pop("next"), r.pop("k_next")
                chunks.append({"step": step, **{k: v for k, v in r.items() if k != "grad"}})
            ok = [r for r in res.values() if r["n"] > 0]
            g_data = np.mean([r["grad"] for r in ok], axis=0)
            opt.zero_grad()
            pen = b.anchor_penalty_weight * ((delta / sig) ** 2).sum()
            pen.backward()  # type: ignore[no-untyped-call]
            assert delta.grad is not None
            g_pen = delta.grad.detach().numpy().copy()
            delta.grad += torch.as_tensor(g_data)
            gnorm = float(torch.nn.utils.clip_grad_norm_([delta], 1.0))
            lr = lr_at(step, steps, p)
            for gr in opt.param_groups:
                gr["lr"] = lr
            opt.step()
            row = {
                "step": step,
                "loss": float(np.mean([r["loss"] for r in ok])),
                "task": float(np.mean([r.get("task", np.nan) for r in ok])),
                "nll": float(np.mean([r.get("nll", np.nan) for r in ok])),
                "d2": float(np.mean([r.get("d2", np.nan) for r in ok])),
                "penalty": float(pen.detach()),
                "grad_norm": gnorm,
                "lr": lr,
                "wall_s": time.time() - t0,
                "chunk_wall_max_s": max(r["wall_s"] for r in res.values()),
                "outage_chunks": sum(r["outage"] for r in res.values()),
                **{f"delta_{k}": float(v) for k, v in zip(TERMS, delta.detach(), strict=True)},
                **{f"gdata_{k}": float(v) for k, v in zip(TERMS, g_data, strict=True)},
                **{f"gpen_{k}": float(v) for k, v in zip(TERMS, g_pen, strict=True)},
            }
            log.append(row)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False, float_format="%.6g")
            pd.DataFrame(chunks).to_csv(out / "chunks.csv", index=False, float_format="%.6g")
            if (step + 1) % b.checkpoint_every == 0:
                np.save(out / f"delta_step{step + 1:04d}.npy", delta.detach().numpy())
            print(
                f"{time.strftime('%H:%M')} step {step:3d} loss {row['loss']:.3f} "
                f"(task {row['task']:.3f} nll {row['nll']:.3f} d2 {row['d2']:.1f}) "
                f"|g| {gnorm:.3f} delta {np.round(delta.detach().numpy(), 3)} "
                f"({row['wall_s']:.0f}s)",
                flush=True,
            )
            if time.time() - t_start > max_hours * 3600:
                print(f"train: stopped after {max_hours} h at step {step + 1}", flush=True)
                break
    finally:
        for ex in pools.values():
            ex.shutdown()
    final = delta.detach().numpy()
    np.save(out / f"delta_step{len(log):04d}.npy", final)
    np.save(out / "delta_final.npy", final)
    return final


def smoke(p: Parameters) -> None:
    out = RUNS / "smoke"
    dates = train_dates(p)[:2]
    t0 = time.time()
    train(p, out, dates, steps=5, max_hours=1.0)
    log = pd.read_csv(out / "train_log.csv")
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9  # bytes on macOS
    b = p.training.beta
    sig = anchor_sigmas(p).numpy()
    g0 = np.array([log[f"gdata_{k}"].iloc[0] for k in TERMS])
    # where the anchor penalty alone would stop each delta against the first data gradient
    eq = -g0 * sig**2 / (2 * b.anchor_penalty_weight)
    bal = pd.DataFrame({"term": TERMS, "sigma_anchor": sig, "grad_data_step0": g0, "delta_eq": eq})
    bal.to_csv(out / "balance.csv", index=False, float_format="%.4g")
    text = [
        f"smoke: {len(dates)} days x {len(log)} steps in {(time.time() - t0) / 60:.1f} min",
        f"step wall time: median {log['wall_s'].median():.0f} s, max {log['wall_s'].max():.0f} s; "
        f"slowest chunk {log['chunk_wall_max_s'].max():.0f} s",
        f"peak worker memory: {peak_gb:.2f} GB (one worker; x{b.workers} for the run)",
        "gradient balance (delta_eq = where the anchor alone would stop the first step's push):",
        bal.to_string(index=False, float_format=lambda x: f"{x:.3g}"),
    ]
    (out / "smoke.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


# --------------------------------------------------------------------------- simulation check


def sim_check(p: Parameters) -> None:
    """Accelerometer-noise gradient on simulated data with the filter's own noise model."""
    from dataclasses import replace

    import tests.unit.test_runner as tr

    from lase.filter.params import FilterParams
    from lase.filter.runner import initial_condition_from_reference, initial_state
    from lase.sim.config import ImuErrors
    from lase.training.beta import chunk_loss, head
    from lase.training.loop import LoopBook, Snapshot, run_segment
    from lase.training.pilot import Session

    out = RUNS / "sim"
    out.mkdir(parents=True, exist_ok=True)
    cfg = p.filter
    cfg = cfg.model_copy(  # white GPS in the simulator, so the filter's GPS model matches it
        update={"gnss": cfg.gnss.model_copy(update={"corr_sigma": False, "sigma_m": 3.0})}
    )
    fs = 1e6 / 21_000  # the helper's IMU rate
    imu = ImuErrors(
        acc_noise_mps2=cfg.noise.acc_noise_density * math.sqrt(fs),
        gyr_noise_radps=cfg.noise.gyr_noise_density * math.sqrt(fs),
        acc_bias_init_mps2=0.0,
        gyr_bias_init_radps=0.0,
    )
    # the test helper's simulated drive, with the filter's own noise model: IMU white noise at
    # the configured densities, white GPS 3 m, wheel noise 0.15 m/s (patched in its namespace)
    tr._zero_imu = lambda: imu
    gps_cls, wh_cls = tr.GpsErrors, tr.WheelErrors
    tr.GpsErrors = lambda **kw: gps_cls(white_sigma_m=3.0, gm_sigma_m=0.0, mode2_frac=0.0)
    tr.WheelErrors = lambda speed_scale, noise_mps: wh_cls(
        speed_scale=speed_scale, noise_mps=cfg.wheel.sigma_mps
    )
    rng_orig = np.random.default_rng
    rows = []
    for seed in range(3):
        np.random.default_rng = lambda s=0, _seed=seed: rng_orig(1000 + _seed)  # type: ignore[assignment]
        try:
            streams, ref, cal = tr._clean_streams(1.0)
        finally:
            np.random.default_rng = rng_orig  # type: ignore[assignment]
        params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
        ic = initial_condition_from_reference(ref, tr.T0 + 20_000_000)
        st, P = initial_state(ic, streams, params, cfg)
        start = Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))
        sess = Session(streams.date, streams, ref, cfg, params)
        for nll_w in (1.0, 0.0):
            pw = p.model_copy(
                update={
                    "training": p.training.model_copy(
                        update={"beta": p.training.beta.model_copy(update={"nll_weight": nll_w})}
                    )
                }
            )
            for x in (-1.0, 0.0, 1.0):
                d = torch.zeros(len(TERMS), dtype=torch.float64)
                d[:3] = x
                d.requires_grad_(True)
                h = head(d)
                res = run_segment(
                    streams,
                    cfg,
                    params,
                    start,
                    tr.T0 + 110_000_000,
                    lambda t, k, h=h: h,
                    t_grad_us=start.t_us,
                    t_out_us=start.t_us + 20_000_000,
                    with_cov=True,
                )
                loss, _n, parts = chunk_loss(sess, res, pw)
                loss.backward()  # type: ignore[no-untyped-call]
                assert d.grad is not None
                rows.append(
                    {
                        "seed": seed,
                        "objective": "v2 (task + NLL)" if nll_w else "task only",
                        "acc_delta": x,
                        "grad_acc_sum": float(d.grad[:3].sum()),
                        "d2": parts.get("d2"),
                    }
                )
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sim_check.csv", index=False, float_format="%.4g")
    summ = df.groupby(["objective", "acc_delta"])["grad_acc_sum"].agg(["mean", "std"])
    text = [
        "Accelerometer-noise gradient (sum over x/y/z) on simulated drives whose noise matches",
        "the filter's model (truth: delta = 0). Correct direction: negative at -1 (raise the",
        "noise), positive at +1 (lower it).",
        "",
        summ.to_string(float_format=lambda x: f"{x:.4g}"),
    ]
    (out / "sim_check.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


# --------------------------------------------------------------------------- selection


def b_overrides(p: Parameters, delta: np.ndarray) -> dict[str, Any]:
    ref = wf._yaml(pp.A_RUNS / "override.yaml")
    return pp._merge(ref, {"filter": filter_overrides(p.filter, delta.tolist())})


def checkpoints(p: Parameters) -> dict[str, Path]:
    tdir = RUNS / "train"
    files = sorted(tdir.glob("delta_step*.npy"))
    if not files:
        raise SystemExit(f"no checkpoints in {tdir}")
    last = int(files[-1].stem.removeprefix("delta_step"))
    steps = sorted({int(f.stem.removeprefix("delta_step")) for f in files})
    picks = []
    for frac in p.training.beta.select_fracs:
        want = frac * last
        picks.append(min(steps, key=lambda s, w=want: abs(s - w)))
    return {f"step{s:04d}": tdir / f"delta_step{s:04d}.npy" for s in sorted(set(picks))}


def select(p: Parameters, workers: int) -> str:
    sdir = OUT / "select"
    sdir.mkdir(parents=True, exist_ok=True)
    f = sdir / "selection.json"
    if f.exists():
        return str(json.loads(f.read_text())["chosen"])
    ref = sdir / "reference"
    if not ref.exists():
        ref.symlink_to(os.path.relpath(pp.A_RUNS, sdir), target_is_directory=True)
    dev = sorted(p.evaluation.dev_sessions)
    cks = checkpoints(p)
    for name, path in cks.items():
        wf.run_finalist(sdir / name, name, b_overrides(p, np.load(path)), dev, workers, None)
    devs = [x.isoformat() for x in dev]
    wf.report(sdir, ["reference", *cks], dev, devs, p)
    rep = json.loads((sdir / "report.json").read_text())
    score = {}
    for name in cks:
        modes = [rep["modes"][m][name] for m in wf.MODES]
        passes = all(all(m["checks"].values()) for m in modes)
        score[name] = {"J_mean": float(np.mean([m["J"] for m in modes])), "passes": passes}
    passing = [n for n in cks if score[n]["passes"]]
    pool = passing or list(cks)
    chosen = min(pool, key=lambda n: score[n]["J_mean"])
    f.write_text(
        json.dumps({"chosen": chosen, "all_checks_pass": bool(passing), "scores": score}, indent=1)
        + "\n"
    )
    print(f"{time.strftime('%H:%M')} select: {chosen} {score[chosen]}", flush=True)
    return chosen


# --------------------------------------------------------------------------- evaluation


def evaluate(p: Parameters, workers: int) -> None:
    chosen = json.loads((OUT / "select" / "selection.json").read_text())["chosen"]
    delta = np.load(RUNS / "train" / f"delta_{chosen}.npy")
    d = pp.Paths("", root="phase4_beta")
    d.fdir.mkdir(parents=True, exist_ok=True)
    a = anchors(p.filter)
    learned = {
        k: {"anchor": a[k], "delta": float(v), "factor": math.exp(v), "value": a[k] * math.exp(v)}
        for k, v in zip(TERMS, delta, strict=True)
    }
    (OUT / "learned.json").write_text(
        json.dumps({"checkpoint": chosen, **learned}, indent=1) + "\n"
    )
    pp.link_reference(d)
    train_days = sorted(load_split().dates(Split.TRAIN))
    wf.run_finalist(d.fdir / B_NAME, B_NAME, b_overrides(p, delta), train_days, workers, None)
    pp.run_dr(p, d, train_days, workers, name=B_NAME)
    pp.run_validation(d, workers, name=B_NAME)
    pp.finalist_report(p, d, name=B_NAME, title="Phase 4 beta (B)", label="B beta")


def rts(workers: int) -> None:
    out = OUT / "rts"
    if (out / "states.csv").exists():
        return
    ov = OUT / "finalists" / B_NAME / "override.yaml"
    cmd = [sys.executable, str(Path(__file__).parent / "rts_check.py"), str(out)]
    subprocess.run([*cmd, "--override", str(ov), "--workers", str(workers)], check=True)


TEST = OUT / "test"
TEST_NAMES = {"reference": "A v1 (Phase 3)", B_NAME: "B beta (Phase 4)"}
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


def literature_lines(res: dict[str, Any], days: list[str]) -> list[str]:
    """Whole-session position RMSE per test day: A and B (GPS mode), Phase 2's fixed baselines,
    and Song et al.'s published numbers."""
    cols = [d for d in SONG_DAYS if d in days]
    lines = [
        "## Literature context: position RMSE per test day (m)",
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

    for n, label in TEST_NAMES.items():
        by_day = {r["date"]: r for r, nodes in res[n] if r["mode"] == "gps" and nodes is not None}
        lines.append(
            row(
                f"**{label}**",
                [float(by_day.get(d, {}).get("nodes_pos_rmse_m", math.nan)) for d in cols],
            )
        )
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


def test_days(p: Parameters, workers: int) -> None:
    """The held-out test days, run once for A v1 and the chosen B (plan section 4b).

    Both configurations are frozen before this step: A since Phase 3 (D30), B by the selection on
    training days (step eval). A crash resumes with the same configurations; a finished run is
    never rerun.
    """
    if (TEST / "report.md").exists():
        print(f"{time.strftime('%H:%M')} test: finished (run once, not rerun)", flush=True)
        return
    ov_b = OUT / "finalists" / B_NAME / "override.yaml"
    if not ov_b.exists() or not (OUT / "select" / "selection.json").exists():
        raise SystemExit("test: B is not frozen yet; run select and eval first")
    fdir = TEST / "finalists"
    dates = sorted(load_split().dates(Split.TEST))
    cfgs = {"reference": wf._yaml(pp.A_RUNS / "override.yaml"), B_NAME: wf._yaml(ov_b)}
    TEST.mkdir(parents=True, exist_ok=True)
    reg = TEST / "preregistration.json"
    if reg.exists():
        if json.loads(reg.read_text())["overrides"] != json.loads(json.dumps(cfgs)):
            raise SystemExit(f"{reg}: the frozen configurations changed; the test run is once only")
    else:
        sel = json.loads((OUT / "select" / "selection.json").read_text())
        reg.write_text(
            json.dumps(
                {
                    "plan": "plans/PHASE_4_BETA.md section 4b",
                    "requested": "user, 5 December 2026: held-out score of Phase 4 next to Phase 3",
                    "test_days": [x.isoformat() for x in dates],
                    "modes": list(pp.MODES),
                    "dr_starts_min": list(wf.DR_STARTS_MIN),
                    "b_checkpoint": sel["chosen"],
                    "overrides": cfgs,
                    "git": git_state(),
                    "frozen": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=1,
            )
            + "\n"
        )
    for name, ov in cfgs.items():
        wf.run_finalist(fdir / name, name, ov, dates, workers, None)
    wf.run_dr(fdir / "dr", {n: fdir / n for n in cfgs}, dates, p, workers, smoke=False)
    test_report(p, fdir, dates)


def test_report(p: Parameters, fdir: Path, dates: list[Any]) -> None:
    s = wf.objective_settings(p)
    days = [x.isoformat() for x in dates]
    res = {n: wf.load_results(fdir / n) for n in TEST_NAMES}
    lines = [
        "# Test days: Phase 4 beta (B) vs baseline A v1 (Phase 3)",
        "",
        f"Run once ({time.strftime('%Y-%m-%d %H:%M')}) on the held-out test days "
        f"{', '.join(days)}; plan: plans/PHASE_4_BETA.md section 4b. Both configurations were "
        "frozen before the run (preregistration.json). J is B relative to A (1 = A, lower is "
        "better; D24). The tuning rule: J more than 1% better and better on at least 75% of the "
        "days (with 3 days: all 3).",
        "",
    ]
    rep: dict[str, Any] = {"days": days, "modes": {}}
    for mode in pp.MODES:
        rows = {n: wf.pooled(res[n], mode, days, p) for n in TEST_NAMES}
        lines += [
            f"## Mode: {mode}",
            "",
            "| method | median m | mean m | p95 m | heading RMSE deg | NEES mean | cov95 | "
            "excursion longest s | lock-out good fixes max | failed | checks |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        mrep: dict[str, Any] = {}
        for n, label in TEST_NAMES.items():
            row = rows[n][0]
            checks = {k: bool(v) for k, v in row.items() if str(k).startswith("pass_")}
            failed = [k for k, ok in checks.items() if not ok]
            lines.append(
                f"| {label} | {wf._f(row.get('nodes_pos_median_m'))} | "
                f"{wf._f(row.get('nodes_pos_mean_m'))} | {wf._f(row.get('nodes_pos_p95_m'))} | "
                f"{wf._f(row.get('nodes_heading_rmse_deg'), 2)} | "
                f"{wf._f(row.get('nodes_nees_pos_mean'), 2)} | "
                f"{wf._f(row.get('nodes_nees_pos_cov95'), 3)} | "
                f"{wf._f(row.get('nodes_nees_pos_excursion_longest_s'), 0)} | "
                f"{wf._f(row.get('gps_lockout_good_fixes_max'), 0)} | "
                f"{int(row.get('failed_sessions', 0))} | "
                f"{'all pass' if checks and not failed else 'FAIL ' + ', '.join(failed)} |"
            )
            mrep[n] = {
                "pooled": {k: v for k, v in row.items() if not isinstance(v, np.ndarray)},
                "checks": checks,
            }
        (ra, sa), (rb, sb) = rows["reference"], rows[B_NAME]
        v = verdict(rb, ra, sb, sa, s)
        dm = wf._pct(rb["nodes_pos_median_m"], ra["nodes_pos_median_m"])
        d95 = wf._pct(rb["nodes_pos_p95_m"], ra["nodes_pos_p95_m"])
        lines += [
            "",
            f"B vs A: J {wf._f(v['J'], 4)} (track {wf._f(v['J_track'], 4)}, outage "
            f"{wf._f(v['J_outage'], 4)}); better on {v['days_improved']}/{v['days']} days; "
            f"tuning rule {'pass' if v['better'] else 'fail'}; median {dm:+.1f}%, p95 {d95:+.1f}%.",
            "",
            "| day | A median m | B median m | A p95 m | B p95 m | J (B vs A) |",
            "|---|---|---|---|---|---|",
        ]
        for day in days:
            a_d, b_d = sa.get(day, {}), sb.get(day, {})
            lines.append(
                f"| {day} | {wf._f(a_d.get('nodes_pos_median_m'))} | "
                f"{wf._f(b_d.get('nodes_pos_median_m'))} | {wf._f(a_d.get('nodes_pos_p95_m'))} | "
                f"{wf._f(b_d.get('nodes_pos_p95_m'))} | "
                f"{wf._f(v['per_day'].get(day, math.nan), 4)} |"
            )
        lines.append("")
        mrep["verdict"] = {k: v[k] for k in ("J", "J_track", "J_outage", "days_improved", "days")}
        mrep["verdict"].update(rule=v["better"], per_day=v["per_day"], median_pct=dm, p95_pct=d95)
        rep["modes"][mode] = mrep
    runs = pd.read_csv(fdir / "dr" / "runs.csv")
    summ = summarize_dr(runs)
    lines += [
        "## No-GPS dead-reckoning band (D1: normalised RMS 0.7-1.5 at every horizon)",
        "",
        "| method | score (mean abs ln z) | in band | z min | z max |",
        "|---|---|---|---|---|",
    ]
    rep["dr"] = {}
    for n, label in TEST_NAMES.items():
        b = band_score(summ, n)
        rep["dr"][n] = b
        lines.append(
            f"| {label} | {wf._f(b['score'])} | {'yes' if b['in_band'] else 'no'} | "
            f"{wf._f(b['z_min'], 2)} | {wf._f(b['z_max'], 2)} |"
        )
    lines += [
        "",
        "| method | horizon s | n | z along | z cross | heading sqrt(NEES) | along m | cross m |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summ.iterrows():
        lines.append(
            f"| {TEST_NAMES.get(r['variant'], r['variant'])} | {r['horizon_s']:g} | {int(r['n'])} | "
            f"{wf._f(r['z_along_rms'], 2)} | {wf._f(r['z_cross_rms'], 2)} | "
            f"{wf._f(math.sqrt(r['nees_head_mean']), 2)} | {wf._f(r['err_along_rms_m'], 2)} | "
            f"{wf._f(r['err_cross_rms_m'], 2)} |"
        )
    lines += ["", *literature_lines(res, days)]
    (TEST / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    (TEST / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{time.strftime('%H:%M')} test: {TEST / 'report.md'}", flush=True)


def summary(p: Parameters) -> None:
    lines = [f"# Phase 4 beta: summary ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    lj = OUT / "learned.json"
    if lj.exists():
        learned = json.loads(lj.read_text())
        lines += [
            f"Chosen checkpoint: `{learned.pop('checkpoint')}`.",
            "",
            "| term | anchor (A v1) | factor | B value |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {k} | {v['anchor']:.4g} | x{v['factor']:.3f} | {v['value']:.4g} |"
            for k, v in learned.items()
        ]
        lines.append("")
    sel = OUT / "select" / "selection.json"
    if sel.exists():
        s = json.loads(sel.read_text())
        lines += ["## Selection (development days)", "", "| checkpoint | J mean | all checks |"]
        lines.append("|---|---|---|")
        lines += [
            f"| `{n}` | {v['J_mean']:.4f} | {'pass' if v['passes'] else 'FAIL'} |"
            for n, v in s["scores"].items()
        ]
        lines += ["", f"Chosen: `{s['chosen']}`.", ""]
    rep = OUT / "finalists" / "report.md"
    if rep.exists():
        lines += [
            f"22-day and validation report: [{rep.relative_to(OUT)}]({rep.relative_to(OUT)})",
            "",
        ]
    st = OUT / "rts" / "states.csv"
    if st.exists() and A_RTS.exists():
        a, b = pd.read_csv(A_RTS), pd.read_csv(st)
        key = [c for c in ("mode", "state") if c in a.columns and c in b.columns]
        zc = next((c for c in a.columns if c.startswith("z") and "rms" in c), None)
        if key and zc:
            m = a[[*key, zc]].merge(b[[*key, zc]], on=key, suffixes=(" A", " B"))
            cols = list(m.columns)
            lines += [
                "## RTS check: per-state z (ideal ~1)",
                "",
                "| " + " | ".join(cols) + " |",
                "|" + "---|" * len(cols),
            ]
            for _, r in m.iterrows():
                vals = [f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
                lines.append("| " + " | ".join(vals) + " |")
            lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "baseline": "baseline-a-v1",
                "train_days": [x.isoformat() for x in train_dates(p)],
                "git": git_state(),
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "beta": p.training.beta.model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{time.strftime('%H:%M')} summary: {OUT / 'summary.md'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--phase7", action="store_true", help="test step: run it (Phase 7 only)")
    a = ap.parse_args()
    p = load_parameters()  # snapshot once
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "parameters_snapshot.yaml").write_text(yaml.safe_dump(p.model_dump(mode="json")))
    b = p.training.beta
    if a.step == "smoke":
        smoke(p)
    elif a.step == "sim":
        sim_check(p)
    elif a.step == "train":
        train(p, RUNS / "train", train_dates(p), b.steps, b.max_train_hours)
    elif a.step in ("select", "night"):
        select(p, a.workers)
    if a.step in ("eval", "night"):
        evaluate(p, a.workers)
    if a.step in ("rts", "night"):
        rts(a.workers)
    if a.step in ("report", "night"):
        summary(p)
    if a.step == "test":  # separate from night on purpose: run once, after every method is frozen
        if not a.phase7:
            print(
                f"{time.strftime('%H:%M')} test: deferred to Phase 7 (user decision, 5 December "
                "02:15): A, B and C run on the test days together once all are frozen",
                flush=True,
            )
            return 0
        test_days(p, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
