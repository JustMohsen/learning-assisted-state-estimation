"""Run the baseline filter on real sessions and score it with the Phase 2 harness."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from typing import Any, Literal

import numpy as np

from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.evaluation import scorecard as sc
from lase.evaluation.consistency import nis
from lase.evaluation.estimate import reference_samples
from lase.evaluation.metrics import compute_errors
from lase.evaluation.outages import plan_outages, withhold_gps
from lase.evaluation.report import evaluate_estimate, natural_outage_spans
from lase.filter.params import FilterConfig, FilterParams
from lase.filter.runner import initial_condition_from_reference, run_filter
from lase.parameters import Parameters, load_parameters

Mode = Literal["gps", "outages", "nogps"]


def run_session(
    date: dt.date,
    cfg: FilterConfig,
    mode: Mode = "gps",
    max_minutes: float | None = None,
    start_offset_min: float = 0.0,
    return_details: bool = False,
    params: Parameters | None = None,
    with_scorecard: bool = False,
) -> Any:
    """Run and evaluate one session.

    With ``with_scorecard`` the row also holds the Phase 3 scorecard metrics
    (:mod:`lase.evaluation.scorecard`) and the call returns ``(row, node_arrays)`` for pooling;
    with ``return_details`` as well, ``(row, node_arrays, report, estimate, injected spans,
    natural spans)``. With ``return_details`` alone: ``(row, report, estimate, injected spans,
    natural spans)``.

    Modes: ``gps`` (all sensors), ``outages`` (GPS withheld in the seeded injected windows),
    ``nogps`` (no GPS updates at all). Optionally restrict to a segment
    ``[start + offset, start + offset + max_minutes]``. Data and evaluation settings come
    from ``params`` (default: ``configs/parameters.yaml``); the filter from ``cfg``.
    """
    P = params or load_parameters()
    ev, op = P.evaluation, P.evaluation.outages
    cfg = cfg.for_date(date)
    cal = load_calibration()
    streams = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    filt_params = FilterParams.build(cal, cfg)
    t_ref0 = int(ref.gt.t_us[ref.gt.valid][0])
    ic = initial_condition_from_reference(
        ref, t_ref0 + int((cfg.init.start_offset_s + start_offset_min * 60) * 1e6)
    )
    t_end = int(streams.imu.t_us[-1])
    if max_minutes is not None:
        t_end = min(t_end, ic.t_us + int(max_minutes * 60e6))
    earliest = ic.t_us + op.earliest_start_after_init_s * 1e6
    spans: list[tuple[int, int]] = []
    run_cfg = cfg
    s = streams
    if mode == "outages":
        planned = plan_outages(
            streams,
            durations_s=op.durations_s,
            per_duration=op.per_duration,
            min_separation_s=op.min_separation_s,
            max_natural_gap_s=op.max_natural_gap_s,
            seed=int(date.strftime("%Y%m%d")),
        )
        spans = [(a, b) for a, b in planned if a > earliest and b < t_end]
        s = withhold_gps(streams, spans)
    elif mode == "nogps":
        run_cfg = cfg.model_copy(update={"gnss": cfg.gnss.model_copy(update={"enabled": False})})
    learned_fn, learned_s = None, 0.0
    if cfg.learned_model is not None:  # method C (Phase 5): features from what the filter sees
        import time

        from lase.learning.cnet import learned_fn_for

        t_l = time.perf_counter()
        learned_fn = learned_fn_for(cfg, s, mode == "nogps", ic.t_us, t_end)
        learned_s = time.perf_counter() - t_l
    res = run_filter(s, ic, run_cfg, filt_params, t_end_us=t_end, learned_fn=learned_fn)
    natural = [
        (a, b)
        for a, b in natural_outage_spans(streams, op.natural_min_gap_s)
        if a > earliest and b < t_end
    ]
    t_window = (ic.t_us + int(ev.score_start_after_init_s * 1e6), t_end)
    rep = evaluate_estimate(
        res.estimate,
        ref,
        t_window=t_window,
        injected_spans=spans,
        natural_spans=natural if mode != "nogps" else (),
        rpe_deltas_s=ev.rpe_deltas_s,
        max_staleness_us=int(ev.max_staleness_s * 1e6),
        dense_rate_hz=ev.dense_rate_hz,
        curve_offsets_s=op.curve_offsets_s,
        curve_sample_tolerance_s=op.curve_sample_tolerance_s,
        velocity_half_window_s=P.data.velocity_half_window_s,
        max_speed_mps=P.data.max_reference_speed_mps,
    )
    row: dict[str, Any] = {"date": date.isoformat(), "mode": mode, **rep.row()}
    for name, log in _update_logs(res):
        n = len(log["nis"])
        if n:
            dof = log["innovation"].reshape(n, -1).shape[1]  # measurement dimension from the data
            r = nis(log["innovation"].reshape(n, dof), log["S"].reshape(n, dof, dof))
            row[f"{name}_nis_mean"] = r.mean
            row[f"{name}_nis_median"] = float(np.median(log["nis"]))
            row[f"{name}_accept"] = float(log["accepted"].mean())
    row["gnss_recoveries"] = res.gnss_recoveries
    row["gnss_reacquisitions"] = res.gnss_reacquisitions
    row["final_wheel_scale"] = (
        float(res.biases["wheel_scale"][-1]) if len(res.biases["wheel_scale"]) else np.nan
    )
    row["final_wheel_scale_sigma"] = float(np.sqrt(res.final_P[0, 16, 16]))
    row["minutes"] = (t_end - ic.t_us) / 60e6
    row["wall_s"] = res.wall_time_s
    row["learned_s"] = learned_s  # network features and outputs (method C), outside wall_s
    row["us_per_step"] = 1e6 * res.wall_time_s / max(res.n_imu_steps, 1)
    if with_scorecard:
        sc_row, nodes = _scorecard(res, ref, streams, cal, t_window, P, run_cfg, spans)
        row.update(sc_row)
        if return_details:
            return row, nodes, rep, res.estimate, spans, natural
        return row, nodes
    if return_details:
        return row, rep, res.estimate, spans, natural
    return row


def _update_logs(res: Any) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Named per-update logs of a run; the course log only when course updates ran (WP4)."""
    logs = [("wheel", res.wheel), ("gnss", res.gnss), ("nhc", res.nonholonomic)]
    if len(res.gnss_course.get("t_us", ())):
        logs.append(("course", res.gnss_course))
    return logs


def _scorecard(
    res: Any,
    ref: Any,
    streams: Any,
    cal: Any,
    t_window: tuple[int, int],
    P: Parameters,
    cfg: FilterConfig,
    injected_spans: Sequence[tuple[int, int]] = (),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Scorecard metrics of one run (graph-node consistency, whiteness, GPS diagnostics,
    and the WP5 objective's error statistics in tracking and in injected-outage windows)."""
    s = scorecard_settings(P)
    nodes_s = reference_samples(
        ref,
        "nodes",
        t_window=t_window,
        velocity_half_window_s=P.data.velocity_half_window_s,
        max_speed_mps=P.data.max_reference_speed_mps,
    )
    e_nodes = compute_errors(res.estimate, nodes_s, int(P.evaluation.max_staleness_s * 1e6))
    g = res.gnss
    acc_t = g["t_us"][g["accepted"]] if len(g["t_us"]) else np.zeros(0, dtype=np.int64)
    nodes = sc.node_consistency(res.estimate, e_nodes, acc_t)
    row: dict[str, Any] = sc.nees_stats(nodes, s, prefix="nodes_")
    row["nodes_nees_pos_excursion_longest_s"] = sc.excursion_longest_s(nodes, s)
    nodes["in_outage"] = sc.outage_mask(nodes["t_us"], injected_spans, s.outage_after_s).astype(
        np.float64
    )
    row.update(sc.tracking_outage_stats(nodes))
    for name, log in _update_logs(res):
        row.update(sc.innovation_stats(name, log, s, t_window))
    if len(g["t_us"]):
        m = (g["t_us"] >= t_window[0]) & (g["t_us"] <= t_window[1])
        gl = {k: v[m] for k, v in g.items()}
        err = sc.gps_fix_errors(gl["t_us"], streams, ref, np.asarray(cal.sensors.gps.l_b))
        g_cfg = cfg.gnss  # the settling window of the run (D22 lock-out)
        row.update(sc.gps_diagnostics(gl, err, s, g_cfg.reacq_settle_s, g_cfg.reacq_trigger_s))
    return row, nodes


def scorecard_settings(P: Parameters) -> sc.ScorecardSettings:
    """Scorecard settings from the parameters file."""
    c = P.evaluation.scorecard
    return sc.ScorecardSettings(
        gps_age_bins_s=c.gps_age_bins_s,
        whiteness_lags_s=c.whiteness_lags_s,
        whiteness_pair_tolerance=c.whiteness_pair_tolerance,
        excursion_prob=c.excursion_prob,
        gps_gross_fix_m=c.gps_gross_fix_m,
        gps_good_fix_m=c.gps_good_fix_m,
        outage_after_s=c.outage_after_s,
    )


def _scorecard_worker(args: tuple[Any, ...]) -> Any:
    import torch

    torch.set_num_threads(1)
    date, cfg, mode, params, *rest = args
    max_minutes = rest[0] if rest else None
    try:
        return run_session(
            date, cfg, mode, max_minutes=max_minutes, params=params, with_scorecard=True
        )
    except Exception as exc:  # keep the other sessions; report the failure in the table
        return {"date": date.isoformat(), "mode": mode, "error": repr(exc)}, None


def run_scorecard(
    dates: Sequence[dt.date],
    cfg: FilterConfig,
    modes: Sequence[Mode],
    params: Parameters,
    workers: int | None = None,
) -> list[tuple[dict[str, Any], dict[str, np.ndarray] | None]]:
    """Full-session scorecard runs in parallel; one ``(row, node_arrays)`` per (date, mode)."""
    import time

    jobs = [(d, cfg, m, params) for d in dates for m in modes]
    n = workers or max(1, (os.cpu_count() or 2) - 2)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n) as ex:
        futures = {ex.submit(_scorecard_worker, j): i for i, j in enumerate(jobs)}
        out: list[Any] = [None] * len(jobs)
        for k, f in enumerate(as_completed(futures), 1):
            i = futures[f]
            out[i] = f.result()
            row = out[i][0]
            status = f"error {row['error']}" if "error" in row else f"{row.get('wall_s', 0):.0f} s"
            print(
                f"[{time.time() - t0:6.0f} s] {k}/{len(jobs)} done: {row['date']} {row['mode']} "
                f"({status})",
                flush=True,
            )
        return out


def run_scorecards(
    runs: Mapping[str, Parameters],
    dates: Sequence[dt.date],
    modes: Sequence[Mode],
    workers: int | None = None,
    max_minutes: float | None = None,
) -> dict[str, list[tuple[dict[str, Any], dict[str, np.ndarray] | None]]]:
    """Scorecard runs of several configurations in **one** worker pool (WP5 packing).

    ``runs`` maps a tag to its parameters (filter configuration included). All
    (tag, date, mode) jobs share the pool, so cores stay busy while the longest session of one
    configuration finishes. Returns, per tag, one ``(row, node_arrays)`` per (date, mode) in
    date-major order, as :func:`run_scorecard`. ``max_minutes`` is for smoke tests only.
    """
    import time

    jobs = [
        (tag, (d, P.filter, m, P, max_minutes))
        for tag, P in runs.items()
        for d in dates
        for m in modes
    ]
    n = workers or max(1, (os.cpu_count() or 2) - 2)
    t0 = time.time()
    out: dict[str, list[Any]] = {tag: [] for tag in runs}
    slots: list[Any] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=n) as ex:
        futures = {ex.submit(_scorecard_worker, j): i for i, (_, j) in enumerate(jobs)}
        for k, f in enumerate(as_completed(futures), 1):
            i = futures[f]
            slots[i] = f.result()
            row = slots[i][0]
            status = f"error {row['error']}" if "error" in row else f"{row.get('wall_s', 0):.0f} s"
            print(
                f"[{time.time() - t0:6.0f} s] {k}/{len(jobs)} done: {jobs[i][0]} {row['date']} "
                f"{row['mode']} ({status})",
                flush=True,
            )
    for (tag, _), res in zip(jobs, slots, strict=True):
        out[tag].append(res)
    return out


def summarize_scorecard(
    results: Sequence[tuple[dict[str, Any], dict[str, np.ndarray] | None]],
    modes: Sequence[Mode],
    params: Parameters,
) -> list[dict[str, Any]]:
    """One pooled row per mode (``pool_sessions``) with the D1 and D22 acceptance checks.

    The checks are computed for every mode: the WP5 screening runs use the injected-outage
    mode only, and its constraints are checked on that run (D24).
    """
    s = scorecard_settings(params)
    acc = params.evaluation.acceptance
    summary = []
    for m in modes:
        ok = [(r, n) for r, n in results if r["mode"] == m and n is not None]
        row: dict[str, Any] = {
            "mode": m,
            **sc.pool_sessions([r for r, _ in ok], [n for _, n in ok], s),
        }
        row["failed_sessions"] = sum(1 for r, n in results if r["mode"] == m and n is None)
        row.update(
            sc.acceptance_checks(
                row,
                acc.nees_pos_mean_max,
                acc.nees_pos_cov95_min,
                acc.excursion_longest_max_s,
                acc.excursion_frac_max,
                acc.lockout_good_fixes_max,
            )
        )
        summary.append(row)
    return summary


def run_dr_consistency(
    cfgs: Mapping[str, FilterConfig],
    dates: Sequence[dt.date],
    horizons_s: Sequence[float],
    starts_min: Sequence[float],
    params: Parameters,
    workers: int | None = None,
    run_margin_min: float = 0.5,
) -> list[dict[str, Any]]:
    """GPS-free runs from reference starts (``starts_min`` into each session) for each
    configuration, scored at ``horizons_s`` (``lase.evaluation.dead_reckoning``). Runs end
    ``run_margin_min`` after the last horizon. One row per (variant, date, start, horizon)."""
    from lase.evaluation.dead_reckoning import horizon_rows

    run_min = max(horizons_s) / 60 + run_margin_min
    jobs: list[tuple[Any, ...]] = []
    tags = []
    for name, cfg in cfgs.items():
        for d in dates:
            for st in starts_min:
                jobs.append((d, cfg, "nogps", run_min, st, True))
                tags.append((name, d, st))
    results = run_many(jobs, workers=workers, params=params)
    refs = {d: load_reference_for(d) for d in dates}
    rows: list[dict[str, Any]] = []
    for (name, d, st), res in zip(tags, results, strict=True):
        if res is None or not isinstance(res, tuple):
            continue
        rows.extend(horizon_rows(name, d.isoformat(), st, res[2], refs[d], horizons_s))
    return rows


def run_chain(
    dates: Sequence[dt.date],
    cfg: FilterConfig,
    mode: Mode = "gps",
    max_minutes: float | None = None,
    params: Parameters | None = None,
    out_csv: str | None = None,
    tag: str = "",
) -> list[dict[str, Any]]:
    """Run sessions in date order, carrying the wheel-scale estimate (``cfg.wheel_scale_chain``).

    If ``out_csv`` is given, the file is rewritten with all completed rows after each
    session (one file per chain; rows may differ in columns, e.g. natural-outage keys), so a
    crash never loses completed sessions.
    """
    import pandas as pd

    params = params or load_parameters()  # snapshot once; never re-read during the chain
    ch = cfg.wheel_scale_chain
    value, sigma, prev = ch.first_value, ch.first_sigma, None
    rows = []
    for d in sorted(dates):
        if prev is not None:
            days = (d - prev).days
            sigma = float(
                np.sqrt(sigma**2 + ch.sigma_floor**2 + (ch.sigma_growth_per_day * days) ** 2)
            )
        c = cfg.model_copy(
            update={
                "wheel": cfg.wheel.model_copy(update={"speed_scale": value}),
                "prior": cfg.prior.model_copy(update={"wheel_scale": sigma}),
            }
        )
        row = run_session(d, c, mode, max_minutes, params=params)
        row["init_wheel_scale"], row["init_wheel_scale_sigma"] = value, sigma
        row["variant"] = tag
        rows.append(row)
        if out_csv is not None:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        value, sigma, prev = row["final_wheel_scale"], row["final_wheel_scale_sigma"], d
    return rows


def _chain_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    import torch

    torch.set_num_threads(1)
    return run_chain(*args)


def _worker(args: tuple[Any, ...]) -> Any:
    import torch

    torch.set_num_threads(1)
    return run_session(*args)


def run_many(
    jobs: Sequence[tuple[Any, ...]],
    workers: int | None = None,
    params: Parameters | None = None,
) -> list[Any]:
    """Run ``run_session`` jobs in parallel processes (one thread each); results in job order.

    ``configs/parameters.yaml`` is loaded **once here** (or ``params`` is used) and passed to
    every job, so editing the file while jobs run cannot change or break them.
    """
    snapshot = params or load_parameters()
    full = []
    for job in jobs:
        j = list(job) + [None] * (6 - len(job))  # date, cfg, mode, max_minutes, offset, details
        j[3] = j[3] if len(job) > 3 else None
        j[4] = j[4] if len(job) > 4 and j[4] is not None else 0.0
        j[5] = bool(j[5]) if len(job) > 5 else False
        full.append((*j[:6], snapshot))
    n = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(_worker, full))


__all__ = [
    "replace",
    "run_dr_consistency",
    "run_many",
    "run_scorecards",
    "run_session",
    "summarize_scorecard",
]
