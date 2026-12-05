"""WP6 RTS smoother check on real sessions (plans/PHASE_3_COMPLETION.md WP6).

    uv run python scripts/rts_check.py OUT_DIR [--override FILE ...] [--all] [--modes gps,outages]
        [--segment-s 300] [--workers 5] [--dates D1,D2] [--max-minutes M]

Runs the filter with the segment-wise RTS smoother (``lase.filter.smoother``) on each session
and compares filter and smoother at the graph nodes:

- accuracy (median, mean, p95) and position NEES (mean, 95% coverage) for both; "interior"
  leaves out the last ``--tail-s`` seconds of each segment, where the smoother has little
  future data (the smoother equals the filter at each segment end);
- per error-state coordinate: how much the future data reduces the variance (smoothed /
  filtered variance) and the smoother's correction normalised by the standard deviation it
  removes (``z``, ideal RMS 1; well above 1: the filter is overconfident in that state).

Outputs ``sessions.csv``, ``states.csv`` and ``summary.md``. Memory: one segment per worker
(~0.6 GB at 300 s).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.evaluation.estimate import associate, reference_samples
from lase.evaluation.metrics import compute_errors
from lase.evaluation.outages import plan_outages, withhold_gps
from lase.filter.params import FilterParams
from lase.filter.runner import initial_condition_from_reference, run_filter
from lase.filter.smoother import STATE_NAMES, SegmentSmoother, segments_for
from lase.parameters import Parameters, load_parameters
from lase.utils.provenance import git_state


def _nees(est: Any, e: Any) -> np.ndarray:
    """Per-node horizontal position NEES (2 dof)."""
    idx, _ = associate(est, e.t_us)
    m = e.associated
    P = est.cov[idx[m], :2, :2]
    d = e.pos_err[m]
    return np.einsum("ni,nij,nj->n", d, np.linalg.inv(P), d)


def _stats(e: np.ndarray, prefix: str) -> dict[str, float]:
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {f"{prefix}_n": 0}
    return {
        f"{prefix}_n": len(e),
        f"{prefix}_median_m": float(np.median(e)),
        f"{prefix}_mean_m": float(np.mean(e)),
        f"{prefix}_p95_m": float(np.percentile(e, 95)),
    }


def _worker(args: tuple[dt.date, str, Parameters, float, float, float | None]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    date, mode, P, seg_s, tail_s, max_minutes = args
    t_start = time.time()
    ev, op = P.evaluation, P.evaluation.outages
    cfg = P.filter.for_date(date)
    cal = load_calibration()
    streams = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    params = FilterParams.build(cal, cfg)
    t_ref0 = int(ref.gt.t_us[ref.gt.valid][0])
    ic = initial_condition_from_reference(ref, t_ref0 + int(cfg.init.start_offset_s * 1e6))
    t_end = int(streams.imu.t_us[-1])
    if max_minutes is not None:
        t_end = min(t_end, ic.t_us + int(max_minutes * 60e6))
    s = streams
    if mode == "outages":
        earliest = ic.t_us + op.earliest_start_after_init_s * 1e6
        planned = plan_outages(
            streams,
            durations_s=op.durations_s,
            per_duration=op.per_duration,
            min_separation_s=op.min_separation_s,
            max_natural_gap_s=op.max_natural_gap_s,
            seed=int(date.strftime("%Y%m%d")),
        )
        s = withhold_gps(streams, [(a, b) for a, b in planned if a > earliest and b < t_end])
    t0 = ic.t_us + int(ev.score_start_after_init_s * 1e6)
    sm = SegmentSmoother(segments_for(t0, t_end, seg_s), l_imu=params.l_imu.numpy())
    fn = None
    if cfg.learned_model is not None:  # method C (Phase 5)
        from lase.learning.cnet import learned_fn_for

        fn = learned_fn_for(cfg, s, False, ic.t_us, t_end)
    run_filter(s, ic, cfg, params, t_end_us=t_end, recorder=sm, learned_fn=fn)
    segs = sm.finish()
    row: dict[str, Any] = {"date": date.isoformat(), "mode": mode, "segments": len(segs)}
    pools: dict[str, list[np.ndarray]] = {k: [] for k in ("f_all", "s_all", "f_in", "s_in")}
    nees: dict[str, list[np.ndarray]] = {"f": [], "s": []}
    z, ratio = [], []
    for sg in segs:
        nodes = reference_samples(ref, "nodes", t_window=(sg.t0_us, sg.t1_us))
        ef, es = compute_errors(sg.filtered, nodes), compute_errors(sg.smoothed, nodes)
        interior = nodes.t_us < sg.t1_us - int(tail_s * 1e6)
        pools["f_all"].append(ef.pos_err_norm)
        pools["s_all"].append(es.pos_err_norm)
        pools["f_in"].append(ef.pos_err_norm[interior])
        pools["s_in"].append(es.pos_err_norm[interior])
        for k, est, e in (("f", sg.filtered, ef), ("s", sg.smoothed, es)):
            if e.associated.any():
                nees[k].append(_nees(est, e))
        keep = sg.filtered.t_us < sg.t1_us - int(tail_s * 1e6)
        z.append(sg.z_correction[keep])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio.append((sg.sigma_smoothed[keep] / sg.sigma_filtered[keep]) ** 2)
    for k, v in pools.items():
        row.update(_stats(np.concatenate(v) if v else np.zeros(0), k))
    for k, v in nees.items():
        x = np.concatenate(v) if v else np.zeros(0)
        x = x[np.isfinite(x)]
        row[f"{k}_nees_mean"] = float(x.mean()) if len(x) else np.nan
        row[f"{k}_nees_cov95"] = float((x <= 5.991).mean()) if len(x) else np.nan
    Z, R = np.concatenate(z), np.concatenate(ratio)
    row["wall_min"] = (time.time() - t_start) / 60
    states = {
        name: {
            "z_rms": float(np.sqrt(np.nanmean(Z[:, j] ** 2)))
            if np.isfinite(Z[:, j]).any()
            else np.nan,
            "var_ratio_median": float(np.nanmedian(R[:, j]))
            if np.isfinite(R[:, j]).any()
            else np.nan,
            "n": int(np.isfinite(Z[:, j]).sum()),
        }
        for j, name in enumerate(STATE_NAMES)
    }
    row["states"] = states
    return row


def summarize(rows: list[dict[str, Any]], states: pd.DataFrame) -> str:
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "states"} for r in rows])
    lines = [
        "# RTS smoother check (WP6)",
        "",
        "Graph-node position error, filter vs smoother (interior: without the last part of each "
        "segment). NEES ideal 2, cov95 ideal 0.95.",
        "",
        "| mode | sessions | filter median / mean / p95 m | smoother median / mean / p95 m | "
        "interior filter | interior smoother | NEES filter / smoother | cov95 filter / smoother |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, g in df.groupby("mode"):
        w = g["f_all_n"].to_numpy()

        def wm(col: str, g: pd.DataFrame = g, w: np.ndarray = w) -> float:
            return float(np.average(g[col], weights=w))

        lines.append(
            f"| {mode} | {len(g)} | {wm('f_all_median_m'):.2f} / {wm('f_all_mean_m'):.2f} / "
            f"{wm('f_all_p95_m'):.2f} | {wm('s_all_median_m'):.2f} / {wm('s_all_mean_m'):.2f} / "
            f"{wm('s_all_p95_m'):.2f} | {wm('f_in_median_m'):.2f} / {wm('f_in_mean_m'):.2f} | "
            f"{wm('s_in_median_m'):.2f} / {wm('s_in_mean_m'):.2f} | {wm('f_nees_mean'):.2f} / "
            f"{wm('s_nees_mean'):.2f} | {wm('f_nees_cov95'):.3f} / {wm('s_nees_cov95'):.3f} |"
        )
    lines += [
        "",
        "(session-weighted averages of per-session statistics; per session in sessions.csv)",
        "",
        "Per error-state coordinate (interior outputs, pooled): variance kept by the smoother "
        "(1 = the future adds nothing) and the RMS of the correction over the removed standard "
        "deviation (ideal 1; >> 1: the filter is overconfident in that state).",
        "",
        "| mode | state | var smoothed / filtered (median) | z RMS |",
        "|---|---|---|---|",
    ]
    for _, r in states.iterrows():
        lines.append(
            f"| {r['mode']} | {r['state']} | {r['var_ratio_median']:.3f} | {r['z_rms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dates", default=None)
    ap.add_argument("--modes", default="gps,outages")
    ap.add_argument("--segment-s", type=float, default=300.0)
    ap.add_argument("--tail-s", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-minutes", type=float, default=None)
    a = ap.parse_args()
    P = load_parameters(overrides=a.override)
    dates = sorted(load_split().dates(Split.TRAIN)) if a.all else list(P.evaluation.dev_sessions)
    if a.dates:
        dates = [dt.date.fromisoformat(x) for x in a.dates.split(",")]
    modes = [m.strip() for m in a.modes.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(d, m, P, a.segment_s, a.tail_s, a.max_minutes) for d in dates for m in modes]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_worker, jobs))
    pd.DataFrame([{k: v for k, v in r.items() if k != "states"} for r in rows]).to_csv(
        out / "sessions.csv", index=False, float_format="%.6g"
    )
    st = []
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        for name in STATE_NAMES:
            n = np.array([r["states"][name]["n"] for r in rs], dtype=float)
            if n.sum() == 0:
                continue
            z2 = np.array([r["states"][name]["z_rms"] ** 2 for r in rs])
            vr = np.array([r["states"][name]["var_ratio_median"] for r in rs])
            ok = np.isfinite(z2) & (n > 0)
            st.append(
                {
                    "mode": mode,
                    "state": name,
                    "z_rms": float(np.sqrt(np.average(z2[ok], weights=n[ok])))
                    if ok.any()
                    else np.nan,
                    "var_ratio_median": float(np.nanmedian(vr)),
                    "n": int(n.sum()),
                }
            )
    states = pd.DataFrame(st)
    states.to_csv(out / "states.csv", index=False, float_format="%.6g")
    (out / "summary.md").write_text(summarize(rows, states))
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "overrides": a.override,
                "dates": [d.isoformat() for d in dates],
                "modes": modes,
                "segment_s": a.segment_s,
                "tail_s": a.tail_s,
                "max_minutes": a.max_minutes,
                "git": git_state(),
                "minutes": round((time.time() - t0) / 60, 1),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=1,
        )
        + "\n"
    )
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
