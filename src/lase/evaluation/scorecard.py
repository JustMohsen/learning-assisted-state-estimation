"""Phase 3 scorecard: accuracy *and* consistency of one run, and their pooled summary.

Everything here is offline evaluation (it uses the reference); nothing feeds the estimator.
Added for the Phase 3 completion plan (plans/PHASE_3_COMPLETION.md, WP0):

- consistency at **graph nodes** (LiDAR/RTK-anchored), not on the odometry-interpolated
  dense reference: position NEES (2 dof) and heading NEES (1 dof), coverage of the 95%
  ellipse, 99.9% excursions, and NEES binned by time since the last accepted GPS fix;
- **innovation whiteness**: autocorrelation of the whitened innovations at fixed time lags.
  A consistent filter has white innovations; correlation at long lags is an error the model
  treats as white;
- **GPS fix diagnostics**: fix error against the reference antenna position for accepted
  and rejected fixes; the time-based lock-out (span during which good fixes were rejected;
  it also counts natural gaps); and the D1a lock-out of decision D22, the most good fixes
  rejected in one run without an acceptance, outside the settling window after GPS gaps.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2

from lase.data.raw import F64, I64
from lase.data.reference import Reference
from lase.data.session import SensorStreams
from lase.evaluation.consistency import normalized_squared
from lase.evaluation.estimate import NavEstimate, associate
from lase.evaluation.metrics import ErrorSeries
from lase.geometry.euler import euler_zyx_to_matrix


@dataclass(frozen=True)
class ScorecardSettings:
    """Scorecard settings (``evaluation.scorecard`` in configs/parameters.yaml)."""

    gps_age_bins_s: tuple[float, ...]
    whiteness_lags_s: tuple[float, ...]
    whiteness_pair_tolerance: float
    excursion_prob: float
    gps_gross_fix_m: float
    gps_good_fix_m: float
    outage_after_s: float = 30.0


# --------------------------------------------------------------------------- nodes


def outage_mask(t_us: F64, spans: Sequence[tuple[int, int]], after_s: float) -> np.ndarray:
    """True inside an injected GPS outage or the ``after_s`` that follow it (re-acquisition).

    The rest of a run is normal tracking; the WP5 objective scores the two parts separately.
    """
    m = np.zeros(len(t_us), dtype=bool)
    for a, b in spans:
        m |= (t_us >= a) & (t_us <= b + after_s * 1e6)
    return m


def error_stats(err_m: F64, prefix: str) -> dict[str, float]:
    """Median, mean and 90th percentile of a position-error sample (WP5 objective)."""
    e = err_m[np.isfinite(err_m)]
    out = {f"{prefix}_n": float(len(e))}
    if len(e):
        out[f"{prefix}_median_m"] = float(np.median(e))
        out[f"{prefix}_mean_m"] = float(np.mean(e))
        out[f"{prefix}_p90_m"] = float(np.percentile(e, 90))
    return out


def tracking_outage_stats(nodes: dict[str, F64]) -> dict[str, float]:
    """Position-error statistics at graph nodes in normal tracking (``track_pos_*``) and in
    the injected-outage windows (``outage_pos_*``; only when the run had injected outages)."""
    e, m = nodes["pos_err_m"], nodes["in_outage"].astype(bool)
    out = error_stats(e[~m], "track_pos")
    if m.any():
        out.update(error_stats(e[m], "outage_pos"))
    return out


def node_consistency(
    est: NavEstimate, e_nodes: ErrorSeries, gnss_accept_t_us: I64
) -> dict[str, F64]:
    """Per-node arrays: position error norm, position/heading NEES, age of the last GPS fix.

    Only nodes with an associated estimate are returned. The GPS age is the time since the
    last *accepted* GPS update at or before the node (inf if none yet).
    """
    if est.cov is None:
        raise ValueError(f"Estimate '{est.name}' has no covariance.")
    idx, _ = associate(est, e_nodes.t_us)
    m = e_nodes.associated
    t = e_nodes.t_us[m]
    cov = est.cov[idx[m]]
    nees_pos = normalized_squared(e_nodes.pos_err[m], cov[:, :2, :2])
    nees_head = e_nodes.heading_err[m] ** 2 / cov[:, 4, 4]
    if len(gnss_accept_t_us) == 0:
        age = np.full(len(t), np.inf)
    else:
        k = np.searchsorted(gnss_accept_t_us, t, side="right") - 1
        age = np.where(k >= 0, (t - gnss_accept_t_us[np.clip(k, 0, None)]) * 1e-6, np.inf)
    return {
        "t_us": t.astype(np.float64),
        "pos_err_m": e_nodes.pos_err_norm[m],
        "heading_err_rad": e_nodes.heading_err[m],
        "nees_pos": nees_pos,
        "nees_head": nees_head,
        "gps_age_s": age,
    }


def _longest_run_s(t_us: F64, flag: np.ndarray) -> float:
    """Longest time span of consecutive flagged samples (first to last, plus one spacing)."""
    if not flag.any():
        return 0.0
    dt = float(np.median(np.diff(t_us))) if len(t_us) > 1 else 0.0
    best, start = 0.0, None
    for i, f in enumerate(flag):
        if f and start is None:
            start = i
        if start is not None and (not f or i == len(flag) - 1):
            end = i if f else i - 1
            best = max(best, (t_us[end] - t_us[start]) * 1e-6 + dt * 1e-6)
            start = None
    return best


def excursion_longest_s(nodes: dict[str, F64], s: ScorecardSettings) -> float:
    """Longest episode (s) of consecutive nodes above the excursion bound, one session only."""
    hi = float(chi2.ppf(s.excursion_prob, 2))
    return _longest_run_s(nodes["t_us"], nodes["nees_pos"] > hi)


def nees_stats(nodes: dict[str, F64], s: ScorecardSettings, prefix: str = "") -> dict[str, float]:
    """NEES summary at graph nodes (works on one session or pooled arrays)."""
    out: dict[str, float] = {}
    npos, nhead = nodes["nees_pos"], nodes["nees_head"]
    ok = np.isfinite(npos)
    if not ok.any():
        return out
    hi = float(chi2.ppf(s.excursion_prob, 2))
    out[f"{prefix}nees_pos_mean"] = float(npos[ok].mean())
    out[f"{prefix}nees_pos_median"] = float(np.median(npos[ok]))  # ideal 1.39
    out[f"{prefix}nees_pos_cov95"] = float(np.mean(npos[ok] <= chi2.ppf(0.95, 2)))  # ideal 0.95
    out[f"{prefix}nees_pos_excursion_frac"] = float(np.mean(npos[ok] > hi))  # ideal 1 - prob
    oh = np.isfinite(nhead)
    out[f"{prefix}nees_head_mean"] = float(nhead[oh].mean()) if oh.any() else np.nan
    out[f"{prefix}nees_head_cov95"] = (
        float(np.mean(nhead[oh] <= chi2.ppf(0.95, 1))) if oh.any() else np.nan
    )
    edges = (0.0, *s.gps_age_bins_s, np.inf)
    for a, b in itertools.pairwise(edges):
        m = ok & (nodes["gps_age_s"] >= a) & (nodes["gps_age_s"] < b)
        tag = f"{a:g}-{b:g}s" if np.isfinite(b) else f"{a:g}s+"
        out[f"{prefix}nees_pos_mean_gpsage_{tag}"] = float(npos[m].mean()) if m.any() else np.nan
        out[f"{prefix}n_nodes_gpsage_{tag}"] = float(m.sum())
    return out


# --------------------------------------------------------------------------- innovations


def whiten(innovation: F64, S: F64) -> F64:
    """Whitened innovations ``L^-1 r`` with ``S = L L^T``; (N, d) for (N, d) and (N, d, d)."""
    r = innovation.reshape(len(innovation), -1)
    d = r.shape[1]
    L = np.linalg.cholesky(S.reshape(len(S), d, d))
    out: F64 = np.linalg.solve(L, r[..., None])[..., 0]
    return out


def lag_autocorrelation(t_us: I64, z: F64, lag_s: float, pair_tolerance: float) -> float:
    """Correlation between whitened innovations ``lag_s`` apart (components pooled).

    Each sample is paired with the sample nearest to ``t + lag``; pairs farther than
    ``pair_tolerance`` x the median update interval from the target are dropped, so gaps
    (outages, rejections) never pair distant samples. Ideal (white): 0.
    """
    if len(t_us) < 3:
        return np.nan
    tol = pair_tolerance * float(np.median(np.diff(t_us)))
    target = t_us + int(lag_s * 1e6)
    j = np.clip(np.searchsorted(t_us, target), 1, len(t_us) - 1)
    j = np.where(np.abs(t_us[j - 1] - target) < np.abs(t_us[j] - target), j - 1, j)
    ok = (np.abs(t_us[j] - target) <= max(tol, 1.0)) & (j > np.arange(len(t_us)))
    if ok.sum() < 10:
        return np.nan
    a, b = z[ok].ravel(), z[j[ok]].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def innovation_stats(
    name: str, log: dict[str, np.ndarray], s: ScorecardSettings, t_window: tuple[int, int]
) -> dict[str, float]:
    """NIS, whitened-innovation mean and whiteness of one sensor's accepted updates."""
    out: dict[str, float] = {}
    t = log["t_us"]
    if len(t) == 0:
        return out
    m = log["accepted"] & (t >= t_window[0]) & (t <= t_window[1])
    out[f"{name}_n"] = float(m.sum())
    out[f"{name}_accept_frac"] = float(log["accepted"].mean())
    if m.sum() < 3:
        return out
    z = whiten(log["innovation"][m], log["S"][m])
    out[f"{name}_nis_accepted_mean"] = float((z**2).sum(1).mean())  # ideal = dof
    out[f"{name}_z_mean"] = float(z.mean())  # ideal 0 (bias in the measurement model)
    for lag in s.whiteness_lags_s:
        out[f"{name}_acf_{lag:g}s"] = lag_autocorrelation(t[m], z, lag, s.whiteness_pair_tolerance)
    return out


# --------------------------------------------------------------------------- GPS fixes


def gps_fix_errors(t_us: I64, streams: SensorStreams, ref: Reference, l_gps_b: F64) -> F64:
    """Horizontal error (m) of the GPS fixes used at ``t_us`` against the reference antenna."""
    g = streams.gps
    k = np.clip(np.searchsorted(g.t_us, t_us), 0, len(g.t_us) - 1)
    if not np.array_equal(g.t_us[k], t_us):
        raise ValueError("GPS update times do not match GPS fix times.")
    p_b, rpy = ref.pose_at(t_us)
    err = np.full(len(t_us), np.nan)
    ok = np.isfinite(p_b).all(1) & np.isfinite(rpy).all(1)
    if ok.any():
        C = euler_zyx_to_matrix(rpy[ok, 0], rpy[ok, 1], rpy[ok, 2])
        p_ant = p_b[ok] + C @ l_gps_b
        err[ok] = np.linalg.norm(streams.gnss_ned[k[ok], :2] - p_ant[:, :2], axis=1)
    return err


def lockout_good_fixes(
    t_us: I64,
    accepted: np.ndarray,
    good: np.ndarray,
    settle_s: float = 0.0,
    gap_s: float = np.inf,
) -> int:
    """Most good fixes rejected in one run without an accepted fix (D1a lock-out, D22).

    Fixes inside a settling window are not counted: the window starts at the first fix after
    a gap longer than ``gap_s`` between consecutive logged fixes and lasts ``settle_s``
    (``gnss.reacq_trigger_s`` and ``gnss.reacq_settle_s``, as in the filter). Counting fixes
    rather than seconds keeps natural gaps inside a run out of the measure.
    """
    best = cur = 0
    settle_until = -np.inf
    prev: int | None = None
    for ti, ai, gi in zip(t_us, accepted, good, strict=True):
        if prev is not None and (ti - prev) * 1e-6 > gap_s:
            settle_until = ti + settle_s * 1e6
        prev = int(ti)
        if ai:
            cur = 0
        elif gi and ti >= settle_until:
            cur += 1
            best = max(best, cur)
    return best


def gps_diagnostics(
    log: dict[str, np.ndarray],
    fix_err_m: F64,
    s: ScorecardSettings,
    settle_s: float = 0.0,
    gap_s: float = np.inf,
) -> dict[str, float]:
    """Accepted-fix errors and lock-out (good fixes rejected) for the GPS updates of a run.

    Time-based lock-out: from the first rejected *good* fix (error <= ``gps_good_fix_m``)
    after an accepted fix until the next accepted fix (or the end of the run); natural gaps
    inside count. D1a lock-out (D22): :func:`lockout_good_fixes` with the settling window
    ``settle_s`` after gaps longer than ``gap_s``.
    """
    t, acc = log["t_us"], log["accepted"]
    out: dict[str, float] = {"gps_fixes_evaluated": float(len(t))}
    if len(t) == 0:
        return out
    fin = np.isfinite(fix_err_m)
    good = fin & (fix_err_m <= s.gps_good_fix_m)
    out["gps_fix_err_median_m"] = float(np.median(fix_err_m[fin])) if fin.any() else np.nan
    a = acc & fin
    out["gps_accepted_err_p99_m"] = float(np.percentile(fix_err_m[a], 99)) if a.any() else np.nan
    out["gps_accepted_err_max_m"] = float(fix_err_m[a].max()) if a.any() else np.nan
    out["gps_accepted_gross_n"] = float((a & (fix_err_m > s.gps_gross_fix_m)).sum())
    n_good, n_bad = int(good.sum()), int((fin & ~good).sum())
    out["gps_rejected_good_frac"] = int((~acc & good).sum()) / max(n_good, 1)
    out["gps_rejected_bad_frac"] = int((~acc & fin & ~good).sum()) / max(n_bad, 1)
    longest, total, start = 0.0, 0.0, None
    for ti, ai, gi in zip(t, acc, good, strict=True):
        if ai:
            if start is not None:
                span = (ti - start) * 1e-6
                longest, total, start = max(longest, span), total + span, None
        elif gi and start is None:
            start = ti
    if start is not None:
        span = (t[-1] - start) * 1e-6
        longest, total = max(longest, span), total + span
    out["gps_lockout_longest_s"] = longest
    out["gps_lockout_total_s"] = total
    out["gps_lockout_good_fixes_max"] = float(lockout_good_fixes(t, acc, good, settle_s, gap_s))
    return out


# --------------------------------------------------------------------------- pooling


def pool_sessions(
    rows: Sequence[dict[str, Any]],
    arrays: Sequence[dict[str, F64]],
    s: ScorecardSettings,
) -> dict[str, float]:
    """Pooled summary over sessions: node-level statistics from the concatenated arrays,
    update statistics weighted by update counts, GPS failure counts summed, worst cases max."""
    out: dict[str, float] = {"sessions": float(len(rows))}
    if not rows:
        return out
    cat = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    pe = cat["pos_err_m"][np.isfinite(cat["pos_err_m"])]
    he = cat["heading_err_rad"][np.isfinite(cat["heading_err_rad"])]
    out["nodes_pos_median_m"] = float(np.median(pe))
    out["nodes_pos_mean_m"] = float(np.mean(pe))
    out["nodes_pos_p90_m"] = float(np.percentile(pe, 90))
    out["nodes_pos_p95_m"] = float(np.percentile(pe, 95))
    out["nodes_pos_rmse_m"] = float(np.sqrt(np.mean(pe**2)))
    out["nodes_heading_rmse_deg"] = float(np.degrees(np.sqrt(np.mean(he**2))))
    out.update(nees_stats(cat, s, prefix="nodes_"))
    if "in_outage" in cat:  # WP5 objective: tracking vs injected-outage windows
        out.update(tracking_outage_stats(cat))
    for name in ("wheel", "gnss", "nhc"):
        n = np.array([r.get(f"{name}_n", 0.0) for r in rows])
        if n.sum() == 0:
            continue
        for key in rows[0]:
            if key.startswith(f"{name}_") and (
                "acf" in key or key.endswith(("nis_accepted_mean", "z_mean"))
            ):
                v = np.array([r.get(key, np.nan) for r in rows], dtype=float)
                w = np.where(np.isfinite(v), n, 0.0)
                out[key] = float(np.nansum(v * w) / w.sum()) if w.sum() else np.nan
    for key, how in (
        ("gps_accepted_gross_n", "sum"),
        ("gps_lockout_total_s", "sum"),
        ("gps_lockout_longest_s", "max"),
        ("gps_accepted_err_max_m", "max"),
        ("nodes_nees_pos_excursion_longest_s", "max"),
        ("gps_lockout_good_fixes_max", "max"),
        ("gnss_recoveries", "sum"),
        ("gnss_reacquisitions", "sum"),
    ):
        v = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        if np.isfinite(v).any():
            out[key] = float(np.nansum(v) if how == "sum" else np.nanmax(v))
    v = np.array([r.get("nodes_nees_pos_excursion_frac", np.nan) for r in rows], dtype=float)
    if np.isfinite(v).any():  # worst session (D22 is a per-session limit)
        out["nodes_nees_pos_excursion_frac_worst"] = float(np.nanmax(v))
    for key in rows[0]:  # injected/natural outage curves: mean of the session medians
        if key.startswith(("inj_outage_med_at_", "nat_outage_med_at_")) or key.startswith(
            "rpe60s_nodes_trans"
        ):
            v = np.array([r.get(key, np.nan) for r in rows], dtype=float)
            out[f"mean_{key}"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return out


def acceptance_checks(
    summary: dict[str, float],
    nees_mean_max: float,
    cov95_min: float,
    excursion_longest_max_s: float = np.inf,
    excursion_frac_max: float = np.inf,
    lockout_good_fixes_max: float = np.inf,
) -> dict[str, Any]:
    """Phase 3 acceptance checks of a with-GPS run: the D1 bands (pooled) and the D1a GPS
    robustness limits of D22 (worst session: excursions at graph nodes, lock-out in fixes)."""
    m = summary.get("nodes_nees_pos_mean", np.nan)
    c = summary.get("nodes_nees_pos_cov95", np.nan)
    el = summary.get("nodes_nees_pos_excursion_longest_s", np.nan)
    ef = summary.get("nodes_nees_pos_excursion_frac_worst", np.nan)
    lk = summary.get("gps_lockout_good_fixes_max", np.nan)
    return {
        "pass_nees_pos_mean": bool(np.isfinite(m) and m <= nees_mean_max),
        "pass_nees_pos_cov95": bool(np.isfinite(c) and c >= cov95_min),
        "pass_gps_excursions": bool(
            np.isfinite(el)
            and np.isfinite(ef)
            and el <= excursion_longest_max_s
            and ef <= excursion_frac_max
        ),
        "pass_gps_lockout": bool(np.isfinite(lk) and lk <= lockout_good_fixes_max),
    }
