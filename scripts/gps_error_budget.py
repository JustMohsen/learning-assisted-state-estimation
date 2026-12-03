"""WP2.1 GPS error budget against the reference (plans/PHASE_3_COMPLETION.md).

    uv run python scripts/gps_error_budget.py [--latency-s L] [--fixes-out PATH]

Error of every valid consumer-GPS fix on the 22 training days: fix minus the reference
antenna position (dense reference pose plus the lever arm), north/east and along/cross-track
(reference course). No filter in the loop. Held fixes (repeats) are excluded, as in the
filter. With ``--latency-s L`` each fix is compared with the reference at t - L (a fix
reported L seconds late); outputs then carry the suffix ``_lat<ms>ms``. Writes
reports/phase3_baseline/gps_error_budget[_lat<ms>ms]_*.csv:

- sessions: per day: offsets, spreads, tails, latency, raw-GPS accuracy at graph nodes;
- latency: a time-shift scan of the residual RMS and along-track mean (per day: shift of
  minimum RMS and of zero along-track error), and the body-frame error by speed: a reporting
  delay L gives a forward error -L * speed and none at rest, a lever-arm error a constant;
- acf: pooled 1-Hz autocovariance of the inlier error, raw (session offset kept, as the
  filter sees it) and with each session's mean removed;
- averaging: Allan deviation and the spread of T-second means against the white prediction,
  i.e. how many independent fixes T seconds of 1-Hz fixes are worth;
- fits: white + Gauss-Markov (GM), + a per-session constant, and white + two GMs;
- bins: error by fix mode, satellite count, speed and time since an outage;
- tails: normalised squared error against the chi-square(2) quantiles;
- velocity (WP4 step 1): the GPS speed and track fields against the reference, and against
  speed/course from differenced GPS positions (Doppler-derived or not).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from lase.data.calibration import load_calibration
from lase.data.conversions import interp_at
from lase.data.raw import RowFlag
from lase.data.session import load_inputs, load_reference_for
from lase.data.splits import Split, load_split
from lase.geometry.euler import euler_zyx_to_matrix
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

INLIER_M = 10.0  # |error| cut for the correlation fits (Phase 2 used the same)
SEG_GAP_US = 2_000_000  # 1-Hz series break at gaps longer than this
OUTAGE_S = 5.0  # a gap this long between valid fixes counts as an outage
MOVING_MPS = 0.5
SHIFTS_S = np.round(np.arange(-1.5, 1.51, 0.1), 2)
MAX_LAG = 900
AVG_T = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200)


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def antenna_error(ref: Any, lever: np.ndarray, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    p, rpy = ref.pose_at(t)
    C = euler_zyx_to_matrix(rpy[:, 0], rpy[:, 1], rpy[:, 2])
    out: np.ndarray = z - (p + C @ lever)[:, :2]
    return out


def extract(job: tuple[dt.date, float]) -> dict[str, Any]:
    """Per-fix table plus the latency scan and the node comparison for one session."""
    date, latency_s = job
    P = load_parameters()
    cal = load_calibration()
    s = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    g = s.gps
    lever = np.asarray(cal.sensors.gps.l_b, dtype=float)
    held = (g.flags & np.uint16(RowFlag.GPS_HELD)) != 0
    use = g.valid & ~held
    t = g.t_us[use]
    lat_us = round(latency_s * 1e6)
    t_ref = t - lat_us  # reference time the fix describes
    z = s.gnss_ned[use, :2]
    r = antenna_error(ref, lever, t_ref, z)
    v, vok = ref.velocity_w(t_ref, half_window_us=500_000)
    yaw = ref.pose_at(t_ref)[1][:, 2]
    bx = r[:, 0] * np.cos(yaw) + r[:, 1] * np.sin(yaw)  # body forward
    by = -r[:, 0] * np.sin(yaw) + r[:, 1] * np.cos(yaw)  # body right
    ok = np.isfinite(r).all(1)
    speed = np.hypot(v[:, 0], v[:, 1])
    course = np.arctan2(v[:, 1], v[:, 0])
    u = np.c_[np.cos(course), np.sin(course)]
    moving = vok & (speed > 0.3)
    along = np.where(moving, (r * u).sum(1), np.nan)
    cross = np.where(moving, r[:, 1] * u[:, 0] - r[:, 0] * u[:, 1], np.nan)
    tv = g.t_us[g.valid]
    prev = np.r_[tv[0], tv[:-1]]
    gap_s = (tv - prev) * 1e-6
    outage_end = np.r_[tv[0], tv[gap_s > OUTAGE_S]]  # the session start counts as one
    k = np.clip(np.searchsorted(outage_end, t, side="right") - 1, 0, None)
    since_outage = (t - outage_end[k]) * 1e-6
    fixes = pd.DataFrame(
        {
            "date": date.isoformat(),
            "t_us": t,
            "rN": r[:, 0],
            "rE": r[:, 1],
            "along": along,
            "cross": cross,
            "bx": bx,
            "by": by,
            "speed": np.where(vok, speed, np.nan),
            "course": np.where(vok, course, np.nan),
            "mode": g.mode[use],
            "nsats": g.num_sats[use],
            "since_outage_s": since_outage,
            "gps_speed": g.speed[use],
            "gps_track_deg": g.track[use],
        }
    )[ok]
    # time-shift scan: error if the fix belonged to time t - shift (positive = fix late)
    inl = (
        ok
        & (np.linalg.norm(np.nan_to_num(r, nan=1e9), axis=1) < INLIER_M)
        & vok
        & (speed > MOVING_MPS)
    )
    scan = []
    for sh in SHIFTS_S:
        rs = antenna_error(ref, lever, t_ref[inl] - int(sh * 1e6), z[inl])
        al = (rs * u[inl]).sum(1)
        scan.append(
            {
                "date": date.isoformat(),
                "shift_s": sh,
                "rms_m": float(np.sqrt(np.nanmean((rs**2).sum(1)))),
                "along_mean_m": float(np.nanmean(al)),
            }
        )
    # raw GPS accuracy at graph nodes (nearest used fix within 0.25 s)
    nv = ref.nodes.valid
    tn = ref.nodes.t_us[nv]
    j = np.clip(np.searchsorted(t, tn), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - tn) < np.abs(t[j] - tn), j - 1, j)
    close = np.abs(t[j] - tn) <= 250_000
    rn = antenna_error(ref, lever, t_ref[j[close]], z[j[close]])
    node_err = np.linalg.norm(rn, axis=1)
    hours = (g.t_us[g.valid][-1] - g.t_us[g.valid][0]) * 1e-6 / 3600
    return {
        "fixes": fixes,
        "scan": pd.DataFrame(scan),
        "node": {
            "date": date.isoformat(),
            "nodes": int(nv.sum()),
            "nodes_with_fix": int(close.sum()),
            "raw_node_median_m": float(np.nanmedian(node_err)),
            "raw_node_p95_m": float(np.nanquantile(node_err, 0.95)),
        },
        "meta": {
            "date": date.isoformat(),
            "hours": hours,
            "valid": int(g.valid.sum()),
            "held": int((held & g.valid).sum()),
            "rate_hz": float(g.valid.sum() / (hours * 3600)),
        },
    }


def one_hz_segments(df: pd.DataFrame, cols: list[str]) -> list[np.ndarray]:
    """Inlier error on a 1-Hz grid, split into contiguous segments (per session)."""
    out = []
    for _, d in df.groupby("date"):
        d = d[np.hypot(d.rN, d.rE) < INLIER_M].dropna(subset=cols)
        t = d.t_us.to_numpy()
        x = d[cols].to_numpy()
        breaks = np.flatnonzero(np.diff(t) > SEG_GAP_US)
        for seg in np.split(np.arange(len(t)), breaks + 1):
            if len(seg) < 60:
                continue
            grid = np.arange(t[seg[0]], t[seg[-1]], 1_000_000, dtype=np.int64)
            out.append(interp_at(t[seg], x[seg], grid))
    return out


def autocov(segs: list[np.ndarray], max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Pooled autocovariance E[x_t x_t+k] over segments and columns (no mean removed)."""
    num = np.zeros(max_lag + 1)
    den = np.zeros(max_lag + 1)
    for x in segs:
        L = min(max_lag, len(x) - 1)
        for k in range(L + 1):
            p = x[: len(x) - k] * x[k:]
            num[k] += p.sum()
            den[k] += p.size
    return num / np.maximum(den, 1), den


def averaging(segs: list[np.ndarray]) -> pd.DataFrame:
    """Allan deviation and the spread of T-second means (per column, pooled)."""
    rows = []
    var0 = np.mean(np.concatenate([(x**2).ravel() for x in segs]))
    for T in AVG_T:
        ad, means = [], []
        for x in segs:
            n = len(x)
            if n < 2 * T:
                continue
            c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
            a = (c[T:] - c[:-T]) / T  # overlapping T-means
            ad.append(((a[T:] - a[:-T]) ** 2).ravel())
            means.append(a[::T].ravel())
        if not ad:
            continue
        m = np.concatenate(means)
        rows.append(
            {
                "T_s": T,
                "allan_dev_m": float(np.sqrt(0.5 * np.mean(np.concatenate(ad)))),
                "mean_sd_m": float(np.sqrt(np.mean(m**2))),
                "white_pred_m": float(np.sqrt(var0 / T)),
                "n_eff": float(var0 / np.mean(m**2)),
                "n_windows": int(m.size),
            }
        )
    return pd.DataFrame(rows)


def fits(c: np.ndarray, max_lag: int = 600) -> pd.DataFrame:
    k = np.arange(1, max_lag + 1, dtype=float)
    y = c[1 : max_lag + 1]
    rows = []

    def add(
        name: str, f: Any, p0: list[float], lo: list[float], hi: list[float], names: list[str]
    ) -> None:
        p, _ = curve_fit(f, k, y, p0=p0, bounds=(lo, hi), maxfev=20000)
        resid = y - f(k, *p)
        at0 = float(f(np.array([0.0]), *p)[0])
        row = {
            "model": name,
            "white_sigma_m": float(np.sqrt(max(c[0] - at0, 0.0))),
            "fit_rms_m2": float(np.sqrt(np.mean(resid**2))),
        }
        for n_, v in zip(names, p, strict=True):
            row[n_] = float(np.sqrt(v)) if n_.startswith("sigma") else float(v)
        rows.append(row)

    add(
        "white+GM",
        lambda kk, a, tau: a * np.exp(-kk / tau),
        [y[0], 60],
        [0, 1],
        [np.inf, 1e4],
        ["sigma_gm_m", "tau_s"],
    )
    add(
        "white+GM+const",
        lambda kk, a, tau, b: a * np.exp(-kk / tau) + b,
        [y[0] / 2, 60, y[0] / 2],
        [0, 1, 0],
        [np.inf, 1e4, np.inf],
        ["sigma_gm_m", "tau_s", "sigma_const_m"],
    )
    add(
        "white+2GM",
        lambda kk, a1, t1, a2, t2: a1 * np.exp(-kk / t1) + a2 * np.exp(-kk / t2),
        [y[0] / 2, 10, y[0] / 2, 300],
        [0, 1, 0, 30],
        [np.inf, 60, np.inf, 1e5],
        ["sigma_fast_m", "tau_fast_s", "sigma_slow_m", "tau_slow_s"],
    )
    return pd.DataFrame(rows)


def fit_gm(c: np.ndarray, max_lag: int) -> dict[str, float]:
    """White + one Gauss-Markov fit to an autocovariance (lags 1..max_lag)."""
    k = np.arange(1, max_lag + 1, dtype=float)
    (a, tau), _ = curve_fit(
        lambda kk, a, tau: a * np.exp(-kk / tau),
        k,
        c[1 : max_lag + 1],
        p0=[c[1], 60],
        bounds=([0, 1], [np.inf, 1e4]),
    )
    return {
        "white_sigma_m": float(np.sqrt(max(c[0] - a, 0))),
        "sigma_gm_m": float(np.sqrt(a)),
        "tau_s": float(tau),
    }


def bins(df: pd.DataFrame) -> pd.DataFrame:
    n = pd.Series(np.hypot(df.rN, df.rE), index=df.index)
    specs = {
        "mode": df["mode"].astype(str),
        "nsats": pd.cut(
            df.nsats, [-1, 0, 4, 6, 8, 99], labels=["0 (missing)", "1-4", "5-6", "7-8", "9+"]
        ),
        "speed_mps": pd.cut(df.speed, [-0.01, 0.2, 0.7, 1.2, 1.7, 10]),
        "since_outage_s": pd.cut(df.since_outage_s, [-0.01, 5, 15, 60, 300, np.inf]),
    }
    rows = []
    for name, key in specs.items():
        for b, idx in df.groupby(key, observed=True).groups.items():
            nn = n.loc[idx]
            e = np.r_[df.rN.loc[idx][nn < INLIER_M], df.rE.loc[idx][nn < INLIER_M]]
            rows.append(
                {
                    "factor": name,
                    "bin": str(b),
                    "n": len(idx),
                    "median_m": float(nn.median()),
                    "p95_m": float(nn.quantile(0.95)),
                    "inlier_sd_m": float(e.std()),
                    "frac_gt10m": float((nn > 10).mean()),
                }
            )
    return pd.DataFrame(rows)


def tails(df: pd.DataFrame) -> pd.DataFrame:
    e = np.r_[df.rN, df.rE]
    s = 1.4826 * np.median(np.abs(e))  # robust per-axis sigma, offsets included
    q = (df.rN**2 + df.rE**2) / s**2
    rows = []
    for p in (0.9, 0.99, 0.999, 0.9999):
        thr = -2 * np.log(1 - p)  # chi-square(2) quantile
        rows.append(
            {
                "robust_sigma_m": s,
                "chi2_prob": p,
                "radius_m": float(s * np.sqrt(thr)),
                "frac_beyond": float((q > thr).mean()),
                "nominal": 1 - p,
            }
        )
    return pd.DataFrame(rows)


def velocity_check(df: pd.DataFrame) -> pd.DataFrame:
    """GPS speed/track fields vs the reference, and vs differenced GPS positions (1 s).

    If the fields are Doppler-derived, their errors are smaller than (and not the same as)
    the errors of speed/course from positions differenced over 1 s.
    """
    rows = []
    for date, d in df.groupby("date"):
        t = d.t_us.to_numpy()
        sp_ref, crs_ref = d.speed.to_numpy(), d.course.to_numpy()
        gsp = d.gps_speed.to_numpy()
        mov = (sp_ref > 0.8) & np.isfinite(gsp)
        if mov.sum() < 100:
            continue
        e = d[["rN", "rE"]].to_numpy()
        de = interp_at(t, e, t + 500_000) - interp_at(t, e, t - 500_000)  # velocity error
        v_ref = sp_ref[:, None] * np.c_[np.cos(crs_ref), np.sin(crs_ref)]
        v_dp = v_ref + de
        m = mov & np.isfinite(de).all(1)
        sp_err = gsp - sp_ref
        dp_sp_err = np.hypot(v_dp[:, 0], v_dp[:, 1]) - sp_ref
        trk_err = np.degrees(wrap(np.radians(d.gps_track_deg.to_numpy()) - crs_ref))
        dp_trk_err = np.degrees(wrap(np.arctan2(v_dp[:, 1], v_dp[:, 0]) - crs_ref))

        def mad(x: np.ndarray) -> float:
            return float(1.4826 * np.median(np.abs(x - np.median(x))))

        rows.append(
            {
                "date": date,
                "n_moving": int(m.sum()),
                "speed_ratio_median": float(np.median(gsp[m] / sp_ref[m])),
                "speed_err_mad_mps": mad(sp_err[m]),
                "diffpos_speed_err_mad_mps": mad(dp_sp_err[m]),
                "speed_err_corr": float(np.corrcoef(sp_err[m], dp_sp_err[m])[0, 1]),
                "track_err_median_deg": float(np.median(trk_err[m])),
                "track_err_mad_deg": mad(trk_err[m]),
                "diffpos_track_err_mad_deg": mad(dp_trk_err[m]),
                "track_err_corr": float(np.corrcoef(trk_err[m], dp_trk_err[m])[0, 1]),
                "track_err_p95_abs_deg": float(np.quantile(np.abs(trk_err[m]), 0.95)),
                "frac_speed_repeats": float(np.mean(np.diff(gsp) == 0)),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--latency-s", type=float, default=0.0, help="GPS reporting delay to undo")
    ap.add_argument("--fixes-out", default=None, help="optional pickle of the per-fix table")
    a = ap.parse_args()
    dates = sorted(load_split().dates(Split.TRAIN))
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(extract, [(d, a.latency_s) for d in dates]))
    df = pd.concat([r["fixes"] for r in res], ignore_index=True)
    if a.fixes_out:
        df.to_pickle(a.fixes_out)
    base = repo_root() / "reports" / "phase3_baseline"
    tag = "gps_error_budget" + (f"_lat{round(a.latency_s * 1000)}ms" if a.latency_s else "")

    def out(name: str) -> Any:
        return base / f"{tag}_{name}.csv"

    dev = {d.isoformat() for d in load_parameters().evaluation.dev_sessions}

    # sessions
    sess = []
    for r in res:
        d = r["fixes"]
        n = np.hypot(d.rN, d.rE)
        inl = d[n < INLIER_M]
        row = {**r["meta"], **r["node"], "dev": r["meta"]["date"] in dev}
        row |= {
            "mean_N_m": float(inl.rN.mean()),
            "mean_E_m": float(inl.rE.mean()),
            "sd_N_m": float(inl.rN.std()),
            "sd_E_m": float(inl.rE.std()),
            "along_mean_m": float(inl.along.mean()),
            "cross_mean_m": float(inl.cross.mean()),
            "sd_along_m": float(inl.along.std()),
            "sd_cross_m": float(inl.cross.std()),
            "median_m": float(n.median()),
            "p95_m": float(n.quantile(0.95)),
            "frac_gt10m": float((n > 10).mean()),
            "frac_gt50m": float((n > 50).mean()),
            "mode2_frac": float((d["mode"] == 2).mean()),
            "nsats_nonzero_frac": float((d.nsats > 0).mean()),
        }
        mv = inl[inl.speed > MOVING_MPS].dropna(subset=["along"])
        if len(mv) > 100:
            b = np.polyfit(mv.speed, mv.along, 1)
            row |= {"along_vs_speed_slope_s": float(b[0]), "along_at_zero_speed_m": float(b[1])}
        sess.append(row)
    S = pd.DataFrame(sess)

    scan = pd.concat([r["scan"] for r in res])
    lat = scan.groupby("shift_s")[["rms_m", "along_mean_m"]].mean().reset_index()
    per_day_lat = []
    for date, d in scan.groupby("date"):
        d = d.sort_values("shift_s")
        sh, al = d.shift_s.to_numpy(), d.along_mean_m.to_numpy()
        i = np.flatnonzero(np.diff(np.sign(al)) != 0)
        zero = (
            float(sh[i[0]] - al[i[0]] * (sh[i[0] + 1] - sh[i[0]]) / (al[i[0] + 1] - al[i[0]]))
            if len(i)
            else np.nan
        )
        per_day_lat.append(
            {
                "date": date,
                "shift_min_rms_s": float(sh[np.argmin(d.rms_m.to_numpy())]),
                "shift_zero_along_s": zero,
            }
        )
    S = S.merge(pd.DataFrame(per_day_lat), on="date")
    S.to_csv(out("sessions"), index=False, float_format="%.4g")
    inl_all = df[np.hypot(df.rN, df.rE) < INLIER_M]
    sp_bins = pd.cut(inl_all.speed, [-0.01, 0.05, 0.3, 0.7, 1.0, 1.3, 1.6, 10])
    lat_speed = (
        inl_all.groupby(sp_bins, observed=True)
        .agg(
            n=("bx", "size"),
            speed_mean=("speed", "mean"),
            bx_mean_m=("bx", "mean"),
            by_mean_m=("by", "mean"),
        )
        .reset_index()
    )
    lat_speed["speed"] = lat_speed["speed"].astype(str)
    lat_speed.to_csv(out("latency_by_speed"), index=False, float_format="%.4g")
    lat.to_csv(out("latency"), index=False, float_format="%.4g")

    segs_ne = one_hz_segments(df, ["rN", "rE"])
    c_raw, den = autocov(segs_ne, MAX_LAG)
    segs_dm = []
    for _, d in df.groupby("date"):
        dd = d.copy()
        m = np.hypot(dd.rN, dd.rE) < INLIER_M
        dd.loc[:, ["rN", "rE"]] -= dd.loc[m, ["rN", "rE"]].mean()
        segs_dm += one_hz_segments(dd, ["rN", "rE"])
    c_dm, _ = autocov(segs_dm, MAX_LAG)
    segs_ac = one_hz_segments(df, ["along", "cross"])
    c_al, _ = autocov([s[:, :1] for s in segs_ac], MAX_LAG)
    c_cr, _ = autocov([s[:, 1:] for s in segs_ac], MAX_LAG)
    acf = pd.DataFrame(
        {
            "lag_s": np.arange(MAX_LAG + 1),
            "cov_ne_raw_m2": c_raw,
            "cov_ne_demeaned_m2": c_dm,
            "cov_along_m2": c_al,
            "cov_cross_m2": c_cr,
            "pairs": den,
        }
    )
    acf.to_csv(out("acf"), index=False, float_format="%.5g")

    avg = pd.concat(
        [averaging(segs_ne).assign(series="raw"), averaging(segs_dm).assign(series="demeaned")]
    )
    avg.to_csv(out("averaging"), index=False, float_format="%.4g")

    F = pd.concat([fits(c_raw).assign(series="raw"), fits(c_dm).assign(series="demeaned")])
    per_day = []
    for date, d in df.groupby("date"):
        cd, _ = autocov(one_hz_segments(d, ["rN", "rE"]), 300)
        with contextlib.suppress(RuntimeError):
            per_day.append({"date": date, **fit_gm(cd, 300)})
    PD = pd.DataFrame(per_day)
    F.to_csv(out("fits"), index=False, float_format="%.4g")
    PD.to_csv(out("fits_per_day"), index=False, float_format="%.4g")

    B = bins(df)
    B.to_csv(out("bins"), index=False, float_format="%.4g")
    T = tails(df)
    T.to_csv(out("tails"), index=False, float_format="%.4g")
    V = velocity_check(df)
    V.to_csv(out("velocity"), index=False, float_format="%.4g")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"{len(df)} fixes, {len(dates)} days, {len(segs_ne)} 1-Hz segments")
    print("\n== sessions\n", S.round(3).to_string(index=False))
    print("\n== latency scan (mean over days)\n", lat.round(3).to_string(index=False))
    print("\n== body-frame error by speed (inliers)\n", lat_speed.round(3).to_string(index=False))
    print(
        "\n== autocovariance (m^2) at selected lags\n",
        acf.iloc[[0, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 900]].round(3).to_string(index=False),
    )
    print("\n== averaging\n", avg.round(3).to_string(index=False))
    print("\n== fits\n", F.round(3).to_string(index=False))
    print("\n== per-day white+GM fits\n", PD.describe().round(2).to_string())
    print("\n== bins\n", B.round(3).to_string(index=False))
    print("\n== tails\n", T.round(4).to_string(index=False))
    print("\n== velocity (WP4)\n", V.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
