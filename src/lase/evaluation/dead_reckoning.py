"""Dead-reckoning consistency without GPS: are the filter's uncertainties honest? (R8, WP1)

Runs start from the reference state with GPS disabled; at fixed horizons the errors are
compared with the claimed covariance:

- position NEES (2 dof, ideal 2) and heading NEES (1 dof, ideal 1);
- along-track and cross-track normalised errors (ideal RMS 1): along-track shows speed/scale
  errors, cross-track heading errors. A value growing above its ideal with time means dead
  reckoning is overconfident; below means under-confident.

The D1 band asks for normalised RMS 0.7-1.5 at ``evaluation.acceptance.dr_horizons_s``. The
runs themselves are made by ``lase.filter.experiment.run_dr_consistency``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from lase.data.reference import Reference
from lase.evaluation.estimate import NavEstimate


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def normalised_errors(est: NavEstimate, ref: Reference) -> dict[str, np.ndarray]:
    """Per-output-sample position/heading NEES and along/cross-track normalised errors."""
    gt = ref.gt
    ok = gt.valid
    t_ref = gt.t_us[ok]
    p_ref = np.c_[
        np.interp(est.t_us, t_ref, gt.p_w[ok, 0]), np.interp(est.t_us, t_ref, gt.p_w[ok, 1])
    ]
    yaw_ref = np.interp(est.t_us, t_ref, np.unwrap(gt.rpy[ok, 2]))
    assert est.cov is not None
    e = est.pos_ne - p_ref
    Pp = est.cov[:, :2, :2]
    nees_pos = np.einsum("ni,nij,nj->n", e, np.linalg.inv(Pp), e)
    eh = _wrap(est.heading - yaw_ref)
    nees_head = eh**2 / est.cov[:, 4, 4]
    u = np.c_[np.cos(yaw_ref), np.sin(yaw_ref)]  # travel direction (north, east)
    n = np.c_[-u[:, 1], u[:, 0]]
    out = {"t_us": est.t_us, "nees_pos": nees_pos, "nees_head": nees_head}
    for name, d in (("along", u), ("cross", n)):
        var = np.einsum("ni,nij,nj->n", d, Pp, d)
        out[f"z_{name}"] = (e * d).sum(1) / np.sqrt(var)
        out[f"err_{name}"] = (e * d).sum(1)
    return out


def horizon_rows(
    variant: str,
    date: str,
    start_min: float,
    est: NavEstimate,
    ref: Reference,
    horizons_s: Sequence[float],
) -> list[dict[str, Any]]:
    """One row per horizon of one run (sample within 1 s of the horizon; else skipped)."""
    if len(est) == 0:
        return []
    ne = normalised_errors(est, ref)
    t = (ne["t_us"] - ne["t_us"][0]) * 1e-6
    rows = []
    for h in horizons_s:
        i = int(np.searchsorted(t, h))
        if i >= len(t) or abs(t[i] - h) > 1.0:
            continue
        rows.append(
            {
                "variant": variant,
                "date": date,
                "start_min": start_min,
                "horizon_s": h,
                **{k: float(v[i]) for k, v in ne.items() if k != "t_us"},
            }
        )
    return rows


def summarize_dr(runs: pd.DataFrame) -> pd.DataFrame:
    """Per variant and horizon: NEES and normalised-error RMS (ideal 2 / 1 / 1)."""
    g = runs.groupby(["variant", "horizon_s"])
    return pd.DataFrame(
        {
            "n": g.size(),
            "nees_pos_mean": g["nees_pos"].mean(),  # ideal 2
            "nees_pos_median": g["nees_pos"].median(),  # ideal ~1.39 (chi2, 2 dof)
            "nees_head_mean": g["nees_head"].mean(),  # ideal 1
            "z_along_rms": g["z_along"].apply(lambda x: float(np.sqrt((x**2).mean()))),
            "z_cross_rms": g["z_cross"].apply(lambda x: float(np.sqrt((x**2).mean()))),
            "err_along_rms_m": g["err_along"].apply(lambda x: float(np.sqrt((x**2).mean()))),
            "err_cross_rms_m": g["err_cross"].apply(lambda x: float(np.sqrt((x**2).mean()))),
        }
    ).reset_index()


def band_score(
    summary: pd.DataFrame, variant: str, band: tuple[float, float] = (0.7, 1.5)
) -> dict[str, float]:
    """Distance of one variant's normalised errors from the ideal 1 over its horizons.

    Uses the along-track, cross-track and heading normalised RMS (heading: sqrt of its mean
    NEES). ``score`` is the mean |ln z| (0 = honest everywhere; 0.1 ~ 10% off);
    ``in_band`` is 1.0 if every z lies inside ``band`` (D1), else 0.0.
    """
    s = summary[summary["variant"] == variant]
    z = np.r_[
        s["z_along_rms"].to_numpy(), s["z_cross_rms"].to_numpy(), np.sqrt(s["nees_head_mean"])
    ]
    z = z[np.isfinite(z) & (z > 0)]
    if len(z) == 0:
        return {"score": np.inf, "in_band": 0.0, "z_min": np.nan, "z_max": np.nan}
    return {
        "score": float(np.mean(np.abs(np.log(z)))),
        "in_band": float(np.all((z >= band[0]) & (z <= band[1]))),
        "z_min": float(z.min()),
        "z_max": float(z.max()),
    }
