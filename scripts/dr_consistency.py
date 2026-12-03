"""Dead-reckoning consistency: are the filter's uncertainties honest without GPS? (R8)

    uv run python scripts/dr_consistency.py [variant ...]

Runs the filter with GPS disabled from several reference-initialised starts per training
session and compares the errors with the claimed covariance as time goes on:
- position NEES (2 dof, ideal 2) and heading NEES (1 dof, ideal 1);
- along-track and cross-track normalised errors (ideal RMS 1): along-track shows speed/scale
  errors, cross-track shows heading errors.
A value growing above its ideal with time means dead reckoning is overconfident.

Variants (configs/parameters.yaml plus the change named): see ``variants()``; any other
name is an experiment override, configs/experiments/<name>.yaml.
Writes reports/phase3_baseline/dr_consistency_runs.csv and _summary.csv.
"""

from __future__ import annotations

import sys
import time

import pandas as pd

from lase.evaluation.dead_reckoning import summarize_dr
from lase.filter.experiment import run_dr_consistency
from lase.filter.params import FilterConfig, load_filter_config
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

STARTS_MIN = (5.0, 15.0, 25.0, 35.0)
RUN_MARGIN_MIN = 0.5  # runs end a little after the last horizon so it is sampled


def variants() -> dict[str, FilterConfig]:
    base = load_filter_config("baseline")
    out = {"baseline": base}
    out["scale_sigma0"] = base.model_copy(
        update={"prior": base.prior.model_copy(update={"wheel_scale": 0.0})}
    )
    for rw in (2e-6, 5e-6):
        out[f"fog_rw{rw:g}"] = base.model_copy(
            update={"noise": base.noise.model_copy(update={"fog_bias_rw": rw})}
        )
    for ws in (0.08, 0.3):
        out[f"wheel_sigma{ws:g}"] = base.model_copy(
            update={"wheel": base.wheel.model_copy(update={"sigma_mps": ws})}
        )
    for an in (0.2,):
        out[f"acc_noise{an:g}"] = base.model_copy(
            update={"noise": base.noise.model_copy(update={"acc_noise_density": an})}
        )
    return out


def main() -> int:
    names = sys.argv[1:] or list(variants())
    built_in = variants()
    # other names: experiment overrides, configs/experiments/<name>.yaml
    cfgs = {k: built_in[k] if k in built_in else load_filter_config(k) for k in names}
    P = load_parameters()
    dates = list(P.evaluation.dev_sessions)  # development set (decision D3)
    horizons = P.evaluation.acceptance.dr_horizons_s
    t0 = time.time()
    rows = run_dr_consistency(
        cfgs, dates, horizons, STARTS_MIN, P, workers=8, run_margin_min=RUN_MARGIN_MIN
    )
    df = pd.DataFrame(rows)
    out = repo_root() / "reports" / "phase3_baseline"
    df.to_csv(out / "dr_consistency_runs.csv", index=False, float_format="%.5g")
    summary = summarize_dr(df)
    summary.to_csv(out / "dr_consistency_summary.csv", index=False, float_format="%.4g")
    print(f"{len(cfgs) * len(dates) * len(STARTS_MIN)} runs in {time.time() - t0:.0f} s")
    print(summary.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
