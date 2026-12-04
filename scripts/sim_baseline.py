"""Run a filter configuration on every simulation scenario (Phase 3; WP6 re-run).

    uv run python scripts/sim_baseline.py [filter_config_name]          # default: baseline
    uv run python scripts/sim_baseline.py --override FILE ... --tag TAG  # parameters.yaml + overrides
    uv run python scripts/sim_baseline.py --defaults                     # FilterConfig class defaults

Writes reports/phase3_baseline/sim_scenarios_<name or tag>.json (``--defaults``:
sim_scenarios_defaults.json). Each scenario's structural sensor facts (encoder pitch
coefficient, GPS delay) replace the configuration's (``lase.filter.validation.match_scenario``).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

from lase.filter.params import FilterConfig, load_filter_config
from lase.filter.validation import run_sim_scenario
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

SCENARIOS = ["clean", "biased", "matched", "nominal", "slip", "gps_degraded", "realistic"]


def _cfg(spec: tuple[str, Any]) -> FilterConfig | None:
    kind, value = spec
    if kind == "defaults":
        return None  # run_sim_scenario: the FilterConfig class defaults
    if kind == "overrides":
        return load_parameters(overrides=value).filter
    return load_filter_config(value)


def _one(args: tuple[str, tuple[str, Any]]) -> tuple[str, dict[str, Any]]:
    import torch

    torch.set_num_threads(1)
    scenario, spec = args
    r = run_sim_scenario(scenario, cfg=_cfg(spec))
    return scenario, {
        "metrics": r["metrics"],
        "nees_pos": asdict(r["nees_pos"]),
        "nis_wheel": asdict(r["nis_wheel"]),
        "nis_gnss": asdict(r["nis_gnss"]),
        "wheel_accept": r["wheel_accept"],
        "gnss_accept": r["gnss_accept"],
        "gyr_bias_rmse_2nd_half": r["gyr_bias_rmse_2nd_half"].tolist(),
        "gyr_bias_true_rms": r["gyr_bias_true_rms"].tolist(),
        "acc_bias_rmse_2nd_half": r["acc_bias_rmse_2nd_half"].tolist(),
        "acc_bias_true_rms": r["acc_bias_true_rms"].tolist(),
        "us_per_step": r["us_per_step"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("name", nargs="?", default="baseline")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--defaults", action="store_true")
    a = ap.parse_args()
    spec: tuple[str, Any]
    if a.defaults:
        spec, name = ("defaults", None), "defaults"
    elif a.override:
        if not a.tag:
            raise SystemExit("--override needs --tag (the output name)")
        spec, name = ("overrides", a.override), a.tag
    else:
        spec, name = ("name", a.name), a.name
    with ProcessPoolExecutor(7) as ex:
        out = dict(ex.map(_one, [(s, spec) for s in SCENARIOS]))
    path = repo_root() / "reports" / "phase3_baseline" / f"sim_scenarios_{name}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        m = v["metrics"]
        print(
            f"{k:13s} pos RMSE {m['pos_rmse_m']:7.3f} med {m['pos_median_m']:6.2f} p95 {m['pos_p95_m']:6.2f} "
            f"| head {m['heading_rmse_deg']:5.2f} | vel {m['vel_rmse_mps']:.3f} | NEES {v['nees_pos']['mean']:7.1f} "
            f"| NIS w {v['nis_wheel']['mean']:.2f} g {v['nis_gnss']['mean']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
