"""Phase 3 scorecard: one configuration, full training-day sessions, accuracy + consistency.

    uv run python scripts/scorecard.py TAG [--override NAME ...] [--all] [--modes gps,outages]
    uv run python scripts/scorecard.py TAG --validation DATE [...]   # confirmation only (D4)

TAG names the output folder: reports/phase3_baseline/scorecard/TAG/ with
- sessions.csv: one row per (session, mode);
- summary.csv: one pooled row per mode (graph-node accuracy and NEES, NIS, whiteness, GPS
  diagnostics), with the D1 and D22 acceptance checks for the with-GPS mode;
- provenance.json: git state, overrides, dates, the parameters snapshot.

Sessions: ``evaluation.dev_sessions`` (development set, D3) or, with ``--all``, all 22
training days (confirmation). Validation days only with ``--validation DATE``, an explicit
confirmation run (D4: at the WP3 confirmation and in WP7, with the user); never for tuning.
Overrides: files in configs/experiments/ (bare names) or paths, deep-merged in order.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import pandas as pd

from lase.data.splits import Split, load_split
from lase.evaluation.scorecard import acceptance_checks, pool_sessions
from lase.filter.experiment import run_scorecard, scorecard_settings
from lase.parameters import load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="all 22 training days")
    ap.add_argument(
        "--validation",
        action="append",
        default=[],
        help="validation day(s) to confirm on instead of training days (D4; with the user)",
    )
    ap.add_argument("--modes", default="gps,outages")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    params = load_parameters(overrides=a.override)
    split = load_split()
    train = set(split.dates(Split.TRAIN))
    if a.validation:
        if a.all:
            raise SystemExit("--validation and --all are exclusive")
        val = set(split.dates(Split.VALIDATION))
        dates = sorted(dt.date.fromisoformat(d) for d in a.validation)
        if not set(dates) <= val:
            raise SystemExit(f"not validation days: {sorted(set(dates) - val)}")
    else:
        dates = sorted(train) if a.all else list(params.evaluation.dev_sessions)
        if not set(dates) <= train:
            raise SystemExit(f"non-training dates requested: {sorted(set(dates) - train)}")
    modes = [m.strip() for m in a.modes.split(",")]
    out = repo_root() / "reports" / "phase3_baseline" / "scorecard" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "tag": a.tag,
                "overrides": a.override,
                "dates": [d.isoformat() for d in dates],
                "validation_confirmation": bool(a.validation),
                "modes": modes,
                "git": git_state(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "parameters": params.model_dump(mode="json"),
            },
            indent=1,
        )
        + "\n"
    )

    t0 = time.time()
    results = run_scorecard(dates, params.filter, modes, params, a.workers)
    rows = [r for r, _ in results]
    pd.DataFrame(rows).to_csv(out / "sessions.csv", index=False, float_format="%.5g")

    s = scorecard_settings(params)
    acc = params.evaluation.acceptance
    summary = []
    for m in modes:
        ok = [(r, n) for r, n in results if r["mode"] == m and n is not None]
        row = {"mode": m, **pool_sessions([r for r, _ in ok], [n for _, n in ok], s)}
        row["failed_sessions"] = sum(1 for r, n in results if r["mode"] == m and n is None)
        if m == "gps":
            row.update(
                acceptance_checks(
                    row,
                    acc.nees_pos_mean_max,
                    acc.nees_pos_cov95_min,
                    acc.excursion_longest_max_s,
                    acc.excursion_frac_max,
                    acc.lockout_good_fixes_max,
                )
            )
        summary.append(row)
    df = pd.DataFrame(summary)
    df.to_csv(out / "summary.csv", index=False, float_format="%.5g")
    print(f"{len(results)} runs in {(time.time() - t0) / 60:.1f} min -> {out}")
    print(df.T.to_string(header=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
