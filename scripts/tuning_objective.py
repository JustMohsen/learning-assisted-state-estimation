"""WP5: score scorecard runs against a reference run with the tuning objective J.

    uv run python scripts/tuning_objective.py REF_TAG CAND_TAG [CAND_TAG ...] [--mode outages]
        [--per-day] [--out CSV] [--targeted DATE [DATE ...]]

Reads reports/phase3_baseline/scorecard/<TAG>/{summary,sessions}.csv (runs made with the
current scorecard, which records the tracking / injected-outage error statistics). For each
candidate, on the sessions it shares with the reference and in one mode (default
``outages``, which holds both parts):

- J, J_track, J_outage (``lase.evaluation.objective``; 1 = the reference, lower is better);
- the adoption rule. Default, the tuning rule (D24, knobs): pooled gain >
  ``evaluation.objective.min_gain_frac`` and per-session J
  improved on >= ``min_days_frac`` of the sessions. With ``--targeted DATE ...``, the
  targeted-fix rule (D27, structural changes aimed at events on those sessions): pooled J < 1,
  no session worse than ``max_day_loss_frac``, every target session better;
- the constraints, which J does not trade against (D2): the D1 consistency bands and the D22
  GPS robustness limits, on the candidate's pooled summary of that mode;
- verdict: ADOPT only if both the rule and the constraints pass.

The no-GPS dead-reckoning band (D1) is not in these runs; check it on the finalists.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from lase.evaluation.objective import ObjectiveSettings, targeted_verdict, verdict
from lase.evaluation.scorecard import acceptance_checks
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

ROOT = repo_root() / "reports" / "phase3_baseline" / "scorecard"


def _load(
    tag: str, mode: str, root: Path = ROOT
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    d = root / tag
    if not (d / "summary.csv").exists():
        raise SystemExit(f"{tag}: no summary.csv in {d}")
    summ = pd.read_csv(d / "summary.csv")
    sess = pd.read_csv(d / "sessions.csv")
    sm, ss = summ[summ["mode"] == mode], sess[sess["mode"] == mode]
    if sm.empty:
        raise SystemExit(f"{tag}: no '{mode}' mode in this run")
    if "track_pos_median_m" not in sm.columns:
        raise SystemExit(f"{tag}: no tracking/outage statistics; rerun with the current scorecard")
    rows = {str(r["date"]): r.to_dict() for _, r in ss.iterrows()}
    return sm.iloc[0].to_dict(), rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--mode", default="outages")
    ap.add_argument("--root", default=str(ROOT), help="folder holding the runs (WP5: .../wp5)")
    ap.add_argument("--per-day", action="store_true", help="print the per-session J")
    ap.add_argument("--out", default=None, help="write the table to this CSV")
    ap.add_argument(
        "--targeted",
        nargs="+",
        default=None,
        metavar="DATE",
        help="targeted-fix rule (D27) with these target sessions instead of the tuning rule",
    )
    a = ap.parse_args()

    P = load_parameters()
    o, acc = P.evaluation.objective, P.evaluation.acceptance
    s = ObjectiveSettings(
        w_median=o.w_median,
        w_mean=o.w_mean,
        w_p90=o.w_p90,
        outage_weight=o.outage_weight,
        min_gain_frac=o.min_gain_frac,
        min_days_frac=o.min_days_frac,
        max_day_loss_frac=o.max_day_loss_frac,
    )
    root = Path(a.root)
    ref, ref_rows = _load(a.ref, a.mode, root)
    table, per_day = [], {}
    for tag in a.cands:
        cand, rows = _load(tag, a.mode, root)
        if a.targeted:
            v = targeted_verdict(cand, ref, rows, ref_rows, a.targeted, s)
            rule = {
                "pooled_ok": v["pooled_ok"],
                "worst_day": f"{v['worst_day']} ({v['worst_day_J']:.4f})",
                "no_day_worse": v["no_day_worse"],
                "targets_better": v["targets_better"],
            }
        else:
            v = verdict(cand, ref, rows, ref_rows, s)
            rule = {
                "days_improved": f"{v['days_improved']}/{v['days']}",
                "gain_ok": v["gain_ok"],
                "days_ok": v["days_ok"],
            }
        c = acceptance_checks(
            cand,
            acc.nees_pos_mean_max,
            acc.nees_pos_cov95_min,
            acc.excursion_longest_max_s,
            acc.excursion_frac_max,
            acc.lockout_good_fixes_max,
        )
        med = float(cand.get("nodes_nees_pos_median", math.nan))
        constraints_ok = all(c.values())
        table.append(
            {
                "tag": tag,
                "J": v["J"],
                "J_track": v["J_track"],
                "J_outage": v["J_outage"],
                **rule,
                **c,
                "nees_mean": cand.get("nodes_nees_pos_mean"),
                "nees_mednorm": math.sqrt(med / 1.386) if med > 0 else math.nan,
                "verdict": "ADOPT"
                if v["better"] and constraints_ok
                else ("better, constraints fail" if v["better"] else "keep reference"),
            }
        )
        per_day[tag] = v["per_day"]
    pd.set_option("display.width", 250)
    df = pd.DataFrame(table).set_index("tag")
    how = f"targeted-fix rule, targets {', '.join(a.targeted)}" if a.targeted else "tuning rule"
    print(f"reference {a.ref}, mode {a.mode}, {how}; J = 1 is the reference, lower is better")
    print(df.round(4).T.to_string())
    if a.per_day:
        print("\nper-session J")
        print(pd.DataFrame(per_day).round(4).T.to_string())
    if a.out:
        df.to_csv(a.out, float_format="%.5g")
    return 0


if __name__ == "__main__":
    sys.exit(main())
