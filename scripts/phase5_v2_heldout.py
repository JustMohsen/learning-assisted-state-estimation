"""Phase 5 v2: every chosen model on all 8 held-out days (validation + development test).

The validation days chose the checkpoints, so this pooled view slightly favours the v2
variants; it is a summary of how each model does across both 4-day sets, with per-day J so
the day-to-day spread is visible. Writes reports/phase5_v2/heldout.csv and heldout_days.csv.

    uv run python scripts/phase5_v2_heldout.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_pilot as pp  # A's stored runs
import phase5_v2 as m
import wp5_finalists as wf
from lase.evaluation.objective import verdict


def main() -> None:
    p = m.c_params()
    days = m.day_sets(p)
    sets = {
        "validation": [d.isoformat() for d in days["val"]],
        "devtest": [d.isoformat() for d in days["devtest"]],
    }
    sets["all 8"] = sets["validation"] + sets["devtest"]
    chosen = json.loads((m.OUT / "selected.json").read_text())
    every = days["val"] + days["devtest"]
    res: dict[str, wf.Results] = {
        "A": wf.load_results(pp.A_RUNS),
        "B": wf.load_results(m.B_RUNS),
        "C beta": wf.load_results(m.CBETA_RUNS),
    }
    for name, s in chosen.items():
        res[f"{name} (step {s})"] = m.load_scored(name, int(s), every)
    s_obj = wf.objective_settings(p)
    rows: list[dict[str, Any]] = []
    per_day: list[dict[str, Any]] = []
    for ref in ("A", "B", f"c0 (step {chosen['c0']})"):
        for tag, r in res.items():
            if tag in ("A", ref):
                continue
            for set_name, ds in sets.items():
                for mode in m.MODES:
                    row, sess = wf.pooled(r, mode, ds, p)
                    rrow, rsess = wf.pooled(res[ref], mode, ds, p)
                    v = verdict(row, rrow, sess, rsess, s_obj)
                    rows.append(
                        {
                            "against": ref,
                            "model": tag,
                            "days": set_name,
                            "mode": mode,
                            "J": v["J"],
                            "days_better": f"{v['days_improved']}/{v['days']}",
                            "rule": "pass" if v["better"] else "fail",
                            "median_m": row.get("nodes_pos_median_m"),
                        }
                    )
                    if ref == "A" and set_name == "all 8":
                        for d in ds:
                            vd = verdict(sess[d], rsess[d], {d: sess[d]}, {d: rsess[d]}, s_obj)
                            per_day.append({"model": tag, "mode": mode, "date": d, "J": vd["J"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(m.OUT / "heldout.csv", index=False, float_format="%.5g")
    pd.DataFrame(per_day).to_csv(m.OUT / "heldout_days.csv", index=False, float_format="%.5g")
    wide = tab.pivot_table(
        index=["against", "model"], columns=["days", "mode"], values="J", aggfunc="first"
    )
    print(wide.round(4).to_string())
    pdd = pd.DataFrame(per_day)
    spread = pdd.groupby(["model", "mode"]).J.agg(["mean", "std", "min", "max"])
    print(spread.round(4).to_string())
    print("mean J over modes, all 8 days, vs A:")
    a8 = tab[(tab.against == "A") & (tab.days == "all 8")].groupby("model").J.mean()
    print(a8.sort_values().round(4).to_string())
    print(f"per-day J std (typical): {float(np.nanmedian(spread['std'])):.4f}")


if __name__ == "__main__":
    main()
