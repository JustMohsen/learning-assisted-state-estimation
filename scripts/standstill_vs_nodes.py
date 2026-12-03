"""WP1.4 check: does the FOG rate at stops measure the FOG bias? (plans/PHASE_3_COMPLETION.md)

Compares each stop's FOG yaw rate (scripts/standstill_check.py) with the FOG heading drift
against graph-node heading (LiDAR/RTK-anchored, independent of the FOG) in a +-10 min
window around the stop. If stops measure bias + Earth rate, the two agree.

    uv run python scripts/standstill_vs_nodes.py [reports/phase3_baseline/standstill_stops.csv]
"""

import datetime as dt
import sys

import numpy as np
import pandas as pd

from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

P = load_parameters()
cal = load_calibration()
default = repo_root() / "reports" / "phase3_baseline" / "standstill_stops.csv"
st = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else default)
out = []
for d, grp in st.groupby("date"):
    date = dt.date.fromisoformat(str(d))
    s = load_inputs(date, cal, P.data.limits)
    ref = load_reference_for(date, P.data.node_match_tolerance_s)
    nv = ref.nodes.valid
    tn = ref.nodes.t_us[nv]
    yn = np.unwrap(ref.node_rpy[nv, 2])
    fy = np.interp(tn, s.fog.t_us, -s.fog_angle)
    resid = np.unwrap(fy - yn)
    t0 = s.wheels.t_us[0]
    for _, r in grp.iterrows():
        tc = t0 + (r.start_min * 60 + r.dur_s / 2 + 2) * 1e6
        m = np.abs(tn - tc) < 600e6
        if m.sum() < 50:
            continue
        slope = np.polyfit((tn[m] - tc) * 1e-6, resid[m], 1)[0]
        out.append({**r.to_dict(), "node_drift_degph": np.degrees(slope) * 3600})
df = pd.DataFrame(out)
ok = df.fog_jitter_1s_deg < 0.5
df["diff"] = df.fog_rate_degph - df.node_drift_degph
print(
    df[["date", "start_min", "dur_s", "fog_rate_degph", "node_drift_degph", "diff"]]
    .round(1)
    .to_string(index=False)
)
d2 = df[ok]
print("n", len(d2), "corr", round(np.corrcoef(d2.fog_rate_degph, d2.node_drift_degph)[0, 1], 2))
print(
    "diff median",
    round(d2["diff"].median(), 1),
    "MAD*1.48",
    round(1.4826 * np.median(np.abs(d2["diff"] - d2["diff"].median())), 1),
    "std",
    round(d2["diff"].std(), 1),
)
print("node drift spread (what we want to estimate): std", round(d2.node_drift_degph.std(), 1))
