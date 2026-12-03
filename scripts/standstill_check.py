"""WP1.4 pre-check (plans/PHASE_3_COMPLETION.md): is the Segway really still (yaw, horizontal position) when stopped?

Stops: wheel forward speed smoothed over 1 s below 0.05 m/s for >= 20 s (Phase 1 audit
heuristic, longer minimum), trimmed by 2 s each side. Per stop:
- FOG yaw rate (NED, sign-corrected) mean over the stop: bias + Earth rate (-10.1 deg/h);
- FOG yaw jitter: std of 1 s yaw increments;
- reference yaw change and horizontal displacement over the stop;
- wheel speed std (balancing jitter), gyro-z mean.
Training (development) days only.

    uv run python scripts/standstill_check.py  # -> reports/phase3_baseline/standstill_stops.csv
"""

import sys

import numpy as np
import pandas as pd

from lase.data.audit import spans_where
from lase.data.calibration import load_calibration
from lase.data.session import load_inputs, load_reference_for
from lase.parameters import load_parameters
from lase.utils.paths import repo_root

P = load_parameters()
cal = load_calibration()
rows = []
for d in P.evaluation.dev_sessions:
    s = load_inputs(d, cal, P.data.limits)
    ref = load_reference_for(d, P.data.node_match_tolerance_s)
    w = s.wheels
    v = 0.5 * (w.left + w.right)
    k = max(1, round(1e6 / np.median(np.diff(w.t_us))))
    vs = np.convolve(v, np.ones(k) / k, mode="same")
    stops = spans_where(w.t_us, np.abs(vs) < 0.05, 20.0)
    tf, af = s.fog.t_us, -s.fog_angle  # NED yaw = -FOG angle
    for a, b in stops:
        a, b = a + 2_000_000, b - 2_000_000
        dur = (b - a) * 1e-6
        m = (tf >= a) & (tf <= b)
        if m.sum() < 100:
            continue
        tt, aa = tf[m], af[m]
        rate = np.polyfit((tt - tt[0]) * 1e-6, aa, 1)[0]  # rad/s
        grid = np.arange(tt[0], tt[-1], 1_000_000)
        inc = np.diff(np.interp(grid, tt, aa))
        jit = float(np.std(inc - rate)) if len(inc) > 2 else np.nan
        p, rpy = ref.pose_at(np.array([a, b], dtype=np.int64))
        ok = np.isfinite(p).all()
        dyaw = np.degrees(np.angle(np.exp(1j * (rpy[1, 2] - rpy[0, 2])))) if ok else np.nan
        disp = float(np.linalg.norm(p[1, :2] - p[0, :2])) if ok else np.nan
        mw = (w.t_us >= a) & (w.t_us <= b)
        mi = (s.imu.t_us >= a) & (s.imu.t_us <= b)
        rows.append(
            {
                "date": d.isoformat(),
                "start_min": (a - w.t_us[0]) / 60e6,
                "dur_s": dur,
                "fog_rate_degph": np.degrees(rate) * 3600,
                "fog_jitter_1s_deg": np.degrees(jit),
                "fog_dyaw_deg": np.degrees(rate * dur),
                "ref_dyaw_deg": dyaw,
                "ref_disp_m": disp,
                "wheel_std_mps": float(np.std(v[mw])),
                "gyr_z_degph": float(np.degrees(np.mean(s.imu.gyr[mi, 2])) * 3600),
            }
        )
    print(d, len(stops), file=sys.stderr)
df = pd.DataFrame(rows)
default = repo_root() / "reports" / "phase3_baseline" / "standstill_stops.csv"
df.to_csv(sys.argv[1] if len(sys.argv) > 1 else default, index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print()
print(df.describe().round(3).to_string())
g = df.groupby("date")["fog_rate_degph"].agg(["count", "mean", "std", "min", "max"])
print(g.round(2))
