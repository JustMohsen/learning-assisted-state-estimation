"""GPS-free wheel dead reckoning with FOG heading vs MEMS-gyro heading (training days only).

A sensor-level probe of what dropping the FOG would cost. Every window starts at the reference
pose. For each heading source, the gyro bias (Earth rate included) and the wheel speed scale are
fitted on the preceding ``CAL_S`` seconds against the reference, as a GPS-aided filter would have
learned them. A third variant uses the reference heading (wheel-only floor). From the repository
root:

    uv run python scripts/nofog_dr_probe.py [out.csv]
"""

from __future__ import annotations

import datetime as dt
import sys

import numpy as np
import pandas as pd
import yaml

from lase.data.session import load_inputs, load_reference_for

CAL_S, STEP_S, DT = 300.0, 60.0, 0.05
HORIZONS_S = (30, 60, 120, 300, 600)
DEFAULT_SCALE = 1.054  # configs/data/nclt_calibration.yaml speed_scale, if a window barely moves


def _integrate(
    t_us: np.ndarray, rate: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    t, r = t_us[valid] * 1e-6, rate[valid]
    ang = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])
    return t, ang


def _session_windows(day: dt.date) -> list[dict[str, object]]:
    s, ref = load_inputs(day), load_reference_for(day)
    gm = ref.gt.valid
    tg = ref.gt.t_us[gm] * 1e-6
    pg = ref.gt.p_w[gm][:, :2]
    yg = np.unwrap(ref.gt.rpy[gm][:, 2])
    grid = np.arange(tg[0], tg[-1], DT)
    keep = np.interp(grid, tg[1:], np.diff(tg)) < 1.0  # skip reference gaps
    p_ref = np.c_[np.interp(grid, tg, pg[:, 0]), np.interp(grid, tg, pg[:, 1])]
    y_ref = np.interp(grid, tg, yg)
    fv = s.fog.valid
    y_fog = np.interp(grid, s.fog.t_us[fv] * 1e-6, -s.fog_angle[fv])  # FOG angle sign is -yaw
    t_imu, a_imu = _integrate(s.imu.t_us, s.imu.gyr[:, 2], s.imu.valid)
    y_mems = np.interp(grid, t_imu, a_imu)
    wv = s.wheels.valid
    v = np.interp(grid, s.wheels.t_us[wv] * 1e-6, 0.5 * (s.wheels.left[wv] + s.wheels.right[wv]))
    n_cal, n_h = int(CAL_S / DT), [int(h / DT) for h in HORIZONS_S]
    rows = []
    for i0 in range(n_cal, len(grid) - n_h[0], int(STEP_S / DT)):
        ic = i0 - n_cal
        if not keep[ic:i0].all():
            continue
        d1 = int(1.0 / DT)
        ref_len = np.linalg.norm(np.diff(p_ref[ic : i0 + 1 : d1], axis=0), axis=1).sum()
        wheel_len = np.abs(v[ic:i0]).sum() * DT
        k = wheel_len / ref_len if ref_len > 30 else DEFAULT_SCALE
        out: dict[str, object] = {"day": str(day), "scale": k}
        for name, ys in (("fog", y_fog), ("mems", y_mems), ("truehead", None)):
            if ys is None:
                psi = y_ref[i0:]
            else:
                bias = ((ys[i0] - ys[ic]) - (y_ref[i0] - y_ref[ic])) / CAL_S
                psi = y_ref[i0] + (ys[i0:] - ys[i0]) - bias * (grid[i0:] - grid[i0])
            step = (v[i0:, None] / k) * np.c_[np.cos(psi), np.sin(psi)] * DT
            p = p_ref[i0] + np.vstack([[0.0, 0.0], np.cumsum(step, 0)[:-1]])
            for h, nh in zip(HORIZONS_S, n_h, strict=True):
                if nh < len(p) and keep[i0 : i0 + nh].all():
                    out[f"{name}_pos_{h}"] = float(np.linalg.norm(p[nh] - p_ref[i0 + nh]))
                    out[f"{name}_head_{h}"] = float(np.degrees(abs(psi[nh] - y_ref[i0 + nh])))
        rows.append(out)
    return rows


def main() -> None:
    with open("configs/data/split.yaml") as f:
        split = yaml.safe_load(f)
    days = [d if isinstance(d, dt.date) else dt.date.fromisoformat(d) for d in split["train"]]
    df = pd.DataFrame([r for day in days for r in _session_windows(day)])
    if len(sys.argv) > 1:
        df.to_csv(sys.argv[1], index=False)
    print(f"{len(df)} windows, {df.day.nunique()} training days, scale {df.scale.median():.3f}")
    print("horizon s | median pos m: FOG / MEMS / true heading | p90: FOG / MEMS | heading deg")
    for h in HORIZONS_S:
        q = {n: df[f"{n}_pos_{h}"].quantile([0.5, 0.9]) for n in ("fog", "mems", "truehead")}
        hd = {n: df[f"{n}_head_{h}"].median() for n in ("fog", "mems")}
        print(
            f"{h:5d} | {q['fog'][0.5]:.2f} / {q['mems'][0.5]:.2f} / {q['truehead'][0.5]:.2f}"
            f" | {q['fog'][0.9]:.2f} / {q['mems'][0.9]:.2f} | {hd['fog']:.2f} / {hd['mems']:.2f}"
        )


if __name__ == "__main__":
    main()
