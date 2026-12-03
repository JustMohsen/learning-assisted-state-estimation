"""Scorecard diagnostics on synthetic data with known answers."""

import numpy as np
import pytest

from lase.evaluation.scorecard import (
    ScorecardSettings,
    acceptance_checks,
    gps_diagnostics,
    lag_autocorrelation,
    lockout_good_fixes,
    nees_stats,
    whiten,
)

S = ScorecardSettings(
    gps_age_bins_s=(2.0, 10.0),
    whiteness_lags_s=(1.0,),
    whiteness_pair_tolerance=0.5,
    excursion_prob=0.999,
    gps_gross_fix_m=20.0,
    gps_good_fix_m=9.0,
)


def test_whiten_recovers_unit_covariance() -> None:
    rng = np.random.default_rng(0)
    A = np.array([[2.0, 0.0], [1.5, 0.5]])
    cov = A @ A.T
    r = rng.standard_normal((20000, 2)) @ A.T
    z = whiten(r, np.broadcast_to(cov, (20000, 2, 2)))
    assert np.cov(z.T) == pytest.approx(np.eye(2), abs=0.03)


def test_lag_autocorrelation_white_and_ar1() -> None:
    rng = np.random.default_rng(1)
    n, dt = 20000, 0.1  # 10 Hz
    t = (np.arange(n) * dt * 1e6).astype(np.int64)
    white = rng.standard_normal((n, 1))
    assert abs(lag_autocorrelation(t, white, 1.0, 0.5)) < 0.03
    rho = 0.95  # per step -> rho^10 at 1 s
    x = np.zeros(n)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + rng.standard_normal()
    assert lag_autocorrelation(t, x[:, None], 1.0, 0.5) == pytest.approx(rho**10, abs=0.05)


def test_lag_autocorrelation_skips_gaps() -> None:
    t = np.r_[np.arange(100), np.arange(1000, 1100)].astype(np.int64) * 100_000
    z = np.r_[np.ones(100), -np.ones(100)][:, None] + 0.01 * np.arange(200)[:, None] % 1
    # pairs across the 90 s gap would need a 90 s lag; at 1 s only within-block pairs exist
    assert np.isfinite(lag_autocorrelation(t, z, 1.0, 0.5))


def test_nees_stats_consistent_samples() -> None:
    rng = np.random.default_rng(2)
    n = 50000
    e = rng.standard_normal((n, 2))
    nodes = {
        "t_us": np.arange(n, dtype=float) * 1e6,
        "nees_pos": (e**2).sum(1),
        "nees_head": rng.standard_normal(n) ** 2,
        "gps_age_s": rng.uniform(0, 20, n),
    }
    out = nees_stats(nodes, S)
    assert out["nees_pos_mean"] == pytest.approx(2.0, abs=0.05)
    assert out["nees_pos_cov95"] == pytest.approx(0.95, abs=0.01)
    assert out["nees_pos_excursion_frac"] == pytest.approx(0.001, abs=0.001)
    assert out["nees_head_mean"] == pytest.approx(1.0, abs=0.03)
    assert out["n_nodes_gpsage_0-2s"] + out["n_nodes_gpsage_2-10s"] + out[
        "n_nodes_gpsage_10s+"
    ] == pytest.approx(n)


def test_gps_lockout_and_gross_counts() -> None:
    t = (np.arange(10) * 1e6).astype(np.int64)
    acc = np.array([1, 1, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    err = np.array([3, 25, 50, 4, 5, 60, 3, 3, 40, 2], float)
    out = gps_diagnostics({"t_us": t, "accepted": acc}, err, S)
    # rejected good fixes at 3 s (until accept at 6 s) and 9 s (until the end)
    assert out["gps_lockout_longest_s"] == pytest.approx(3.0)
    assert out["gps_lockout_total_s"] == pytest.approx(3.0)
    assert out["gps_accepted_gross_n"] == 1  # the 25 m fix
    assert out["gps_accepted_err_max_m"] == 25.0
    assert out["gps_rejected_good_frac"] == pytest.approx(3 / 6)
    assert out["gps_rejected_bad_frac"] == pytest.approx(3 / 4)


def test_lockout_good_fixes_counts_fixes_outside_the_settling_window() -> None:
    # fixes at 1 Hz; a 20 s gap before t = 30 s; all rejected good fixes unless marked
    t = (np.r_[np.arange(10), np.arange(30, 50)] * 1e6).astype(np.int64)
    acc = np.zeros(len(t), bool)
    acc[:3] = True  # accepted until 2 s, then a run without acceptance to the end
    good = np.ones(len(t), bool)
    # no settling window: 7 rejected before the gap + 20 after, one run
    assert lockout_good_fixes(t, acc, good) == 27
    # a 15 s window after the gap: fixes at 30..44 s are not counted (7 + 5)
    assert lockout_good_fixes(t, acc, good, settle_s=15.0, gap_s=5.0) == 12
    # an acceptance resets the run; bad fixes are never counted
    acc2, good2 = acc.copy(), good.copy()
    acc2[12] = True  # accepted at 32 s
    good2[3:5] = False
    assert lockout_good_fixes(t, acc2, good2) == 17  # 33..49 s
    out = gps_diagnostics({"t_us": t, "accepted": acc}, np.full(len(t), 2.0), S, 15.0, 5.0)
    assert out["gps_lockout_good_fixes_max"] == 12


def test_acceptance_checks_gps_robustness() -> None:
    base = {"nodes_nees_pos_mean": 2.0, "nodes_nees_pos_cov95": 0.95}
    ok = {
        **base,
        "nodes_nees_pos_excursion_longest_s": 40.0,
        "nodes_nees_pos_excursion_frac_worst": 0.005,
        "gps_lockout_good_fixes_max": 30.0,
    }
    r = acceptance_checks(ok, 4.0, 0.85, 60.0, 0.01, 30.0)
    assert r["pass_gps_excursions"]
    assert r["pass_gps_lockout"]
    r = acceptance_checks(
        {**ok, "nodes_nees_pos_excursion_longest_s": 61.0}, 4.0, 0.85, 60.0, 0.01, 30.0
    )
    assert not r["pass_gps_excursions"]
    r = acceptance_checks(
        {**ok, "nodes_nees_pos_excursion_frac_worst": 0.02}, 4.0, 0.85, 60.0, 0.01, 30.0
    )
    assert not r["pass_gps_excursions"]
    r = acceptance_checks({**ok, "gps_lockout_good_fixes_max": 31.0}, 4.0, 0.85, 60.0, 0.01, 30.0)
    assert not r["pass_gps_lockout"]
    assert not acceptance_checks(base, 4.0, 0.85)["pass_gps_lockout"]  # missing = not passed
