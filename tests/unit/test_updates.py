import itertools

import numpy as np
import pytest
import torch

from lase.data.calibration import load_calibration
from lase.filter.learned import HeadOutputs
from lase.filter.params import FilterConfig, FilterParams
from lase.filter.propagation import boxminus
from lase.filter.so3 import matrix_to_quat, so3_exp
from lase.filter.state import N_ERR, NavState
from lase.filter.updates import (
    gnss_prediction,
    kalman_update,
    update_gnss,
    update_wheel,
    wheel_prediction,
)

D = torch.float64


def _state() -> NavState:
    g = torch.Generator().manual_seed(4)
    return NavState(
        p_w=torch.randn(1, 3, generator=g, dtype=D),
        v_w=torch.tensor([[1.2, -0.4, 0.1]], dtype=D),
        q_wb=matrix_to_quat(so3_exp(torch.tensor([[0.1, -0.2, 0.9]], dtype=D))),
        b_acc=torch.zeros(1, 3, dtype=D),
        b_gyr=torch.zeros(1, 3, dtype=D),
        b_fog=torch.zeros(1, 1, dtype=D),
        wheel_scale=torch.full((1, 1), 1.05, dtype=D),
        gps_err=torch.tensor([[0.7, -0.4, 0.3, 0.2]], dtype=D),
        grade=torch.tensor([[0.03, -0.02]], dtype=D),
    )


def _H_numeric(fun, x0: NavState) -> torch.Tensor:  # type: ignore[no-untyped-def]
    return torch.autograd.functional.jacobian(
        lambda dx: fun(x0.inject(dx[None]))[0], torch.zeros(N_ERR, dtype=D)
    )


def test_wheel_jacobian_matches_autograd() -> None:
    from lase.filter.so3 import so3_exp
    from lase.filter.updates import update_wheel, wheel_prediction

    cfg = FilterConfig()
    params = FilterParams.build(load_calibration(), cfg)
    x0 = _state()
    x0 = NavState(
        x0.p_w,
        x0.v_w,
        matrix_to_quat(so3_exp(torch.tensor([[0.1, 0.25, 0.9]], dtype=D))),
        x0.b_acc,
        x0.b_gyr,
        x0.b_fog,
        x0.wheel_scale,
        x0.gps_err,
        x0.grade,
    )
    omega = torch.tensor([[0.05, -0.2, 0.3]], dtype=D)
    J = _H_numeric(
        lambda x: (x.wheel_scale[:, 0] * wheel_prediction(x, omega, params))[:, None], x0
    )
    # recover the analytic H from a scalar update: K = P H^T S^-1 with P = I -> H = K * S
    P = torch.eye(N_ERR, dtype=D)[None]
    z = torch.zeros(1, dtype=D)
    update_wheel(
        x0, P, z, z, omega, params, cfg.wheel, HeadOutputs.neutral(1)
    )  # runs with this state
    from lase.filter.so3 import skew
    from lase.filter.updates import axle_velocity_world, rolling_direction

    C = x0.C_wb
    f, norm = rolling_direction(C)
    u = axle_velocity_world(x0, omega, params)
    s = x0.wheel_scale[:, 0]
    eye3 = torch.eye(3, dtype=D)[None]
    e_y = torch.tensor([[0.0, 1.0, 0.0]], dtype=D)
    down = torch.tensor([[0.0, 0.0, 1.0]], dtype=D)
    lever = torch.linalg.cross(omega, params.l_imu[None])
    proj = (eye3 - f[..., None] * f[..., None, :]) / norm[..., None]
    H = torch.zeros(N_ERR, dtype=D)
    H[3:6] = s * f[0]
    H[6:9] = s * (
        (u[:, None, :] @ (proj @ skew(down) @ C @ skew(e_y)))[0, 0]
        + (f[:, None, :] @ (C @ skew(lever)))[0, 0]
    )
    H[16] = (f * u).sum()
    np.testing.assert_allclose(H.numpy(), J[0].numpy(), atol=1e-10)


def test_rolling_speed_is_pitch_independent() -> None:
    from lase.filter.so3 import so3_exp
    from lase.filter.updates import wheel_prediction

    params = FilterParams.build(load_calibration(), FilterConfig())
    omega = torch.zeros(1, 3, dtype=D)
    for pitch in (0.0, 0.1, -0.2):  # axle moving horizontally north at 1.4 m/s, body pitched
        C = so3_exp(torch.tensor([[0.0, pitch, 0.0]], dtype=D))
        x = NavState(
            torch.zeros(1, 3, dtype=D),
            torch.tensor([[1.4, 0.0, 0.0]], dtype=D),
            matrix_to_quat(C),
            torch.zeros(1, 3, dtype=D),
            torch.zeros(1, 3, dtype=D),
            torch.zeros(1, 1, dtype=D),
            torch.ones(1, 1, dtype=D),
            torch.zeros(1, 2, dtype=D),
            torch.zeros(1, 2, dtype=D),
        )
        assert float(wheel_prediction(x, omega, params)[0]) == pytest.approx(1.4, abs=1e-12)


@pytest.mark.parametrize("latency_s", [0.0, 1.15])
def test_gnss_jacobian_matches_autograd(latency_s: float) -> None:
    from lase.filter.updates import gnss_jacobian

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    J = _H_numeric(lambda x: gnss_prediction(x, params, latency_s), x0)
    H = gnss_jacobian(x0, params, latency_s)[0]
    np.testing.assert_allclose(H.numpy(), J.numpy(), atol=1e-10)
    np.testing.assert_allclose(H[:, 3:5].numpy(), -latency_s * np.eye(2), atol=1e-12)  # delay
    np.testing.assert_allclose(H[:, 17:21].numpy(), np.hstack([np.eye(2)] * 2))  # fast + slow


def test_gnss_delay_shifts_the_prediction_back_along_the_velocity() -> None:
    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    shift = gnss_prediction(x0, params, 1.15) - gnss_prediction(x0, params, 0.0)
    np.testing.assert_allclose(shift[0].numpy(), -1.15 * x0.v_w[0, :2].numpy(), atol=1e-12)


def _corr_cfg() -> FilterConfig:
    base = FilterConfig()
    g = base.gnss.model_copy(
        update={
            "corr_sigma": True,
            "error_white_sigma_m": 0.3,
            "error_gm_sigma_m": 2.55,
            "error_gm_tau_s": 23.0,
            "error_gm_slow_sigma_m": 1.39,
            "error_gm_slow_tau_s": 950.0,
        }
    )
    return base.model_copy(update={"gnss": g})


def test_correlation_aware_variance() -> None:
    g = _corr_cfg().gnss
    single = 0.3**2 + 2.55**2 + 1.39**2
    assert g.single_fix_var == pytest.approx(single)
    assert g.corr_var(float("inf")) == pytest.approx(single)  # no previous fix: full weight
    rho_f, rho_s = np.exp(-1 / 23), np.exp(-1 / 950)
    expect = 0.09 + 2.55**2 * (1 + rho_f) / (1 - rho_f) + 1.39**2 * (1 + rho_s) / (1 - rho_s)
    assert g.corr_var(1.0) == pytest.approx(expect)
    assert np.sqrt(g.corr_var(1.0)) == pytest.approx(63.0, abs=0.5)  # 1 Hz: ~63 m
    v = [g.corr_var(dt) for dt in (1.0, 10.0, 60.0, 600.0, 1e5)]
    assert all(a > b for a, b in itertools.pairwise(v))  # decreasing with the gap
    assert v[-1] == pytest.approx(single, rel=1e-3)


def test_correlation_aware_update_gates_on_the_single_fix_covariance() -> None:
    cfg = _corr_cfg()
    params = FilterParams.build(load_calibration(), cfg)
    x0 = _state()
    P = torch.eye(N_ERR, dtype=D)[None] * 0.01
    z = gnss_prediction(x0, params, cfg.gnss.latency_s) + torch.tensor([[12.0, 0.0]], dtype=D)
    with pytest.raises(ValueError, match="dt_since_accept_s"):
        update_gnss(x0, P, z, params, cfg.gnss, HeadOutputs.neutral(1))
    # 12 m is ~4 single-fix sigmas: rejected, although the 1 Hz R (~63 m) would let it in
    _, _, d1 = update_gnss(
        x0, P, z, params, cfg.gnss, HeadOutputs.neutral(1), dt_since_accept_s=1.0
    )
    assert not bool(d1.accepted[0])
    S_single = 0.02 + cfg.gnss.single_fix_var  # H P H^T for P = 0.01 I (position + 0 lever)
    assert float(d1.S[0, 1, 1]) == pytest.approx(S_single, rel=0.05)
    # a 3 m innovation passes; at 1 Hz it moves the position ~S_first / S_1hz as much
    z3 = gnss_prediction(x0, params, cfg.gnss.latency_s) + torch.tensor([[3.0, 0.0]], dtype=D)
    s1, _, d3 = update_gnss(
        x0, P, z3, params, cfg.gnss, HeadOutputs.neutral(1), dt_since_accept_s=1.0
    )
    sinf, _, _ = update_gnss(
        x0, P, z3, params, cfg.gnss, HeadOutputs.neutral(1), dt_since_accept_s=float("inf")
    )
    assert bool(d3.accepted[0])
    step_1hz = float(s1.p_w[0, 0] - x0.p_w[0, 0])
    step_first = float(sinf.p_w[0, 0] - x0.p_w[0, 0])
    hph = float(d3.S[0, 0, 0]) - cfg.gnss.single_fix_var  # H P H^T (gate S minus R_gate)
    ratio = (hph + cfg.gnss.single_fix_var) / (hph + cfg.gnss.corr_var(1.0))
    assert step_1hz / step_first == pytest.approx(ratio, rel=1e-6)


def test_kalman_update_gates_on_r_gate_when_given() -> None:
    x0 = _state()
    P = torch.eye(N_ERR, dtype=D)[None]
    H = torch.zeros(1, 2, N_ERR, dtype=D)
    H[0, :, :2] = torch.eye(2, dtype=D)
    r = torch.tensor([[5.0, 0.0]], dtype=D)
    big, small = torch.eye(2, dtype=D)[None] * 100.0, torch.eye(2, dtype=D)[None]
    _, _, d_big = kalman_update(x0, P, r, H, big, gate=9.0)
    _, _, d_gate = kalman_update(x0, P, r, H, big, gate=9.0, R_gate=small)
    assert bool(d_big.accepted[0])
    assert not bool(d_gate.accepted[0])
    assert float(d_gate.nis[0]) == pytest.approx(25.0 / 2.0)


def test_gps_models_are_exclusive() -> None:
    base = FilterConfig()
    with pytest.raises(ValueError, match="alternatives"):
        base.gnss.model_validate(
            {**base.gnss.model_dump(), "error_state": True, "corr_sigma": True}
        )


def test_linear_case_equals_batch_weighted_least_squares() -> None:
    rng = np.random.default_rng(0)
    P0 = np.diag(rng.uniform(0.5, 2.0, N_ERR))
    x0 = _state()
    p_prior = x0.p_w[0].numpy()
    zs = [p_prior[:2] + rng.normal(0, 1, 2) for _ in range(3)]
    Rm = np.diag([0.7, 1.3])
    s, P = x0, torch.as_tensor(P0)[None]
    H = np.zeros((2, N_ERR))
    H[:, :2] = np.eye(2)
    for z in zs:  # position-only linear measurements, applied sequentially
        r = torch.as_tensor(z - s.p_w[0, :2].numpy())[None]
        s, P, _ = kalman_update(
            s, P, r, torch.as_tensor(H)[None], torch.as_tensor(Rm)[None], gate=1e9
        )
    info = np.linalg.inv(P0) + sum(H.T @ np.linalg.inv(Rm) @ H for _ in zs)
    P_wls = np.linalg.inv(info)
    dx_wls = P_wls @ sum(H.T @ np.linalg.inv(Rm) @ (z - p_prior[:2]) for z in zs)
    np.testing.assert_allclose(P[0].numpy(), P_wls, atol=1e-10)
    np.testing.assert_allclose(s.p_w[0, :2].numpy() - p_prior[:2], dx_wls[:2], atol=1e-10)


def test_gnss_outlier_rejected_and_state_unchanged() -> None:
    cfg = FilterConfig()
    params = FilterParams.build(load_calibration(), cfg)
    x0 = _state()
    P = torch.eye(N_ERR, dtype=D)[None]
    far = gnss_prediction(x0, params) + 1000.0
    s, P1, diag = update_gnss(x0, P, far, params, cfg.gnss, HeadOutputs.neutral(1))
    assert not bool(diag.accepted[0])
    torch.testing.assert_close(P1, P)
    torch.testing.assert_close(boxminus(s, x0), torch.zeros(1, N_ERR, dtype=D))


def test_wheel_update_reduces_speed_error() -> None:
    cfg = FilterConfig()
    params = FilterParams.build(load_calibration(), cfg)
    x0 = _state()
    P = torch.eye(N_ERR, dtype=D)[None] * 0.1
    omega = torch.zeros(1, 3, dtype=D)
    pred = params.wheel_scale * wheel_prediction(x0, omega, params)
    meas = pred + 0.2
    s, _, diag = update_wheel(x0, P, meas, meas, omega, params, cfg.wheel, HeadOutputs.neutral(1))
    assert bool(diag.accepted[0])
    new_pred = params.wheel_scale * wheel_prediction(s, omega, params)
    assert abs(float(meas - new_pred)) < 0.2


def test_nonholonomic_jacobian_matches_autograd() -> None:
    from lase.filter.params import NonholonomicConfig
    from lase.filter.so3 import skew
    from lase.filter.updates import axle_velocity_body, update_nonholonomic

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    omega = torch.tensor([[0.05, -0.02, 0.3]], dtype=D)
    J = _H_numeric(lambda x: axle_velocity_body(x, omega, params)[:, 1:3], x0)
    C = x0.C_wb[0]
    v_b = C.T @ x0.v_w[0]
    H = torch.zeros(2, N_ERR, dtype=D)
    H[:, 3:6] = C.T[1:3]
    H[:, 6:9] = skew(v_b[None])[0, 1:3]
    np.testing.assert_allclose(H.numpy(), J.numpy(), atol=1e-10)
    P = torch.eye(N_ERR, dtype=D)[None]
    s, _, d = update_nonholonomic(
        x0, P, omega, params, NonholonomicConfig(enabled=True, vertical_mode="body")
    )
    assert bool(d.accepted[0])
    after = axle_velocity_body(s, omega, params)[0, 1:3].abs().sum()
    before = axle_velocity_body(x0, omega, params)[0, 1:3].abs().sum()
    assert after < before


def test_nonholonomic_lateral_only_is_one_dof() -> None:
    from lase.filter.params import NonholonomicConfig
    from lase.filter.updates import update_nonholonomic

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    omega = torch.zeros(1, 3, dtype=D)
    P = torch.eye(N_ERR, dtype=D)[None]
    _, _, d = update_nonholonomic(x0, P, omega, params, NonholonomicConfig(enabled=True))
    assert d.innovation.shape == (1, 1)
    m = HeadOutputs.neutral(1)
    big = HeadOutputs(
        m.bias_drift, m.wheel_residual, m.wheel_var_mult, m.gnss_var_mult, m.nhc_var_mult * 100
    )
    _, _, d2 = update_nonholonomic(x0, P, omega, params, NonholonomicConfig(enabled=True), big)
    assert float(d2.S[0, 0, 0]) > float(d.S[0, 0, 0])  # learned multiplier inflates the variance


def test_nonholonomic_level_vertical_jacobian_and_pitch_independence() -> None:
    from lase.filter.params import NonholonomicConfig
    from lase.filter.updates import axle_velocity_world, update_nonholonomic

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    omega = torch.tensor([[0.05, -0.2, 0.3]], dtype=D)
    J = _H_numeric(lambda x: axle_velocity_world(x, omega, params)[:, 2:3], x0)
    from lase.filter.so3 import skew

    lever = torch.linalg.cross(omega, params.l_imu[None])
    H = torch.zeros(N_ERR, dtype=D)
    H[5] = 1.0
    H[6:9] = (x0.C_wb @ skew(lever))[0, 2, :]
    np.testing.assert_allclose(H.numpy(), J[0].numpy(), atol=1e-10)
    cfg = NonholonomicConfig(enabled=True, vertical_mode="level")
    _, _, d = update_nonholonomic(x0, torch.eye(N_ERR, dtype=D)[None], omega, params, cfg)
    assert d.innovation.shape == (1, 2)


def test_terrain_following_jacobian_matches_autograd() -> None:
    from lase.filter.params import NonholonomicConfig
    from lase.filter.updates import terrain_following_row, update_nonholonomic

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    omega = torch.tensor([[0.05, -0.2, 0.3]], dtype=D)
    J = _H_numeric(lambda x: terrain_following_row(x, omega, params)[0][:, None], x0)
    _, H = terrain_following_row(x0, omega, params)
    np.testing.assert_allclose(H[0].numpy(), J[0].numpy(), atol=1e-10)
    cfg = NonholonomicConfig(enabled=True, vertical_mode="grade")
    _, _, d = update_nonholonomic(x0, torch.eye(N_ERR, dtype=D)[None], omega, params, cfg)
    assert d.innovation.shape == (1, 2)


def test_terrain_following_on_a_slope_is_zero() -> None:
    from lase.filter.updates import terrain_following_row

    params = FilterParams.build(load_calibration(), FilterConfig())
    x0 = _state()
    # climbing a 5% slope northwards at 1 m/s, no rotation: axle down-velocity -0.05
    x = NavState(
        x0.p_w,
        torch.tensor([[1.0, 0.0, -0.05]], dtype=D),
        x0.q_wb,
        x0.b_acc,
        x0.b_gyr,
        x0.b_fog,
        x0.wheel_scale,
        x0.gps_err,
        torch.tensor([[0.05, 0.0]], dtype=D),
    )
    h, _ = terrain_following_row(x, torch.zeros(1, 3, dtype=D), params)
    assert abs(float(h[0])) < 1e-12


def test_consider_state_is_never_updated_but_inflates_uncertainty() -> None:
    from lase.filter.state import WS
    from lase.filter.updates import update_wheel, wheel_prediction

    x0 = _state()
    omega = torch.tensor([[0.0, 0.0, 0.0]], dtype=D)
    P0 = torch.eye(N_ERR, dtype=D)[None] * 0.01
    P0[0, WS, WS] = 0.004**2
    out = {}
    for consider in (False, True):
        cfg = FilterConfig(
            wheel=FilterConfig().wheel.model_copy(update={"scale_consider": consider})
        )
        params = FilterParams.build(load_calibration(), cfg)
        z = wheel_prediction(x0, omega, params) + 0.05  # small innovation (passes the gate)
        left = right = z
        out[consider] = update_wheel(
            x0, P0, left, right, omega, params, cfg.wheel, HeadOutputs.neutral(1)
        )
    s_c, P_c, _ = out[True]
    s_e, P_e, _ = out[False]
    assert float(s_c.wheel_scale[0, 0]) == float(x0.wheel_scale[0, 0])  # consider: not updated
    assert float(s_e.wheel_scale[0, 0]) != float(x0.wheel_scale[0, 0])  # estimated: updated
    assert float(P_c[0, WS, WS]) == pytest.approx(0.004**2)  # its uncertainty is kept
    assert float(P_e[0, WS, WS]) < 0.004**2  # estimated: uncertainty shrinks from data
    # its uncertainty enters the innovation covariance: S grows with the consider sigma
    _, _, d_c = out[True]
    P_no = P0.clone()
    P_no[0, WS, WS] = 0.0
    cfg = FilterConfig(wheel=FilterConfig().wheel.model_copy(update={"scale_consider": True}))
    params = FilterParams.build(load_calibration(), cfg)
    z = wheel_prediction(x0, omega, params) + 0.05
    _, _, d_no = update_wheel(x0, P_no, z, z, omega, params, cfg.wheel, HeadOutputs.neutral(1))
    assert float(d_c.S[0, 0, 0]) > float(d_no.S[0, 0, 0])
    # Joseph form stays symmetric positive definite
    assert torch.linalg.eigvalsh(P_c[0]).min() > 0


@pytest.mark.parametrize("which", ["wheel", "nonholonomic"])
def test_heading_consider_leaves_yaw_and_fog_bias_unchanged(which: str) -> None:
    """With heading_consider, velocity updates cannot move world yaw or the FOG bias, and
    leave their variances as they were; without it, the lateral constraint does move yaw."""
    from lase.filter.params import NonholonomicConfig
    from lase.filter.state import BF, TH
    from lase.filter.updates import axle_velocity_body, update_nonholonomic

    x0 = _state()
    v_b = torch.tensor([1.2, 0.12, 0.0], dtype=D)  # forward, with a small lateral slip
    x0 = NavState(
        x0.p_w,
        (x0.C_wb[0] @ v_b)[None],
        x0.q_wb,
        x0.b_acc,
        x0.b_gyr,
        x0.b_fog,
        x0.wheel_scale,
        x0.gps_err,
        x0.grade,
    )
    omega = torch.tensor([[0.02, -0.05, 0.3]], dtype=D)
    g = torch.Generator().manual_seed(7)
    L = torch.randn(N_ERR, N_ERR, generator=g, dtype=D) * 0.05
    P0 = (L @ L.T + 1e-4 * torch.eye(N_ERR, dtype=D))[None]  # correlated: yaw couples to all
    yaw_dir = torch.zeros(N_ERR, dtype=D)
    yaw_dir[TH] = x0.C_wb[0, 2, :]
    out = {}
    for hc in (False, True):
        cfg = FilterConfig(heading_consider=hc)
        params = FilterParams.build(load_calibration(), cfg)
        if which == "wheel":
            z = wheel_prediction(x0, omega, params) * x0.wheel_scale[:, 0] + 0.1
            out[hc] = update_wheel(x0, P0, z, z, omega, params, cfg.wheel, HeadOutputs.neutral(1))
        else:
            nh = NonholonomicConfig(enabled=True, vertical_mode="level")
            assert float(axle_velocity_body(x0, omega, params)[0, 1].abs()) > 0.05
            out[hc] = update_nonholonomic(x0, P0, omega, params, nh)
    for hc, (s, P, d) in out.items():
        assert bool(d.accepted[0])
        dx = boxminus(s, x0)[0]
        moved_yaw = float(yaw_dir @ dx)
        moved_bf = float(dx[BF][0])
        yaw_dir1 = torch.zeros(N_ERR, dtype=D)  # world yaw in the posterior body frame
        yaw_dir1[TH] = s.C_wb[0, 2, :]
        var_yaw = float(yaw_dir1 @ P[0] @ yaw_dir1)
        var_yaw0 = float(yaw_dir @ P0[0] @ yaw_dir)
        if hc:
            assert abs(moved_yaw) < 1e-12
            assert abs(moved_bf) < 1e-15
            # no heading information gained, up to the O(|dtheta|) attitude reset
            dth = float(dx[TH].norm())
            assert abs(var_yaw / var_yaw0 - 1) < dth
            assert float(P[0, BF, BF]) == pytest.approx(float(P0[0, BF, BF]), rel=1e-12)
            assert torch.linalg.eigvalsh(P[0]).min() > 0
        else:
            assert abs(moved_yaw) > 1e-6 or which == "wheel"
            assert var_yaw < var_yaw0 * (1 - 1e-6) or which == "wheel"
    # the other states are still corrected: the velocity moves in both cases
    assert float((out[True][0].v_w - x0.v_w).abs().sum()) > 1e-6


def test_blocked_direction_is_exact_schmidt() -> None:
    """A blocked unit direction (outside the attitude block, so the reset does not touch it)
    is not updated and keeps its variance exactly; the gain is the optimal one projected."""
    x0 = _state()
    g = torch.Generator().manual_seed(3)
    L = torch.randn(N_ERR, N_ERR, generator=g, dtype=D) * 0.1
    P0 = (L @ L.T + 1e-3 * torch.eye(N_ERR, dtype=D))[None]
    H = torch.randn(1, 2, N_ERR, generator=g, dtype=D)
    R = torch.eye(2, dtype=D)[None] * 0.5
    r = torch.tensor([[0.3, -0.2]], dtype=D)
    a = torch.zeros(N_ERR, dtype=D)
    a[0:2] = torch.tensor([0.6, 0.8], dtype=D)  # a position combination
    s, P, _ = kalman_update(x0, P0, r, H, R, gate=1e9, blocked=a[None, None, :])
    s0, Pf, _ = kalman_update(x0, P0, r, H, R, gate=1e9)
    dx, dx0 = boxminus(s, x0)[0], boxminus(s0, x0)[0]
    assert abs(float(a @ dx)) < 1e-14
    assert float(a @ P[0] @ a) == pytest.approx(float(a @ P0[0] @ a), rel=1e-12)
    np.testing.assert_allclose(dx.numpy(), (dx0 - a * (a @ dx0)).numpy(), atol=1e-12)
    # projected gain: trace of the posterior no smaller than the unconstrained optimum
    assert float(torch.diagonal(P[0]).sum()) >= float(torch.diagonal(Pf[0]).sum())
    assert torch.linalg.eigvalsh(P[0]).min() > 0


@pytest.mark.parametrize("which", ["wheel", "nonholonomic"])
def test_position_consider_leaves_position_and_its_covariance_unchanged(which: str) -> None:
    from lase.filter.params import NonholonomicConfig
    from lase.filter.state import P_
    from lase.filter.updates import update_nonholonomic

    x0 = _state()
    v_b = torch.tensor([1.2, 0.12, 0.0], dtype=D)
    x0 = NavState(
        x0.p_w,
        (x0.C_wb[0] @ v_b)[None],
        x0.q_wb,
        x0.b_acc,
        x0.b_gyr,
        x0.b_fog,
        x0.wheel_scale,
        x0.gps_err,
        x0.grade,
    )
    omega = torch.tensor([[0.02, -0.05, 0.3]], dtype=D)
    g = torch.Generator().manual_seed(11)
    L = torch.randn(N_ERR, N_ERR, generator=g, dtype=D) * 0.05
    P0 = (L @ L.T + 1e-4 * torch.eye(N_ERR, dtype=D))[None]
    cfg = FilterConfig(position_consider=True, heading_consider=True)
    params = FilterParams.build(load_calibration(), cfg)
    if which == "wheel":
        z = wheel_prediction(x0, omega, params) * x0.wheel_scale[:, 0] + 0.1
        s, P, d = update_wheel(x0, P0, z, z, omega, params, cfg.wheel, HeadOutputs.neutral(1))
    else:
        s, P, d = update_nonholonomic(
            x0, P0, omega, params, NonholonomicConfig(enabled=True, vertical_mode="level")
        )
    assert bool(d.accepted[0])
    assert torch.equal(s.p_w, x0.p_w)  # position untouched
    np.testing.assert_allclose(P[0, P_, P_].numpy(), P0[0, P_, P_].numpy(), rtol=1e-12)
    assert float((s.v_w - x0.v_w).abs().sum()) > 1e-6  # velocity still corrected
    assert torch.linalg.eigvalsh(P[0]).min() > 0


def test_gate_run_limit_rejects_for_at_most_the_limit_then_accepts_until_a_pass() -> None:
    from lase.filter.updates import gate_run_limit

    def run(results: list[tuple[int, bool]], limit: float | None) -> list[bool]:
        """Final acceptance of each reading (passed or forced)."""
        start, out = None, []
        for t, passed in results:
            force, start = gate_run_limit(t, passed, start, limit)
            out.append(passed or force)
        return out

    us = 100_000  # readings every 0.1 s
    seq = [(0, True), (us, False), (2 * us, False), (3 * us, False), (4 * us, False)]
    seq += [(5 * us, True), (6 * us, False), (7 * us, True)]
    # classic gate: every failure rejected
    assert run(seq, None) == [True, False, False, False, False, True, False, True]
    # 0 = no gate: every failure accepted
    assert run(seq, 0.0) == [True] * len(seq)
    # 0.25 s: the run starts at 0.1 s; failures at 0.1, 0.2, 0.3 s (0, 0.1, 0.2 s into the run)
    # are rejected, 0.4 s (0.3 s in) is forced; the pass at 0.5 s ends the run, so the next
    # failure (0.6 s) starts a new run and is rejected again
    assert run(seq, 0.25) == [True, False, False, False, True, True, False, True]


def test_forced_wheel_update_applies_a_gated_out_reading() -> None:
    import math

    cfg = FilterConfig()
    params = FilterParams.build(load_calibration(), cfg)
    x0 = _state()
    P = torch.eye(N_ERR, dtype=D)[None] * 1e-4
    omega = torch.zeros(1, 3, dtype=D)
    meas = params.wheel_scale * wheel_prediction(x0, omega, params) + 3.0  # gross
    s, P1, d = update_wheel(x0, P, meas, meas, omega, params, cfg.wheel, HeadOutputs.neutral(1))
    assert not bool(d.accepted[0])
    assert torch.equal(P1, P)
    s, P2, d = update_wheel(
        x0, P, meas, meas, omega, params, cfg.wheel, HeadOutputs.neutral(1), gate=math.inf
    )
    assert bool(d.accepted[0])
    assert float(torch.linalg.norm(s.v_w - x0.v_w)) > 0.0
    assert torch.all(torch.linalg.eigvalsh(P2[0]) > 0)


def _course_setup():  # type: ignore[no-untyped-def]
    from lase.filter.so3 import so3_exp

    base = FilterConfig()
    cfg = base.gnss.model_copy(update={"course_enabled": True, "latency_s": 1.15})
    params = FilterParams.build(load_calibration(), base)
    x0 = _state()
    x0 = NavState(
        x0.p_w,
        x0.v_w,
        matrix_to_quat(so3_exp(torch.tensor([[0.05, -0.08, -0.3]], dtype=D))),
        x0.b_acc,
        x0.b_gyr,
        x0.b_fog,
        x0.wheel_scale,
        x0.gps_err,
        x0.grade,
    )
    omega = torch.tensor([[0.02, -0.03, 0.25]], dtype=D)  # turning at 0.25 rad/s
    return cfg, params, x0, omega


def test_gnss_course_jacobian_matches_autograd() -> None:
    from lase.filter.updates import gnss_course_jacobian, gnss_course_prediction

    _, params, x0, omega = _course_setup()
    dpsi = torch.tensor([0.2], dtype=D)  # a known input: constant under the error state
    J = _H_numeric(lambda x: gnss_course_prediction(x, omega, params, dpsi)[:, None], x0)
    H = gnss_course_jacobian(x0, omega, params)[0]
    np.testing.assert_allclose(H.numpy(), J.numpy(), atol=1e-10)
    assert float(H[0, 6:9].abs().sum()) > 0  # the lever-arm rate makes it see attitude


def test_gnss_course_prediction_is_the_velocity_direction_minus_the_turn() -> None:
    from lase.filter.updates import gnss_course_prediction

    _, params, x0, omega = _course_setup()
    zero = torch.zeros(1, 3, dtype=D)
    x = NavState(
        x0.p_w,
        torch.tensor([[0.0, 1.3, 0.0]], dtype=D),  # due east
        x0.q_wb,
        *(x0.b_acc, x0.b_gyr, x0.b_fog, x0.wheel_scale, x0.gps_err, x0.grade),
    )
    assert float(gnss_course_prediction(x, zero, params)[0]) == pytest.approx(np.pi / 2)
    dpsi = torch.tensor([0.3], dtype=D)
    lag = gnss_course_prediction(x, omega, params, dpsi) - gnss_course_prediction(x, omega, params)
    assert float(lag[0]) == pytest.approx(-0.3, abs=1e-12)


def test_course_variance_is_ar1_equivalent() -> None:
    import math

    cfg, *_ = _course_setup()
    s2 = math.radians(7.0) ** 2
    assert cfg.course_var(math.inf) == pytest.approx(s2)
    rho = math.exp(-1.0 / 3.5)
    assert cfg.course_var(1.0) == pytest.approx(s2 * (1 + rho) / (1 - rho))  # ~7x at 1 Hz


def test_gnss_course_update_wraps_turns_heading_and_gates() -> None:
    import math

    from lase.filter.updates import gnss_course_prediction, update_gnss_course

    cfg, params, x0, omega = _course_setup()
    dpsi = torch.tensor([0.1], dtype=D)
    P = torch.diag(torch.full((N_ERR,), 0.01, dtype=D))[None]
    P[:, 8, 8] = math.radians(5.0) ** 2  # some yaw uncertainty
    h = float(gnss_course_prediction(x0, omega, params, dpsi)[0])
    # a reading 4 deg clockwise of the prediction, written across the +-pi seam
    z = torch.tensor([h + math.radians(4.0) - 2 * math.pi], dtype=D)
    x1, P1, d = update_gnss_course(x0, P, z, omega, params, cfg, math.inf, dpsi)
    assert bool(d.accepted[0])
    assert float(d.innovation[0, 0]) == pytest.approx(math.radians(4.0), abs=1e-12)  # wrapped
    h1 = float(gnss_course_prediction(x1, omega, params, dpsi)[0])
    assert 0 < h1 - h < math.radians(4.0)  # the heading moved toward the reading
    assert float(P1[0, 8, 8]) < float(P[0, 8, 8])
    far = torch.tensor([h + math.radians(60.0)], dtype=D)
    _, P2, d2 = update_gnss_course(x0, P, far, omega, params, cfg, 1.0, dpsi)
    assert not bool(d2.accepted[0])  # gated on the single-reading covariance, not the 1-Hz R
    assert torch.equal(P2, P)
