"""Measurement updates: generic gated Kalman update, wheel speed and GPS position.

Gain and covariance are analytical (linear solves, Joseph form). Rejected measurements
leave state and covariance unchanged. After injection, the attitude-error covariance is
reset consistently (first-order reset Jacobian).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.stats import chi2
from torch import Tensor

from lase.filter.learned import HeadOutputs
from lase.filter.params import FilterParams, GnssUpdateConfig, NonholonomicConfig, WheelUpdateConfig
from lase.filter.so3 import skew
from lase.filter.state import BF, GE, GR, N_ERR, P_, TH, V_, WS, NavState


@dataclass(frozen=True)
class UpdateDiagnostics:
    """Pre-update quantities (usable as causal context for learned heads)."""

    innovation: Tensor  # (B, d)
    S: Tensor  # (B, d, d)
    nis: Tensor  # (B,)
    accepted: Tensor  # (B,) bool


def gate_threshold(prob: float, dof: int) -> float:
    """Chi-square gate for a given acceptance probability."""
    return float(chi2.ppf(prob, dof))


def gate_run_limit(
    t_us: int, passed: bool, fail_start_us: int | None, max_reject_s: float | None
) -> tuple[bool, int | None]:
    """Rejection-run limit for a gated update (wheel; decision D9).

    A run of readings that fail the gate may be rejected for at most ``max_reject_s``; after
    that every failing reading is accepted (forced) until one passes the gate and ends the
    run. ``0`` means no gate, ``None`` no limit (classic gate).

    Returns ``(force_accept, fail_start_us)``: whether this failing reading must be applied
    anyway, and the start time of the current failing run (``None`` once a reading passes).
    """
    if passed:
        return False, None
    start = t_us if fail_start_us is None else fail_start_us
    force = max_reject_s is not None and (t_us - start) >= max_reject_s * 1e6
    return force, start


def kalman_update(
    state: NavState,
    P: Tensor,
    r: Tensor,
    H: Tensor,
    R: Tensor,
    gate: float,
    apply: Tensor | None = None,
    consider: Tensor | None = None,
    blocked: Tensor | None = None,
    R_gate: Tensor | None = None,
) -> tuple[NavState, Tensor, UpdateDiagnostics]:
    """Gated error-state Kalman update.

    ``consider`` (N_ERR,) marks Schmidt consider states: their gain rows are zero, so they
    are never updated, while their uncertainty still enters S and the cross-covariances
    (the Joseph form below is exact for any gain).

    ``blocked`` (B, m, N_ERR), orthonormal rows ``A``: consider *directions* that need not be
    coordinates (e.g. world yaw, a combination of the body attitude errors). The gain is
    projected so that ``A dx = 0`` (``K <- (I - A^T A) K``); for orthonormal ``A`` this is the
    minimum-trace gain under that constraint, the Schmidt gain in a rotated basis.

    Args:
        r: Innovation ``z - h(x)`` (B, d).
        H: Measurement Jacobian w.r.t. the error state (B, d, 16).
        R: Measurement covariance (B, d, d).
        gate: Chi-square threshold on the NIS.
        apply: Optional (B,) bool mask of batch elements that have this measurement.
        R_gate: Optional covariance for the gate and the reported S / NIS, when the update
            weight ``R`` is deliberately not the measurement's marginal covariance (D14).
    """
    PHt = P @ H.transpose(-1, -2)
    S = H @ PHt + R
    S = 0.5 * (S + S.transpose(-1, -2))
    S_g = S if R_gate is None else 0.5 * (H @ PHt + R_gate + (H @ PHt + R_gate).transpose(-1, -2))
    Sinv_r = torch.linalg.solve(S_g, r[..., None])
    nis = (r[..., None] * Sinv_r).sum((-1, -2))
    ok = nis <= gate
    if apply is not None:
        ok = ok & apply
    K = torch.linalg.solve(S, PHt.transpose(-1, -2)).transpose(-1, -2)  # P H^T S^-1
    if consider is not None:
        K = K * (1.0 - consider)[:, None]
    if blocked is not None:
        K = K - blocked.transpose(-1, -2) @ (blocked @ K)
    dx = (K @ r[..., None])[..., 0] * ok[:, None]
    eye = torch.eye(N_ERR, dtype=P.dtype)
    IKH = eye - K @ H
    P_post = IKH @ P @ IKH.transpose(-1, -2) + K @ R @ K.transpose(-1, -2)
    # reset Jacobian for the attitude error after injection
    G = eye.repeat(P.shape[0], 1, 1)
    G[:, TH, TH] = torch.eye(3, dtype=P.dtype) - 0.5 * skew(dx[:, TH])
    P_post = G @ P_post @ G.transpose(-1, -2)
    P_post = 0.5 * (P_post + P_post.transpose(-1, -2))
    P_new = torch.where(ok[:, None, None], P_post, P)
    return state.inject(dx), P_new, UpdateDiagnostics(r, S_g, nis, ok)


def velocity_update_blocked_rows(state: NavState, params: FilterParams) -> Tensor | None:
    """Consider directions for wheel/constraint updates (orthonormal rows, B x m x N_ERR).

    ``heading_consider``: world yaw of the body attitude error (``C[2, :] . dtheta``, the
    attitude error is in body axes) and the FOG bias. ``position_consider``: the position.
    ``None`` when neither is enabled.
    """
    C = state.C_wb
    B = C.shape[0]
    rows = []
    if params.heading_consider:
        A = torch.zeros(B, 2, N_ERR, dtype=C.dtype)
        A[:, 0, TH] = C[:, 2, :]
        A[:, 1, BF] = 1.0
        rows.append(A)
    if params.position_consider:
        A = torch.zeros(B, 3, N_ERR, dtype=C.dtype)
        A[:, :, P_] = torch.eye(3, dtype=C.dtype)
        rows.append(A)
    return torch.cat(rows, dim=1) if rows else None


def axle_velocity_world(state: NavState, omega_b: Tensor, params: FilterParams) -> Tensor:
    """World-frame velocity of the axle centre (B, 3): v_IMU - C (omega x l_imu)."""
    lever = torch.linalg.cross(omega_b, params.l_imu.expand_as(omega_b))
    out: Tensor = state.v_w - (state.C_wb @ lever[..., None])[..., 0]
    return out


def rolling_direction(C: Tensor) -> tuple[Tensor, Tensor]:
    """Horizontal unit direction (B, 3) perpendicular to the axle, and the norm used.

    ``f = normalize(axle_w x down)`` with ``axle_w = C e_y``. For a level body this is body x.
    It depends on attitude (well observed via gravity), not on the vertical velocity estimate,
    and is independent of body pitch. Assumes locally level ground (campus slopes of a few
    percent change the rolling speed by < 0.1%).
    """
    axle = C[:, :, 1]
    down = torch.tensor([0.0, 0.0, 1.0], dtype=C.dtype).expand_as(axle)
    n = torch.linalg.cross(axle, down)
    norm = n.norm(dim=-1, keepdim=True)
    return n / norm, norm


def rolling_speed_with_jacobian(
    state: NavState, omega_b: Tensor, params: FilterParams
) -> tuple[Tensor, Tensor, Tensor]:
    """Rolling speed V = f . v_axle (B,), the direction f (B, 3), and dV/dtheta (B, 3).

    d f / d theta: n = (C e_y) x d, dn = [d]x C [e_y]x dtheta, df = (I - f f^T)/|n| dn;
    v_axle = v - C (omega x l): d v_axle / d theta = C [omega x l]x.
    """
    C = state.C_wb
    f, norm = rolling_direction(C)
    u = axle_velocity_world(state, omega_b, params)
    v_roll = (f * u).sum(-1)
    B = C.shape[0]
    eye3 = torch.eye(3, dtype=C.dtype).expand(B, 3, 3)
    e_y = torch.tensor([0.0, 1.0, 0.0], dtype=C.dtype).expand(B, 3)
    down = torch.tensor([0.0, 0.0, 1.0], dtype=C.dtype).expand(B, 3)
    lever = torch.linalg.cross(omega_b, params.l_imu.expand_as(omega_b))
    proj = (eye3 - f[..., None] * f[..., None, :]) / norm[..., None]
    df_dth = proj @ skew(down) @ C @ skew(e_y)
    du_dth = C @ skew(lever)
    dv = (u[:, None, :] @ df_dth)[:, 0] + (f[:, None, :] @ du_dth)[:, 0]
    return v_roll, f, dv


def terrain_following_row(
    state: NavState, omega_b: Tensor, params: FilterParams
) -> tuple[Tensor, Tensor]:
    """Terrain-following residual h = u_D + g_N u_N + g_E u_E (B,) and its Jacobian (B, N_ERR).

    The axle stays on the ground, h(N, E): its down-velocity is -(grad h . horizontal velocity).
    The gradient g is estimated, so slopes are allowed; only motion off the terrain is penalised.
    u = v - C (omega x l), so du/dv = I and du/dtheta = C [omega x l]x.
    """
    C = state.C_wb
    u = axle_velocity_world(state, omega_b, params)
    g = state.grade
    a = torch.cat([g, torch.ones_like(g[:, :1])], dim=-1)  # d h / d u
    lever = torch.linalg.cross(omega_b, params.l_imu.expand_as(omega_b))
    H = torch.zeros(C.shape[0], N_ERR, dtype=C.dtype)
    H[:, V_] = a
    H[:, TH] = (a[:, None, :] @ C @ skew(lever))[:, 0]
    H[:, GR] = u[:, :2]
    return (a * u).sum(-1), H


def wheel_prediction(state: NavState, omega_b: Tensor, params: FilterParams) -> Tensor:
    """Rolling speed of the axle centre (B,), before wheel scale and encoder pitch-rate term."""
    f, _ = rolling_direction(state.C_wb)
    out: Tensor = (f * axle_velocity_world(state, omega_b, params)).sum(-1)
    return out


def update_wheel(
    state: NavState,
    P: Tensor,
    left: Tensor,
    right: Tensor,
    omega_b: Tensor,
    params: FilterParams,
    cfg: WheelUpdateConfig,
    learned: HeadOutputs,
    apply: Tensor | None = None,
    gate: float | None = None,
) -> tuple[NavState, Tensor, UpdateDiagnostics]:
    """Scalar forward-speed update (mean of left/right wheel speeds).

    ``omega_b`` (latest corrected body rate) is treated as an exogenous input; its shared
    gyro noise with propagation is a disclosed approximation. ``gate`` overrides the
    chi-square threshold from ``cfg.gate_prob`` (``math.inf``: forced, see
    :func:`gate_run_limit`).
    """
    s = state.wheel_scale[:, 0]
    z = 0.5 * (left + right)
    v_roll, f, dvroll_dth = rolling_speed_with_jacobian(state, omega_b, params)
    # Encoders measure wheel rotation relative to the chassis: w_enc = V/R + w_pitch, so the
    # reported speed contains R * q (q = body pitch rate, gyro y; Phase 3 review).
    h = s * v_roll + cfg.encoder_pitch_coef_m * omega_b[:, 1] + learned.wheel_residual[:, 0]
    B = P.shape[0]
    H = torch.zeros(B, 1, N_ERR, dtype=P.dtype)
    H[:, 0, V_] = s[:, None] * f
    H[:, 0, TH] = s[:, None] * dvroll_dth
    H[:, 0, WS] = v_roll[:, None]  # (B, 1): batch-safe (a bare (B,) only broadcasts for B = 1)
    R = (cfg.sigma_mps**2 * learned.wheel_var_mult[:, 0])[:, None, None]
    return kalman_update(
        state,
        P,
        (z - h)[:, None],
        H,
        R,
        gate_threshold(cfg.gate_prob, 1) if gate is None else gate,
        apply,
        params.consider_mask,
        velocity_update_blocked_rows(state, params),
    )


def axle_velocity_body(state: NavState, omega_b: Tensor, params: FilterParams) -> Tensor:
    """Body-frame velocity of the axle centre (B, 3)."""
    C = state.C_wb
    v_b = (C.transpose(-1, -2) @ state.v_w[..., None])[..., 0]
    out: Tensor = v_b - torch.linalg.cross(omega_b, params.l_imu.expand_as(omega_b))
    return out


def update_nonholonomic(
    state: NavState,
    P: Tensor,
    omega_b: Tensor,
    params: FilterParams,
    cfg: NonholonomicConfig,
    learned: HeadOutputs | None = None,
) -> tuple[NavState, Tensor, UpdateDiagnostics]:
    """Soft pseudo-measurements on the axle velocity.

    Lateral (always): velocity along the axle (body y) ~ 0; unaffected by pitch.
    Vertical (``cfg.vertical_mode``): "body" constrains body-z velocity (biased by
    v sin(pitch) when the Segway pitches); "level" constrains world-vertical velocity
    (pitch-independent; road slopes fall within its sigma); "off" omits it.
    ``learned.nhc_var_mult`` scales the lateral variance (B/C methods).
    """
    C = state.C_wb
    Ct = C.transpose(-1, -2)
    v_b = (Ct @ state.v_w[..., None])[..., 0]
    B = P.shape[0]
    lever = torch.linalg.cross(omega_b, params.l_imu.expand_as(omega_b))
    h_rows = [axle_velocity_body(state, omega_b, params)[:, 1]]
    H_rows = []
    Hl = torch.zeros(B, N_ERR, dtype=P.dtype)
    Hl[:, V_] = Ct[:, 1, :]
    Hl[:, TH] = skew(v_b)[:, 1, :]
    H_rows.append(Hl)
    if cfg.vertical_mode == "body":
        h_rows.append(axle_velocity_body(state, omega_b, params)[:, 2])
        Hv = torch.zeros(B, N_ERR, dtype=P.dtype)
        Hv[:, V_] = Ct[:, 2, :]
        Hv[:, TH] = skew(v_b)[:, 2, :]
        H_rows.append(Hv)
    elif cfg.vertical_mode == "level":
        # world-down axle velocity: v_D - (C (omega x l))_D; d/dtheta = (C [omega x l]x)_D
        h_rows.append(axle_velocity_world(state, omega_b, params)[:, 2])
        Hv = torch.zeros(B, N_ERR, dtype=P.dtype)
        Hv[:, 5] = 1.0
        Hv[:, TH] = (C @ skew(lever))[:, 2, :]
        H_rows.append(Hv)
    elif cfg.vertical_mode == "grade":
        hv, Hv = terrain_following_row(state, omega_b, params)
        h_rows.append(hv)
        H_rows.append(Hv)
    h = torch.stack(h_rows, dim=-1)
    H = torch.stack(H_rows, dim=1)
    d = h.shape[1]
    var = [cfg.sigma_lateral_mps**2, cfg.sigma_vertical_mps**2][:d]
    R = torch.diag(torch.tensor(var, dtype=P.dtype)).expand(B, d, d).clone()
    if learned is not None:
        R[:, 0, 0] = R[:, 0, 0].clone() * learned.nhc_var_mult[:, 0]  # clone: keep autograd-safe
    return kalman_update(
        state,
        P,
        -h,
        H,
        R,
        gate_threshold(cfg.gate_prob, d),
        consider=params.consider_mask,
        blocked=velocity_update_blocked_rows(state, params),
    )


def gnss_prediction(state: NavState, params: FilterParams, latency_s: float = 0.0) -> Tensor:
    """Predicted GPS fix (B, 2): horizontal antenna position plus the correlated GPS error.

    A fix reported ``latency_s`` late describes the antenna at t - latency, predicted to first
    order as p_ant(t) - latency * v (the lever-arm rotation term is below 0.1 m here).
    """
    d = params.l_gps - params.l_imu
    p_ant = (state.p_w + (state.C_wb @ d))[:, :2] - latency_s * state.v_w[:, :2]
    out: Tensor = p_ant + state.gps_err[:, :2] + state.gps_err[:, 2:]
    return out


def gnss_jacobian(state: NavState, params: FilterParams, latency_s: float = 0.0) -> Tensor:
    """Jacobian (B, 2, N_ERR) of :func:`gnss_prediction` w.r.t. the error state."""
    d = params.l_gps - params.l_imu
    B = state.p_w.shape[0]
    dtype = state.p_w.dtype
    eye2 = torch.eye(3, dtype=dtype)[:2]
    H = torch.zeros(B, 2, N_ERR, dtype=dtype)
    H[:, :, P_] = eye2
    H[:, :, V_] = -latency_s * eye2
    H[:, :, TH] = -(state.C_wb @ skew(d))[:, :2, :]
    H[:, :, GE] = torch.cat([torch.eye(2, dtype=dtype)] * 2, dim=-1)
    return H


def update_gnss(
    state: NavState,
    P: Tensor,
    z_ne: Tensor,
    params: FilterParams,
    cfg: GnssUpdateConfig,
    learned: HeadOutputs,
    apply: Tensor | None = None,
    dt_since_accept_s: float | None = None,
) -> tuple[NavState, Tensor, UpdateDiagnostics]:
    """Horizontal antenna-position update (2-dof).

    The GPS error model is one of: white ``sigma_m`` (A); Gauss-Markov error states with the
    white part as R (C, ``error_state``); or a correlation-aware white R per fix (B,
    ``corr_sigma``), which needs ``dt_since_accept_s`` (inf before the first accepted fix)
    and gates on the single-fix covariance (D14).
    """
    H = gnss_jacobian(state, params, cfg.latency_s)
    mult = learned.gnss_var_mult  # (B, 2) per axis
    R_gate = None
    if cfg.corr_sigma:
        if dt_since_accept_s is None:
            raise ValueError("gnss.corr_sigma needs dt_since_accept_s (inf before the first fix)")
        R = torch.diag_embed(cfg.corr_var(dt_since_accept_s) * mult)
        R_gate = torch.diag_embed(cfg.single_fix_var * mult)
    else:
        sigma = cfg.error_white_sigma_m if cfg.error_state else cfg.sigma_m
        R = torch.diag_embed(sigma**2 * mult)
    r = z_ne - gnss_prediction(state, params, cfg.latency_s)
    return kalman_update(
        state,
        P,
        r,
        H,
        R,
        gate_threshold(cfg.gate_prob, 2),
        apply,
        params.consider_mask,
        R_gate=R_gate,
    )


def _gnss_course_terms(
    state: NavState, omega_b: Tensor, params: FilterParams
) -> tuple[Tensor, Tensor]:
    """Antenna velocity (B, 3) and the lever-arm rate omega x d (B, 3), body axes for the latter."""
    d = (params.l_gps - params.l_imu).expand_as(omega_b)
    w = torch.linalg.cross(omega_b, d)
    v_ant = state.v_w + (state.C_wb @ w[..., None])[..., 0]
    return v_ant, w


def gnss_course_prediction(
    state: NavState, omega_b: Tensor, params: FilterParams, heading_change: Tensor | None = None
) -> Tensor:
    """Predicted GPS course (B,), rad clockwise from north: direction of the antenna velocity.

    A course reported ``latency`` late describes the velocity at t - latency. The vehicle does
    not slip, so that course is today's minus the heading change over the delay,
    ``heading_change`` = yaw(t) - yaw(t - latency) (B,), a known input from the filter's own
    heading history (FOG-integrated, so its error is negligible). The first-order
    ``latency * yaw rate`` does not work here: the Segway's body yaw oscillates faster than
    its course (WP4 check on the reference: robust sd 11 vs 6 deg). ``omega_b`` is the
    bias-corrected body rate, also an input.
    """
    v_ant, _ = _gnss_course_terms(state, omega_b, params)
    out: Tensor = torch.atan2(v_ant[:, 1], v_ant[:, 0])
    if heading_change is not None:
        out = out - heading_change
    return out


def gnss_course_jacobian(state: NavState, omega_b: Tensor, params: FilterParams) -> Tensor:
    """Jacobian (B, 1, N_ERR) of :func:`gnss_course_prediction` w.r.t. the error state."""
    v_ant, w = _gnss_course_terms(state, omega_b, params)
    C = state.C_wb
    B, dtype = C.shape[0], C.dtype
    u = v_ant[:, :2]
    datan = torch.stack([-u[:, 1], u[:, 0]], dim=-1) / (u * u).sum(-1, keepdim=True).clamp_min(
        1e-6
    )  # d atan2(uE, uN) / d(uN, uE)
    H = torch.zeros(B, 1, N_ERR, dtype=dtype)
    H[:, 0, V_] = torch.cat([datan, torch.zeros(B, 1, dtype=dtype)], dim=-1)
    # attitude error in body axes: C -> C (I + [dtheta x]), so C a -> C a - C [a x] dtheta
    H[:, 0, TH] = (datan[:, None, :] @ -(C @ skew(w))[:, :2, :])[:, 0, :]
    return H


def update_gnss_course(
    state: NavState,
    P: Tensor,
    course_rad: Tensor,
    omega_b: Tensor,
    params: FilterParams,
    cfg: GnssUpdateConfig,
    dt_since_accept_s: float,
    heading_change: Tensor | None = None,
    apply: Tensor | None = None,
) -> tuple[NavState, Tensor, UpdateDiagnostics]:
    """GPS course (track) as a heading update (1-dof; WP4 candidate).

    The course error is AR(1) (``course_tau_s``), so R is the correlation-aware variance for
    a reading ``dt_since_accept_s`` after the last accepted one (inf before the first), and
    the gate and NIS use the single-reading variance, as for B (D14). Unlike the wheel and
    constraint updates, world yaw is not blocked: observing it is the point.
    ``heading_change``: yaw(t) - yaw(t - latency), see :func:`gnss_course_prediction`.
    """
    H = gnss_course_jacobian(state, omega_b, params)
    r = course_rad - gnss_course_prediction(state, omega_b, params, heading_change)
    r = torch.remainder(r + torch.pi, 2 * torch.pi) - torch.pi  # wrap to [-pi, pi)
    dtype = P.dtype
    R = torch.full((P.shape[0], 1, 1), cfg.course_var(dt_since_accept_s), dtype=dtype)
    R_gate = torch.full((P.shape[0], 1, 1), cfg.course_single_var, dtype=dtype)
    return kalman_update(
        state,
        P,
        r[:, None],
        H,
        R,
        gate_threshold(cfg.course_gate_prob, 1),
        apply,
        params.consider_mask,
        R_gate=R_gate,
    )
