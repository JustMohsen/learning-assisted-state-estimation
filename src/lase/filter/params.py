"""Filter configuration (tunable, YAML) and derived constant parameters (tensors)."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from pydantic import model_validator
from torch import Tensor

from lase.data.calibration import NcltCalibration
from lase.geometry.constants import GRAVITY_MPS2, earth_rate_ned
from lase.utils.config import Config, load_config


class ProcessNoise(Config):
    """Continuous-time noise densities."""

    acc_noise_density: float = 0.02  # m/s^2/sqrt(Hz) (white specific-force noise, incl. vibration)
    gyr_noise_density: float = 0.002  # rad/s/sqrt(Hz)
    fog_angle_random_walk: float = (
        2e-5  # rad/sqrt(s); KVH DSP-3000 datasheet ARW 0.0667 deg/sqrt(h)
    )
    acc_bias_rw: float = 1e-4  # m/s^2/sqrt(s)
    gyr_bias_rw: float = 1e-5  # rad/s/sqrt(s)
    fog_bias_rw: float = 1e-7  # rad/s/sqrt(s)
    wheel_scale_rw: float = 0.0  # 1/sqrt(s); 0 with a zero prior keeps the wheel scale fixed
    # Learned variance multipliers, one per lase.filter.learned.PROCESS_NOISE_TERMS
    # (Phase 4); None = the analytical baseline, propagation unchanged.
    process_var_mult: tuple[float, ...] | None = None

    @model_validator(mode="after")
    def _check_multipliers(self) -> ProcessNoise:
        from lase.filter.learned import N_PROCESS_NOISE

        m = self.process_var_mult
        if m is not None and (len(m) != N_PROCESS_NOISE or min(m) <= 0):
            raise ValueError(f"noise.process_var_mult: {N_PROCESS_NOISE} positive values")
        return self


class InitialPrior(Config):
    """Initial standard deviations (common initial-pose prior)."""

    pos_m: float = 0.5
    vel_mps: float = 0.3
    att_rad: tuple[float, float, float] = (0.02, 0.02, 0.02)
    acc_bias_mps2: float = 0.1
    gyr_bias_radps: float = 0.01
    fog_bias_radps: float = 1e-5  # KVH DSP-3000 bias stability ~1 deg/h = 4.8e-6 rad/s
    fog_bias_mean_radps: float = 0.0  # initial FOG-bias estimate (prior mean; decision D7)
    wheel_scale: float = 0.0  # 0: fixed at the calibration value; > 0: estimated as a state


class WheelUpdateConfig(Config):
    """Forward-speed update."""

    enabled: bool = True
    sigma_mps: float = 0.1
    speed_scale: float | None = None  # None: date trend if enabled, else the calibration value
    # Fixed scale from a linear trend in date fitted on training days (tyre wear/pressure):
    # scale = intercept + per_year * (date - ref_date) / 365.25 (user decision, Phase 3 review)
    scale_trend_enabled: bool = False
    scale_trend_ref_date: dt.date = dt.date(2012, 1, 1)
    scale_trend_intercept: float = 1.054
    scale_trend_per_year: float = 0.0
    # Schmidt "consider" state: the scale stays at its fixed value, but its uncertainty
    # (prior.wheel_scale) is carried in the covariance (honest dead reckoning; user decision)
    scale_consider: bool = False
    gate_prob: float = 0.999
    # Rejection-run limit (decision D9): once readings have failed the gate for this long in a
    # row, they are accepted until one passes again, so a runaway velocity cannot lock the
    # wheels out. 0 = no gate; None = no limit (classic gate).
    gate_max_reject_s: float | None = None
    encoder_pitch_coef_m: float = 0.0  # R_w: reported speed includes R_w * body pitch rate


class NonholonomicConfig(Config):
    """Soft non-holonomic pseudo-measurement: axle lateral/vertical body velocity ~ 0.

    Scope stage 3 lists the (learned-trust) lateral no-slip constraint as an extension;
    here it is an optional analytical baseline component (decision pending with the user).
    """

    enabled: bool = False
    sigma_lateral_mps: float = 0.1
    # Vertical part: "off"; "body" = body-z axle velocity ~ 0 (biased by v sin(pitch));
    # "level" = world-vertical axle velocity ~ 0 (pitch-independent; slopes within sigma).
    # "grade": the axle follows a terrain with estimated slope: v_D = -(grad h . v_horizontal)
    vertical_mode: Literal["off", "body", "level", "grade"] = "off"
    grade_prior_sigma: float = 0.05  # initial terrain-gradient sigma per axis (rise/run)
    grade_rw_per_sqrt_m: float = 0.01  # terrain-gradient random walk per sqrt(metre travelled)
    sigma_vertical_mps: float = 0.1
    gate_prob: float = 0.999


class GnssUpdateConfig(Config):
    """Horizontal GPS position update."""

    enabled: bool = True
    sigma_m: float = 3.0
    gate_prob: float = 0.999
    skip_held: bool = True
    recovery_enabled: bool = True  # time-based recovery (False: WP3 candidate R1, the gate decides)
    recovery_after_s: float = 90.0  # inflate position covariance after this long of rejections (> most gross GPS episodes)
    recovery_pos_sigma_m: float = 30.0
    recovery_min_rejections: int = 5  # consecutive rejections required before recovery
    reacq_enabled: bool = True
    reacq_trigger_s: float = 5.0  # gap without accepted GPS that starts re-acquisition
    reacq_min_fixes: int = 5  # consecutive gated fixes required
    reacq_window_s: float = 10.0  # the fixes must lie within this window
    reacq_consistency_m: float = 5.0  # max deviation of each innovation from their mean
    reacq_max_offset_m: float = 10.0  # allowed mean innovation at a zero-length gap
    reacq_offset_growth_mps: float = 0.1  # plus this per second of gap (dead-reckoning drift)
    reacq_settle_s: float = 0.0  # ignore fixes this long after a GPS gap > reacq_trigger_s (R2)
    min_interval_s: float = 0.0  # skip fixes closer than this to the previous GPS update
    latency_s: float = 0.0  # GPS reporting delay: a fix describes the antenna at t - latency
    error_state: bool = False  # model time-correlated GPS error as Gauss-Markov states (C)
    corr_sigma: bool = False  # correlation-aware white sigma per fix (B; D14 gating)
    error_gm_sigma_m: float = 2.53  # fast GM stationary sigma
    error_gm_tau_s: float = 55.0  # fast GM correlation time
    error_gm_slow_sigma_m: float = 0.0  # slow GM stationary sigma (0 = no slow process)
    error_gm_slow_tau_s: float = 950.0  # slow GM correlation time
    error_white_sigma_m: float = 1.44  # white part, used instead of sigma_m by B and C
    course_enabled: bool = False  # GPS course (track field) as a heading update (WP4 candidate)
    course_sigma_deg: float = 7.0  # single-fix course sigma above course_min_speed_mps
    course_tau_s: float = 3.5  # AR(1) correlation time of the course error
    course_min_speed_mps: float = 1.0  # course used only above this reported speed
    course_gate_prob: float = 0.999  # chi-square gate on the single-fix course covariance

    @model_validator(mode="after")
    def _one_gps_model(self) -> GnssUpdateConfig:
        if self.error_state and self.corr_sigma:
            raise ValueError("gnss.error_state and gnss.corr_sigma are alternatives")
        return self

    @property
    def single_fix_var(self) -> float:
        """Marginal per-axis variance of one fix's error (white + all GM parts)."""
        return (
            self.error_white_sigma_m**2 + self.error_gm_sigma_m**2 + self.error_gm_slow_sigma_m**2
        )

    def corr_var(self, dt_s: float) -> float:
        """Per-axis R of B for a fix dt_s after the last accepted one.

        Each AR(1) part sampled dt apart carries the information of (1-rho)/(1+rho)
        independent samples per fix, so its equivalent white variance is
        sigma^2 (1+rho)/(1-rho), rho = exp(-dt/tau). dt = inf gives the single-fix variance.
        """
        out = self.error_white_sigma_m**2
        for s, tau in (
            (self.error_gm_sigma_m, self.error_gm_tau_s),
            (self.error_gm_slow_sigma_m, self.error_gm_slow_tau_s),
        ):
            out += ar1_equivalent_var(s**2, tau, dt_s)
        return out

    @property
    def course_single_var(self) -> float:
        """Marginal variance (rad^2) of one course reading's error."""
        return math.radians(self.course_sigma_deg) ** 2

    def course_var(self, dt_s: float) -> float:
        """R (rad^2) of a course reading dt_s after the last accepted one (as B, one AR(1))."""
        return ar1_equivalent_var(self.course_single_var, self.course_tau_s, dt_s)


def ar1_equivalent_var(var: float, tau_s: float, dt_s: float) -> float:
    """White variance carrying the information of one AR(1) sample taken dt_s after the last.

    var (1+rho)/(1-rho), rho = exp(-dt/tau); dt = inf gives var.
    """
    rho = math.exp(-dt_s / tau_s) if math.isfinite(dt_s) else 0.0
    return var * (1 + rho) / max(1 - rho, 1e-12)


class WheelScaleChainConfig(Config):
    """Carry the wheel-scale estimate from one session to the next (by date).

    Session 1 starts at ``first_value`` with ``first_sigma``; later sessions start at the
    previous session's final estimate with sigma = sqrt(final^2 + floor^2 + (growth * days)^2).
    """

    enabled: bool = False
    first_value: float = 1.0
    first_sigma: float = 0.05
    sigma_floor: float = 0.005
    sigma_growth_per_day: float = 0.0005


class FogHandlingConfig(Config):
    """Causal FOG angle interpolation/extrapolation at interval boundaries."""

    max_extrapolation_s: float = 0.05  # beyond this since the last sample: no FOG for the interval
    extrapolation_baseline_s: float = 0.02  # min time span for the extrapolation rate


class InitConfig(Config):
    """Run start."""

    start_offset_s: float = 1.0  # start this long after the first valid reference pose


class FilterConfig(Config):
    """Complete analytical-baseline configuration."""

    name: str = "eskf-baseline"
    noise: ProcessNoise = ProcessNoise()
    prior: InitialPrior = InitialPrior()
    wheel: WheelUpdateConfig = WheelUpdateConfig()
    nonholonomic: NonholonomicConfig = NonholonomicConfig()
    gnss: GnssUpdateConfig = GnssUpdateConfig()
    wheel_scale_chain: WheelScaleChainConfig = WheelScaleChainConfig()
    fog_handling: FogHandlingConfig = FogHandlingConfig()
    init: InitConfig = InitConfig()
    use_fog: bool = True
    # Remove the Earth rate (~10.1 deg/h on the local vertical at NCLT) sensed by gyro and FOG;
    # the per-session FOG/gyro offsets are left to the bias states (user decision, Phase 3 review).
    earth_rotation: bool = True
    # Wheel and constraint (lateral/vertical) updates leave yaw and the FOG bias unchanged:
    # both are treated as Schmidt consider directions for those updates (WP1.3, Phase 3
    # completion plan). Body-frame velocity measurements carry no absolute heading
    # information; without this, the lateral constraint's yaw coupling (H = -v) lets them move
    # heading and the FOG bias with false confidence.
    heading_consider: bool = False
    # Wheel and constraint updates leave position unchanged, so position is the integral of
    # the (corrected) velocity, as in odometry. Their position gain comes only through
    # cross-covariances (mainly position-yaw), and with correlated wheel/constraint errors it
    # accumulates tens of metres of false corrections in 10 min without GPS (WP1.3).
    position_consider: bool = False
    output_every: int = 1  # emit an estimate every n-th propagation step
    # Phase 5: a saved method-C model (lase.learning.cnet) whose per-step outputs multiply the
    # configured noise; None runs the filter without a network (Phases 3-4).
    learned_model: str | None = None

    def for_date(self, date: dt.date) -> FilterConfig:
        """This configuration with the wheel speed scale resolved for ``date``.

        An explicit ``wheel.speed_scale`` wins; otherwise the date trend, if enabled.
        """
        w = self.wheel
        if w.speed_scale is not None or not w.scale_trend_enabled:
            return self
        years = (date - w.scale_trend_ref_date).days / 365.25
        scale = w.scale_trend_intercept + w.scale_trend_per_year * years
        return self.model_copy(update={"wheel": w.model_copy(update={"speed_scale": scale})})


def load_filter_config(name_or_path: str | Path = "baseline") -> FilterConfig:
    """Filter configuration from ``configs/parameters.yaml``.

    ``"baseline"`` returns the parameters file as is; another bare name applies the
    override file ``configs/experiments/<name>.yaml``; a path to a YAML file containing a
    complete FilterConfig is loaded directly.
    """
    from lase.parameters import load_parameters

    p = Path(name_or_path)
    if p.suffix:
        return load_config(p, FilterConfig)
    if str(name_or_path) == "baseline":
        return load_parameters().filter
    return load_parameters(overrides=[str(name_or_path)]).filter


@dataclass(frozen=True)
class FilterParams:
    """Constant tensors derived from calibration + config (float64)."""

    l_imu: Tensor  # (3,) body origin -> IMU, body axes
    l_gps: Tensor  # (3,) body origin -> GPS antenna
    C_b_imu: Tensor  # (3, 3) IMU axes -> body
    fog_sign: float
    wheel_scale: float
    gravity_w: Tensor  # (3,)
    earth_rate_w: Tensor  # (3,) Earth rotation in NED (zeros if not compensated)
    gps_gm_tau_s: float = 55.0  # fast GPS-error correlation time
    gps_gm_var: float = 0.0  # fast GPS-error stationary variance (0 = state disabled)
    gps_gm_slow_tau_s: float = 950.0  # slow GPS-error correlation time
    gps_gm_slow_var: float = 0.0  # slow GPS-error stationary variance (0 = disabled)
    grade_rw_per_sqrt_m: float = 0.0  # terrain-gradient random walk (0 = state disabled)
    consider_mask: Tensor | None = None  # (N_ERR,) 1 = consider state (never updated)
    heading_consider: bool = False  # wheel/constraint updates do not change yaw or FOG bias
    position_consider: bool = False  # wheel/constraint updates do not change position

    @classmethod
    def build(cls, cal: NcltCalibration, cfg: FilterConfig) -> FilterParams:
        """Derive tensors from the calibration config."""

        def t(x: object) -> Tensor:
            return torch.as_tensor(x, dtype=torch.float64)

        scale = cfg.wheel.speed_scale or cal.wheels.speed_scale or 1.0
        return cls(
            l_imu=t(cal.sensors.imu.l_b),
            l_gps=t(cal.sensors.gps.l_b),
            C_b_imu=t(cal.sensors.imu.C_bs),
            fog_sign=cal.fog_convention.angle_sign_to_ned_yaw,
            wheel_scale=float(scale),
            gravity_w=t([0.0, 0.0, GRAVITY_MPS2]),
            earth_rate_w=t(
                earth_rate_ned(cal.local_frame.lat_origin_deg)
                if cfg.earth_rotation
                else (0.0, 0.0, 0.0)
            ),
            gps_gm_tau_s=cfg.gnss.error_gm_tau_s,
            gps_gm_var=cfg.gnss.error_gm_sigma_m**2 if cfg.gnss.error_state else 0.0,
            gps_gm_slow_tau_s=cfg.gnss.error_gm_slow_tau_s,
            gps_gm_slow_var=cfg.gnss.error_gm_slow_sigma_m**2 if cfg.gnss.error_state else 0.0,
            grade_rw_per_sqrt_m=cfg.nonholonomic.grade_rw_per_sqrt_m
            if cfg.nonholonomic.vertical_mode == "grade"
            else 0.0,
            consider_mask=_consider_mask(cfg),
            heading_consider=cfg.heading_consider,
            position_consider=cfg.position_consider,
        )


def _consider_mask(cfg: FilterConfig) -> Tensor | None:
    from lase.filter.state import N_ERR, WS

    if not cfg.wheel.scale_consider:
        return None
    m = torch.zeros(N_ERR, dtype=torch.float64)
    m[WS] = 1.0
    return m
