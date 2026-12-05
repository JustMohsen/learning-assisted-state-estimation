"""All tunable parameters of the project, loaded from ``configs/parameters.yaml``.

``configs/parameters.yaml`` is the single, commented source of every tunable value
(filter, data validity, evaluation, training). Experiments override a subset with small YAML files
that are deep-merged on top (``load_parameters(overrides=[...])``). Measured physical
facts (mounting, origin, FOG sign) stay in ``configs/data/nclt_calibration.yaml``;
simulator scenarios stay in ``configs/sim/``.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml

from lase.data.raw import RawLimits
from lase.filter.params import FilterConfig
from lase.utils.config import Config
from lase.utils.paths import repo_root

DEFAULT_PARAMETERS_PATH = Path("configs/parameters.yaml")


class DataParams(Config):
    """Data validity and reference handling."""

    limits: RawLimits = RawLimits()
    node_match_tolerance_s: float = 0.05
    velocity_half_window_s: float = 0.05
    max_reference_speed_mps: float = 5.0


class OutageParams(Config):
    """Injected and natural GPS-outage evaluation."""

    durations_s: tuple[float, ...] = (30.0, 60.0, 120.0)
    per_duration: int = 3
    min_separation_s: float = 180.0
    max_natural_gap_s: float = 2.0
    earliest_start_after_init_s: float = 60.0
    natural_min_gap_s: float = 5.0
    curve_offsets_s: tuple[float, ...] = (0, 5, 10, 20, 30, 45, 60, 90, 120)
    curve_sample_tolerance_s: float = 3.0


class AcceptanceParams(Config):
    """Phase 3 acceptance bands (plans/PHASE_3_COMPLETION.md, decisions D1-D2)."""

    nees_pos_mean_max: float = 4.0
    nees_pos_cov95_min: float = 0.85
    dr_norm_rms_min: float = 0.7
    dr_norm_rms_max: float = 1.5
    dr_horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 300.0, 600.0)
    accuracy_tolerance_frac: float = 0.05
    excursion_longest_max_s: float = 60.0
    excursion_frac_max: float = 0.01
    lockout_good_fixes_max: float = 30.0


class ScorecardParams(Config):
    """Phase 3 scorecard diagnostics (lase.evaluation.scorecard; plans/PHASE_3_COMPLETION.md WP0)."""

    gps_age_bins_s: tuple[float, ...] = (2.0, 10.0, 30.0, 120.0)
    whiteness_lags_s: tuple[float, ...] = (1.0, 10.0, 60.0)
    whiteness_pair_tolerance: float = 0.5
    excursion_prob: float = 0.999
    gps_gross_fix_m: float = 20.0
    gps_good_fix_m: float = 9.0
    outage_after_s: float = 30.0


class ObjectiveParams(Config):
    """WP5 tuning objective (plans/PHASE_3_COMPLETION.md WP5; lase.evaluation.objective)."""

    w_median: float = 0.4
    w_mean: float = 0.4
    w_p90: float = 0.2
    outage_weight: float = 0.5
    min_gain_frac: float = 0.01
    min_days_frac: float = 0.75
    max_day_loss_frac: float = 0.01


class EvaluationParams(Config):
    """Scoring."""

    max_staleness_s: float = 0.2
    dense_rate_hz: float = 10.0
    score_start_after_init_s: float = 10.0
    rpe_deltas_s: tuple[float, ...] = (10.0, 60.0)
    outages: OutageParams = OutageParams()
    dev_sessions: tuple[dt.date, ...] = ()
    acceptance: AcceptanceParams = AcceptanceParams()
    scorecard: ScorecardParams = ScorecardParams()
    objective: ObjectiveParams = ObjectiveParams()


class TrainingWindowParams(Config):
    """Chunking for truncated backpropagation (Phase 4, D3)."""

    burn_in_s: float = 20.0
    loss_window_s: float = 10.0
    carry_state: bool = True
    grad_through_burn_in: bool = True


class OptimizerParams(Config):
    """Optimiser and learning-rate schedule (Phase 4, D6)."""

    name: Literal["adamw"] = "adamw"
    lr: float = 1.0e-2
    lr_final: float = 1.0e-4
    warmup_steps: int = 20
    schedule: Literal["cosine"] = "cosine"
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0


class EarlyStoppingParams(Config):
    """Validation replays and stopping (Phase 4, D6)."""

    max_steps: int = 2000
    val_every_steps: int = 100
    patience: int = 5


class TrainingLossParams(Config):
    """loss = (1 - alpha) * task + alpha * innovation NLL + anchor penalty (Phase 4, D2)."""

    innovation_nll_weight: float = 0.0
    huber_delta: float = 2.0
    pos_scale_m: float = 3.0
    heading_scale_rad: float = 0.03
    vel_scale_mps: float = 0.2
    pos_weight: float = 1.0
    heading_weight: float = 1.0
    vel_weight: float = 1.0
    anchor_penalty_weight: float = 1.0


class AnchorSigmaParams(Config):
    """Prior width of each learned deviation from its anchor (Phase 4, D1)."""

    gnss_sigma: float = 0.7
    wheel_sigma: float = 0.7
    lateral_sigma: float = 0.7
    vertical_sigma: float = 0.7
    acc_noise_density: float = 0.7
    gyr_noise_density: float = 0.7
    fog_angle_random_walk: float = 0.35
    grade_rw: float = 0.7
    wheel_scale_offset: float = 0.01
    encoder_pitch_coef_m: float = 0.04


class SlowGridParams(Config):
    """Full-session grid for the slow parameters (Phase 4, D7)."""

    fog_bias_prior_radps: tuple[float, ...] = (3.0e-5, 1.0e-4, 3.0e-4)
    fog_bias_rw: tuple[float, ...] = (3.0e-7, 1.0e-6, 3.0e-6)
    gnss_error_sigma_m: tuple[float, ...] = (1.5, 2.53)
    gnss_error_tau_s: tuple[float, ...] = (20.0, 55.0)
    round2_fog_bias_rw_factors: tuple[float, ...] = (0.333, 1.0, 3.0)
    round3_enabled: bool = True
    round3_bias_rw_factors: tuple[float, ...] = (0.333, 3.0)


class PilotParams(Config):
    """Phase 4 pilot: quick method-B run on a few training days."""

    n_sessions: int = 9
    snapshot_every_s: float = 30.0
    steps: int = 40
    lr: float = 0.05
    warmup_steps: int = 5
    chunks_per_step: int = 18
    workers: int = 9


class PilotCParams(Config):
    """Phase 5 pilot: small causal GRU setting GPS, wheel and lateral noise multipliers."""

    hidden: int = 32
    mult_bound: float = 4.0
    grid_hz: float = 10.0
    gru_warmup_s: float = 30.0
    steps: int = 120
    lr: float = 3.0e-3
    warmup_steps: int = 3
    chunks_per_step: int = 9
    seed: int = 0


class BetaParams(Config):
    """Phase 4 beta (plans/PHASE_4_BETA.md): objective v2 on chronological day streams."""

    n_sessions: int = 9
    workers: int = 9
    chunk_s: float = 40.0
    lead_in_s: float = 10.0
    outage_every: int = 2
    nll_weight: float = 1.0
    nll_robust_d2: float = 25.0
    anchor_sigma: float = 0.7
    anchor_sigma_acc: float = 1.5
    anchor_penalty_weight: float = 1.0
    steps: int = 400
    max_train_hours: float = 4.5
    lr: float = 0.05
    warmup_steps: int = 5
    lr_final: float = 1.0e-3
    checkpoint_every: int = 25
    select_fracs: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)


class CBetaParams(Config):
    """Phase 5 beta (plans/PHASE_5_BETA.md): method C, a GRU on top of the frozen B, trained
    on B's streams with B's objective (``beta`` settings: chunks, outage chunks, NLL)."""

    base_override: str = "reports/phase4_beta/finalists/beta-b/override.yaml"
    hidden: int = 32
    mult_bound: float = 4.0
    grid_hz: float = 10.0
    gru_warmup_s: float = 30.0
    output_sigma: float = 0.7
    output_penalty_weight: float = 1.0
    seed: int = 0
    steps: int = 300
    max_train_hours: float = 3.5
    lr: float = 3.0e-3
    warmup_steps: int = 5
    lr_final: float = 1.0e-4
    checkpoint_every: int = 25


class CV2Variant(Config):
    """One Phase 5 v2 model: a GRU of ``layers`` x ``hidden`` or a constant (``kind``)."""

    name: str
    kind: Literal["gru", "const"] = "gru"
    hidden: int = 32
    layers: int = 1
    output_sigma: float = 0.7


def _v2_days(*days: str) -> tuple[dt.date, ...]:
    return tuple(dt.date.fromisoformat(d) for d in days)


class CV2Params(Config):
    """Phase 5 v2 (plans/PHASE_5_V2.md): C retrained with validation, five variants. Streams
    and objective as the beta (``beta`` settings); training days = the training split minus
    ``val_days`` and ``devtest_days``."""

    base_override: str = "reports/phase4_beta/finalists/beta-b/override.yaml"
    val_days: tuple[dt.date, ...] = _v2_days("2012-01-15", "2012-03-31", "2012-05-26", "2012-08-20")
    devtest_days: tuple[dt.date, ...] = _v2_days(
        "2012-01-22", "2012-02-12", "2012-03-17", "2012-06-15"
    )
    variants: tuple[CV2Variant, ...] = (
        CV2Variant(name="c0", kind="const"),
        CV2Variant(name="c1s", hidden=8),
        CV2Variant(name="c1"),
        CV2Variant(name="c2", layers=2),
        CV2Variant(name="c1t", output_sigma=0.35),
    )
    mult_bound: float = 4.0
    grid_hz: float = 10.0
    gru_warmup_s: float = 30.0
    output_penalty_weight: float = 1.0
    seed: int = 0
    lr: float = 3.0e-3
    warmup_steps: int = 5
    lr_final: float = 1.0e-4
    weight_decay: float = 0.01
    train_hours: float = 3.0
    max_steps: int = 1000
    checkpoint_every: int = 25
    select_every: int = 50
    replay_val_chunks: int = 60
    replay_train_chunks: int = 30

    def names(self) -> list[str]:
        return [v.name for v in self.variants]

    def variant(self, name: str) -> CV2Variant:
        return next(v for v in self.variants if v.name == name)


class TrainingParams(Config):
    """Method B training (Phase 4, plans/PHASE_4_TRAINING.md)."""

    device: Literal["cpu"] = "cpu"
    dtype: Literal["float64"] = "float64"
    batch_size: int = 64
    seeds_dev: tuple[int, ...] = (0,)
    seeds_report: tuple[int, ...] = (0, 1, 2)
    windows: TrainingWindowParams = TrainingWindowParams()
    optimizer: OptimizerParams = OptimizerParams()
    early_stopping: EarlyStoppingParams = EarlyStoppingParams()
    loss: TrainingLossParams = TrainingLossParams()
    anchor_sigma: AnchorSigmaParams = AnchorSigmaParams()
    slow_grid: SlowGridParams = SlowGridParams()
    pilot: PilotParams = PilotParams()
    pilot_c: PilotCParams = PilotCParams()
    beta: BetaParams = BetaParams()
    c_beta: CBetaParams = CBetaParams()
    c_v2: CV2Params = CV2Params()


class Parameters(Config):
    """Every tunable value of the project."""

    filter: FilterConfig = FilterConfig()
    data: DataParams = DataParams()
    evaluation: EvaluationParams = EvaluationParams()
    training: TrainingParams = TrainingParams()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for k, v in override.items():
        out[k] = (
            deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping.")
    return data


def load_parameters(
    path: str | Path | None = None, overrides: list[str | Path] | None = None
) -> Parameters:
    """Load ``configs/parameters.yaml`` (or ``path``) with optional override files merged on top.

    An override given as a bare name refers to ``configs/experiments/<name>.yaml``.
    """
    data = _read(Path(path) if path else repo_root() / DEFAULT_PARAMETERS_PATH)
    for ov in overrides or []:
        p = Path(ov)
        if not p.suffix:
            p = repo_root() / "configs" / "experiments" / f"{ov}.yaml"
        data = deep_merge(data, _read(p))
    return Parameters.model_validate(data)
