"""WP5 tuning objective: one number for "is this configuration better than the reference?".

Decided by the user on 3 December 2026 (plans/PHASE_3_COMPLETION.md, WP5). For one run part
(normal tracking, or the injected-outage windows: each outage plus the
``evaluation.scorecard.outage_after_s`` that follow it), the graph-node position error is
summarised by its median, mean and 90th percentile, each **relative to a reference run on
the same sessions**:

    J_part = (w_med * med / med_ref + w_mean * mean / mean_ref + w_p90 * p90 / p90_ref) / sum(w)
    J      = (1 - w_out) * J_track + w_out * J_outage        (J_track alone without outages)

J = 1 is the reference; lower is better. Two adoption rules (consistency, D1, and GPS
robustness, D22, are constraints checked separately, not part of J; D2):

- **tuning rule** (:func:`verdict`; D24), for knobs, which change every session: the pooled J
  gains more than ``min_gain_frac`` **and** the per-session J improves on at least
  ``min_days_frac`` of the sessions (day-to-day noise is ~1-2%);
- **targeted-fix rule** (:func:`targeted_verdict`; D27), for structural changes aimed at
  specific events, which leave most sessions unchanged (J exactly 1, so the tuning rule could
  never pass): the pooled J improves, no session worsens by more than ``max_day_loss_frac``,
  and every target session improves.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

STATS = ("median", "mean", "p90")


@dataclass(frozen=True)
class ObjectiveSettings:
    """Objective weights and adoption rule (``evaluation.objective`` in parameters.yaml)."""

    w_median: float = 0.4
    w_mean: float = 0.4
    w_p90: float = 0.2
    outage_weight: float = 0.5
    min_gain_frac: float = 0.01
    min_days_frac: float = 0.75
    max_day_loss_frac: float = 0.01

    @property
    def weights(self) -> dict[str, float]:
        return {"median": self.w_median, "mean": self.w_mean, "p90": self.w_p90}


def _num(row: Mapping[str, Any], key: str) -> float:
    v = row.get(key, math.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def has_part(row: Mapping[str, Any], part: str) -> bool:
    """Whether ``row`` holds all statistics of ``part`` ("track" or "outage")."""
    return all(math.isfinite(_num(row, f"{part}_pos_{k}_m")) for k in STATS)


def part_score(
    row: Mapping[str, Any], ref: Mapping[str, Any], part: str, s: ObjectiveSettings
) -> float:
    """J of one part: weighted mean of the candidate / reference error statistics."""
    w = s.weights
    total = sum(w.values())
    return (
        sum(w[k] * _num(row, f"{part}_pos_{k}_m") / _num(ref, f"{part}_pos_{k}_m") for k in STATS)
        / total
    )


def objective(
    row: Mapping[str, Any], ref: Mapping[str, Any], s: ObjectiveSettings
) -> dict[str, float]:
    """J, J_track and J_outage of a candidate against the reference (same sessions, mode)."""
    if not (has_part(row, "track") and has_part(ref, "track")):
        raise ValueError("track_pos_* statistics missing: rerun the scorecard with current code")
    jt = part_score(row, ref, "track", s)
    if has_part(row, "outage") and has_part(ref, "outage"):
        jo = part_score(row, ref, "outage", s)
        j = (1 - s.outage_weight) * jt + s.outage_weight * jo
    else:
        jo, j = math.nan, jt
    return {"J": j, "J_track": jt, "J_outage": jo}


def verdict(
    pooled: Mapping[str, Any],
    pooled_ref: Mapping[str, Any],
    sessions: Mapping[str, Mapping[str, Any]],
    sessions_ref: Mapping[str, Mapping[str, Any]],
    s: ObjectiveSettings,
) -> dict[str, Any]:
    """Pooled J, per-session J and the tuning rule (D24).

    ``sessions`` and ``sessions_ref`` map a session key (the date) to its scorecard row; only
    sessions present in both count.
    """
    out: dict[str, Any] = dict(objective(pooled, pooled_ref, s))
    per_day = _per_day(sessions, sessions_ref, s)
    n = len(per_day)
    improved = sum(1 for j in per_day.values() if j < 1.0)
    need = math.ceil(s.min_days_frac * n - 1e-9)
    out["days"] = n
    out["days_improved"] = improved
    out["gain_ok"] = bool(out["J"] < 1.0 - s.min_gain_frac)
    out["days_ok"] = bool(n > 0 and improved >= need)
    out["better"] = out["gain_ok"] and out["days_ok"]
    out["per_day"] = per_day
    return out


def targeted_verdict(
    pooled: Mapping[str, Any],
    pooled_ref: Mapping[str, Any],
    sessions: Mapping[str, Mapping[str, Any]],
    sessions_ref: Mapping[str, Mapping[str, Any]],
    targets: Sequence[str],
    s: ObjectiveSettings,
) -> dict[str, Any]:
    """Pooled J, per-session J and the targeted-fix rule (D27) for a structural change aimed
    at the events in the ``targets`` sessions: pooled J < 1, no session J above
    ``1 + max_day_loss_frac``, and J < 1 on every target session. Whether the target event
    itself is fixed is checked by the analyst on its own metric as well."""
    if not targets:
        raise ValueError("the targeted-fix rule needs at least one target session")
    out: dict[str, Any] = dict(objective(pooled, pooled_ref, s))
    per_day = _per_day(sessions, sessions_ref, s)
    missing = [t for t in targets if t not in per_day]
    if missing:
        raise ValueError(f"target sessions not in both runs: {missing}")
    worst = max(per_day, key=lambda d: per_day[d])
    out["days"] = len(per_day)
    out["worst_day"] = worst
    out["worst_day_J"] = per_day[worst]
    out["pooled_ok"] = bool(out["J"] < 1.0)
    out["no_day_worse"] = bool(per_day[worst] <= 1.0 + s.max_day_loss_frac)
    out["targets_better"] = all(per_day[t] < 1.0 for t in targets)
    out["better"] = out["pooled_ok"] and out["no_day_worse"] and out["targets_better"]
    out["per_day"] = per_day
    return out


def _per_day(
    sessions: Mapping[str, Mapping[str, Any]],
    sessions_ref: Mapping[str, Mapping[str, Any]],
    s: ObjectiveSettings,
) -> dict[str, float]:
    common = sorted(set(sessions) & set(sessions_ref))
    return {d: objective(sessions[d], sessions_ref[d], s)["J"] for d in common}
