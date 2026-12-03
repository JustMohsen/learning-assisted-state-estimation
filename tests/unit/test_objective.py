"""WP5 tuning objective: known answers."""

import math

import pytest

from lase.evaluation.objective import ObjectiveSettings, objective, targeted_verdict, verdict

S = ObjectiveSettings()  # 0.4 / 0.4 / 0.2, outage weight 0.5, gain > 1%, >= 75% of days


def _row(track: float, outage: float | None = None) -> dict[str, float]:
    """Error statistics all equal to ``track`` (and ``outage``) metres."""
    r = {f"track_pos_{k}_m": track for k in ("median", "mean", "p90")}
    if outage is not None:
        r.update({f"outage_pos_{k}_m": outage for k in ("median", "mean", "p90")})
    return r


def test_reference_scores_one_and_relative_changes_are_weighted() -> None:
    ref = _row(2.0, 4.0)
    assert objective(ref, ref, S)["J"] == pytest.approx(1.0)
    # tracking 10% better, outages unchanged: J = 0.5 * 0.9 + 0.5 * 1.0
    j = objective(_row(1.8, 4.0), ref, S)
    assert j["J_track"] == pytest.approx(0.9)
    assert j["J"] == pytest.approx(0.95)
    # only the median improves by 10%: the part improves by 0.4 * 10% = 4%
    c = {**ref, "track_pos_median_m": 1.8}
    assert objective(c, ref, S)["J_track"] == pytest.approx(0.96)
    # only the p90 worsens by 10%: +0.2 * 10%
    c = {**ref, "outage_pos_p90_m": 4.4}
    assert objective(c, ref, S)["J_outage"] == pytest.approx(1.02)


def test_gps_mode_has_no_outage_part() -> None:
    j = objective(_row(1.8), _row(2.0), S)
    assert j["J"] == pytest.approx(0.9)
    assert math.isnan(j["J_outage"])


def test_missing_statistics_are_an_error() -> None:
    with pytest.raises(ValueError, match="track_pos"):
        objective({}, _row(2.0), S)


def test_adoption_needs_pooled_gain_and_most_days() -> None:
    ref_days = {f"d{i}": _row(2.0, 4.0) for i in range(8)}
    # 6 of 8 days better by 5%, 2 days worse by 1%: pooled 3% better -> adopt
    cand_days = {d: _row(1.9, 3.8) if i < 6 else _row(2.02, 4.04) for i, d in enumerate(ref_days)}
    v = verdict(_row(1.94, 3.88), _row(2.0, 4.0), cand_days, ref_days, S)
    assert v["days_improved"] == 6
    assert v["gain_ok"]
    assert v["days_ok"]
    assert v["better"]
    # same pooled gain, but only 5 of 8 days better: one day drives it -> keep
    cand5 = {d: _row(1.9, 3.8) if i < 5 else _row(2.02, 4.04) for i, d in enumerate(ref_days)}
    v = verdict(_row(1.94, 3.88), _row(2.0, 4.0), cand5, ref_days, S)
    assert not v["days_ok"]
    assert not v["better"]
    # every day better, but by 0.5% only: below the noise floor -> keep
    small = {d: _row(1.99, 3.98) for d in ref_days}
    v = verdict(_row(1.99, 3.98), _row(2.0, 4.0), small, ref_days, S)
    assert v["days_ok"]
    assert not v["gain_ok"]
    assert not v["better"]


def test_targeted_fix_rule_judges_a_change_that_touches_one_day() -> None:
    ref_days = {f"d{i}": _row(2.0, 4.0) for i in range(8)}
    # the fix improves the target day by 10% and leaves the other days exactly unchanged
    fix = {**ref_days, "d3": _row(1.8, 3.6)}
    pooled = _row(1.98, 3.96)
    tuning = verdict(pooled, _row(2.0, 4.0), fix, ref_days, S)
    assert not tuning["better"]  # 1 of 8 days "improved": the tuning rule cannot judge this
    v = targeted_verdict(pooled, _row(2.0, 4.0), fix, ref_days, ["d3"], S)
    assert v["pooled_ok"]
    assert v["no_day_worse"]
    assert v["targets_better"]
    assert v["better"]
    # a side effect costing another day 2% fails, even with the target fixed
    side = {**fix, "d5": _row(2.04, 4.08)}
    v = targeted_verdict(pooled, _row(2.0, 4.0), side, ref_days, ["d3"], S)
    assert v["worst_day"] == "d5"
    assert not v["no_day_worse"]
    assert not v["better"]
    # a change that helps elsewhere but not the target fails
    v = targeted_verdict(pooled, _row(2.0, 4.0), fix, ref_days, ["d4"], S)
    assert not v["targets_better"]
    assert not v["better"]
    with pytest.raises(ValueError, match="not in both runs"):
        targeted_verdict(pooled, _row(2.0, 4.0), fix, ref_days, ["2012-03-17"], S)
