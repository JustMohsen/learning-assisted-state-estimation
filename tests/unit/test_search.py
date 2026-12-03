"""WP5 coordinate search on a synthetic evaluator with a known optimum."""

import math
from collections.abc import Mapping
from typing import Any

import pytest

from lase.evaluation.objective import ObjectiveSettings
from lase.evaluation.search import CoordinateSearch, Knob, RunStats, Stage

DEFAULTS = {
    "filter": {
        "noise": {"acc": 0.05},
        "gnss": {"s_fast": 2.0, "s_slow": 1.0, "gate": 0.999},
        "earth": True,
        "vertical": "grade",
    }
}
DAYS = [f"d{i}" for i in range(8)]


def _value(o: Mapping[str, Any], path: str) -> Any:
    if path in o:
        return o[path]
    node: Any = DEFAULTS
    for k in path.split("."):
        node = node[k]
    return node


def _stats(m: float, passes: bool = True, day_m: list[float] | None = None) -> RunStats:
    """Error statistics all scaled by m (each session by its own factor if given)."""

    def row(f: float) -> dict[str, Any]:
        r: dict[str, Any] = {f"track_pos_{k}_m": 2.0 * f for k in ("median", "mean", "p90")}
        r.update({f"outage_pos_{k}_m": 3.0 * f for k in ("median", "mean", "p90")})
        return r

    pooled = {**row(m), "pass_nees_pos_mean": True, "pass_gps_lockout": passes}
    days = day_m or [m] * len(DAYS)
    return RunStats(pooled, {d: row(f) for d, f in zip(DAYS, days, strict=True)})


class Fake:
    """Error multiplier from the configuration; counts how many runs were really made."""

    def __init__(self, model) -> None:  # type: ignore[no-untyped-def]
        self.model = model
        self.cache: dict[str, RunStats] = {}
        self.computed = 0

    def __call__(self, cands: Mapping[str, dict[str, Any]]) -> dict[str, RunStats]:
        out = {}
        for tag, o in cands.items():
            if tag not in self.cache:
                self.computed += 1
                self.cache[tag] = self.model(o)
            out[tag] = self.cache[tag]
        return out


def _search(fake: Fake) -> CoordinateSearch:
    s = CoordinateSearch(evaluate=fake, defaults=DEFAULTS, settings=ObjectiveSettings())
    s.reference()
    return s


def test_scale_knob_brackets_then_steps_to_the_optimum() -> None:
    # error grows with the squared log-distance from acc = 0.2 (4x the default)
    def model(o):  # type: ignore[no-untyped-def]
        return _stats(1 + 0.05 * math.log2(_value(o, "filter.noise.acc") / 0.2) ** 2)

    fake = Fake(model)
    s = _search(fake)
    s.run_stage(Stage("s4", (Knob("acc", ("filter.noise.acc",), factors=(0.5, 2.0)),)))
    assert s.base["filter.noise.acc"] == pytest.approx(0.2)  # 0.05 -> 0.1 -> 0.2, 0.4 rejected
    assert s.base_tag == "s4-acc-x4"
    assert fake.computed == 1 + 2 + 2  # reference, bracket, two steps
    assert [d["adopted"] for d in s.decisions] == ["s4-acc-x2", "s4-acc-x4", None]


def test_grouped_multiplier_scales_every_path_together() -> None:
    def model(o):  # type: ignore[no-untyped-def]
        return _stats(0.9 if _value(o, "filter.gnss.s_fast") > 2.0 else 1.0)

    s = _search(Fake(model))
    knob = Knob("gps_sigma", ("filter.gnss.s_fast", "filter.gnss.s_slow"), factors=(0.7, 1.4))
    s.run_stage(Stage("s2", (knob,)))
    assert s.base["filter.gnss.s_fast"] == pytest.approx(2.8)
    assert s.base["filter.gnss.s_slow"] == pytest.approx(1.4)  # moved with it


def test_choice_needs_the_rule_and_the_constraints() -> None:
    def model(o):  # type: ignore[no-untyped-def]
        if _value(o, "filter.earth") is False:
            return _stats(0.8, passes=False)  # more accurate, but fails a D22 check
        if _value(o, "filter.vertical") == "level":
            return _stats(0.95)
        return _stats(1.0)

    s = _search(Fake(model))
    s.run_stage(
        Stage(
            "s1",
            (
                Knob("earth", ("filter.earth",), kind="choice", values=(False,)),
                Knob("vertical", ("filter.vertical",), kind="choice", values=("level",)),
            ),
        )
    )
    assert "filter.earth" not in s.base
    assert s.base == {"filter.vertical": "level"}
    earth = s.decisions[0]["candidates"][0]
    assert earth["rule"]
    assert earth["failed_checks"] == ["pass_gps_lockout"]
    assert not earth["adoptable"]


def test_one_good_day_is_not_enough() -> None:
    # 12% better pooled, but better on only 5 of 8 days: the tuning rule keeps the base
    def model(o):  # type: ignore[no-untyped-def]
        if _value(o, "filter.gnss.gate") == 0.99:
            return _stats(0.88, day_m=[0.7] * 5 + [1.02] * 3)
        return _stats(1.0)

    s = _search(Fake(model))
    s.run_stage(Stage("s3", (Knob("gate", ("filter.gnss.gate",), kind="choice", values=(0.99,)),)))
    assert s.base == {}
    assert s.decisions[0]["candidates"][0]["days_improved"] == 5


@pytest.mark.parametrize(("combo_m", "expected"), [(0.88, "combined"), (0.97, "single")])
def test_parallel_stage_verifies_the_combination(combo_m: float, expected: str) -> None:
    def model(o):  # type: ignore[no-untyped-def]
        earth_off = _value(o, "filter.earth") is False
        level = _value(o, "filter.vertical") == "level"
        if earth_off and level:
            return _stats(combo_m)
        return _stats(0.95 if earth_off else 0.96 if level else 1.0)

    s = _search(Fake(model))
    s.run_stage(
        Stage(
            "s1",
            (
                Knob("earth", ("filter.earth",), kind="choice", values=(False,)),
                Knob("vertical", ("filter.vertical",), kind="choice", values=("level",)),
            ),
            parallel=True,
        )
    )
    if expected == "combined":
        assert s.base == {"filter.earth": False, "filter.vertical": "level"}
        assert s.base_tag == "s1-combined-earth+vertical"
    else:  # the combination is worse than the best single change
        assert s.base == {"filter.earth": False}


def test_rerun_reproduces_the_decisions_from_the_cache() -> None:
    def model(o):  # type: ignore[no-untyped-def]
        return _stats(1 + 0.05 * math.log2(_value(o, "filter.noise.acc") / 0.2) ** 2)

    stage = Stage("s4", (Knob("acc", ("filter.noise.acc",)),))
    fake = Fake(model)
    first = _search(fake)
    first.run_stage(stage)
    n = fake.computed
    again = _search(fake)  # e.g. the driver restarted after a crash
    again.run_stage(stage)
    assert fake.computed == n  # nothing re-run
    assert again.base == first.base
    assert [d["adopted"] for d in again.decisions] == [d["adopted"] for d in first.decisions]


def test_a_tag_cannot_change_its_configuration() -> None:
    s = _search(Fake(lambda o: _stats(1.0)))
    with pytest.raises(ValueError, match="reused"):
        s.run({"reference": {"filter.noise.acc": 1.0}})


def test_a_failed_run_is_logged_not_fatal() -> None:
    def model(o):  # type: ignore[no-untyped-def]
        if _value(o, "filter.gnss.gate") == 0.99:
            return RunStats({"pass_nees_pos_mean": False}, {}, failed=8)  # every session failed
        return _stats(1.0)

    s = _search(Fake(model))
    s.run_stage(Stage("s3", (Knob("gate", ("filter.gnss.gate",), kind="choice", values=(0.99,)),)))
    assert s.base == {}
    row = s.decisions[0]["candidates"][0]
    assert not row["adoptable"]
    assert row["failed_checks"][0].startswith("no statistics")
