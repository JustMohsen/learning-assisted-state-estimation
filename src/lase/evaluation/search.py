"""WP5 coordinate search over filter parameters (plans/PHASE_3_COMPLETION.md WP5; D24-D28).

The engine keeps a current best configuration (the **base**) and walks through stages of
knobs. For each knob it asks an evaluator to run candidate configurations, compares every
candidate with the base using the WP5 tuning rule (``lase.evaluation.objective.verdict``:
pooled J better by more than 1% and better on at least 75% of the sessions) and the D1 / D22
constraints, adopts the best passing candidate, and logs every decision.

- **scale** knobs multiply one or more parameters together (a measured group moves under one
  multiplier): bracket ``factors`` around the base value, then keep stepping by the winning
  factor while the rule passes (at most ``max_steps`` extra steps);
- **choice** knobs try alternative values.
- A **parallel** stage tests all its knobs against the same base at once (cheap single runs);
  if more than one is adopted, their combination is run and kept only if it passes too and
  is at least as good as the best single change.

Configurations are override dictionaries (dotted parameter path -> value) on top of
``configs/parameters.yaml``. Runs are named by tag; the evaluator is expected to cache runs
on disk, so running the search again reproduces the earlier decisions from the cache and
continues where it stopped (the search itself is deterministic given the run results).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from lase.evaluation.objective import ObjectiveSettings, verdict

Overrides = dict[str, Any]


@dataclass(frozen=True)
class RunStats:
    """What the engine needs from one run: pooled and per-session scorecard rows (one mode)."""

    pooled: Mapping[str, Any]
    sessions: Mapping[str, Mapping[str, Any]]
    failed: int = 0


Evaluator = Callable[[Mapping[str, Overrides]], Mapping[str, RunStats]]


@dataclass(frozen=True)
class Knob:
    """One tuning dimension.

    ``paths`` are dotted parameter paths set together (scale: each multiplied by the same
    factor; choice: each set to the value). ``values`` are the alternatives of a choice knob.
    """

    name: str
    paths: tuple[str, ...]
    kind: Literal["scale", "choice"] = "scale"
    values: tuple[Any, ...] = ()
    factors: tuple[float, float] = (0.5, 2.0)
    max_steps: int = 2


@dataclass(frozen=True)
class Stage:
    name: str
    knobs: tuple[Knob, ...]
    parallel: bool = False


@dataclass
class CoordinateSearch:
    """The search state: base configuration, every run's statistics, and the decision log."""

    evaluate: Evaluator
    defaults: Mapping[str, Any]  # nested parameters (``Parameters.model_dump()``)
    settings: ObjectiveSettings
    base_tag: str = "reference"
    base: Overrides = field(default_factory=dict)
    stats: dict[str, RunStats] = field(default_factory=dict)
    configs: dict[str, Overrides] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    on_decision: Callable[[CoordinateSearch], None] | None = None

    # ------------------------------------------------------------------ helpers

    def value(self, overrides: Mapping[str, Any], path: str) -> Any:
        """Value of ``path`` in a configuration (override, else the default)."""
        if path in overrides:
            return overrides[path]
        node: Any = self.defaults
        for key in path.split("."):
            node = node[key]
        return node

    def run(self, candidates: Mapping[str, Overrides]) -> None:
        """Evaluate the candidates not run yet."""
        new = {t: dict(o) for t, o in candidates.items() if t not in self.stats}
        for t, o in candidates.items():
            if t in self.configs and self.configs[t] != dict(o):
                raise ValueError(f"tag {t} reused for a different configuration")
        if new:
            out = self.evaluate(new)
            missing = set(new) - set(out)
            if missing:
                raise RuntimeError(f"evaluator returned no result for {sorted(missing)}")
            self.stats.update({t: out[t] for t in new})
        self.configs.update({t: dict(o) for t, o in candidates.items()})

    def compare(self, tag: str, ref_tag: str) -> dict[str, Any]:
        """The tuning rule and the constraints for ``tag`` against ``ref_tag``."""
        c, r = self.stats[tag], self.stats[ref_tag]
        try:
            v = verdict(c.pooled, r.pooled, c.sessions, r.sessions, self.settings)
        except ValueError as exc:  # e.g. every session of the candidate failed
            return {
                "tag": tag,
                "J": math.nan,
                "J_track": math.nan,
                "J_outage": math.nan,
                "days_improved": 0,
                "days": 0,
                "rule": False,
                "constraints_ok": False,
                "failed_checks": [f"no statistics: {exc}"],
                "adoptable": False,
            }
        checks = {k: bool(v_) for k, v_ in c.pooled.items() if str(k).startswith("pass_")}
        constraints_ok = bool(checks) and all(checks.values()) and c.failed == 0
        return {
            "tag": tag,
            "J": v["J"],
            "J_track": v["J_track"],
            "J_outage": v["J_outage"],
            "days_improved": v["days_improved"],
            "days": v["days"],
            "rule": v["better"],
            "constraints_ok": constraints_ok,
            "failed_checks": [k for k, ok in checks.items() if not ok],
            "adoptable": bool(v["better"] and constraints_ok),
        }

    def _adopt(self, tag: str) -> None:
        self.base_tag, self.base = tag, dict(self.configs[tag])

    def _log(
        self,
        stage: str,
        knob: str,
        ref: str,
        rows: list[dict[str, Any]],
        adopted: str | None,
        note: str = "",
    ) -> None:
        self.decisions.append(
            {
                "stage": stage,
                "knob": knob,
                "compared_with": ref,
                "candidates": rows,
                "adopted": adopted,
                "base_after": self.base_tag,
                "base_overrides": dict(self.base),
                "note": note,
            }
        )
        if self.on_decision is not None:
            self.on_decision(self)

    def _scaled(self, base: Overrides, knob: Knob, factor: float) -> Overrides:
        out = dict(base)
        for p in knob.paths:
            out[p] = float(self.value(base, p)) * factor
        return out

    def _label(self, overrides: Overrides, knob: Knob) -> str:
        p = knob.paths[0]
        if knob.kind == "choice":
            return str(overrides[p]).replace(" ", "")
        default = self.value({}, p)
        return f"x{float(overrides[p]) / float(default):.4g}"

    def _tag(self, stage: Stage, knob: Knob, overrides: Overrides) -> str:
        return f"{stage.name}-{knob.name}-{self._label(overrides, knob)}"

    def _alternatives(self, stage: Stage, knob: Knob) -> dict[str, Overrides]:
        if knob.kind == "choice":
            out = {}
            for v in knob.values:
                if all(self.value(self.base, p) == v for p in knob.paths):
                    continue  # the base already has this value
                o = dict(self.base)
                o.update(dict.fromkeys(knob.paths, v))
                out[self._tag(stage, knob, o)] = o
            return out
        o_lo = self._scaled(self.base, knob, knob.factors[0])
        o_hi = self._scaled(self.base, knob, knob.factors[1])
        return {self._tag(stage, knob, o_lo): o_lo, self._tag(stage, knob, o_hi): o_hi}

    @staticmethod
    def _best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        ok = [r for r in rows if r["adoptable"]]
        return min(ok, key=lambda r: r["J"]) if ok else None

    # ------------------------------------------------------------------ search

    def reference(self, overrides: Overrides | None = None) -> None:
        """Run the starting configuration (the first base)."""
        self.base = dict(overrides or {})
        self.run({self.base_tag: self.base})

    def run_stage(self, stage: Stage) -> None:
        if stage.parallel:
            self._parallel(stage)
            return
        for knob in stage.knobs:
            self._knob(stage, knob)

    def _knob(self, stage: Stage, knob: Knob) -> None:
        ref = self.base_tag
        cands = self._alternatives(stage, knob)
        if not cands:
            self._log(stage.name, knob.name, ref, [], None, "no alternative to the base value")
            return
        self.run(cands)
        rows = [self.compare(t, ref) for t in cands]
        best = self._best(rows)
        if best is None:
            self._log(stage.name, knob.name, ref, rows, None, f"keep {ref}")
            return
        self._adopt(best["tag"])
        self._log(stage.name, knob.name, ref, rows, best["tag"], f"adopt over {ref}")
        if knob.kind != "scale":
            return
        cfg = self.configs[best["tag"]]
        factor = float(cfg[knob.paths[0]]) / float(self.value(self.configs[ref], knob.paths[0]))
        for step in range(knob.max_steps):  # keep going in the winning direction
            prev = self.base_tag
            o = self._scaled(self.base, knob, factor)
            tag = self._tag(stage, knob, o)
            self.run({tag: o})
            row = self.compare(tag, prev)
            if not row["adoptable"]:
                self._log(
                    stage.name,
                    f"{knob.name} (step {step + 1})",
                    prev,
                    [row],
                    None,
                    f"stop: keep {prev}",
                )
                return
            self._adopt(tag)
            self._log(
                stage.name, f"{knob.name} (step {step + 1})", prev, [row], tag, f"adopt over {prev}"
            )

    def _parallel(self, stage: Stage) -> None:
        ref = self.base_tag
        per_knob = {k.name: self._alternatives(stage, k) for k in stage.knobs}
        self.run({t: o for c in per_knob.values() for t, o in c.items()})
        winners: dict[str, dict[str, Any]] = {}
        all_rows = []
        for name, cands in per_knob.items():
            rows = [self.compare(t, ref) for t in cands]
            all_rows.extend(rows)
            best = self._best(rows)
            if best is not None:
                winners[name] = best
        if not winners:
            self._log(stage.name, "parallel", ref, all_rows, None, f"keep {ref}")
            return
        single = min(winners.values(), key=lambda r: r["J"])
        if len(winners) == 1:
            self._adopt(single["tag"])
            self._log(stage.name, "parallel", ref, all_rows, single["tag"], f"adopt over {ref}")
            return
        combo = dict(self.configs[ref])
        changed: dict[str, Any] = {}
        for w in winners.values():
            for p, v in self.configs[w["tag"]].items():
                if p not in self.configs[ref] or self.configs[ref][p] != v:
                    changed[p] = v
        combo.update(changed)
        combo_tag = f"{stage.name}-combined-" + "+".join(sorted(winners))
        self.run({combo_tag: combo})
        row = self.compare(combo_tag, ref)
        all_rows.append(row)
        if row["adoptable"] and row["J"] <= single["J"]:
            self._adopt(combo_tag)
            self._log(
                stage.name, "parallel", ref, all_rows, combo_tag, f"combination adopted over {ref}"
            )
        else:
            self._adopt(single["tag"])
            self._log(
                stage.name,
                "parallel",
                ref,
                all_rows,
                single["tag"],
                f"combination not better than the best single change; adopt {single['tag']}",
            )

    def summary(self) -> dict[str, Any]:
        """Final base and the changes from the starting configuration."""
        return {
            "base_tag": self.base_tag,
            "base_overrides": dict(self.base),
            "runs": len(self.stats),
            "decisions": len(self.decisions),
        }


def J_of(stats: RunStats, ref: RunStats, settings: ObjectiveSettings) -> float:
    """Pooled J of one run against another (convenience for reports)."""
    v = verdict(stats.pooled, ref.pooled, stats.sessions, ref.sessions, settings)
    j = float(v["J"])
    return j if math.isfinite(j) else math.nan
