"""WP5 driver: the coordinate search of plans/PHASE_3_COMPLETION.md (D24 objective, D25
protocol and knobs, D28 sequence), run unattended.

    uv run python scripts/wp5_search.py [--out DIR] [--stages priors,s1,...] [--workers N]
    uv run python scripts/wp5_search.py --dry-run          # the plan, no runs
    uv run python scripts/wp5_search.py --smoke --out DIR  # 2 days x 12 min, end to end
    uv run python scripts/wp5_search.py --until s2       # every stage up to s2, then stop
    uv run python scripts/wp5_search.py --max-batches 1  # one new batch, then pause (check-in)

Stages (each compared with the current best, the "base"):
- priors: start priors (position, velocity) in short GPS-free runs, scored on the
  short-horizon dead-reckoning band (D12; ``lase.evaluation.dead_reckoning.band_score``);
- s0: the reference run (the current configuration, with the adopted priors);
- s1 (parallel): Earth rate off, vertical mode level, encoder pitch coefficient 0.20 m;
  their combination is verified if more than one is adopted;
- s2: GPS error sigma multiplier (fast, slow and white terms together), x0.7 / x1.4;
- s3: GPS gate probability 0.99 / 0.9999;
- s4: process noise, one knob at a time (x0.5 / x2): accelerometer noise, FOG-bias random
  walk, accelerometer-bias random walk, gyro-bias random walk;
- s5: lateral-constraint sigma and wheel sigma (x0.5 / x2);
- s6: second pass, finer factors, on the coupled groups: the GPS sigma multiplier always,
  plus every scale knob that moved in s2, s4 or s5.

Screening: the development days (D3), injected-outage mode only (D25), configurations packed
into one worker pool (``run_scorecards``). Every run is a folder under ``--out`` with its
override file, provenance, sessions.csv and summary.csv; existing runs are reused, so a
restart continues where the last run stopped. ``search_log.json`` and ``decisions.md`` are
rewritten after every decision; ``final_overrides.yaml`` holds the result. Adopting it into
configs/parameters.yaml is the user's decision.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from lase.evaluation.dead_reckoning import band_score, summarize_dr
from lase.evaluation.objective import ObjectiveSettings
from lase.evaluation.search import CoordinateSearch, Knob, Overrides, RunStats, Stage
from lase.filter.experiment import run_dr_consistency, run_scorecards, summarize_scorecard
from lase.parameters import Parameters, load_parameters
from lase.utils.paths import repo_root
from lase.utils.provenance import git_state

MODE = "outages"
ORDER = ("priors", "s0", "s1", "s2", "s3", "s4", "s5", "s6")  # each stage builds on the ones before
DR_STARTS_MIN = (5.0, 15.0, 25.0, 35.0)  # as scripts/dr_consistency.py
PRIOR_GRID = {
    "filter.prior.pos_m": (0.05, 0.1, 0.25, 0.5, 1.0),  # the smallest kept winning the smoke test
    "filter.prior.vel_mps": (0.15, 0.3, 0.6),
}
PRIOR_MIN_GAIN = 0.02  # adopt priors only if the band score improves by this (mean |ln z|)

GPS_SIGMA = (
    "filter.gnss.error_gm_sigma_m",
    "filter.gnss.error_gm_slow_sigma_m",
    "filter.gnss.error_white_sigma_m",
)
PROCESS = {
    "acc_noise": "filter.noise.acc_noise_density",
    "fog_bias_rw": "filter.noise.fog_bias_rw",
    "acc_bias_rw": "filter.noise.acc_bias_rw",
    "gyr_bias_rw": "filter.noise.gyr_bias_rw",
}
DR_GROUP = {
    "lateral_sigma": "filter.nonholonomic.sigma_lateral_mps",
    "wheel_sigma": "filter.wheel.sigma_mps",
}


def first_pass() -> list[Stage]:
    choice = lambda n, p, v: Knob(n, (p,), kind="choice", values=v)  # noqa: E731
    return [
        Stage(
            "s1",
            (
                choice("earth_rate", "filter.earth_rotation", (False,)),
                choice("vertical_mode", "filter.nonholonomic.vertical_mode", ("level",)),
                choice("encoder_pitch", "filter.wheel.encoder_pitch_coef_m", (0.20,)),
            ),
            parallel=True,
        ),
        Stage("s2", (Knob("gps_sigma", GPS_SIGMA, factors=(0.7, 1.4)),)),
        Stage("s3", (choice("gps_gate", "filter.gnss.gate_prob", (0.99, 0.9999)),)),
        Stage("s4", tuple(Knob(n, (p,), factors=(0.5, 2.0)) for n, p in PROCESS.items())),
        Stage("s5", tuple(Knob(n, (p,), factors=(0.5, 2.0)) for n, p in DR_GROUP.items())),
    ]


def second_pass(search: CoordinateSearch, start: Overrides) -> Stage:
    """GPS sigma always (coupled with process noise), plus every scale knob that moved."""
    knobs = [Knob("gps_sigma", GPS_SIGMA, factors=(0.8, 1.25), max_steps=1)]
    for name, p in {**PROCESS, **DR_GROUP}.items():
        if search.value(search.base, p) != search.value(start, p):
            knobs.append(Knob(name, (p,), factors=(0.7, 1.4), max_steps=1))
    return Stage("s6", tuple(knobs))


# --------------------------------------------------------------------------- runs


def nest(overrides: Overrides) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path, v in sorted(overrides.items()):
        node = out
        *head, last = path.split(".")
        for k in head:
            node = node.setdefault(k, {})
        node[last] = v
    return out


class PauseForApproval(Exception):
    """Raised before a batch when this launch's batch budget is used up (``--max-batches``)."""


class BatchBudget:
    """At most ``limit`` new batches per launch (None = no limit). Cached runs cost nothing, so
    relaunching continues with the next batch."""

    def __init__(self, limit: int | None) -> None:
        self.limit, self.used = limit, 0

    def take(self, what: str) -> None:
        if self.limit is not None and self.used >= self.limit:
            raise PauseForApproval(what)
        self.used += 1


def _params(override_file: Path) -> Parameters:
    return load_parameters(overrides=[override_file])


class ScorecardEvaluator:
    """Runs candidate configurations (cached on disk) and returns their statistics."""

    def __init__(
        self,
        out: Path,
        dates: list[dt.date],
        workers: int,
        max_minutes: float | None,
        budget: BatchBudget,
    ):
        self.out, self.dates, self.workers, self.max_minutes = out, dates, workers, max_minutes
        self.budget = budget

    def _load(self, tag: str) -> RunStats:
        d = self.out / tag
        summ = pd.read_csv(d / "summary.csv")
        sess = pd.read_csv(d / "sessions.csv")
        pooled = summ[summ["mode"] == MODE].iloc[0].to_dict()
        rows = {str(r["date"]): r.to_dict() for _, r in sess[sess["mode"] == MODE].iterrows()}
        return RunStats(pooled, rows, int(pooled.get("failed_sessions", 0) or 0))

    def _cached(self, tag: str, overrides: Overrides) -> bool:
        d = self.out / tag
        if not (d / "summary.csv").exists():
            return False
        saved = yaml.safe_load((d / "override.yaml").read_text()) or {}
        if saved != nest(overrides):
            raise SystemExit(f"{d}: cached run has a different configuration; move it away")
        return True

    def __call__(self, cands: dict[str, Overrides]) -> dict[str, RunStats]:
        todo = {t: o for t, o in cands.items() if not self._cached(t, o)}
        if todo:
            self.budget.take(
                f"scorecard runs {sorted(todo)} ({len(todo) * len(self.dates)} sessions)"
            )
            runs = {}
            for tag, o in todo.items():
                d = self.out / tag
                d.mkdir(parents=True, exist_ok=True)
                (d / "override.yaml").write_text(yaml.safe_dump(nest(o), sort_keys=True))
                runs[tag] = _params(d / "override.yaml")
            print(f"{time.strftime('%H:%M')} running {sorted(todo)}", flush=True)
            results = run_scorecards(runs, self.dates, [MODE], self.workers, self.max_minutes)
            for tag, res in results.items():
                d = self.out / tag
                pd.DataFrame([r for r, _ in res]).to_csv(
                    d / "sessions.csv", index=False, float_format="%.6g"
                )
                summ = summarize_scorecard(res, [MODE], runs[tag])
                pd.DataFrame(summ).to_csv(d / "summary.csv", index=False, float_format="%.6g")
                (d / "provenance.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "overrides": todo[tag],
                            "dates": [x.isoformat() for x in self.dates],
                            "mode": MODE,
                            "max_minutes": self.max_minutes,
                            "git": git_state(),
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "parameters": runs[tag].model_dump(mode="json"),
                        },
                        indent=1,
                    )
                    + "\n"
                )
        return {t: self._load(t) for t in cands}


def tune_priors(
    out: Path, dates: list[dt.date], workers: int, base: Parameters, budget: BatchBudget
) -> Overrides:
    """Stage 'priors': start priors on the short-horizon dead-reckoning band (D12)."""
    d = out / "priors"
    d.mkdir(parents=True, exist_ok=True)
    horizons = tuple(h for h in base.evaluation.acceptance.dr_horizons_s if h <= 120.0)
    variants: dict[str, Overrides] = {}
    for pos in PRIOR_GRID["filter.prior.pos_m"]:
        for vel in PRIOR_GRID["filter.prior.vel_mps"]:
            variants[f"pos{pos:g}_vel{vel:g}"] = {
                "filter.prior.pos_m": pos,
                "filter.prior.vel_mps": vel,
            }
    cached = d / "summary.csv"
    stale = cached.exists() and set(pd.read_csv(cached)["variant"]) != set(variants)
    if stale:
        print("priors: the grid changed since the cached runs; rerunning", flush=True)
    if not cached.exists() or stale:
        budget.take(
            f"priors: {len(variants)} variants x {len(dates)} days x {len(DR_STARTS_MIN)} starts"
        )
        cfgs = {}
        for name, o in variants.items():
            f = d / f"{name}.yaml"
            f.write_text(yaml.safe_dump(nest(o), sort_keys=True))
            cfgs[name] = _params(f).filter
        print(f"{time.strftime('%H:%M')} priors: {len(cfgs)} variants", flush=True)
        rows = run_dr_consistency(cfgs, dates, horizons, DR_STARTS_MIN, base, workers)
        pd.DataFrame(rows).to_csv(d / "runs.csv", index=False, float_format="%.6g")
        summarize_dr(pd.DataFrame(rows)).to_csv(d / "summary.csv", index=False, float_format="%.5g")
    summary = pd.read_csv(d / "summary.csv")
    scores = {n: band_score(summary, n) for n in variants}
    pd.DataFrame(scores).T.to_csv(d / "scores.csv", float_format="%.5g")
    cur = (base.filter.prior.pos_m, base.filter.prior.vel_mps)
    base_name = f"pos{cur[0]:g}_vel{cur[1]:g}"
    best = min(scores, key=lambda n: scores[n]["score"])
    b, c = scores[best], scores[base_name]
    adopt = (
        best != base_name
        and b["score"] < c["score"] - PRIOR_MIN_GAIN
        and b["in_band"] >= c["in_band"]
    )
    decision = {
        "stage": "priors",
        "base": base_name,
        "base_score": c,
        "best": best,
        "best_score": b,
        "adopted": best if adopt else None,
        "rule": f"score gain > {PRIOR_MIN_GAIN} and not leaving the band",
    }
    (d / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print(
        f"{time.strftime('%H:%M')} priors: {decision['adopted'] or 'keep ' + base_name}", flush=True
    )
    return dict(variants[best]) if adopt else {}


# --------------------------------------------------------------------------- reporting


def write_log(search: CoordinateSearch, out: Path, extra: dict[str, Any]) -> None:
    (out / "search_log.json").write_text(
        json.dumps(
            {**extra, **search.summary(), "decisions": search.decisions}, indent=1, default=str
        )
        + "\n"
    )
    lines = ["# WP5 search decisions", "", f"Base now: `{search.base_tag}`", ""]
    if "s0-reference" in search.stats:
        ref = search.stats["s0-reference"].pooled
        checks = {k: v for k, v in ref.items() if str(k).startswith("pass_")}
        lines += [f"Reference checks: {checks}", ""]
    lines += [
        "| stage | knob | compared with | candidate | J | J_track | J_outage | days | rule | constraints | adopted |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dcs in search.decisions:
        for r in dcs["candidates"] or [{}]:
            lines.append(
                f"| {dcs['stage']} | {dcs['knob']} | {dcs['compared_with']} | {r.get('tag', '-')} | "
                f"{r.get('J', float('nan')):.4f} | {r.get('J_track', float('nan')):.4f} | "
                f"{r.get('J_outage', float('nan')):.4f} | {r.get('days_improved', '-')}/{r.get('days', '-')} | "
                f"{r.get('rule', '-')} | {'ok' if r.get('constraints_ok') else r.get('failed_checks', '-')} | "
                f"{'**yes**' if r.get('tag') and r.get('tag') == dcs['adopted'] else ''} |"
            )
    lines += [
        "",
        "Final overrides (on top of configs/parameters.yaml):",
        "",
        "```yaml",
        yaml.safe_dump(nest(search.base), sort_keys=True).strip() or "{}",
        "```",
        "",
    ]
    (out / "decisions.md").write_text("\n".join(lines))


def _pause(out: Path, budget: BatchBudget, next_batch: str) -> int:
    msg = (
        f"{time.strftime('%H:%M')} paused after {budget.used} new batch(es) (--max-batches). "
        f"Next: {next_batch}"
    )
    print(msg, flush=True)
    (out / "next_batch.txt").write_text(msg + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "phase3_baseline" / "wp5"))
    ap.add_argument("--stages", default=",".join(ORDER))
    ap.add_argument(
        "--until",
        choices=ORDER,
        default=None,
        help="run every stage up to and including this one (earlier ones replay from cache)",
    )
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="run at most this many new batches, then pause (relaunch to continue)",
    )
    ap.add_argument("--smoke", action="store_true", help="2 development days x 12 min")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    a = ap.parse_args()

    P = load_parameters()
    out = Path(a.out)
    dates = list(P.evaluation.dev_sessions)
    max_minutes = None
    if a.smoke:
        dates, max_minutes = dates[:2], 12.0
    stages = [s.strip() for s in a.stages.split(",")]
    if a.until:
        stages = list(ORDER[: ORDER.index(a.until) + 1])
    plan = [s for s in first_pass() if s.name in stages]
    if a.dry_run:
        print(f"dates {[d.isoformat() for d in dates]}, mode {MODE}, out {out}")
        if "priors" in stages:
            print("priors: grid", PRIOR_GRID)
        for s in plan:
            print(f"{s.name} ({'parallel' if s.parallel else 'sequential'}):")
            for k in s.knobs:
                what = (
                    k.values
                    if k.kind == "choice"
                    else f"x{k.factors[0]:g} / x{k.factors[1]:g}, <= {k.max_steps} steps"
                )
                print(f"   {k.name}: {k.paths} {what}")
        if "s6" in stages:
            print("s6: gps_sigma x0.8 / x1.25 + every scale knob that moved (x0.7 / x1.4)")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    o = P.evaluation.objective
    settings = ObjectiveSettings(
        o.w_median,
        o.w_mean,
        o.w_p90,
        o.outage_weight,
        o.min_gain_frac,
        o.min_days_frac,
        o.max_day_loss_frac,
    )
    extra = {
        "dates": [d.isoformat() for d in dates],
        "mode": MODE,
        "max_minutes": max_minutes,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_state(),
    }
    budget = BatchBudget(a.max_batches)
    try:
        priors = tune_priors(out, dates, a.workers, P, budget) if "priors" in stages else {}
    except PauseForApproval as nxt:
        return _pause(out, budget, str(nxt))
    if "s0" not in stages:
        print(f"{time.strftime('%H:%M')} stopped after the priors (--until priors)", flush=True)
        return 0
    evaluator = ScorecardEvaluator(out, dates, a.workers, max_minutes, budget)
    search = CoordinateSearch(
        evaluate=evaluator,
        defaults=P.model_dump(),
        settings=settings,
        base_tag="s0-reference",
        on_decision=lambda s: write_log(s, out, extra),
    )
    try:
        search.reference(priors)
        write_log(search, out, extra)
        for stage in plan:
            print(
                f"{time.strftime('%H:%M')} stage {stage.name}: base {search.base_tag}", flush=True
            )
            search.run_stage(stage)
        if "s6" in stages:
            stage = second_pass(search, priors)
            print(f"{time.strftime('%H:%M')} stage s6 {[k.name for k in stage.knobs]}", flush=True)
            search.run_stage(stage)
    except PauseForApproval as nxt:
        if search.stats:
            write_log(search, out, extra)
        return _pause(out, budget, str(nxt))
    (out / "final_overrides.yaml").write_text(yaml.safe_dump(nest(search.base), sort_keys=True))
    write_log(search, out, {**extra, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(
        f"{time.strftime('%H:%M')} done: base {search.base_tag}\n"
        f"{yaml.safe_dump(nest(search.base), sort_keys=True)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
