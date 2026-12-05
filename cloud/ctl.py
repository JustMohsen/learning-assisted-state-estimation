"""Drive the deployed Phase 5 v2 Modal app (plans/PHASE_5_V2.md).

    modal deploy cloud/modal_app.py              # after any code change
    uvx --from modal==1.7.0 python cloud/ctl.py COMMAND [args]

COMMAND:
- fetch: download the 22 training-phase days into the data volume (blocking, ~10 min).
- smoke: cloud check. c2 trains 2 days x 2 steps; one replay, one 2-minute scored session and
  one band job, all under runs/phase5_v2/_smoke on the volume.
- train [VARIANT ...] [--hours H]: spawn trainings (default: every variant), detached.
- stage select|devtest: spawn a fan-out stage (devtest reads reports/phase5_v2/selected.json).
- status: state of every spawned call; the latest checkpoint per variant.
- pull: copy the runs volume to runs/phase5_v2/.

Spawned calls run in the cloud to completion whether or not this machine stays connected.
Their ids are kept in runs/phase5_v2/calls.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import modal

APP = "lase-p5v2"
ROOT = Path(__file__).resolve().parents[1]
CALLS = ROOT / "runs" / "phase5_v2" / "calls.json"
VARIANTS = ("c0", "c1s", "c1", "c2", "c1t")
VAL0 = dt.date(2012, 1, 15)


def fn(name: str) -> modal.Function:
    return modal.Function.from_name(APP, name)


def record(kind: str, call: modal.FunctionCall) -> None:
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    calls = json.loads(CALLS.read_text()) if CALLS.exists() else []
    calls.append({"kind": kind, "id": call.object_id, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    CALLS.write_text(json.dumps(calls, indent=1) + "\n")
    print(f"spawned {kind}: {call.object_id}")


def status() -> None:
    calls = json.loads(CALLS.read_text()) if CALLS.exists() else []
    for c in calls:
        try:
            res = modal.FunctionCall.from_id(c["id"]).get(timeout=0)
            state = "done: " + json.dumps(res, default=str)[:300]
        except TimeoutError:
            state = "running"
        except Exception as exc:
            state = f"FAILED: {exc!r}"[:400]
        print(f"{c['at']}  {c['kind']:<16} {state}")
    for v in VARIANTS:
        out = subprocess.run(
            ["modal", "volume", "ls", "lase-runs", f"/{v}"], capture_output=True, text=True
        ).stdout
        steps = sorted(
            int(w[-7:-3])
            for w in out.split()
            if w.startswith(f"{v}/model_step") or "model_step" in w
        )
        if steps:
            print(f"{v}: latest checkpoint step {steps[-1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "smoke", "train", "stage", "status", "pull"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hours", type=float)
    a = ap.parse_args()
    if a.command == "fetch":
        print(fn("fetch").remote())
    elif a.command == "smoke":
        t0 = time.time()
        meta = fn("train").remote("c2", max_steps=2, n_days=2, smoke=True)
        print(f"train: {meta['final_step']} steps, {meta['params']} parameters")
        out = fn("batch").remote(
            [("replay", ("c2", 2, VAL0, "val", 2)), ("score", ("c2", 2, VAL0, "gps", 2.0))],
            smoke=True,
        )
        print("batch:", out)
        print("dr:", fn("dr").remote(("dr", ("c2", 2, VAL0)), smoke=True))
        print(f"smoke: {(time.time() - t0) / 60:.1f} min")
    elif a.command == "train":
        for v in a.args or VARIANTS:
            record(f"train:{v}", fn("train").spawn(v, hours=a.hours))
    elif a.command == "stage":
        name = a.args[0]
        chosen = None
        if name == "devtest":
            chosen = json.loads((ROOT / "reports" / "phase5_v2" / "selected.json").read_text())
        record(f"stage:{name}", fn("stage").spawn(name, chosen))
    elif a.command == "status":
        status()
    else:
        dst = ROOT / "runs" / "phase5_v2"
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["modal", "volume", "get", "--force", "lase-runs", "/", str(dst)], check=True
        )


if __name__ == "__main__":
    main()
