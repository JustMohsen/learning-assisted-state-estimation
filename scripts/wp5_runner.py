"""WP5 batch runner: one search batch at a time, with a decision window between batches.

    caffeinate -is uv run python scripts/wp5_runner.py [--workers 5] [--grace-min 10]
        [--priority background|normal] [--out DIR]

Loop (user request, 3 December 2026):
1. wait for the batch in progress (``logs/current.pid``) to finish;
2. log ``batch NN finished`` in ``logs/runner.log``; ``logs/status.txt`` says what happens next;
3. wait up to ``--grace-min`` minutes for a decision in ``logs/control.txt`` (one line, read
   and removed at the batch boundary, so a decision written mid-batch applies at the next
   boundary):
   - ``continue``: start the next batch now;
   - ``workers N``: change the number of workers, start now;
   - ``priority normal`` / ``priority background``: change the priority, start now;
   - ``pause``: wait until another decision arrives;
   - ``stop``: exit (relaunch the runner to resume; nothing is lost);
   no decision in time: start the next batch with the same settings;
4. run ``scripts/wp5_search.py --max-batches 1`` (one new batch; cached runs replay), log to
   ``logs/batch_NN.log``; stop when the search reports ``done`` or the driver fails.

``background`` priority runs the driver under ``taskpolicy -b nice -n 10``, which leaves the
performance cores to interactive use.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from lase.utils.paths import repo_root

DRIVER = [sys.executable, str(repo_root() / "scripts" / "wp5_search.py")]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Runner:
    def __init__(
        self,
        out: Path,
        workers: int,
        grace_s: float,
        priority: str,
        driver: list[str],
        poll_s: float = 10.0,
    ) -> None:
        self.out, self.logs = out, out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.workers, self.grace_s, self.priority = workers, grace_s, priority
        self.driver, self.poll_s = driver, poll_s

    # ---------------------------------------------------------------- files

    def log(self, msg: str) -> None:
        line = f"{_now()} {msg}"
        print(line, flush=True)
        with (self.logs / "runner.log").open("a") as f:
            f.write(line + "\n")

    def status(self, msg: str) -> None:
        (self.logs / "status.txt").write_text(f"{_now()} {msg}\n")

    def take_control(self) -> str | None:
        f = self.logs / "control.txt"
        if not f.exists():
            return None
        cmd = f.read_text().strip().lower()
        f.unlink()
        return cmd or None

    def next_batch_number(self) -> int:
        return len(list(self.logs.glob("batch_*.log"))) + 1

    # ---------------------------------------------------------------- loop

    def wait_for_running(self) -> None:
        pid_file = self.logs / "current.pid"
        if not pid_file.exists():
            return
        pid = int(pid_file.read_text().split()[0])
        if _alive(pid):
            self.status(f"waiting for the batch in progress (pid {pid})")
            self.log(f"waiting for the batch in progress (pid {pid})")
            while _alive(pid):
                time.sleep(self.poll_s)

    def apply(self, cmd: str) -> str:
        """Apply one decision; returns 'go', 'pause' or 'stop'."""
        words = cmd.split()
        if words[0] == "continue":
            return "go"
        if words[0] == "workers" and len(words) == 2 and words[1].isdigit() and int(words[1]) > 0:
            self.workers = int(words[1])
            self.log(f"decision: workers {self.workers}")
            return "go"
        if words[0] == "priority" and len(words) == 2 and words[1] in ("normal", "background"):
            self.priority = words[1]
            self.log(f"decision: priority {self.priority}")
            return "go"
        if words[0] in ("pause", "stop"):
            return words[0]
        self.log(f"ignored unknown decision {cmd!r}")
        return "wait"

    def decide(self, finished: int) -> bool:
        """Decision window after batch ``finished``; False means stop."""
        deadline = time.time() + self.grace_s
        paused = False
        while True:
            cmd = self.take_control()
            if cmd is not None:
                self.log(f"decision after batch {finished:02d}: {cmd}")
                what = self.apply(cmd)
                if what == "go":
                    return True
                if what == "stop":
                    self.status("stopped by decision; relaunch the runner to resume")
                    return False
                if what == "pause":
                    paused = True
                    self.status(f"paused after batch {finished:02d}; waiting for a decision")
            if not paused and time.time() >= deadline:
                self.log(f"no decision within {self.grace_s / 60:g} min: continue")
                return True
            time.sleep(self.poll_s)

    def run_batch(self, n: int) -> str:
        """Run one driver launch; returns 'paused', 'done' or 'failed'."""
        log_file = self.logs / f"batch_{n:02d}.log"
        prefix = ["taskpolicy", "-b", "nice", "-n", "10"] if self.priority == "background" else []
        cmd = [
            *prefix,
            *self.driver,
            "--out",
            str(self.out),
            "--workers",
            str(self.workers),
            "--max-batches",
            "1",
        ]
        self.log(f"batch {n:02d} started: workers {self.workers}, priority {self.priority}")
        self.status(f"batch {n:02d} running (workers {self.workers}, priority {self.priority})")
        with log_file.open("w") as f:
            f.write(f"# {_now()} {shlex.join(cmd)}\n")
            f.flush()
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=repo_root())
            (self.logs / "current.pid").write_text(f"{p.pid}\n")
            rc = p.wait()
        text = log_file.read_text()
        if rc != 0:
            return "failed"
        return "paused" if "paused after" in text else "done"

    def loop(self) -> int:
        self.log(
            f"runner started (pid {os.getpid()}): workers {self.workers}, "
            f"priority {self.priority}, grace {self.grace_s / 60:g} min"
        )
        self.wait_for_running()
        n = self.next_batch_number()
        if n > 1:  # a batch finished before the runner took over
            self.log(f"batch {n - 1:02d} finished")
            self.status(
                f"batch {n - 1:02d} finished; waiting up to {self.grace_s / 60:g} min "
                "for a decision"
            )
            if not self.decide(n - 1):
                return 0
        while True:
            result = self.run_batch(n)
            if result == "failed":
                self.log(f"batch {n:02d} FAILED; see logs/batch_{n:02d}.log; runner stops")
                self.status(f"batch {n:02d} failed; runner stopped")
                return 1
            if result == "done":
                self.log(f"batch {n:02d} finished; the search is done")
                self.status("search finished")
                return 0
            self.log(f"batch {n:02d} finished")
            self.status(
                f"batch {n:02d} finished; waiting up to {self.grace_s / 60:g} min for a decision"
            )
            if not self.decide(n):
                return 0
            n += 1


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "phase3_baseline" / "wp5"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--grace-min", type=float, default=10.0)
    ap.add_argument("--priority", choices=("background", "normal"), default="background")
    ap.add_argument("--driver", default=None, help="driver command (tests only)")
    ap.add_argument("--poll-s", type=float, default=10.0)
    a = ap.parse_args()
    driver = shlex.split(a.driver) if a.driver else DRIVER
    r = Runner(Path(a.out), a.workers, a.grace_min * 60, a.priority, driver, a.poll_s)
    return r.loop()


if __name__ == "__main__":
    raise SystemExit(main())
