"""Phase 5 v2 on Modal (plans/PHASE_5_V2.md): CPU containers, data and runs on volumes.

Deploy after any code change, then drive it with cloud/ctl.py:

    modal deploy cloud/modal_app.py
    uvx --from modal==1.7.0 python cloud/ctl.py fetch|smoke|train|stage|status|pull

- ``lase-nclt`` (mounted at /data): NCLT, the 22 training-phase days only (``--split train``),
  fetched from the NCLT bucket with the repository's checksums. Test and official validation
  days never reach the cloud.
- ``lase-runs`` (mounted at <repo>/runs/phase5_v2): models, logs and evaluation outputs; pulled
  to the same path locally, so overrides and model paths agree.

A GPU does not help: the filter is a CPU-only Python loop of small float64 operations with
data-dependent decisions at every update.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

APP = "lase-p5v2"
REPO = "/root/repo"
RUNS_MOUNT = f"{REPO}/runs/phase5_v2"
ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path(REPO)
B_OVERRIDE = "reports/phase4_beta/finalists/beta-b/override.yaml"

app = modal.App(APP)
nclt = modal.Volume.from_name("lase-nclt", create_if_missing=True)
runs = modal.Volume.from_name("lase-runs", create_if_missing=True)
VOLS = {"/data": nclt, RUNS_MOUNT: runs}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements(str(ROOT / "cloud" / "requirements.txt"))
    .env(
        {
            "PYTHONPATH": f"{REPO}/src:{REPO}/scripts",
            "LASE_DATA_DIR": "/data",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
        }
    )
    .add_local_dir(
        str(ROOT / "src"),
        f"{REPO}/src",
        ignore=["**/__pycache__/**", "**/context_net.py"],
    )
    .add_local_dir(str(ROOT / "scripts"), f"{REPO}/scripts", ignore=["**/__pycache__/**"])
    .add_local_dir(str(ROOT / "configs"), f"{REPO}/configs")
    .add_local_file(str(ROOT / "pyproject.toml"), f"{REPO}/pyproject.toml")
    .add_local_file(str(ROOT / B_OVERRIDE), f"{REPO}/{B_OVERRIDE}")
)


@app.function(image=image, volumes=VOLS, cpu=4.0, memory=8192, timeout=2 * 3600)
def fetch() -> str:
    """Download, verify and extract the 22 training-phase days into ``lase-nclt``."""
    subprocess.run(
        [sys.executable, f"{REPO}/scripts/download_nclt.py", "--split", "train"],
        check=True,
        cwd=REPO,
    )
    nclt.commit()
    ex = Path("/data/nclt/extracted")
    return f"{len(list(ex.iterdir()))} sessions extracted" if ex.exists() else "nothing extracted"


@app.function(image=image, volumes=VOLS, cpu=16.0, memory=57344, timeout=6 * 3600)
def train(
    variant: str,
    hours: float | None = None,
    max_steps: int | None = None,
    n_days: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train one variant (14 day streams, one process each); commits at every checkpoint."""
    import phase5_v2 as m

    if smoke:
        m.RUNS = Path(RUNS_MOUNT) / "_smoke"
    runs.reload()
    return m.train(
        variant,
        m.c_params(),
        hours=hours,
        n_days=n_days,
        max_steps=max_steps,
        on_checkpoint=runs.commit,
    )


@app.function(image=image, volumes=VOLS, cpu=8.0, memory=16384, timeout=4 * 3600)
def batch(jobs: list[tuple[str, tuple[Any, ...]]], smoke: bool = False) -> list[str]:
    """Run up to 8 replay/score jobs in parallel in one container."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    import phase5_v2 as m

    if smoke:
        m.RUNS = Path(RUNS_MOUNT) / "_smoke"  # forked workers inherit it
    runs.reload()
    out = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("fork")) as ex:
        futs = {ex.submit(m.run_job, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                out.append(f.result())
            except Exception as exc:  # report and keep the others
                out.append(f"FAILED {futs[f]}: {exc!r}")
            runs.commit()
    return out


@app.function(image=image, volumes=VOLS, cpu=4.0, memory=8192, timeout=2 * 3600)
def dr(job: tuple[str, tuple[Any, ...]], smoke: bool = False) -> str:
    """One no-GPS band job (its own 4-process pool: one per reference start)."""
    import phase5_v2 as m

    if smoke:
        m.RUNS = Path(RUNS_MOUNT) / "_smoke"
    runs.reload()
    try:
        out = m.run_job(*job)
    except Exception as exc:
        out = f"FAILED {job}: {exc!r}"
    runs.commit()
    return out


@app.function(image=image, volumes=VOLS, cpu=1.0, memory=4096, timeout=8 * 3600)
def stage(name: str, chosen: dict[str, int] | None = None) -> dict[str, Any]:
    """Plan a stage's jobs from the volume and fan them out (``select`` or ``devtest``)."""
    import json
    import time

    import phase5_v2 as m

    runs.reload()
    jobs = m.cloud_jobs(name, m.c_params(), chosen)
    drs = [j for j in jobs if j[0] == "dr"]
    rest = [j for j in jobs if j[0] != "dr"]
    rest.sort(key=lambda j: j[0] != "score")  # long scoring jobs first
    chunks = [rest[i : i + 8] for i in range(0, len(rest), 8)]
    print(f"stage {name}: {len(rest)} jobs in {len(chunks)} batches, {len(drs)} band jobs")
    t0 = time.time()
    results: list[str] = []
    calls = [dr.spawn(j) for j in drs]
    for r in batch.map(chunks, return_exceptions=True):
        results += [str(x) for x in r] if isinstance(r, list) else [f"FAILED batch: {r!r}"]
    results += [str(c.get()) for c in calls]
    failed = [r for r in results if r.startswith("FAILED")]
    summary = {
        "stage": name,
        "jobs": len(jobs),
        "failed": failed,
        "minutes": round((time.time() - t0) / 60, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    runs.reload()
    Path(RUNS_MOUNT, f"stage_{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.commit()
    return summary
