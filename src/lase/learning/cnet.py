"""Method C (Phase 5 beta): a causal GRU that modulates the noise terms per step.

Plan: plans/PHASE_5_BETA.md.

- **Outputs** (``TERMS``): log variance multipliers u for GPS, wheel, the lateral constraint and
  the accelerometer noise in body x and y, each ``tanh(z) * log(bound)``, so the multiplier
  ``exp(u)`` lies in ``[1/bound, bound]``. The head starts at zero: an untrained network leaves
  the filter exactly as configured (C = B).
- **Features:** the Phase 5 pilot's 16 causal, sensor-only features
  (:func:`lase.training.pilot_c.features`) on a regular grid, from the streams the filter sees
  (GPS withheld where the filter has none).
- **Hidden state:** every block of ``block_s`` gets its GRU state by running over the preceding
  ``warmup_s``. Training chunks and evaluation blocks are built the same way, so the network never
  meets sequences longer than it was trained on.
- **Evaluation:** ``filter.learned_model`` names a model saved by :func:`save_model`;
  :func:`session_learned_fn` turns it into the per-event outputs ``run_session`` passes to the
  filter.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lase.data.events import SensorId
from lase.data.session import SensorStreams
from lase.filter.learned import N_PROCESS_NOISE, PROCESS_NOISE_TERMS, HeadOutputs
from lase.filter.runner import LearnedFn
from lase.training.pilot_c import N_FEATURES, features, grid
from lase.utils.paths import repo_root

D = torch.float64
TERMS: tuple[str, ...] = ("gnss", "wheel", "lateral", "acc_x", "acc_y")
_PV_COL = {"acc_x": PROCESS_NOISE_TERMS.index("acc_x"), "acc_y": PROCESS_NOISE_TERMS.index("acc_y")}


@dataclass(frozen=True)
class CSpec:
    """Architecture and timing of a C model (saved with its weights)."""

    hidden: int = 32
    bound: float = 4.0
    grid_hz: float = 10.0
    warmup_s: float = 30.0
    block_s: float = 40.0
    layers: int = 1  # GRU layers (Phase 5 v2)
    kind: str = "gru"  # "gru" | "const" (5 learned constants, no inputs: the v2 control)


class CNet(nn.Module):
    """GRU over the feature grid and a linear head -> log variance multipliers (T, len(TERMS)).

    ``kind="const"``: the same output form from 5 learned constants (no inputs), so a constant
    model is trained and evaluated through exactly the same code as the GRU."""

    def __init__(self, spec: CSpec) -> None:
        super().__init__()
        self.spec = spec
        f32 = torch.float32  # explicit: independent of torch's default dtype
        self.log_bound = math.log(spec.bound)
        if spec.kind == "const":
            self.bias = nn.Parameter(torch.zeros(len(TERMS), dtype=f32))
            return
        if spec.kind != "gru":
            raise ValueError(f"unknown C kind {spec.kind!r}")
        self.gru = nn.GRU(
            N_FEATURES, spec.hidden, num_layers=spec.layers, batch_first=True, dtype=f32
        )
        self.head = nn.Linear(spec.hidden, len(TERMS), dtype=f32)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """x (T, N_FEATURES) float32 -> u (T, len(TERMS)) float64."""
        if self.spec.kind == "const":
            return (torch.tanh(self.bias) * self.log_bound).expand(x.shape[0], -1).to(D)
        y, _ = self.gru(x[None])
        return (torch.tanh(self.head(y[0])) * self.log_bound).to(D)


def make_net(spec: CSpec, seed: int = 0) -> CNet:
    torch.manual_seed(seed)
    return CNet(spec)


def save_model(path: Path, net: CNet, meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"spec": asdict(net.spec), "state": net.state_dict(), "meta": meta or {}, "terms": TERMS},
        path,
    )


def load_model(path: str | Path) -> CNet:
    p = Path(path)
    if not p.is_absolute():
        p = repo_root() / p
    blob = torch.load(p, map_location="cpu", weights_only=True)
    if tuple(blob["terms"]) != TERMS:
        raise ValueError(f"{p}: model terms {blob['terms']} differ from {TERMS}")
    net = CNet(CSpec(**blob["spec"]))
    net.load_state_dict(blob["state"])
    net.eval()
    return net


def heads_fn(u: Tensor, tg: np.ndarray) -> LearnedFn:
    """Per-event head outputs from grid outputs ``u`` (T, K) at times ``tg``: the latest grid
    output at or before the event time (differentiable in ``u``)."""
    m = torch.exp(u)
    one = torch.ones(len(tg), dtype=D)
    cols = [one] * N_PROCESS_NOISE
    for k, c in _PV_COL.items():
        cols[c] = m[:, TERMS.index(k)]
    pv = torch.stack(cols, dim=1)
    i_g, i_w, i_l = TERMS.index("gnss"), TERMS.index("wheel"), TERMS.index("lateral")
    tl = tg.tolist()
    cache: dict[int, HeadOutputs] = {}
    z6, z1 = torch.zeros(1, 6, dtype=D), torch.zeros(1, 1, dtype=D)

    def fn(t: int, k: SensorId) -> HeadOutputs:
        j = max(bisect.bisect_right(tl, t) - 1, 0)
        h = cache.get(j)
        if h is None:
            mj = m[j]
            h = HeadOutputs(
                bias_drift=z6,
                wheel_residual=z1,
                wheel_var_mult=mj[i_w].reshape(1, 1),
                gnss_var_mult=mj[i_g].expand(2).reshape(1, 2),
                nhc_var_mult=mj[i_l].reshape(1, 1),
                process_var_mult=pv[j : j + 1],
            )
            cache[j] = h
        return h

    return fn


def chunk_outputs(
    net: CNet, streams: SensorStreams, t0_us: int, t1_us: int
) -> tuple[Tensor, np.ndarray]:
    """Grid outputs for one chunk [t0, t1]: the GRU runs from ``t0 - warmup`` (training form).
    Returns ``(u, tg)`` for the grid points at or after ``t0``."""
    s = net.spec
    tg = grid(t0_us - round(s.warmup_s * 1e6), t1_us, s.grid_hz)
    u = net(torch.as_tensor(features(streams, tg), dtype=torch.float32))
    keep = tg >= t0_us
    first = int(np.argmax(keep)) if keep.any() else len(tg)
    return u[first:], tg[first:]


def session_outputs(
    net: CNet, streams: SensorStreams, t_first_us: int, t_end_us: int
) -> tuple[np.ndarray, np.ndarray]:
    """Grid outputs over a whole run, block by block as in training (no gradient)."""
    s = net.spec
    step = round(1e6 / s.grid_hz)
    w = round(s.warmup_s * s.grid_hz)
    tg_all = np.arange(t_first_us - w * step, t_end_us + step, step, dtype=np.int64)
    with torch.no_grad():
        x = torch.as_tensor(features(streams, tg_all), dtype=torch.float32)
        blk = round(s.block_s * s.grid_hz)
        out = []
        for i0 in range(w, len(tg_all), blk):
            i1 = min(i0 + blk, len(tg_all))
            out.append(net(x[i0 - w : i1])[w:].numpy())
    return np.concatenate(out), tg_all[w:]


def session_learned_fn(
    net: CNet, streams: SensorStreams, t_first_us: int, t_end_us: int
) -> LearnedFn:
    """``LearnedFn`` for a whole run from ``t_first_us`` (the filter start)."""
    u, tg = session_outputs(net, streams, t_first_us, t_end_us)
    return heads_fn(torch.as_tensor(u, dtype=D), tg)


def learned_fn_for(
    cfg: Any, streams: SensorStreams, no_gps: bool, t_first_us: int, t_end_us: int
) -> LearnedFn | None:
    """The run's ``LearnedFn`` from ``cfg.learned_model`` (None without a model). ``streams`` are
    those the filter sees; with ``no_gps`` (GPS updates disabled) the features see no GPS
    either."""
    if cfg.learned_model is None:
        return None
    from lase.evaluation.outages import withhold_gps

    seen = withhold_gps(streams, [(int(streams.imu.t_us[0]), t_end_us + 1)]) if no_gps else streams
    return session_learned_fn(_cached_model(str(cfg.learned_model)), seen, t_first_us, t_end_us)


_MODELS: dict[str, CNet] = {}


def _cached_model(path: str) -> CNet:
    if path not in _MODELS:
        _MODELS[path] = load_model(path)
    return _MODELS[path]


__all__ = [
    "TERMS",
    "CNet",
    "CSpec",
    "chunk_outputs",
    "heads_fn",
    "learned_fn_for",
    "load_model",
    "make_net",
    "save_model",
    "session_learned_fn",
    "session_outputs",
]
