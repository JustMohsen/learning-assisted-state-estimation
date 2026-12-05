"""Phase 4 beta: method B with objective v2 on chronological day streams.

Plan: plans/PHASE_4_BETA.md (decision D8 in plans/PHASE_4_TRAINING.md).

- **Learned:** 10 anchored deviations (``TERMS``), value = anchor * exp(delta), delta = 0 is
  baseline A. The process-noise terms act through ``HeadOutputs.process_var_mult``, the
  measurement terms through the existing variance multipliers (multiplier exp(2 delta)).
- **Streams:** each training day is one stream. A chunk continues from where the previous
  chunk of that day ended (state, covariance and loop bookkeeping carried, gradients cut at
  the boundary), so the covariance is B's own. The first ``lead_in_s`` of a chunk carry the
  gradient without loss; every ``outage_every``-th chunk withholds GPS over the whole chunk.
- **Loss per chunk:** mean over loss-window samples of the Huber task loss (as the pilot) plus
  ``nll_weight`` times the error NLL 0.5 e' S^-1 e + 0.5 log det S, e = (north, east, v_n, v_e,
  heading) against the dense reference, S the filter's own output covariance. Above
  ``nll_robust_d2`` the Mahalanobis term grows linearly in d (robust to rare large errors).
- **Evaluation:** :func:`filter_overrides` writes B into configuration overrides
  (``noise.process_var_mult`` and the measurement sigmas), so every Phase 3 tool runs B.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lase.evaluation.outages import withhold_gps
from lase.filter.learned import N_PROCESS_NOISE, PROCESS_NOISE_TERMS, HeadOutputs
from lase.filter.params import FilterConfig
from lase.parameters import Parameters
from lase.training.loop import SegmentResult, Snapshot, _detach_state, run_segment
from lase.training.pilot import (
    Session,
    _gnss_sigma,
    huber,
    learned_overrides,
    load_session,
    session_start,
)

D = torch.float64

TERMS: tuple[str, ...] = (
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "acc_bias_rw",
    "grade_rw",
    "wheel_sigma",
    "lateral_sigma",
    "gnss_sigma",
)
PROCESS_TERMS = TERMS[:7]  # columns of PROCESS_NOISE_TERMS with the same names
ACC_TERMS = ("acc_x", "acc_y", "acc_z")
_COL = {k: PROCESS_NOISE_TERMS.index(k) for k in PROCESS_TERMS}
_I = {k: i for i, k in enumerate(TERMS)}


def anchor_sigmas(p: Parameters) -> Tensor:
    """Prior widths (log units) of the deltas, in the order of ``TERMS``."""
    b = p.training.beta
    return torch.tensor(
        [b.anchor_sigma_acc if k in ACC_TERMS else b.anchor_sigma for k in TERMS], dtype=D
    )


def anchors(cfg: FilterConfig) -> dict[str, float]:
    """Baseline-A values (sigma or noise density) the deltas are relative to."""
    n = cfg.noise
    return {
        **dict.fromkeys(ACC_TERMS, n.acc_noise_density),
        "gyr_x": n.gyr_noise_density,
        "gyr_y": n.gyr_noise_density,
        "acc_bias_rw": n.acc_bias_rw,
        "grade_rw": cfg.nonholonomic.grade_rw_per_sqrt_m,
        "wheel_sigma": cfg.wheel.sigma_mps,
        "lateral_sigma": cfg.nonholonomic.sigma_lateral_mps,
        "gnss_sigma": _gnss_sigma(cfg),
    }


def head(delta: Tensor) -> HeadOutputs:
    """Constant head outputs for ``delta`` (10,), differentiable."""
    m = torch.exp(2.0 * delta)
    one = torch.ones((), dtype=D)
    col = {c: m[_I[k]] for k, c in _COL.items()}
    pv = torch.stack([col.get(c, one) for c in range(N_PROCESS_NOISE)]).reshape(1, -1)
    return HeadOutputs(
        bias_drift=torch.zeros(1, 6, dtype=D),
        wheel_residual=torch.zeros(1, 1, dtype=D),
        wheel_var_mult=m[_I["wheel_sigma"]].reshape(1, 1),
        gnss_var_mult=m[_I["gnss_sigma"]].expand(2).reshape(1, 2),
        nhc_var_mult=m[_I["lateral_sigma"]].reshape(1, 1),
        process_var_mult=pv,
    )


def filter_overrides(cfg: FilterConfig, delta: Sequence[float]) -> dict[str, Any]:
    """``filter`` overrides that run like ``cfg`` with ``head(delta)``."""
    d = [float(x) for x in delta]
    out: dict[str, Any] = learned_overrides(
        cfg, [d[_I["gnss_sigma"]], d[_I["wheel_sigma"]], d[_I["lateral_sigma"]]]
    )
    pv = [1.0] * N_PROCESS_NOISE
    for k, c in _COL.items():
        pv[c] = math.exp(2.0 * d[_I[k]])
    out["noise"] = {"process_var_mult": pv}
    return out


def chunk_loss(
    sess: Session, res: SegmentResult, p: Parameters
) -> tuple[Tensor, int, dict[str, float]]:
    """Mean of task loss + nll_weight * error NLL over the segment's outputs."""
    lp, b = p.training.loss, p.training.beta
    zero = torch.zeros((), dtype=D)
    if not res.out_t_us:
        return zero, 0, {}
    tq = np.asarray(res.out_t_us, dtype=np.int64)
    p_ref, rpy_ref = sess.ref.pose_at(tq)
    v_ref, v_ok = sess.ref.velocity_w(
        tq, int(p.data.velocity_half_window_s * 1e6), p.data.max_reference_speed_mps
    )
    ok = np.isfinite(p_ref).all(1) & np.isfinite(rpy_ref[:, 2]) & v_ok
    if not ok.any():
        return zero, 0, {}
    k = torch.as_tensor(np.flatnonzero(ok))
    ep = torch.stack(res.out_p)[k] - torch.as_tensor(p_ref[ok, :2], dtype=D)
    dy = torch.stack(res.out_yaw)[k] - torch.as_tensor(rpy_ref[ok, 2], dtype=D)
    eh = torch.atan2(torch.sin(dy), torch.cos(dy))
    ev = torch.stack(res.out_v)[k] - torch.as_tensor(v_ref[ok, :2], dtype=D)
    hd = lp.huber_delta
    task = (
        lp.pos_weight * huber(ep / lp.pos_scale_m, hd).sum(1)
        + lp.heading_weight * huber(eh / lp.heading_scale_rad, hd)
        + lp.vel_weight * huber(ev / lp.vel_scale_mps, hd).sum(1)
    )
    e = torch.cat([ep, ev, eh[:, None]], dim=1)  # order of the output covariance
    S = torch.stack(res.out_cov)[k]
    L = torch.linalg.cholesky(S)
    z = torch.linalg.solve_triangular(L, e[..., None], upper=False)[..., 0]
    d2 = (z**2).sum(1)
    c = b.nll_robust_d2
    rho = torch.where(d2 <= c, d2, 2.0 * torch.sqrt(c * d2) - c)
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(1)
    nll = 0.5 * rho + 0.5 * logdet
    loss = (task + b.nll_weight * nll).mean()
    parts = {
        "task": float(task.mean().detach()),
        "nll": float(nll.mean().detach()),
        "d2": float(d2.mean().detach()),  # 5-dof NEES of the outputs (ideal 5)
        "pos_err_m": float(torch.linalg.vector_norm(ep.detach(), dim=1).mean()),
    }
    return loss, int(ok.sum()), parts


def warm_session(args: tuple[dt.date, Parameters]) -> str:
    """Worker: load (and cache) one session; loading is the memory peak, so it is staggered."""
    date, p = args
    torch.set_num_threads(1)
    load_session(date, p)
    return date.isoformat()


def stream_chunk(
    args: tuple[dt.date, Snapshot | None, int, list[float], Parameters],
) -> dict[str, Any]:
    """Worker: one chunk of a day stream. Returns loss, gradient and the snapshot to continue."""
    date, snap, k, delta_list, p = args
    t_start = time.time()
    torch.set_num_threads(1)
    sess = load_session(date, p)
    b = p.training.beta
    chunk_us, lead_us = round(b.chunk_s * 1e6), round(b.lead_in_s * 1e6)
    restart = snap is None or snap.t_us + chunk_us > int(sess.streams.imu.t_us[-1]) - 1_000_000
    if restart:
        snap, k = session_start(sess), 0
    assert snap is not None
    t0 = snap.t_us
    t_loss, t_end = t0 + lead_us, t0 + chunk_us
    outage = k % b.outage_every == b.outage_every - 1
    streams = withhold_gps(sess.streams, [(t0, t_end)]) if outage else sess.streams
    delta = torch.tensor(delta_list, dtype=D, requires_grad=True)
    h = head(delta)
    res = run_segment(
        streams,
        sess.cfg,
        sess.params,
        snap,
        t_end,
        lambda t, s: h,
        t_grad_us=t0,
        t_out_us=t_loss,
        with_cov=True,
    )
    loss, n, parts = chunk_loss(sess, res, p)
    grad = np.zeros(len(TERMS))
    if n and loss.requires_grad:
        loss.backward()  # type: ignore[no-untyped-call]
        if delta.grad is not None:
            grad = delta.grad.numpy().copy()
    assert res.t_last_us is not None
    assert res.book is not None
    nxt = Snapshot(res.t_last_us, _detach_state(res.state), res.P.detach().clone(), res.book)
    return {
        "date": date.isoformat(),
        "loss": float(loss.detach()),
        "grad": grad,
        "n": n,
        "outage": outage,
        "restart": restart,
        "t0_s": (t0 - int(sess.streams.imu.t_us[0])) * 1e-6,
        "wall_s": time.time() - t_start,
        "next": nxt,
        "k_next": k + 1,
        **parts,
    }


__all__ = [
    "ACC_TERMS",
    "TERMS",
    "anchor_sigmas",
    "anchors",
    "chunk_loss",
    "filter_overrides",
    "head",
    "stream_chunk",
    "warm_session",
]
