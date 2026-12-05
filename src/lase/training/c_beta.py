"""Phase 5 beta: training method C on B's day streams (plans/PHASE_5_BETA.md).

C is the GRU of :mod:`lase.learning.cnet` on top of the frozen Phase 4 beta B: the session
configuration is B's (its overrides applied), and C's per-step multipliers act on top. Training
is B's exactly (chronological day streams with carried state, outage chunks, objective v2 through
:func:`lase.training.beta.chunk_loss`), so C vs B isolates the value of context. One addition:
an output penalty ``weight * sum_k mean_t (u_k / (2 sigma))^2`` on the log variance multipliers,
B's anchor penalty in per-step form (sigma in log-sigma units, as B's anchor widths).
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Any

import numpy as np
import torch

from lase.evaluation.outages import withhold_gps
from lase.learning.cnet import TERMS, CNet, CSpec, chunk_outputs, heads_fn, make_net
from lase.parameters import Parameters
from lase.training.beta import chunk_loss
from lase.training.loop import Snapshot, _detach_state, run_segment
from lase.training.pilot import load_session, session_start


def spec_from(p: Parameters) -> CSpec:
    c, b = p.training.c_beta, p.training.beta
    return CSpec(
        hidden=c.hidden,
        bound=c.mult_bound,
        grid_hz=c.grid_hz,
        warmup_s=c.gru_warmup_s,
        block_s=b.chunk_s,
    )


def net_from_state(p: Parameters, state: dict[str, np.ndarray]) -> CNet:
    net = make_net(spec_from(p), p.training.c_beta.seed)
    net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return net


def stream_chunk_c(
    args: tuple[dt.date, Snapshot | None, int, dict[str, np.ndarray], Parameters],
) -> dict[str, Any]:
    """Worker: one chunk of a day stream with C. Returns loss, parameter gradients, output
    statistics and the snapshot to continue from."""
    date, snap, k, state, p = args
    t_start = time.time()
    torch.set_num_threads(1)
    sess = load_session(date, p)  # p carries B's overrides: the session configuration is B
    b, c = p.training.beta, p.training.c_beta
    chunk_us, lead_us = round(b.chunk_s * 1e6), round(b.lead_in_s * 1e6)
    restart = snap is None or snap.t_us + chunk_us > int(sess.streams.imu.t_us[-1]) - 1_000_000
    if restart:
        snap, k = session_start(sess), 0
    assert snap is not None
    t0 = snap.t_us
    t_loss, t_end = t0 + lead_us, t0 + chunk_us
    outage = k % b.outage_every == b.outage_every - 1
    streams = withhold_gps(sess.streams, [(t0, t_end)]) if outage else sess.streams
    net = net_from_state(p, state)
    u, tg = chunk_outputs(net, streams, t0, t_end)
    res = run_segment(
        streams,
        sess.cfg,
        sess.params,
        snap,
        t_end,
        heads_fn(u, tg),
        t_grad_us=t0,
        t_out_us=t_loss,
        with_cov=True,
    )
    loss, n, parts = chunk_loss(sess, res, p)
    pen = c.output_penalty_weight * ((u / (2.0 * c.output_sigma)) ** 2).sum(1).mean()
    grads = {name: np.zeros(tuple(v.shape), dtype=np.float32) for name, v in state.items()}
    if n:
        (loss + pen).backward()  # type: ignore[no-untyped-call]
        for name, prm in net.named_parameters():
            if prm.grad is not None:
                grads[name] = prm.grad.numpy().copy()
    assert res.t_last_us is not None
    assert res.book is not None
    nxt = Snapshot(res.t_last_us, _detach_state(res.state), res.P.detach().clone(), res.book)
    ud = u.detach().numpy()
    return {
        "date": date.isoformat(),
        "loss": float(loss.detach()),
        "penalty": float(pen.detach()),
        "grads": grads,
        "n": n,
        "outage": outage,
        "restart": restart,
        "t0_s": (t0 - int(sess.streams.imu.t_us[0])) * 1e-6,
        "wall_s": time.time() - t_start,
        "next": nxt,
        "k_next": k + 1,
        **{f"u_mean_{t}": float(ud[:, i].mean()) for i, t in enumerate(TERMS)},
        **{f"u_std_{t}": float(ud[:, i].std()) for i, t in enumerate(TERMS)},
        **parts,
    }


__all__ = ["net_from_state", "spec_from", "stream_chunk_c"]
