"""Phase 5 beta (method C): neutral start, training/evaluation agreement, gradient, saved model."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from lase.filter.learned import HeadOutputs
from lase.filter.params import FilterParams
from lase.filter.runner import initial_condition_from_reference, initial_state
from lase.learning.cnet import (
    TERMS,
    CSpec,
    chunk_outputs,
    heads_fn,
    learned_fn_for,
    make_net,
    save_model,
    session_learned_fn,
    session_outputs,
)
from lase.parameters import Parameters, load_parameters
from lase.training.beta import chunk_loss
from lase.training.loop import LoopBook, Snapshot, run_segment
from lase.training.pilot import Session
from tests.unit.test_runner import _clean_streams
from tests.unit.test_sim_sensors import T0

D = torch.float64
FIELDS = ("p_w", "v_w", "q_wb", "b_acc", "b_gyr", "b_fog", "grade")
SPEC = CSpec(hidden=8, bound=4.0, grid_hz=10.0, warmup_s=5.0, block_s=10.0)


@pytest.fixture(scope="module")
def sim():  # type: ignore[no-untyped-def]
    streams, ref, cal = _clean_streams(1.0)
    cfg = load_parameters().filter
    params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
    ic = initial_condition_from_reference(ref, T0 + 20_000_000)
    st, P = initial_state(ic, streams, params, cfg)
    return streams, ref, cfg, params, Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))


def _trained_net(seed: int = 1):  # type: ignore[no-untyped-def]
    net = make_net(SPEC, seed)
    with torch.no_grad():
        nn.init.normal_(net.head.weight, std=0.5)
        nn.init.normal_(net.head.bias, std=0.3)
    return net


def _neutral(t: int, k: object) -> HeadOutputs:
    return HeadOutputs.neutral(1)


def test_untrained_c_runs_like_the_configured_filter(sim) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, cfg, params, start = sim
    t_end = T0 + 50_000_000
    fn = session_learned_fn(make_net(SPEC), streams, start.t_us, t_end)
    c = run_segment(streams, cfg, params, start, t_end, fn)
    base = run_segment(streams, cfg, params, start, t_end, _neutral)
    for k in FIELDS:
        torch.testing.assert_close(getattr(c.state, k), getattr(base.state, k), rtol=0, atol=1e-9)
    torch.testing.assert_close(c.P, base.P, rtol=1e-9, atol=1e-15)


def test_evaluation_blocks_match_training_chunks(sim) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, _cfg, _params, start = sim
    net = _trained_net()
    blk_us = round(SPEC.block_s * 1e6)
    u_ev, tg_ev = session_outputs(net, streams, start.t_us, start.t_us + 3 * blk_us)
    for b in range(3):
        t_b = start.t_us + b * blk_us
        with torch.no_grad():
            u_tr, tg_tr = chunk_outputs(net, streams, t_b, t_b + blk_us)
        n = round(SPEC.block_s * SPEC.grid_hz)
        i0 = int((tg_ev == t_b).nonzero()[0][0])
        assert (tg_ev[i0 : i0 + n] == tg_tr[:n]).all()
        torch.testing.assert_close(
            torch.as_tensor(u_ev[i0 : i0 + n]), u_tr[:n], rtol=1e-6, atol=1e-6
        )


def test_c_gradient_matches_finite_differences(sim) -> None:  # type: ignore[no-untyped-def]
    streams, ref, cfg, params, start = sim
    p = Parameters()
    sess = Session(streams.date, streams, ref, cfg, params)
    t_loss, t_end = T0 + 26_000_000, T0 + 32_000_000
    net = _trained_net(2)

    def loss() -> torch.Tensor:
        u, tg = chunk_outputs(net, streams, start.t_us, t_end)
        res = run_segment(
            streams,
            cfg,
            params,
            start,
            t_end,
            heads_fn(u, tg),
            t_grad_us=start.t_us,
            t_out_us=t_loss,
            with_cov=True,
        )
        out, n, _ = chunk_loss(sess, res, p)
        assert n > 0
        return out

    net.zero_grad()
    loss().backward()  # type: ignore[no-untyped-call]
    g = net.head.bias.grad
    assert g is not None
    eps = 1e-3  # float32 network: a larger step, a looser tolerance
    for i, term in enumerate(TERMS):
        with torch.no_grad():
            net.head.bias[i] += eps
            up = float(loss())
            net.head.bias[i] -= 2 * eps
            down = float(loss())
            net.head.bias[i] += eps
        fd = (up - down) / (2 * eps)
        assert float(g[i]) == pytest.approx(fd, rel=2e-2, abs=1e-4), term


def test_saved_model_runs_through_the_configuration(sim, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, cfg, _params, start = sim
    net = _trained_net(3)
    f = tmp_path / "c.pt"
    save_model(f, net)
    t_end = start.t_us + 25_000_000
    assert learned_fn_for(cfg, streams, False, start.t_us, t_end) is None
    fn_cfg = learned_fn_for(
        cfg.model_copy(update={"learned_model": str(f)}), streams, False, start.t_us, t_end
    )
    assert fn_cfg is not None
    fn_net = session_learned_fn(net, streams, start.t_us, t_end)
    for t in range(start.t_us, t_end, 1_700_000):
        a, b = fn_cfg(t, None), fn_net(t, None)  # type: ignore[arg-type]
        torch.testing.assert_close(a.gnss_var_mult, b.gnss_var_mult)
        torch.testing.assert_close(a.process_var_mult, b.process_var_mult)
