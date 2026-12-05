"""Method C (Phase 5 beta and v2): neutral start, training/evaluation agreement, gradient, saved
model; v2 kinds (two GRU layers, constant)."""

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
    load_model,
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
SPEC2 = replace(SPEC, layers=2)
SPEC0 = replace(SPEC, kind="const")


@pytest.fixture(scope="module")
def sim():  # type: ignore[no-untyped-def]
    streams, ref, cal = _clean_streams(1.0)
    cfg = load_parameters().filter
    params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
    ic = initial_condition_from_reference(ref, T0 + 20_000_000)
    st, P = initial_state(ic, streams, params, cfg)
    return streams, ref, cfg, params, Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))


def _trained_net(seed: int = 1, spec: CSpec = SPEC):  # type: ignore[no-untyped-def]
    net = make_net(spec, seed)
    with torch.no_grad():
        if spec.kind == "const":
            nn.init.normal_(net.bias, std=0.3)
        else:
            nn.init.normal_(net.head.weight, std=0.5)
            nn.init.normal_(net.head.bias, std=0.3)
    return net


def _neutral(t: int, k: object) -> HeadOutputs:
    return HeadOutputs.neutral(1)


@pytest.mark.parametrize("spec", [SPEC, SPEC2, SPEC0], ids=["gru", "gru2", "const"])
def test_untrained_c_runs_like_the_configured_filter(sim, spec: CSpec) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, cfg, params, start = sim
    t_end = T0 + 50_000_000
    fn = session_learned_fn(make_net(spec), streams, start.t_us, t_end)
    c = run_segment(streams, cfg, params, start, t_end, fn)
    base = run_segment(streams, cfg, params, start, t_end, _neutral)
    for k in FIELDS:
        torch.testing.assert_close(getattr(c.state, k), getattr(base.state, k), rtol=0, atol=1e-9)
    torch.testing.assert_close(c.P, base.P, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("spec", [SPEC, SPEC2], ids=["gru", "gru2"])
def test_evaluation_blocks_match_training_chunks(sim, spec: CSpec) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, _cfg, _params, start = sim
    net = _trained_net(1, spec)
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


def test_v2_kinds_save_load_and_old_models_still_load(tmp_path: Path) -> None:
    x = torch.randn(7, 16, dtype=torch.float32)  # explicit: other tests change the default dtype
    for spec in (SPEC0, SPEC2):
        net = _trained_net(4, spec)
        f = tmp_path / f"{spec.kind}{spec.layers}.pt"
        save_model(f, net)
        back = load_model(f)
        assert back.spec == spec
        torch.testing.assert_close(back(x), net(x))
    u = _trained_net(5, SPEC0)(x)
    assert torch.equal(u, u[:1].expand_as(u))  # constant over time
    beta = Path(__file__).resolve().parents[2] / "reports" / "phase5_beta" / "model.pt"
    if beta.exists():  # the Phase 5 beta model (saved before layers/kind existed)
        old = load_model(beta)
        assert (old.spec.kind, old.spec.layers, old.spec.hidden) == ("gru", 1, 32)
