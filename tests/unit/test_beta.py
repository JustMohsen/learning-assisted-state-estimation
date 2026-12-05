"""Phase 4 beta: stream continuation, evaluation through configuration, objective v2 gradient."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from lase.filter.learned import HeadOutputs
from lase.filter.params import FilterParams
from lase.filter.runner import initial_condition_from_reference, initial_state
from lase.parameters import Parameters, load_parameters
from lase.training.beta import TERMS, chunk_loss, filter_overrides, head
from lase.training.loop import LoopBook, Snapshot, _detach_state, run_segment
from lase.training.pilot import Session
from tests.unit.test_runner import _clean_streams
from tests.unit.test_sim_sensors import T0

D = torch.float64
FIELDS = ("p_w", "v_w", "q_wb", "b_acc", "b_gyr", "b_fog", "grade")
DELTA = [0.6, -0.2, 0.4, 0.3, -0.3, 0.5, -0.4, 0.2, -0.3, 0.25]


@pytest.fixture(scope="module")
def sim():  # type: ignore[no-untyped-def]
    streams, ref, cal = _clean_streams(1.0)
    cfg = load_parameters().filter  # baseline A v1: grade states, correlation-aware GPS
    params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
    ic = initial_condition_from_reference(ref, T0 + 20_000_000)
    st, P = initial_state(ic, streams, params, cfg)
    return streams, ref, cfg, params, Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))


def _neutral(t: int, k: object) -> HeadOutputs:
    return HeadOutputs.neutral(1)


def test_chunks_continue_like_one_run(sim) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, cfg, params, start = sim
    t_end = T0 + 70_000_000
    whole = run_segment(streams, cfg, params, start, t_end, _neutral)
    a = run_segment(streams, cfg, params, start, T0 + 45_000_000, _neutral)
    assert a.t_last_us is not None
    assert a.book is not None
    snap = Snapshot(a.t_last_us, _detach_state(a.state), a.P.detach().clone(), a.book)
    b = run_segment(streams, cfg, params, snap, t_end, _neutral)
    for k in FIELDS:
        torch.testing.assert_close(getattr(b.state, k), getattr(whole.state, k), rtol=0, atol=1e-9)
    torch.testing.assert_close(b.P, whole.P, rtol=1e-9, atol=1e-15)


def test_configuration_runs_like_the_head(sim, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """B written into configuration overrides (evaluation) equals the learned head (training)."""
    streams, _ref, cfg, params, start = sim
    f = tmp_path / "b.yaml"
    f.write_text(yaml.safe_dump({"filter": filter_overrides(cfg, DELTA)}))
    cfg_b = load_parameters(overrides=[f]).filter
    t_end = T0 + 60_000_000
    h = head(torch.tensor(DELTA, dtype=D))
    trained = run_segment(streams, cfg, params, start, t_end, lambda t, k: h)
    configured = run_segment(streams, cfg_b, params, start, t_end, _neutral)
    for k in FIELDS:
        torch.testing.assert_close(
            getattr(configured.state, k), getattr(trained.state, k), rtol=1e-9, atol=1e-12
        )
    torch.testing.assert_close(configured.P, trained.P, rtol=1e-9, atol=1e-15)


def test_output_covariance_is_symmetric_and_positive(sim) -> None:  # type: ignore[no-untyped-def]
    streams, _ref, cfg, params, start = sim
    res = run_segment(
        streams,
        cfg,
        params,
        start,
        T0 + 30_000_000,
        _neutral,
        t_out_us=T0 + 25_000_000,
        with_cov=True,
    )
    S = torch.stack(res.out_cov)
    assert S.shape[1:] == (5, 5)
    assert len(res.out_cov) == len(res.out_t_us) > 0
    torch.testing.assert_close(S, S.transpose(-1, -2))
    assert bool((torch.linalg.eigvalsh(S) > 0).all())


def test_objective_gradient_matches_finite_differences(sim) -> None:  # type: ignore[no-untyped-def]
    streams, ref, cfg, params, start = sim
    p = Parameters()
    sess = Session(streams.date, streams, ref, cfg, params)
    t_loss, t_end = T0 + 26_000_000, T0 + 32_000_000

    def loss(delta: torch.Tensor) -> torch.Tensor:
        h = head(delta)
        res = run_segment(
            streams,
            cfg,
            params,
            start,
            t_end,
            lambda t, k: h,
            t_grad_us=start.t_us,
            t_out_us=t_loss,
            with_cov=True,
        )
        out, n, _ = chunk_loss(sess, res, p)
        assert n > 0
        return out

    x0 = torch.tensor(DELTA, dtype=D) * 0.5
    d = x0.clone().requires_grad_(True)
    loss(d).backward()  # type: ignore[no-untyped-call]
    assert d.grad is not None
    eps = 1e-5
    for i in range(len(TERMS)):
        e = torch.zeros(len(TERMS), dtype=D)
        e[i] = eps
        with torch.no_grad():
            fd = float(loss(x0 + e) - loss(x0 - e)) / (2 * eps)
        assert float(d.grad[i]) == pytest.approx(fd, rel=1e-4, abs=1e-8), TERMS[i]
