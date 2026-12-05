"""Learnable process noise (Phase 4): optional variance multipliers on the propagation noise.

Without multipliers the filter takes the analytical code path unchanged (baseline A). The
tests check that the multiplier path reproduces it, that each multiplier means what its
name says (equal to scaling the configured density), that accelerometer noise is per body
axis, and that gradients are correct.
"""

from dataclasses import replace

import pytest
import torch

from lase.filter.learned import N_PROCESS_NOISE, PROCESS_NOISE_TERMS, HeadOutputs
from lase.filter.params import FilterConfig, FilterParams
from lase.filter.propagation import propagate
from lase.filter.runner import initial_condition_from_reference, initial_state
from lase.filter.state import V_
from lase.parameters import load_parameters
from lase.training.loop import LoopBook, Snapshot, run_segment
from tests.unit.test_propagation import _interval, _params, _state
from tests.unit.test_runner import _clean_streams
from tests.unit.test_sim_sensors import T0

D = torch.float64
FIELDS = ("p_w", "v_w", "q_wb", "b_acc", "b_gyr", "b_fog", "grade")
PN = {k: i for i, k in enumerate(PROCESS_NOISE_TERMS)}


def _head(mult: torch.Tensor | None) -> HeadOutputs:
    return replace(HeadOutputs.neutral(1), process_var_mult=mult)


def _mult(**terms: float) -> torch.Tensor:
    m = torch.ones(1, N_PROCESS_NOISE, dtype=D)
    for k, v in terms.items():
        m[0, PN[k]] = v
    return m


@pytest.fixture(scope="module")
def sim():  # type: ignore[no-untyped-def]
    """Simulated circle drive under the baseline A v1 configuration (grade states on)."""
    streams, ref, cal = _clean_streams(1.0)
    cfg = load_parameters().filter
    ic = initial_condition_from_reference(ref, T0 + 20_000_000)
    return streams, cal, cfg, ic


def _run(sim, cfg: FilterConfig, mult: torch.Tensor | None):  # type: ignore[no-untyped-def]
    streams, cal, _cfg, ic = sim
    params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
    st, P = initial_state(ic, streams, params, cfg)
    head = _head(mult)
    start = Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))
    return run_segment(streams, cfg, params, start, T0 + 60_000_000, lambda t, k: head)


def _close(a, b, rtol: float = 1e-9) -> None:  # type: ignore[no-untyped-def]
    for k in FIELDS:
        torch.testing.assert_close(getattr(a.state, k), getattr(b.state, k), rtol=rtol, atol=1e-12)
    torch.testing.assert_close(a.P, b.P, rtol=rtol, atol=1e-15)


def test_neutral_head_has_no_process_multiplier() -> None:
    assert HeadOutputs.neutral(3).process_var_mult is None


def test_unit_multipliers_reproduce_the_baseline(sim) -> None:  # type: ignore[no-untyped-def]
    cfg = sim[2]
    _close(_run(sim, cfg, _mult()), _run(sim, cfg, None))


def _scaled(cfg: FilterConfig, term: str, k: float) -> FilterConfig:
    """The configuration whose density equals the multiplier ``k`` on ``term``'s variance."""
    s = k**0.5
    n = cfg.noise
    noise = {
        "acc": {"acc_noise_density": n.acc_noise_density * s},
        "gyr": {"gyr_noise_density": n.gyr_noise_density * s},
        "fog_arw": {"fog_angle_random_walk": n.fog_angle_random_walk * s},
        "acc_bias_rw": {"acc_bias_rw": n.acc_bias_rw * s},
        "gyr_bias_rw": {"gyr_bias_rw": n.gyr_bias_rw * s},
        "fog_bias_rw": {"fog_bias_rw": n.fog_bias_rw * s},
    }
    if term == "grade_rw":
        g = cfg.nonholonomic.grade_rw_per_sqrt_m * s
        nh = cfg.nonholonomic.model_copy(update={"grade_rw_per_sqrt_m": g})
        return cfg.model_copy(update={"nonholonomic": nh})
    return cfg.model_copy(update={"noise": n.model_copy(update=noise[term])})


@pytest.mark.parametrize(
    ("term", "columns"),
    [
        ("acc", ("acc_x", "acc_y", "acc_z")),
        ("gyr", ("gyr_x", "gyr_y", "gyr_z")),
        ("fog_arw", ("fog_arw",)),
        ("acc_bias_rw", ("acc_bias_rw",)),
        ("gyr_bias_rw", ("gyr_bias_rw",)),
        ("fog_bias_rw", ("fog_bias_rw",)),
        ("grade_rw", ("grade_rw",)),
    ],
)
def test_multiplier_equals_the_scaled_density(sim, term: str, columns: tuple[str, ...]) -> None:  # type: ignore[no-untyped-def]
    cfg, k = sim[2], 3.7
    learned = _run(sim, cfg, _mult(**dict.fromkeys(columns, k)))
    configured = _run(sim, _scaled(cfg, term, k), None)
    _close(learned, configured)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_accelerometer_noise_is_per_body_axis(axis: int) -> None:
    """Q_vv(k on one axis) - Q_vv(baseline) = (k - 1) q dt u u^T, u = that body axis in the world."""
    st, iv, params, noise = _state(), _interval(), _params(), FilterConfig().noise
    P0 = torch.zeros(1, 23, 23, dtype=D)
    k = 5.0
    _, Pb, _ = propagate(st, P0, iv, params, noise, HeadOutputs.neutral(1))
    m = _mult(**{("acc_x", "acc_y", "acc_z")[axis]: k})
    _, Pk, _ = propagate(st, P0, iv, params, noise, _head(m))
    dQ = (Pk - Pb)[0][V_, V_]
    expect = (k - 1) * noise.acc_noise_density**2 * float(iv.dt[0])
    ev, evec = torch.linalg.eigh(dQ)
    assert float(ev[-1]) == pytest.approx(expect, rel=1e-9)
    assert float(ev[:2].abs().max()) < 1e-12 * expect
    u_body = st.C_wb[0][:, axis]  # world direction of the body axis at the step start
    assert abs(float(evec[:, -1] @ u_body)) > 0.99


def test_gradient_matches_finite_differences(sim) -> None:  # type: ignore[no-untyped-def]
    """d(loss) / d(log multiplier) for the pitch-plane terms, autograd vs central FD.

    The loss is O(1) in every term (log variances of position, velocity, attitude and
    accelerometer bias, plus the displacement), so FD is accurate to well below 1e-4.
    """
    streams, cal, cfg, ic = sim
    params = replace(FilterParams.build(cal, cfg), wheel_scale=1.0)
    st, P = initial_state(ic, streams, params, cfg)
    start = Snapshot(ic.t_us, st, P, LoopBook(ic.t_us))
    cols = [PN["acc_x"], PN["acc_z"], PN["gyr_y"], PN["acc_bias_rw"]]
    t_end = ic.t_us + 8_000_000

    def loss(delta: torch.Tensor) -> torch.Tensor:
        m = torch.ones(1, N_PROCESS_NOISE, dtype=D).index_put(
            (torch.zeros(4, dtype=torch.long), torch.tensor(cols)), torch.exp(2 * delta)
        )
        head = _head(m)
        res = run_segment(streams, cfg, params, start, t_end, lambda t, k: head, t_grad_us=ic.t_us)
        moved = res.state.p_w[0, :2] - st.p_w[0, :2]
        return torch.log(torch.diagonal(res.P[0])[:12]).sum() + 0.01 * (moved**2).sum()

    x0 = torch.tensor([0.4, -0.3, 0.5, 0.2], dtype=D)
    d = x0.clone().requires_grad_(True)
    loss(d).backward()  # type: ignore[no-untyped-call]
    assert d.grad is not None
    eps = 1e-5
    for i in range(4):
        e = torch.zeros(4, dtype=D)
        e[i] = eps
        with torch.no_grad():
            fd = float(loss(x0 + e) - loss(x0 - e)) / (2 * eps)
        assert float(d.grad[i]) == pytest.approx(fd, rel=1e-4, abs=1e-10), PROCESS_NOISE_TERMS[
            cols[i]
        ]
