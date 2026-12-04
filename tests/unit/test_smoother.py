"""RTS smoother (WP6): error-state algebra and the recursion on a linear-Gaussian model."""

import numpy as np
import torch

from lase.filter.propagation import boxminus as boxminus_torch
from lase.filter.smoother import SegmentSmoother, boxminus, boxplus, pack
from lase.filter.so3 import matrix_to_quat, so3_exp
from lase.filter.state import N_ERR, NavState

D = torch.float64


def _state(rng: np.random.Generator, p: np.ndarray | None = None, v: np.ndarray | None = None):  # type: ignore[no-untyped-def]
    C = so3_exp(torch.tensor(rng.normal(0, 0.5, (1, 3)), dtype=D))
    return NavState(
        p_w=torch.tensor(rng.normal(0, 10, (1, 3)) if p is None else p[None], dtype=D),
        v_w=torch.tensor(rng.normal(0, 1, (1, 3)) if v is None else v[None], dtype=D),
        q_wb=matrix_to_quat(C),
        b_acc=torch.tensor(rng.normal(0, 0.05, (1, 3)), dtype=D),
        b_gyr=torch.tensor(rng.normal(0, 0.003, (1, 3)), dtype=D),
        b_fog=torch.tensor(rng.normal(0, 1e-5, (1, 1)), dtype=D),
        wheel_scale=torch.tensor(1 + rng.normal(0, 0.01, (1, 1)), dtype=D),
        gps_err=torch.tensor(rng.normal(0, 2, (1, 4)), dtype=D),
        grade=torch.tensor(rng.normal(0, 0.02, (1, 2)), dtype=D),
    )


def test_error_state_algebra_matches_the_filter() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = _state(rng), _state(rng)
        np.testing.assert_allclose(
            boxminus(pack(a), pack(b)), boxminus_torch(a, b)[0].numpy(), atol=1e-9
        )
        dx = rng.normal(0, 0.1, N_ERR)
        np.testing.assert_allclose(
            boxplus(pack(a), dx), pack(a.inject(torch.tensor(dx[None], dtype=D))), atol=1e-12
        )
        np.testing.assert_allclose(boxminus(boxplus(pack(b), dx), pack(b)), dx, atol=1e-9)


def test_rts_recursion_on_a_linear_gaussian_model() -> None:
    """Constant velocity with velocity random walk, position measurements; every other error
    coordinate has no variance (inert). The segment smoother must reproduce a textbook RTS
    smoother on the 6-dimensional model exactly."""
    rng = np.random.default_rng(1)
    dt, n, q, r = 0.1, 60, 0.05, 0.5
    A = np.eye(6)
    A[0:3, 3:6] = dt * np.eye(3)
    Q = np.zeros((6, 6))
    Q[3:6, 3:6] = q**2 * dt * np.eye(3)
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    x, P = np.zeros(6), np.diag([1.0, 1.0, 1.0, 0.25, 0.25, 0.25])
    truth = rng.normal(0, 1, 6)
    xs_f, Ps_f, xs_p, Ps_p = [x], [P], [], []
    F_big = np.eye(N_ERR)
    F_big[0:3, 3:6] = dt * np.eye(3)
    base = _state(rng)

    def big(M: np.ndarray) -> np.ndarray:
        return np.pad(M, ((0, N_ERR - 6), (0, N_ERR - 6)))

    def st(v: np.ndarray) -> NavState:
        return NavState(
            torch.tensor(v[None, 0:3], dtype=D),
            torch.tensor(v[None, 3:6], dtype=D),
            torch.tensor([[1.0, 0, 0, 0]], dtype=D),
            base.b_acc,
            base.b_gyr,
            base.b_fog,
            base.wheel_scale,
            base.gps_err,
            base.grade,
        )

    sm = SegmentSmoother([(0, 10**9)], l_imu=np.zeros(3), output_every_us=1)
    for k in range(n):
        truth = A @ truth + rng.multivariate_normal(np.zeros(6), Q + 1e-12 * np.eye(6))
        xp, Pp = A @ x, A @ P @ A.T + Q
        sm.on_step(
            int(k * dt * 1e6),
            int((k + 1) * dt * 1e6),
            st(x),
            torch.tensor(big(P)[None], dtype=D),
            st(xp),
            torch.tensor(big(Pp)[None], dtype=D),
            torch.tensor(F_big[None], dtype=D),
        )
        xs_p.append(xp)
        Ps_p.append(Pp)
        z = H @ truth + rng.normal(0, r, 3)
        K = Pp @ H.T @ np.linalg.inv(H @ Pp @ H.T + r**2 * np.eye(3))
        x, P = xp + K @ (z - H @ xp), (np.eye(6) - K @ H) @ Pp
        xs_f.append(x)
        Ps_f.append(P)
    (seg,) = sm.finish()
    # textbook RTS over the posteriors 0..n-1 (the segment ends at the last recorded posterior)
    m = n
    xs, Ps = [None] * m, [None] * m
    xs[-1], Ps[-1] = xs_f[m - 1], Ps_f[m - 1]
    for k in range(m - 2, -1, -1):
        C = Ps_f[k] @ A.T @ np.linalg.inv(Ps_p[k])
        xs[k] = xs_f[k] + C @ (xs[k + 1] - xs_p[k])
        Ps[k] = Ps_f[k] + C @ (Ps[k + 1] - Ps_p[k]) @ C.T
    assert len(seg.smoothed.t_us) == m
    np.testing.assert_allclose(seg.smoothed.pos_ne, np.array(xs)[:, 0:2], atol=1e-9)
    np.testing.assert_allclose(seg.smoothed.vel_ne, np.array(xs)[:, 3:5], atol=1e-9)
    np.testing.assert_allclose(seg.filtered.pos_ne, np.array(xs_f[:m])[:, 0:2], atol=1e-12)
    np.testing.assert_allclose(seg.smoothed.cov[:, 0, 0], np.array(Ps)[:, 0, 0], atol=1e-9)
    # the smoother never claims more uncertainty than the filter
    assert np.all(seg.sigma_smoothed[:, :6] <= seg.sigma_filtered[:, :6] + 1e-12)
