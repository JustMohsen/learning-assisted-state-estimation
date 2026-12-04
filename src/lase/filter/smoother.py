"""Fixed-interval RTS smoother over segments of a filter run (WP6; plans/PHASE_3_COMPLETION.md).

The forward filter (:func:`lase.filter.runner.run_filter`) hands every propagation step to a
:class:`SegmentSmoother` (its ``recorder``): the posterior before the step (x_a+, P_a+), the
transition F and the prior after it (x_b-, P_b-). Measurement updates between two steps are
contained in the next step's posterior, so the steps alone carry everything the
Rauch-Tung-Striebel recursion needs. Within each segment, backwards from its last step:

    C     = P_a+ F^T (P_b-)^-1
    x_a^s = x_a+ ⊞ C (x_b^s ⊟ x_b-)
    P_a^s = P_a+ + C (P_b^s - P_b-) C^T

with ⊟ / ⊞ the filter's error-state difference and injection (additive except the attitude,
right-multiplicative: C_wb Exp(dθ)). The recursion starts from the filter's posterior at the
segment end, so the smoother equals the filter there and the last part of each segment is
only partly smoothed. Error-state coordinates without variance (inert states) keep their
filtered values. Memory: the steps of one segment (~13 kB per step, ~150 steps per second).

Uses (WP6): the smoother should be at least as accurate as the filter, and the corrections it
makes, normalised by the variance the future data removes (``z_correction``), show which
states the filter estimates poorly or overconfidently.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from torch import Tensor

from lase.evaluation.estimate import NavEstimate
from lase.filter.state import N_ERR, NavState

F64 = np.ndarray
NX = (
    29  # packed nominal state: p 3, v 3, C_wb 9, b_acc 3, b_gyr 3, b_fog 1, scale 1, gps 4, grade 2
)
STATE_NAMES = (
    "p_n",
    "p_e",
    "p_d",
    "v_n",
    "v_e",
    "v_d",
    "th_x",
    "th_y",
    "th_z",
    "ba_x",
    "ba_y",
    "ba_z",
    "bg_x",
    "bg_y",
    "bg_z",
    "b_fog",
    "wheel_scale",
    "gps_fast_n",
    "gps_fast_e",
    "gps_slow_n",
    "gps_slow_e",
    "grade_n",
    "grade_e",
)


def pack(x: NavState) -> F64:
    """Nominal state (batch element 0) as one vector of length :data:`NX`."""
    return np.concatenate(
        [
            x.p_w[0].numpy(),
            x.v_w[0].numpy(),
            x.C_wb[0].numpy().reshape(9),
            x.b_acc[0].numpy(),
            x.b_gyr[0].numpy(),
            x.b_fog[0].numpy(),
            x.wheel_scale[0].numpy(),
            x.gps_err[0].numpy(),
            x.grade[0].numpy(),
        ]
    )


def _C(x: F64) -> F64:
    return x[6:15].reshape(3, 3)


def boxminus(a: F64, b: F64) -> F64:
    """Error-state difference a ⊟ b (length N_ERR), as ``lase.filter.propagation.boxminus``."""
    dth = Rotation.from_matrix(_C(b).T @ _C(a)).as_rotvec()
    return np.concatenate([a[0:6] - b[0:6], dth, a[15:] - b[15:]])


def boxplus(x: F64, dx: F64) -> F64:
    """Injection x ⊞ dx, as ``NavState.inject`` (attitude right-multiplicative)."""
    out = x.copy()
    out[0:6] += dx[0:6]
    out[6:15] = (_C(x) @ Rotation.from_rotvec(dx[6:9]).as_matrix()).reshape(9)
    out[15:] += dx[9:]
    return out


def _skew(v: F64) -> F64:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def output_jacobian(C: F64, l_imu: F64) -> F64:
    """d [north, east, v_n, v_e, heading] / d error state (5, N_ERR), as the runner's."""
    J = np.zeros((5, N_ERR))
    J[0:2, 0:3] = np.eye(3)[:2]
    J[0:2, 6:9] = (C @ _skew(l_imu))[:2]
    J[2:4, 3:6] = np.eye(3)[:2]
    J[4, 6:9] = C[2, :]
    return J


@dataclass(frozen=True)
class SmoothedSegment:
    """Filtered and smoothed outputs of one segment, at the output times."""

    t0_us: int
    t1_us: int
    filtered: NavEstimate
    smoothed: NavEstimate
    correction: F64  # (M, N_ERR) smoothed ⊟ filtered
    sigma_filtered: F64  # (M, N_ERR)
    sigma_smoothed: F64  # (M, N_ERR)
    steps: int

    @property
    def z_correction(self) -> F64:
        """Correction over the standard deviation the future data removes (ideal RMS 1)."""
        removed = self.sigma_filtered**2 - self.sigma_smoothed**2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(removed > 0, self.correction / np.sqrt(removed), np.nan)


class SegmentSmoother:
    """RTS smoother over consecutive time segments; pass as ``run_filter(..., recorder=)``.

    ``segments``: non-overlapping (t0, t1) windows (us). A step is recorded when it starts in
    a window. Each window is smoothed as soon as the run leaves it, so memory holds one window.
    Call :meth:`finish` after the run. Outputs every ``output_every_us`` at the body reference
    point (``l_imu``: IMU lever arm in the body frame; velocity is that of the IMU origin).
    """

    def __init__(
        self,
        segments: Sequence[tuple[int, int]],
        l_imu: F64,
        output_every_us: int = 100_000,
        min_var: float = 1e-30,
    ) -> None:
        self.segs = sorted((int(a), int(b)) for a, b in segments)
        self.l_imu = np.asarray(l_imu, dtype=np.float64)
        self.output_every_us = int(output_every_us)
        self.min_var = min_var
        self.k = 0
        self.buf: list[tuple[int, F64, F64, F64, F64, F64]] = []
        self.results: list[SmoothedSegment] = []

    def on_step(
        self, t_a: int, t_b: int, x_a: NavState, P_a: Tensor, x_b: NavState, P_b: Tensor, F: Tensor
    ) -> None:
        while self.k < len(self.segs) and t_a >= self.segs[self.k][1]:
            self._close()
        if self.k >= len(self.segs) or t_a < self.segs[self.k][0]:
            return
        self.buf.append(
            (
                int(t_a),
                pack(x_a),
                P_a[0].numpy().copy(),
                F[0].numpy().copy(),
                pack(x_b),
                P_b[0].numpy().copy(),
            )
        )

    def finish(self) -> list[SmoothedSegment]:
        while self.k < len(self.segs):
            self._close()
        return self.results

    def _close(self) -> None:
        if len(self.buf) >= 2:
            self.results.append(self._smooth(*self.segs[self.k]))
        self.buf = []
        self.k += 1

    def _smooth(self, t0: int, t1: int) -> SmoothedSegment:
        buf = self.buf
        n = len(buf)
        t = np.array([b[0] for b in buf], dtype=np.int64)
        grid = (t - t[0]) // self.output_every_us
        keep = np.r_[True, grid[1:] != grid[:-1]]  # first step in each output interval
        idx = np.flatnonzero(keep)
        m = len(idx)
        slot = {int(i): j for j, i in enumerate(idx)}
        xf, xs_out = np.zeros((m, NX)), np.zeros((m, NX))
        Pf, Ps_out = np.zeros((m, N_ERR, N_ERR)), np.zeros((m, N_ERR, N_ERR))

        xs, Ps = buf[-1][1].copy(), buf[-1][2].copy()  # filter = smoother at the segment end
        if (n - 1) in slot:
            j = slot[n - 1]
            xf[j], Pf[j], xs_out[j], Ps_out[j] = xs, Ps, xs, Ps
        for i in range(n - 2, -1, -1):
            _, xa, Pa, F, xb, Pb = buf[i]
            act = np.diag(Pb) > self.min_var
            G = Pa @ F.T[:, act]  # (N_ERR, n_act)
            C = np.linalg.solve(Pb[np.ix_(act, act)], G.T).T
            xs = boxplus(xa, C @ boxminus(xs, xb)[act])
            Ps = Pa + C @ (Ps - Pb)[np.ix_(act, act)] @ C.T
            Ps = 0.5 * (Ps + Ps.T)
            if i in slot:
                j = slot[i]
                xf[j], Pf[j], xs_out[j], Ps_out[j] = xa, Pa, xs, Ps
        ts = t[idx]
        return SmoothedSegment(
            t0_us=t0,
            t1_us=t1,
            filtered=self._estimate("filtered", ts, xf, Pf),
            smoothed=self._estimate("smoothed", ts, xs_out, Ps_out),
            correction=np.array([boxminus(a, b) for a, b in zip(xs_out, xf, strict=True)]),
            sigma_filtered=np.sqrt(np.clip(np.diagonal(Pf, axis1=1, axis2=2), 0, None)),
            sigma_smoothed=np.sqrt(np.clip(np.diagonal(Ps_out, axis1=1, axis2=2), 0, None)),
            steps=n,
        )

    def _estimate(self, name: str, t: F64, x: F64, P: F64) -> NavEstimate:
        C = x[:, 6:15].reshape(-1, 3, 3)
        pos = x[:, 0:3] - np.einsum("nij,j->ni", C, self.l_imu)
        cov = np.array([output_jacobian(c, self.l_imu) for c in C])
        cov = np.einsum("nij,njk,nlk->nil", cov, P, cov)
        return NavEstimate(
            name,
            t.astype(np.int64),
            pos[:, :2].copy(),
            x[:, 3:5].copy(),
            np.arctan2(C[:, 1, 0], C[:, 0, 0]),
            cov,
        )


def segments_for(t0_us: int, t1_us: int, length_s: float) -> list[tuple[int, int]]:
    """Consecutive windows of ``length_s`` covering [t0, t1) (the last one may be shorter)."""
    step = int(length_s * 1e6)
    return [(a, min(a + step, t1_us)) for a in range(int(t0_us), int(t1_us), step)]


__all__ = [
    "NX",
    "STATE_NAMES",
    "SegmentSmoother",
    "SmoothedSegment",
    "boxminus",
    "boxplus",
    "output_jacobian",
    "pack",
    "segments_for",
]
