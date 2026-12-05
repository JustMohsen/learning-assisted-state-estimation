"""Learned-output interface (CONVENTIONS section 6.3), with neutral defaults.

With neutral values (zero corrections, unit multipliers) the filter is exactly the
analytical baseline. Method B (learned constants) and C (GRU) produce the same type.

Process noise (Phase 4): ``process_var_mult`` multiplies the continuous-time variances of
the propagation noise, one column per term of ``PROCESS_NOISE_TERMS``. It is optional:
``None`` (the default, and the neutral value) leaves propagation on the analytical code
path, untouched, so baseline A runs are unchanged bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

# Columns of HeadOutputs.process_var_mult: variance multipliers of the propagation noise.
# Body axes are Forward-Right-Down (CONVENTIONS); the Segway pitches in the x-z plane.
PROCESS_NOISE_TERMS: tuple[str, ...] = (
    "acc_x",  # accelerometer white noise, body x (forward)
    "acc_y",  # body y (right)
    "acc_z",  # body z (down)
    "gyr_x",  # MEMS gyro white noise, body x (roll rate)
    "gyr_y",  # body y (pitch rate)
    "gyr_z",  # body z (yaw rate; also sets the FOG / gyro fusion weight)
    "fog_arw",  # FOG angle random walk (also sets the fusion weight)
    "acc_bias_rw",  # accelerometer bias random walk, all axes
    "gyr_bias_rw",  # gyro bias random walk, all axes
    "fog_bias_rw",  # FOG bias random walk
    "grade_rw",  # terrain-gradient random walk per sqrt(metre)
)
N_PROCESS_NOISE = len(PROCESS_NOISE_TERMS)


@dataclass(frozen=True)
class HeadOutputs:
    """Per-step learned quantities (batch-first)."""

    bias_drift: Tensor  # (B, 6): accel m/s^3 (0-2), gyro rad/s^2 (3-5)
    wheel_residual: Tensor  # (B, 1) m/s
    wheel_var_mult: Tensor  # (B, 1)
    gnss_var_mult: Tensor  # (B, 2) north, east
    nhc_var_mult: Tensor  # (B, 1) lateral no-slip constraint
    process_var_mult: Tensor | None = None  # (B, N_PROCESS_NOISE); None = baseline path

    @classmethod
    def neutral(cls, batch: int, dtype: torch.dtype = torch.float64) -> HeadOutputs:
        """Zero corrections and unit multipliers: the analytical baseline."""
        return cls(
            bias_drift=torch.zeros(batch, 6, dtype=dtype),
            wheel_residual=torch.zeros(batch, 1, dtype=dtype),
            wheel_var_mult=torch.ones(batch, 1, dtype=dtype),
            gnss_var_mult=torch.ones(batch, 2, dtype=dtype),
            nhc_var_mult=torch.ones(batch, 1, dtype=dtype),
        )
