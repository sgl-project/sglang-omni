# SPDX-License-Identifier: Apache-2.0
"""Fixed-grid Euler integration shared by flow-matching samplers."""

from __future__ import annotations

from typing import Protocol

import torch


class VelocityField(Protocol):
    """Velocity at grid time t; the result may be a buffer the next call overwrites."""

    def __call__(self, t: torch.Tensor, x: torch.Tensor, /) -> torch.Tensor: ...


def integrate_flow(
    velocity: VelocityField, x: torch.Tensor, time_grid: torch.Tensor
) -> torch.Tensor:
    """Integrate x along time_grid with one velocity evaluation per interval.

    The loop has no host synchronization, so it can be captured whole or per step.
    """
    for step in range(time_grid.numel() - 1):
        # note (Zhendong Li): dt is the first operand so a 0-dim fp32 step size
        # times a bf16 velocity rounds the same way as the samplers this replaced.
        x = x + (time_grid[step + 1] - time_grid[step]) * velocity(time_grid[step], x)
    return x
