# SPDX-License-Identifier: Apache-2.0
"""Fixed-grid ODE integration shared by flow-matching samplers."""

from __future__ import annotations

from typing import Literal, Protocol

import torch

FlowMethod = Literal["euler", "adams_bashforth_2"]
FLOW_METHODS: tuple[FlowMethod, ...] = ("euler", "adams_bashforth_2")


class VelocityField(Protocol):
    """Velocity at grid time t; the result may be a buffer the next call overwrites."""

    def __call__(self, t: torch.Tensor, x: torch.Tensor, /) -> torch.Tensor: ...


def integrate_flow(
    velocity: VelocityField,
    x: torch.Tensor,
    time_grid: torch.Tensor,
    method: FlowMethod = "euler",
) -> torch.Tensor:
    """Integrate x along time_grid with one velocity evaluation per interval.

    adams_bashforth_2 reuses the previous interval's velocity for second order
    at the cost of Euler. The previous velocity is copied before the next call,
    so a velocity field that returns a reused static buffer stays correct. The
    loop has no host synchronization, so it can be captured whole or per step.
    """
    intervals = time_grid.numel() - 1
    if method == "euler":
        for step in range(intervals):
            # note (Zhendong Li): dt is the first operand so a 0-dim fp32 step size
            # times a bf16 velocity rounds the same way as the samplers this replaced.
            x = x + (time_grid[step + 1] - time_grid[step]) * velocity(
                time_grid[step], x
            )
        return x
    elif method == "adams_bashforth_2":
        if intervals == 0:
            return x
        else:
            pass
        # The first interval has no history, so it takes an Euler step.
        previous_dt = time_grid[1] - time_grid[0]
        previous_velocity = velocity(time_grid[0], x).clone()
        x = x + previous_dt * previous_velocity
        for step in range(1, intervals):
            dt = time_grid[step + 1] - time_grid[step]
            current = velocity(time_grid[step], x)
            # Variable-step AB2, so a warped grid keeps second order.
            # note (Zhendong Li): a zero-length previous interval (a repeated grid
            # point) carries no slope history, so that step falls back to Euler
            # instead of dividing by zero; torch.where keeps the loop sync-free.
            ratio = torch.where(
                previous_dt != 0, dt / previous_dt, torch.zeros_like(dt)
            )
            x = x + dt * ((1 + ratio / 2) * current - (ratio / 2) * previous_velocity)
            previous_velocity = current.clone()
            previous_dt = dt
        return x
    else:
        raise ValueError(f"unknown flow ODE method {method!r}")
