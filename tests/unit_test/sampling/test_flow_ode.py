# SPDX-License-Identifier: Apache-2.0
"""Accuracy and capture-safety contract of the shared flow-matching integrator."""

from __future__ import annotations

import math

import pytest
import torch

from sglang_omni.sampling.flow_ode import FLOW_METHODS, integrate_flow

LATENT_DIM = 16
BATCH_SIZE = 4
STEP_COUNT = 7
EXPECTED_ORDER = {"euler": 1, "adams_bashforth_2": 2}


class ToyVelocity(torch.nn.Module):
    """A small time-conditioned MLP standing in for a flow-matching backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden: torch.nn.Linear = torch.nn.Linear(LATENT_DIM + 1, 64)
        self.output: torch.nn.Linear = torch.nn.Linear(64, LATENT_DIM)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        time_column = t.to(x.dtype).expand(x.shape[0], 1)
        hidden_states = torch.tanh(self.hidden(torch.cat([x, time_column], dim=1)))
        return self.output(hidden_states)


def linear_velocity(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return -x + torch.cos(3 * t)


def linear_solution(x0: torch.Tensor) -> torch.Tensor:
    # x' = -x + cos(3t), x(0) = x0, evaluated at t = 1.
    particular = (math.cos(3.0) + 3 * math.sin(3.0)) / 10
    return (x0 - 0.1) * math.exp(-1.0) + particular


@pytest.mark.parametrize("method", FLOW_METHODS)
def test_method_converges_at_its_order(method: str) -> None:
    x0 = torch.linspace(-1, 1, 5, dtype=torch.float64)
    errors = []
    for intervals in (16, 32):
        # note (Zhendong Li): steps alternate h and 2h, so the step ratio never
        # tends to 1; on a smoothly warped grid constant-step AB2 also looks
        # second order and the variable-step correction would go untested.
        steps = torch.tensor([1.0, 2.0], dtype=torch.float64).repeat(intervals // 2)
        grid = torch.cat([torch.zeros(1, dtype=torch.float64), steps.cumsum(0)])
        grid = grid / grid[-1]
        result = integrate_flow(linear_velocity, x0, grid, method=method)
        errors.append((result - linear_solution(x0)).abs().max().item())
    observed_order = math.log2(errors[0] / errors[1])
    assert observed_order == pytest.approx(EXPECTED_ORDER[method], abs=0.25)


@pytest.mark.parametrize("method", FLOW_METHODS)
def test_method_survives_a_reused_velocity_buffer(method: str) -> None:
    torch.manual_seed(0)
    velocity = ToyVelocity().double()
    noise = torch.randn(BATCH_SIZE, LATENT_DIM, dtype=torch.float64)
    grid = torch.linspace(0, 1, STEP_COUNT + 1, dtype=torch.float64)
    static_buffer = torch.empty(BATCH_SIZE, LATENT_DIM, dtype=torch.float64)
    calls = []

    def buffered_velocity(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Poison the previous result the way a replayed graph overwrites it.
        static_buffer.fill_(float("nan"))
        static_buffer.copy_(velocity(t, x))
        calls.append(float(t))
        return static_buffer

    with torch.no_grad():
        expected = integrate_flow(velocity, noise, grid, method=method)
        result = integrate_flow(buffered_velocity, noise, grid, method=method)
    assert torch.equal(result, expected)
    # Every method evaluates the velocity once per interval.
    assert len(calls) == STEP_COUNT


def test_euler_is_the_default() -> None:
    torch.manual_seed(0)
    velocity = ToyVelocity().to(torch.bfloat16)
    noise = torch.randn(BATCH_SIZE, LATENT_DIM).to(torch.bfloat16)
    grid = torch.linspace(0, 1, STEP_COUNT + 1).to(torch.bfloat16)
    with torch.no_grad():
        default = integrate_flow(velocity, noise, grid)
        explicit = integrate_flow(velocity, noise, grid, method="euler")
    assert torch.equal(default, explicit)


@pytest.mark.parametrize("method", FLOW_METHODS)
@pytest.mark.parametrize(
    "points",
    [
        # note (Zhendong Li): AuK's sway grid gives [0, 0, 1] in float32 for nfe=2, sway=-2.414213562373095.
        pytest.param([0.0, 0.0, 1.0], id="repeated-start"),
        pytest.param([0.0, 0.5, 0.5, 1.0], id="repeated-middle"),
    ],
)
def test_a_zero_length_interval_stays_finite(method: str, points: list[float]) -> None:
    grid = torch.tensor(points, dtype=torch.float32)
    x0 = torch.zeros(3)

    def unit_velocity(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)

    result = integrate_flow(unit_velocity, x0, grid, method=method)
    # A constant unit velocity moves x by the grid's total length, whatever the steps.
    assert torch.equal(result, x0 + 1)


def test_unknown_method_is_rejected() -> None:
    grid = torch.linspace(0, 1, 3)
    with pytest.raises(ValueError, match="unknown flow ODE method"):
        integrate_flow(linear_velocity, torch.zeros(2), grid, method="rk4")


@pytest.mark.accelerator
@pytest.mark.parametrize("method", FLOW_METHODS)
@pytest.mark.parametrize(
    "state_dtype, grid_dtype",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)],
)
def test_whole_loop_cuda_graph_matches_eager(
    method: str, state_dtype: torch.dtype, grid_dtype: torch.dtype
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    else:
        pass
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    velocity = ToyVelocity().to(device=device, dtype=torch.bfloat16).eval()

    def bf16_velocity(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return velocity(t, x.to(torch.bfloat16)).to(state_dtype)

    time_grid = torch.linspace(0, 1, STEP_COUNT + 1, device=device).to(grid_dtype)
    static_noise = torch.randn(BATCH_SIZE, LATENT_DIM, device=device).to(state_dtype)
    with torch.no_grad():
        expected = integrate_flow(bf16_velocity, static_noise, time_grid, method)
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            integrate_flow(bf16_velocity, static_noise, time_grid, method)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = integrate_flow(
                bf16_velocity, static_noise, time_grid, method
            )
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_output, expected)


@pytest.mark.accelerator
@pytest.mark.parametrize("method", FLOW_METHODS)
def test_integrate_flow_has_no_host_sync(method: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    else:
        pass
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    velocity = ToyVelocity().to(device=device).eval()
    time_grid = torch.linspace(0, 1, STEP_COUNT + 1, device=device)
    noise = torch.randn(BATCH_SIZE, LATENT_DIM, device=device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.no_grad():
            integrate_flow(velocity, noise, time_grid, method)
    finally:
        torch.cuda.set_sync_debug_mode("default")
