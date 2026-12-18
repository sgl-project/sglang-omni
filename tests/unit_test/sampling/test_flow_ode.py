# SPDX-License-Identifier: Apache-2.0
"""Capture-safety contract of the shared flow-matching integrator."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.sampling.flow_ode import integrate_flow

LATENT_DIM = 16
BATCH_SIZE = 4
STEP_COUNT = 7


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


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "state_dtype, grid_dtype",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)],
)
def test_whole_loop_cuda_graph_matches_eager(
    state_dtype: torch.dtype, grid_dtype: torch.dtype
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
        expected = integrate_flow(bf16_velocity, static_noise, time_grid)
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            integrate_flow(bf16_velocity, static_noise, time_grid)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = integrate_flow(bf16_velocity, static_noise, time_grid)
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_output, expected)


@pytest.mark.accelerator
def test_integrate_flow_has_no_host_sync() -> None:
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
            integrate_flow(velocity, noise, time_grid)
    finally:
        torch.cuda.set_sync_debug_mode("default")
