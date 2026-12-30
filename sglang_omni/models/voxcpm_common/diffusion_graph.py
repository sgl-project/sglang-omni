# SPDX-License-Identifier: Apache-2.0
"""Startup-only diffusion graphs keyed by step count and batch capacity."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Protocol

import torch

from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)

MAX_CUSTOM_DIFFUSION_STEP_COUNTS = 4


class DiffusionForward(Protocol):
    def __call__(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
        *,
        temperature: torch.Tensor,
        cfg_value: torch.Tensor,
        z_noise: torch.Tensor,
        inference_timesteps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def validate_additional_diffusion_step_counts(
    additional_step_counts: Sequence[int] | None,
    *,
    max_custom_counts: int = MAX_CUSTOM_DIFFUSION_STEP_COUNTS,
) -> list[int] | None:
    """Validate optional extra diffusion step counts without mutating caller input."""
    if additional_step_counts is None:
        return None
    else:
        pass
    if isinstance(additional_step_counts, (str, bytes)):
        raise ValueError("diffusion graph step counts must be positive integers")
    else:
        pass
    max_steps = torch.iinfo(torch.int64).max
    validated: list[int] = []
    for count in additional_step_counts:
        if type(count) is not int or count < 1:
            raise ValueError("diffusion graph step counts must be positive integers")
        elif count >= max_steps:
            raise ValueError("diffusion graph step counts plus one must fit in int64")
        else:
            validated.append(count)
    unique_counts = sorted(set(validated))
    if len(unique_counts) > max_custom_counts:
        raise ValueError(
            f"At most {max_custom_counts} custom diffusion step counts can be captured"
        )
    else:
        pass
    return unique_counts


def normalize_diffusion_step_counts(
    default_steps: int,
    additional_step_counts: Sequence[int] | None,
    *,
    max_custom_counts: int = MAX_CUSTOM_DIFFUSION_STEP_COUNTS,
) -> list[int]:
    """Return sorted unique step counts including default_steps within the custom cap."""
    validated = validate_additional_diffusion_step_counts(
        additional_step_counts,
        max_custom_counts=max_custom_counts,
    )
    if validated is None:
        return [default_steps]
    else:
        pass
    step_counts = {default_steps, *validated}
    if len(step_counts - {default_steps}) > max_custom_counts:
        raise ValueError(
            f"At most {max_custom_counts} custom diffusion step counts can be captured"
        )
    else:
        pass
    return sorted(step_counts)


@dataclass(kw_only=True)
class CapturedDiffusionGraph:
    graph: ReplayableGraph
    inputs: dict[str, torch.Tensor]
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    def replay(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        *,
        temperature: torch.Tensor,
        cfg_value: torch.Tensor,
        z_noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = hidden_states.shape[0]
        for input_name, input_tensor, padding_value in (
            ("hidden_states", hidden_states, 0),
            ("cond", conditioning, 0),
            ("temperature", temperature, 1),
            ("cfg_value", cfg_value, 1),
            ("z_noise", z_noise, 0),
        ):
            buffer = self.inputs[input_name]
            active = buffer[:batch_size]
            if input_tensor.shape != active.shape:
                raise ValueError(
                    f"Expected {input_name} shape {tuple(active.shape)}, "
                    f"got {tuple(input_tensor.shape)}"
                )
            else:
                active.copy_(input_tensor)
            if batch_size < buffer.shape[0]:
                buffer[batch_size:].fill_(padding_value)
            else:
                pass
        self.graph.replay()
        latents, stop_flags, feedback = self.outputs
        return latents[:batch_size], stop_flags[:batch_size], feedback[:batch_size]


class DiffusionGraphCache:
    """Immutable graph inventory; the model runner serializes replay and consumption."""

    def __init__(
        self,
        forward: DiffusionForward,
        *,
        batch_sizes: list[int],
        step_counts: list[int],
        hidden_size: int,
        feature_size: int,
        patch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        backend: DeviceGraphBackend,
        pool: DeviceGraphPool | None = None,
    ) -> None:
        self.batch_sizes: list[int] = sorted(set(batch_sizes))
        self.graphs: dict[tuple[int, int], CapturedDiffusionGraph] = {}
        device_module = torch.get_device_module(device)
        diff_pool = backend.graph_pool_handle() if pool is None else pool
        capture_stream = (
            None if device.type == "cpu" else device_module.Stream(device=device)
        )
        for step_count in sorted(set(step_counts)):
            for batch_size in reversed(self.batch_sizes):
                inputs = {
                    "hidden_states": torch.zeros(
                        batch_size, 2 * hidden_size, device=device, dtype=dtype
                    ),
                    "cond": torch.zeros(
                        batch_size, feature_size, patch_size, device=device, dtype=dtype
                    ),
                    "temperature": torch.ones(
                        batch_size, device=device, dtype=torch.float32
                    ),
                    "cfg_value": torch.ones(
                        batch_size, device=device, dtype=torch.float32
                    ),
                    "z_noise": torch.zeros(
                        batch_size, feature_size, patch_size, device=device, dtype=dtype
                    ),
                }
                # Outputs outlive shared-pool intermediates across mixed-group replays.
                output_buffers = (
                    torch.empty(
                        batch_size, patch_size, feature_size, device=device, dtype=dtype
                    ),
                    torch.empty(batch_size, device=device, dtype=torch.long),
                    torch.empty(batch_size, hidden_size, device=device, dtype=dtype),
                )
                stream_context: AbstractContextManager[object] = (
                    nullcontext()
                    if capture_stream is None
                    else device_module.stream(capture_stream)
                )
                if capture_stream is not None:
                    capture_stream.wait_stream(device_module.current_stream(device))
                else:
                    pass
                with stream_context:
                    for _ in range(2):
                        forward(**inputs, inference_timesteps=step_count)
                if capture_stream is not None:
                    capture_stream.synchronize()
                else:
                    pass
                with backend.capture(
                    pool=diff_pool, stream=capture_stream, thread_local_errors=True
                ) as graph:
                    generated = forward(**inputs, inference_timesteps=step_count)
                    for output_buffer, output in zip(output_buffers, generated):
                        output_buffer.copy_(output)
                if capture_stream is not None:
                    capture_stream.synchronize()
                else:
                    pass
                self.graphs[step_count, batch_size] = CapturedDiffusionGraph(
                    graph=graph, inputs=inputs, outputs=output_buffers
                )
        self.pool = diff_pool

    def lookup(
        self, step_count: int, batch_size: int, *, allow_padding: bool = False
    ) -> CapturedDiffusionGraph | None:
        if not allow_padding:
            return self.graphs.get((step_count, batch_size))
        else:
            pass
        for bucket_size in self.batch_sizes:
            if bucket_size >= batch_size:
                return self.graphs.get((step_count, bucket_size))
            else:
                pass
        return None
