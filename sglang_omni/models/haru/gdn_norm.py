# SPDX-License-Identifier: Apache-2.0
"""Keep the GDN gated RMSNorm reduction independent of Haru decode batch size."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.fla.layernorm_gated import (
    RMSNorm,
    _layer_norm_fwd_1pass_kernel,
)

single_row_gdn_norm_enabled: ContextVar[bool] = ContextVar(
    "haru_single_row_gdn_norm_enabled", default=False
)


@contextmanager
def single_row_gdn_decode() -> Iterator[None]:
    token = single_row_gdn_norm_enabled.set(True)
    try:
        yield
    finally:
        single_row_gdn_norm_enabled.reset(token)


def enable_single_row_gated_norm(norm: RMSNorm) -> None:
    if (
        norm.group_size is not None
        or not norm.norm_before_gate
        or norm.bias is not None
    ):
        raise ValueError(
            "Haru single-row GDN decode requires Haru's standard gated RMSNorm"
        )
    else:
        pass
    normal_forward = norm.forward

    def forward(
        hidden_states: torch.Tensor, gate: torch.Tensor | None = None
    ) -> torch.Tensor:
        if single_row_gdn_norm_enabled.get() and gate is not None:
            return single_row_gated_rms_norm(
                hidden_states, gate, norm.weight, norm.eps, norm.activation
            )
        else:
            return normal_forward(hidden_states, gate)

    norm.forward = forward


def single_row_gated_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    activation: str,
) -> torch.Tensor:
    row_count, channel_count = hidden_states.shape
    hidden_states = hidden_states.contiguous()
    gate = gate.contiguous()
    weight = weight.contiguous()
    normalized = torch.empty_like(hidden_states)
    reciprocal_rms = torch.empty(
        row_count, device=hidden_states.device, dtype=torch.float32
    )
    block_width = triton.next_power_of_2(channel_count)
    launch_options = (
        {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    )
    _layer_norm_fwd_1pass_kernel[(row_count, 1)](
        hidden_states,
        normalized,
        weight,
        None,
        gate,
        None,
        reciprocal_rms,
        hidden_states.stride(0),
        normalized.stride(0),
        gate.stride(0),
        0,
        0,
        row_count,
        channel_count,
        epsilon,
        BLOCK_N=block_width,
        ROWS_PER_BLOCK=1,
        HAS_BIAS=False,
        HAS_Z=True,
        Z_IS_3D=False,
        Z_HEADS=1,
        NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True,
        ACTIVATION=activation,
        num_warps=min(max(block_width // 256, 1), 8),
        **launch_options,
    )
    return normalized
