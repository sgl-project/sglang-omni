# SPDX-License-Identifier: Apache-2.0
"""MurmurHash32 for Ascend and CPU reference checks."""

from __future__ import annotations

import torch

UINT32_MASK = (1 << 32) - 1
HASH_SHIFT_CONSTANTS: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def hash_shift_constants(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Initialize shift tensors on the input tensor's indexed device before NPU graph capture.

    Call outside the compiled region so replay cannot overwrite cached graph outputs.
    """
    if device not in HASH_SHIFT_CONSTANTS:
        # note (micha): Hash32 splits the 64-bit seed at 32, rotates 32-bit words by 15 (right 17) and 13 (right 19), and finalizes with shifts 16/13/16.
        HASH_SHIFT_CONSTANTS[device] = torch.tensor(
            [32, 15, 17, 13, 19, 16], dtype=torch.int64, device=device
        ).unbind()
    else:
        pass
    return HASH_SHIFT_CONSTANTS[device]


def murmur_hash32_pytorch(
    seeds: torch.Tensor, positions: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Hash seed halves, position and original token ID with uint32 wrapping."""
    seeds = seeds.to(torch.int64)
    positions = positions.to(torch.int64)
    token_ids = token_ids.to(torch.int64)
    shift32, shift15, shift17, shift13, shift19, shift16 = hash_shift_constants(
        seeds.device
    )
    # Skip the initial XOR with zero to avoid transfer_to_npu factory wrappers during tracing.
    values = None
    for block in (
        (seeds & UINT32_MASK)[:, None],
        ((seeds >> shift32) & UINT32_MASK)[:, None],
        (positions & UINT32_MASK)[:, None],
        (token_ids & UINT32_MASK)[None, :],
    ):
        keys = (block * 0xCC9E2D51) & UINT32_MASK
        keys = ((keys << shift15) | (keys >> shift17)) & UINT32_MASK
        keys = (keys * 0x1B873593) & UINT32_MASK
        values = keys if values is None else values ^ keys
        values = ((values << shift13) | (values >> shift19)) & UINT32_MASK
        values = (values * 5 + 0xE6546B64) & UINT32_MASK
    values = values ^ 16
    values = values ^ (values >> shift16)
    values = (values * 0x85EBCA6B) & UINT32_MASK
    values = values ^ (values >> shift13)
    values = (values * 0xC2B2AE35) & UINT32_MASK
    return values ^ (values >> shift16)
