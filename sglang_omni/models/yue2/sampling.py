# SPDX-License-Identifier: Apache-2.0
"""Seeded multinomial sampling for YuE2.

SGLang hashes (seed, position and column) in a Triton kernel that needs uint32
and uint64 tensor math. Ascend NPU has no such tensor types, so the NPU branch
mirrors the same murmur3 and Gumbel arithmetic with int64 tensors and explicit
32-bit masks. Both branches return the same shape and use the same tie-break.
"""

import torch
from sglang.srt.layers.sampler import multinomial_with_seed

from sglang_omni.platforms import current_platform

UINT32_MASK = (1 << 32) - 1
UINT32_MAX = UINT32_MASK


def rotl32(values: torch.Tensor, bits: int) -> torch.Tensor:
    return ((values << bits) | (values >> (32 - bits))) & UINT32_MASK


def murmur_hash32(
    seeds: torch.Tensor, positions: torch.Tensor, columns: torch.Tensor
) -> torch.Tensor:
    """Mirror SGLang's Triton murmur_hash32 on int64 tensors."""
    seeds = seeds.to(torch.int64)
    positions = positions.to(torch.int64)
    columns = columns.to(torch.int64)
    hashed = torch.zeros(
        (seeds.shape[0], columns.shape[0]),
        dtype=torch.int64,
        device=seeds.device,
    )
    blocks = (
        (seeds & UINT32_MASK)[:, None],
        ((seeds >> 32) & UINT32_MASK)[:, None],
        (positions & UINT32_MASK)[:, None],
        (columns & UINT32_MASK)[None, :],
    )
    for block in blocks:
        key = (block * 0xCC9E2D51) & UINT32_MASK
        key = rotl32(key, 15)
        key = (key * 0x1B873593) & UINT32_MASK
        hashed ^= key
        hashed = rotl32(hashed, 13)
        hashed = (hashed * 5 + 0xE6546B64) & UINT32_MASK
    hashed ^= 16
    hashed ^= hashed >> 16
    hashed = (hashed * 0x85EBCA6B) & UINT32_MASK
    hashed ^= hashed >> 13
    hashed = (hashed * 0xC2B2AE35) & UINT32_MASK
    hashed ^= hashed >> 16
    return hashed


def multinomial_with_seed_npu(
    logprobs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Return one sampled column per row with SGLang's seeded Gumbel rule."""
    columns = torch.arange(logprobs.shape[1], device=logprobs.device)
    hashed = murmur_hash32(seeds, positions, columns)
    values = hashed.to(torch.float64) / UINT32_MAX
    values.log_().clamp_(min=torch.finfo(values.dtype).min, max=-(2.0**-32)).neg_()
    values.log_().neg_()
    values.add_(logprobs.to(torch.float64))
    return torch.argmax(values, dim=1, keepdim=True)


def seeded_multinomial(
    logprobs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Dispatch to SGLang's kernel off NPU and to the int64 mirror on NPU."""
    if current_platform.is_npu():
        return multinomial_with_seed_npu(logprobs, seeds, positions)
    else:
        return multinomial_with_seed(logprobs, seeds, positions)
