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
    rows, width = seeds.shape[0], columns.shape[0]
    # The four key mixes do not depend on the running state, so they run as one
    # batched pass. On NPU the cost is operator dispatch, not arithmetic: this
    # measured ~20% faster per call (2.50 ms -> 1.95 ms at 16x100) with
    # bit-identical output.
    keys = torch.stack(
        [
            (seeds & UINT32_MASK)[:, None].expand(rows, width),
            ((seeds >> 32) & UINT32_MASK)[:, None].expand(rows, width),
            (positions & UINT32_MASK)[:, None].expand(rows, width),
            (columns & UINT32_MASK)[None, :].expand(rows, width),
        ]
    )
    keys = (keys * 0xCC9E2D51) & UINT32_MASK
    keys = rotl32(keys, 15)
    keys = (keys * 0x1B873593) & UINT32_MASK
    hashed = torch.zeros((rows, width), dtype=torch.int64, device=seeds.device)
    for key in keys:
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


# murmur_hash32(seed 831001, position 0, column 1) under SGLang's reference
# semantics. SGLang pins the same function in test/registered/cpu/test_sampling.py,
# so this value belongs to the algorithm, not to this mirror.
WARMUP_HASH = 564067429


def warmup_npu_sampling(device: torch.device) -> None:
    """Fail at startup instead of on the first request if NPU sampling breaks."""
    seeds = torch.tensor([831001], dtype=torch.long, device=device)
    positions = torch.tensor([0], dtype=torch.long, device=device)
    columns = torch.tensor([1], dtype=torch.long, device=device)
    hashed = murmur_hash32(seeds, positions, columns)
    # A wrong hash is silent: shapes stay valid while the token stream diverges,
    # which is exactly the failure this file exists to prevent.
    if int(hashed[0, 0]) != WARMUP_HASH:
        raise RuntimeError(
            f"YuE2 NPU sampling warmup hashed {int(hashed[0, 0])}, expected {WARMUP_HASH}"
        )
    else:
        pass
    # masked_scores hands the sampler bfloat16 or float32 depending on the mode.
    for dtype in (torch.float32, torch.bfloat16):
        logprobs = torch.tensor([[0.0, -1.0, -2.0, -3.0]], dtype=dtype, device=device)
        sampled = multinomial_with_seed_npu(logprobs, seeds, positions)
        if sampled.shape != (1, 1):
            raise RuntimeError(
                f"YuE2 NPU sampling warmup returned {sampled.shape} for {dtype}"
            )
        else:
            pass
