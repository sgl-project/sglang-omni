# SPDX-License-Identifier: Apache-2.0
"""Device dispatch for request-seeded categorical draws."""

import torch
from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32
from sglang.srt.layers.sampler import (
    multinomial_with_seed as sglang_multinomial_with_seed,
)

from sglang_omni.platforms import current_platform
from sglang_omni.sampling.murmur_hash import UINT32_MASK, murmur_hash32_pytorch

if current_platform.is_npu():
    import torch_npu
else:
    pass


def multinomial_with_seed(
    scores: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw one column per row of logits or log probabilities, returning shape [batch].

    Shared token_ids [width] key the noise by original ID. The result is always a column index.
    Before NPU graph capture, call hash_shift_constants(scores.device) outside the compiled region.
    """
    assert scores.ndim == 2 and scores.shape[1] > 0
    assert seeds.shape == positions.shape == (scores.shape[0],)
    assert seeds.device == positions.device == scores.device
    assert token_ids is None or (
        token_ids.shape == (scores.shape[1],) and token_ids.device == scores.device
    )
    if scores.shape[0] == 0:
        return scores.new_empty((0,), dtype=torch.long)
    elif scores.device.type == "npu":
        return sample_with_columns(scores, seeds, positions, token_ids)
    else:
        # SGLang's hash kernel reads consecutive elements without stride arguments.
        positions = positions.contiguous()
        seeds = seeds.contiguous()
    if token_ids is None:
        return sglang_multinomial_with_seed(scores, seeds, positions).view(-1)
    else:
        return sample_with_columns(scores, seeds, positions, token_ids.contiguous())


@torch.compile(dynamic=True, disable=current_platform.is_npu())
def sample_with_columns(
    scores: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    token_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Match SGLang's FP64 draw for explicit columns and Ascend's signed hash path."""
    if scores.device.type == "npu":
        columns = (
            torch.arange(scores.shape[1], device=scores.device)
            if token_ids is None
            else token_ids
        )
        hashes = murmur_hash32_pytorch(seeds, positions, columns)
        noise = torch_npu.npu_dtype_cast(hashes, torch.float64)
        scores = torch_npu.npu_dtype_cast(scores, torch.float64)
    else:
        assert token_ids is not None
        hashes = murmur_hash32(seeds.to(torch.uint64), positions, token_ids)
        noise = hashes.to(torch.float64)
        scores = scores.to(torch.float64)

    noise.div_(UINT32_MASK)
    noise.log_().clamp_(min=torch.finfo(torch.float64).min, max=-(2.0**-32)).neg_()
    noise.log_().neg_()
    noise.add_(scores)
    return torch.argmax(noise, dim=1)
