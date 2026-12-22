# SPDX-License-Identifier: Apache-2.0
"""Read expert weights a checkpoint stores in NVFP4 as the bf16 weights they stand for.

A stored matrix is three tensors under the plain tensor's name plus a suffix: packed e2m1 codes (two a byte, the even column in the low four bits), one e4m3 scale per 16 columns of a row, and one fp32 scale per expert.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

PACKED_SUFFIX = "_packed"
BLOCK_SCALE_SUFFIX = "_block_scale"
GLOBAL_SCALE_SUFFIX = "_global_scale"
NVFP4_SUFFIXES = (PACKED_SUFFIX, BLOCK_SCALE_SUFFIX, GLOBAL_SCALE_SUFFIX)
EXPERT_NAME_FRAGMENT = ".experts."
# Bytes the loaded bf16 matrix adds for each element of a stored tensor: a packed byte holds two weights of two bytes, and the scales are dropped.
NVFP4_LOADED_BYTE_CHANGES = {
    PACKED_SUFFIX: 3,
    BLOCK_SCALE_SUFFIX: -1,
    GLOBAL_SCALE_SUFFIX: -4,
}
# Columns that share one block scale.
GROUP_SIZE = 16
# The eight magnitudes of e2m1; a code's low three bits index them and bit 3 is the sign.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Experts converted at a time, which bounds the memory of the conversion.
EXPERTS_PER_STEP = 16


def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """The bf16 [experts, rows, columns] weight of packed [experts, rows, columns / 2], block_scale [experts, rows, columns / 16] and global_scale [experts], computed on device and returned on the CPU."""
    magnitudes = torch.tensor(E2M1_MAGNITUDES, device=device)
    weights: list[torch.Tensor] = []
    for start in range(0, packed.shape[0], EXPERTS_PER_STEP):
        stop = start + EXPERTS_PER_STEP
        bytes_of_step = packed[start:stop].to(device)
        codes = torch.stack((bytes_of_step & 15, bytes_of_step >> 4), dim=-1).flatten(
            -2
        )
        magnitude = magnitudes[(codes & 7).long()]
        values = torch.where((codes & 8) != 0, -magnitude, magnitude)
        scale = (
            block_scale[start:stop].to(device).float()
            * global_scale[start:stop].to(device).float()[:, None, None]
        )
        weight = values.unflatten(-1, (-1, GROUP_SIZE)) * scale[..., None]
        weights.append(weight.flatten(-2).to(torch.bfloat16).cpu())
    return torch.cat(weights)


def plain_expert_weights(
    weights: Iterable[tuple[str, torch.Tensor]], device: torch.device
) -> Iterator[tuple[str, torch.Tensor]]:
    """The checkpoint's tensors with every NVFP4 expert matrix as one bf16 tensor under its plain name, yielded once its three tensors arrived."""
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        suffix = next(
            (suffix for suffix in NVFP4_SUFFIXES if name.endswith(suffix)), None
        )
        if suffix is None or EXPERT_NAME_FRAGMENT not in name:
            yield name, tensor
            continue
        else:
            pass
        plain_name = name.removesuffix(suffix)
        parts.setdefault(plain_name, {})[suffix] = tensor
        if len(parts[plain_name]) == len(NVFP4_SUFFIXES):
            matrix = parts.pop(plain_name)
            yield plain_name, dequantize_nvfp4(
                matrix[PACKED_SUFFIX],
                matrix[BLOCK_SCALE_SUFFIX],
                matrix[GLOBAL_SCALE_SUFFIX],
                device,
            )
        else:
            pass
    if parts:
        raise ValueError(f"checkpoint is missing NVFP4 tensors of {sorted(parts)}")
    else:
        pass
