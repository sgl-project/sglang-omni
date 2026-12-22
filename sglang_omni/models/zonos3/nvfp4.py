# SPDX-License-Identifier: Apache-2.0
"""Load Zonos3 NVFP4 experts as BF16 and account for their expanded size."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open

PACKED_SUFFIX = "_packed"
BLOCK_SCALE_SUFFIX = "_block_scale"
GLOBAL_SCALE_SUFFIX = "_global_scale"
# note (gabrielclark3330): Each packed byte expands into two BF16 weights. Neither scale tensor survives loading.
LOADED_BYTE_DELTA = {PACKED_SUFFIX: 3, BLOCK_SCALE_SUFFIX: -1, GLOBAL_SCALE_SUFFIX: -4}
COLUMNS_PER_BLOCK = 16
EXPERTS_PER_CHUNK = 16
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def expert_suffix(name: str) -> str | None:
    if ".experts." in name:
        return next(
            (suffix for suffix in LOADED_BYTE_DELTA if name.endswith(suffix)), None
        )
    else:
        return None


def expert_size_delta_bytes(path: Path) -> int:
    """Read only the safetensors header during GPU placement."""
    with safe_open(path, framework="pt") as checkpoint:
        return sum(
            LOADED_BYTE_DELTA[suffix]
            * math.prod(checkpoint.get_slice(name).get_shape())
            for name in checkpoint.keys()
            if (suffix := expert_suffix(name)) is not None
        )


def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Decode low nibble first, with one E4M3 scale per block and one FP32 scale per expert."""
    expert_count, row_count, packed_columns = packed.shape
    column_count = packed_columns * 2
    if (
        column_count % COLUMNS_PER_BLOCK
        or block_scale.shape
        != (expert_count, row_count, column_count // COLUMNS_PER_BLOCK)
        or global_scale.shape != (expert_count,)
    ):
        raise ValueError(
            f"Incompatible NVFP4 tensor shapes: {packed.shape}, {block_scale.shape}, {global_scale.shape}"
        )
    else:
        magnitudes = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=device)
    values = torch.cat((magnitudes, -magnitudes))
    weights = torch.empty(
        (expert_count, row_count, column_count), device=device, dtype=torch.bfloat16
    )
    for start in range(0, expert_count, EXPERTS_PER_CHUNK):
        chunk = slice(start, start + EXPERTS_PER_CHUNK)
        packed_bytes = packed[chunk].to(device)
        codes = torch.stack((packed_bytes & 15, packed_bytes >> 4), dim=-1)
        blocks = values[codes.int()].reshape(
            *packed_bytes.shape[:2], -1, COLUMNS_PER_BLOCK
        )
        scales = (
            block_scale[chunk].to(device=device, dtype=torch.float32)
            * global_scale[chunk].to(device=device, dtype=torch.float32)[:, None, None]
        )
        weights[chunk].copy_((blocks * scales[..., None]).flatten(-2))
    return weights


def plain_expert_weights(
    weights: Iterable[tuple[str, torch.Tensor]], device: torch.device
) -> Iterator[tuple[str, torch.Tensor]]:
    """Reassemble interleaved expert tensors before translating export names."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        suffix = expert_suffix(name)
        if suffix is None:
            yield name, tensor
        else:
            matrix_name = name.removesuffix(suffix)
            parts = pending.setdefault(matrix_name, {})
            parts[suffix] = tensor
            if len(parts) < len(LOADED_BYTE_DELTA):
                continue
            else:
                pending.pop(matrix_name)
                yield matrix_name, dequantize_nvfp4(
                    parts[PACKED_SUFFIX],
                    parts[BLOCK_SCALE_SUFFIX],
                    parts[GLOBAL_SCALE_SUFFIX],
                    device,
                )
    if pending:
        missing = sorted(
            name + suffix
            for name, parts in pending.items()
            for suffix in LOADED_BYTE_DELTA.keys() - parts.keys()
        )
        raise ValueError(f"checkpoint is missing NVFP4 tensors: {missing}")
    else:
        pass
