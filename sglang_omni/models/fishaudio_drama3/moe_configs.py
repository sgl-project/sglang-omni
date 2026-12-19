# SPDX-License-Identifier: Apache-2.0
"""Tuned fused-MoE Triton configs for the Drama 3 experts on H100 and RTX 4090.

sglang has no config for this expert shape, so its kernel runs one 64-row tile
that is mostly padding at Drama 3 token counts. The configs choose tiling only.
"""

from __future__ import annotations

import logging
import os
from functools import partial

import triton
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config

logger = logging.getLogger(__name__)

DEVICE_NAME = "NVIDIA H100 80GB HBM3"
RTX_4090 = "NVIDIA GeForce RTX 4090"
TRITON_VERSION = "3.8.0"
# note (Wenyao Gao): (E, N, dtype, block_n, block_k) as sglang's get_moe_configs
# receives them.
EXPERT_SHAPE = (256, 512, "fp8_w8a8", 128, 128)
RTX_4090_TP2_SHAPE = (256, 256, "fp8_w8a8", 128, 128)

# note (Wenyao Gao): sglang's get_default_config for this shape, which does not
# depend on M; token counts that were not tuned keep it.
DEFAULT_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 3,
}
DEFAULT_TOKEN_COUNTS = (24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 4096)


def tuned_tile(block_size_m: int, group_size_m: int) -> dict[str, int]:
    return {
        "BLOCK_SIZE_M": block_size_m,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": group_size_m,
        "num_warps": 4,
        "num_stages": 3,
    }


# note (Wenyao Gao): tuned with sglang's fused_moe_triton tuning script on one H100
# 80GB HBM3 under Triton 3.8.0; keys are token counts M. Decode runs one token per
# running request (up to 64 at concurrency 64); a prefill runs every prompt token of
# its batch (about 200 at concurrency 16, 500 to 1,000 at concurrency 64).
TUNED_CONFIGS: dict[int, dict[str, int]] = {
    8: tuned_tile(16, 64),
    16: tuned_tile(16, 64),
    24: tuned_tile(16, 16),
    32: tuned_tile(16, 16),
    40: tuned_tile(16, 16),
    48: tuned_tile(16, 32),
    56: tuned_tile(16, 16),
    64: tuned_tile(16, 32),
    128: tuned_tile(16, 1),
    256: tuned_tile(16, 1),
    512: tuned_tile(32, 16),
    1024: tuned_tile(64, 32),
}

# note (Wenyao Gao): sglang serves the key nearest to M and breaks a tie by key
# order, so the default counts come first even where a tuned tile replaces them.
CONFIGS = {
    **{token_count: DEFAULT_CONFIG for token_count in DEFAULT_TOKEN_COUNTS},
    **TUNED_CONFIGS,
}

# note (RobinWitch): Adjacent keys keep the nearest-tile lookup on the default from 17 rows onward. The two projections share the expert sort and its row tile.
RTX_4090_TILE = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 1,
    "num_warps": 2,
}
RTX_4090_UP = {16: {**RTX_4090_TILE, "num_stages": 4}, 17: DEFAULT_CONFIG}
RTX_4090_DOWN = {16: {**RTX_4090_TILE, "num_stages": 2}, 17: DEFAULT_CONFIG}


SGLANG_GET_MOE_CONFIGS = fused_moe_triton_config.get_moe_configs


def get_moe_configs(
    E: int,
    N: int,
    dtype: str | None,
    block_n: int | None = 0,
    block_k: int | None = 0,
    per_channel_quant: bool = False,
    down_moe: bool = False,
    *,
    device_name: str,
) -> dict[int, dict[str, int]] | None:
    """Keep the H100 down-projection fallback and tune each TP2 projection on RTX 4090."""
    if device_name == RTX_4090:
        expert_shape = RTX_4090_TP2_SHAPE
        configs = RTX_4090_DOWN if down_moe else RTX_4090_UP
    else:
        expert_shape = EXPERT_SHAPE
        configs = None if down_moe else CONFIGS
    if (
        configs is not None
        and (E, N, dtype, block_n, block_k) == expert_shape
        and not per_channel_quant
        and not fused_moe_triton_config.get_exec().deterministic.enable_deterministic_inference
    ):
        return configs
    else:
        return SGLANG_GET_MOE_CONFIGS(
            E,
            N,
            dtype,
            block_n,
            block_k,
            per_channel_quant=per_channel_quant,
            down_moe=down_moe,
        )


def install_tuned_moe_configs() -> None:
    """Install only on validated devices, respecting explicit RTX 4090 config directories."""
    device_name = fused_moe_triton_config.get_device_name()
    if (
        device_name not in (DEVICE_NAME, RTX_4090)
        or triton.__version__ != TRITON_VERSION
        or (device_name == RTX_4090 and "SGLANG_MOE_CONFIG_DIR" in os.environ)
    ):
        logger.info(
            f"Drama 3 fused MoE: no tuned configs for {device_name} "
            f"under Triton {triton.__version__}"
        )
    else:
        fused_moe_triton_config.get_moe_configs = partial(
            get_moe_configs, device_name=device_name
        )
        token_counts = (
            "1-16 (TP2)" if device_name == RTX_4090 else sorted(TUNED_CONFIGS)
        )
        logger.info(
            f"Drama 3 fused MoE: {device_name} tuned token counts {token_counts}"
        )
