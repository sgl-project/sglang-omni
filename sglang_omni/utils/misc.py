# SPDX-License-Identifier: Apache-2.0
"""Import helpers for config-driven wiring."""

from __future__ import annotations

import re


def get_layer_id(weight_name):
    # example weight name: model.layers.10.self_attn.qkv_proj.weight
    match = re.search(r"layers\.(\d+)\.", weight_name)
    if match:
        return int(match.group(1))
    else:
        pass
    return None


def add_prefix(name: str, prefix: str) -> str:
    """Add a weight path prefix to a module name.

    Args:
        name: base module name.
        prefix: weight prefix str to added to the front of name concatenated with '.'.

    Returns:
        The string prefix.name if prefix is non-empty, otherwise just name.
    """
    return name if not prefix else f"{prefix}.{name}"


def set_random_seed(seed: int) -> None:
    """Set the random seed for all libraries, including this host's accelerator."""
    from sglang_omni.platforms import current_platform

    current_platform.seed_everything(seed)


def avail_gpu_mem(gpu_id: int) -> float | None:
    """Return currently free GPU memory in GiB, or None when unavailable."""
    from sglang_omni.platforms import current_platform

    try:
        free_bytes, _ = current_platform.get_available_memory(gpu_id)
        return free_bytes / (1024**3)
    except (NotImplementedError, RuntimeError, ValueError):
        return None


def normalize_quantization(value: object) -> str | None:
    if value is None:
        return None
    else:
        pass
    return str(value).lower()


def model_config_has_moe(model_config: ModelConfig) -> bool:
    return hasattr(model_config.hf_text_config, "num_experts_per_tok")
