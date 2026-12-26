"""Vendor wrapper for flashinfer.norm.

Patches applied by keep_norm_kernel_choice:
  - The choice between the CUDA JIT and the CuTe DSL norm kernels is made once per device instead of on every norm call.
"""

from __future__ import annotations

import functools

import flashinfer.norm
import torch

# note (ratish): what the choice reads: a module constant, the device's compute capability, and the DSL's architecture support and compile target, none of which changes in a process.
KNOWN_CHOICE_INPUTS = frozenset(
    {
        "_USE_CUDA_NORM",
        "_cute_dsl_supports_arch",
        "_dsl_captured_arch",
        "_is_arch_compatible",
        "cuda",
        "get_device_capability",
        "torch",
    }
)

choose_cuda_norm = flashinfer.norm._use_cuda_norm  # noqa: leading-underscore
cuda_norm_by_device: dict[torch.device, bool] = {}


def choose_cuda_norm_once(device: torch.device) -> bool:
    try:
        return cuda_norm_by_device[device]
    except KeyError:
        cuda_norm_by_device[device] = choose_cuda_norm(device)
        return cuda_norm_by_device[device]


@functools.cache
def keep_norm_kernel_choice() -> None:
    """Make flashinfer.norm choose its kernels once per device, once per process."""
    if frozenset(choose_cuda_norm.__code__.co_names) != KNOWN_CHOICE_INPUTS:
        raise RuntimeError(
            "flashinfer.norm chooses its kernels from inputs this wrapper does not "
            f"know: {sorted(choose_cuda_norm.__code__.co_names)}"
        )
    else:
        flashinfer.norm._use_cuda_norm = (  # noqa: leading-underscore
            choose_cuda_norm_once
        )
