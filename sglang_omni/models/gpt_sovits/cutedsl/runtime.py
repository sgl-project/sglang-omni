# SPDX-License-Identifier: Apache-2.0
"""Which GPUs the CuTe DSL kernels run on and what they may use there, without importing CUTLASS."""

from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec

import torch

HAS_CUTE_DSL = find_spec("cutlass") is not None
# note (XXXXRT666): the block layouts are measured up to this many rows on an H200, a 4090 and a 5090; larger batches take the Triton path.
MAX_DECODE_ROWS = 128
# note (XXXXRT666): the generator kernels average the outputs of this many residual blocks.
RESIDUAL_BRANCHES = 3


@dataclass(frozen=True)
class KernelTarget:
    """What the kernels may use on the GPUs from one compute capability on. dependent_launches lets a kernel start before the one ahead of it ends, warpgroup_multiply is wgmma, half_sums adds short products in FP16, which GeForce GPUs do twice as fast, and byte_multiply is mma.sync on FP8."""

    architecture: str
    dependent_launches: bool
    warpgroup_multiply: bool
    half_sums: bool
    byte_multiply: bool


# note (XXXXRT666): by the oldest compute capability, newest first. Only GPUs of the same major one share a target.
KERNEL_TARGETS = {
    (12, 0): KernelTarget(
        architecture="sm_120",
        dependent_launches=True,
        warpgroup_multiply=False,
        half_sums=True,
        byte_multiply=True,
    ),
    # note (XXXXRT666): FP16 and FP32 sums have not been compared on a B200.
    (10, 0): KernelTarget(
        architecture="sm_100",
        dependent_launches=True,
        warpgroup_multiply=False,
        half_sums=False,
        byte_multiply=True,
    ),
    (9, 0): KernelTarget(
        architecture="sm_90a",
        dependent_launches=True,
        warpgroup_multiply=True,
        half_sums=False,
        byte_multiply=True,
    ),
    (8, 9): KernelTarget(
        architecture="sm_89",
        dependent_launches=False,
        warpgroup_multiply=False,
        half_sums=True,
        byte_multiply=True,
    ),
    (8, 0): KernelTarget(
        architecture="sm_80",
        dependent_launches=False,
        warpgroup_multiply=False,
        half_sums=True,
        byte_multiply=False,
    ),
}


@dataclass(frozen=True)
class BlockLimits:
    """What decides how a launch is cut into blocks: the SMs of the GPU, and the bytes of shared memory that one block may take."""

    processors: int
    shared_memory: int


def find_target(capability: tuple[int, int]) -> KernelTarget | None:
    """The newest target that GPUs of this compute capability run."""
    return next(
        (
            target
            for oldest, target in KERNEL_TARGETS.items()
            if capability[0] == oldest[0] and capability >= oldest
        ),
        None,
    )


@cache
def supports_cute_dsl(device: torch.device) -> bool:
    return (
        HAS_CUTE_DSL
        and device.type == "cuda"
        and find_target(torch.cuda.get_device_capability(device)) is not None
    )


@cache
def kernel_target() -> KernelTarget:
    """The target of the current device."""
    target = find_target(torch.cuda.get_device_capability())
    assert target is not None
    return target


@cache
def block_limits() -> BlockLimits:
    """The limits of the current device."""
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return BlockLimits(
        processors=properties.multi_processor_count,
        shared_memory=properties.shared_memory_per_block_optin,
    )
