# SPDX-License-Identifier: Apache-2.0
"""Runs the CuTe DSL tests with the kernels of every GPU that the current one can stand in for."""

from __future__ import annotations

import gc
import sys
from collections.abc import Iterator
from dataclasses import replace
from types import ModuleType

import pytest
import torch

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    KERNEL_TARGETS,
    block_limits,
    find_target,
)

KERNEL_PACKAGE = "sglang_omni.models.gpt_sovits.cutedsl"
# note (XXXXRT666): the shared memory of a block on an RTX 30, an RTX 40, an H200, a B200 and an RTX 50.
SHARED_MEMORY = {
    (8, 0): 99 * 1024,
    (8, 9): 99 * 1024,
    (9, 0): 227 * 1024,
    (10, 0): 227 * 1024,
    (12, 0): 99 * 1024,
}


def kernel_modules() -> list[ModuleType]:
    return [
        module
        for name, module in list(sys.modules.items())
        if name.startswith(KERNEL_PACKAGE)
    ]


def forget_kernels() -> None:
    """Clear what the kernel modules cached for the target before."""
    for module in kernel_modules():
        for value in vars(module).values():
            if hasattr(value, "cache_clear"):
                value.cache_clear()
            else:
                pass


@pytest.fixture(
    params=sorted(KERNEL_TARGETS), ids="compute_capability_{0[0]}{0[1]}".format
)
def each_kernel_target(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Allow the kernels only what they may use on the GPUs of one target."""
    own = find_target(torch.cuda.get_device_capability())
    assert own is not None
    oldest = next(key for key, target in KERNEL_TARGETS.items() if target == own)
    wanted = KERNEL_TARGETS[request.param]
    if (
        wanted.dependent_launches > own.dependent_launches
        or wanted.warpgroup_multiply > own.warpgroup_multiply
        or wanted.byte_multiply > own.byte_multiply
        or SHARED_MEMORY[request.param] > block_limits().shared_memory
    ):
        pytest.skip("the current GPU lacks a feature of this target")
    else:
        stand_in = replace(wanted, architecture=own.architecture)
        limits = replace(block_limits(), shared_memory=SHARED_MEMORY[request.param])
        monkeypatch.setitem(KERNEL_TARGETS, oldest, stand_in)
        for module in kernel_modules():
            if hasattr(module, "block_limits"):
                monkeypatch.setattr(module, "block_limits", lambda: limits)
            else:
                pass
        forget_kernels()
        yield
        forget_kernels()
        # note (XXXXRT666): a graph of this test that the garbage collector destroys during a later capture would invalidate that capture.
        gc.collect()
