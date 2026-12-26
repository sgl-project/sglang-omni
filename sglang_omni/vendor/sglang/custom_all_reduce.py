"""Vendor wrapper for sglang.srt.distributed.device_communicators.custom_all_reduce.

Patches applied by copy_inputs_of_expandable_segments:
  - With expandable segments on, dispatch_custom_allreduce builds CustomAllreduce to copy the inputs of a captured all-reduce into its own buffer, as upstream does on ROCm. CUDA IPC cannot export the memory of an expandable segment, so registering those inputs fails the graph capture.
This patch can be removed once CustomAllreduce reads the allocator settings on CUDA too.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
from sglang.srt.distributed.device_communicators import (
    custom_all_reduce as upstream_module,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
)
from torch.distributed import ProcessGroup

dispatch_by_platform = upstream_module.dispatch_custom_allreduce


def dispatch_by_segment_kind(
    group: ProcessGroup, device: torch.device
) -> Callable[..., object]:
    communicator_class = dispatch_by_platform(group, device)
    if (
        communicator_class is CustomAllreduce
        and upstream_module._allocator_settings().get("expandable_segments")
    ):
        return functools.partial(CustomAllreduce, enable_register_for_capturing=False)
    else:
        return communicator_class


@functools.cache
def copy_inputs_of_expandable_segments() -> None:
    """Make every custom all-reduce the process builds from now on follow the allocator's segment kind, once per process."""
    upstream_module.dispatch_custom_allreduce = dispatch_by_segment_kind
