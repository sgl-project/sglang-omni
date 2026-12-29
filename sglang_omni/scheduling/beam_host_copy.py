# SPDX-License-Identifier: Apache-2.0
"""Device-to-host reads of a beam step's small tensors, queued when the step launches and read when it commits."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# The tensors one copy carries: one flat list per tensor, ints for integer tensors and floats for floating ones, as tolist() gives them.
HostValues = list[int] | list[float]


@dataclass(kw_only=True)
class StagedHostCopy:
    """Tensors flattened into one host buffer; copied is the event behind the copy until the values are read."""

    host_buffer: torch.Tensor
    sizes: list[int]
    is_integer: list[bool]
    copied: torch.cuda.Event | None


class HostCopyQueue:
    """Copies small device tensors to pinned host memory behind an event, so neither the launch nor the commit waits for the whole stream."""

    def __init__(self) -> None:
        # note (zhumengzhiren): an event is created at its first record, which waits while another thread is inside the CUDA runtime, so events are reused.
        self.free_events: list[torch.cuda.Event] = []

    def stage(self, *tensors: torch.Tensor) -> StagedHostCopy:
        """Queue one copy of tensors' current values; tensors may be written after this returns."""
        flat_tensors = [tensor.reshape(-1) for tensor in tensors]
        if all(tensor.dtype == flat_tensors[0].dtype for tensor in flat_tensors):
            packed = torch.cat(flat_tensors)
        else:
            # Token ids, rows, slots and counts are far below 2**53, so float64 carries them exactly.
            packed = torch.cat([tensor.to(torch.float64) for tensor in flat_tensors])
        if packed.device.type == "cuda":
            host_buffer = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
            host_buffer.copy_(packed, non_blocking=True)
            copied = self.free_events.pop() if self.free_events else torch.cuda.Event()
            copied.record()
        else:
            host_buffer = packed
            copied = None
        return StagedHostCopy(
            host_buffer=host_buffer,
            sizes=[tensor.numel() for tensor in flat_tensors],
            is_integer=[not tensor.is_floating_point() for tensor in flat_tensors],
            copied=copied,
        )

    def read(self, staged: StagedHostCopy) -> list[HostValues]:
        """The staged tensors' values, waiting only for their own copy."""
        if staged.copied is not None:
            staged.copied.synchronize()
            self.free_events.append(staged.copied)
            staged.copied = None
        else:
            pass
        flat_values = staged.host_buffer.tolist()
        values: list[HostValues] = []
        start = 0
        for size, is_integer in zip(staged.sizes, staged.is_integer):
            chunk = flat_values[start : start + size]
            values.append(
                [int(value) for value in chunk]
                if is_integer
                else [float(value) for value in chunk]
            )
            start += size
        return values

    def discard(self, staged: StagedHostCopy) -> None:
        """Drop a copy nobody reads; its event goes back to the pool, where the next record replaces its work."""
        if staged.copied is not None:
            self.free_events.append(staged.copied)
            staged.copied = None
        else:
            pass


__all__ = ["HostCopyQueue", "HostValues", "StagedHostCopy"]
