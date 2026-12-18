# SPDX-License-Identifier: Apache-2.0
"""Host and device byte accounting for inter-stage streaming ingress buffers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, kw_only=True)
class StreamPayloadBytes:
    """Host and accelerator bytes attributed to one or more stream chunks."""

    host_bytes: int = 0
    device_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self.host_bytes + self.device_bytes

    def add(self, other: StreamPayloadBytes) -> StreamPayloadBytes:
        return StreamPayloadBytes(
            host_bytes=self.host_bytes + other.host_bytes,
            device_bytes=self.device_bytes + other.device_bytes,
        )

    def subtract(self, other: StreamPayloadBytes) -> StreamPayloadBytes:
        return StreamPayloadBytes(
            host_bytes=max(0, self.host_bytes - other.host_bytes),
            device_bytes=max(0, self.device_bytes - other.device_bytes),
        )


@dataclass(frozen=True, kw_only=True)
class StreamIngressStats:
    """Point-in-time byte and eviction summary for a stream ingress buffer."""

    request_count: int
    chunk_count: int
    host_bytes: int
    device_bytes: int
    peak_host_bytes: int
    peak_device_bytes: int
    evicted_request_count: int
    evicted_bytes: int


def measure_payload_bytes(payload: object) -> StreamPayloadBytes:
    """Measure host and device tensor/buffer bytes reachable from payload.

    Uses iterative traversal with object-id and tensor-storage deduplication so
    cyclic containers and views over shared tensor storage are never double
    counted.
    """
    host_bytes = 0
    device_bytes = 0
    seen_ids: set[int] = set()
    seen_tensor_ptrs: set[tuple[str, int, int]] = set()
    stack: list[object] = [payload]

    while stack:
        current = stack.pop()
        if current is None or isinstance(current, (bool, int, float, str)):
            continue
        else:
            pass
        obj_id = id(current)
        if obj_id in seen_ids:
            continue
        else:
            seen_ids.add(obj_id)

        if isinstance(current, torch.Tensor):
            nbytes = current.numel() * current.element_size()
            if nbytes <= 0:
                continue
            else:
                pass
            ptr_key = (str(current.device), int(current.data_ptr()), nbytes)
            if ptr_key in seen_tensor_ptrs:
                continue
            else:
                seen_tensor_ptrs.add(ptr_key)
            if current.device.type == "cpu":
                host_bytes += nbytes
            else:
                device_bytes += nbytes
        elif isinstance(current, (bytes, bytearray)):
            host_bytes += len(current)
        elif isinstance(current, memoryview):
            host_bytes += current.nbytes
        elif isinstance(current, np.ndarray):
            host_bytes += int(current.nbytes)
        elif isinstance(current, Mapping):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)
        else:
            pass

    return StreamPayloadBytes(host_bytes=host_bytes, device_bytes=device_bytes)


def measure_stream_item_bytes(item: object) -> StreamPayloadBytes:
    """Measure host and device bytes held by a StreamItem data and metadata."""
    data = getattr(item, "data", item)
    metadata = getattr(item, "metadata", None)
    if metadata is None:
        return measure_payload_bytes(data)
    else:
        return measure_payload_bytes((data, metadata))


class StreamIngressByteBudget:
    """Byte ledger and optional host/device budget for buffered stream ingress.

    Tracks live and peak host/device bytes per request and in aggregate.
    Eviction or throttling policy stays with the owning queue or scheduler.
    """

    def __init__(
        self,
        *,
        max_host_bytes: int | None = None,
        max_device_bytes: int | None = None,
    ) -> None:
        if max_host_bytes is not None and max_host_bytes < 1:
            raise ValueError("max_host_bytes must be >= 1 when set")
        else:
            pass
        if max_device_bytes is not None and max_device_bytes < 1:
            raise ValueError("max_device_bytes must be >= 1 when set")
        else:
            pass
        self.max_host_bytes = max_host_bytes
        self.max_device_bytes = max_device_bytes
        self.request_bytes: dict[str, StreamPayloadBytes] = {}
        self.request_chunks: dict[str, int] = {}
        self.host_bytes: int = 0
        self.device_bytes: int = 0
        self.chunk_count: int = 0
        self.peak_host_bytes: int = 0
        self.peak_device_bytes: int = 0
        self.evicted_request_count: int = 0
        self.evicted_bytes: int = 0

    def has_limit(self) -> bool:
        return self.max_host_bytes is not None or self.max_device_bytes is not None

    def record(self, request_id: str, item_bytes: StreamPayloadBytes) -> None:
        previous = self.request_bytes.get(request_id, StreamPayloadBytes())
        self.request_bytes[request_id] = previous.add(item_bytes)
        self.request_chunks[request_id] = self.request_chunks.get(request_id, 0) + 1
        self.host_bytes += item_bytes.host_bytes
        self.device_bytes += item_bytes.device_bytes
        self.chunk_count += 1
        if self.host_bytes > self.peak_host_bytes:
            self.peak_host_bytes = self.host_bytes
        else:
            pass
        if self.device_bytes > self.peak_device_bytes:
            self.peak_device_bytes = self.device_bytes
        else:
            pass

    def release_chunks(
        self,
        request_id: str,
        released_bytes: StreamPayloadBytes,
        chunk_count: int = 1,
    ) -> None:
        previous = self.request_bytes.get(request_id)
        if previous is None:
            return
        else:
            pass
        remaining = previous.subtract(released_bytes)
        delta_host = previous.host_bytes - remaining.host_bytes
        delta_device = previous.device_bytes - remaining.device_bytes
        self.host_bytes = max(0, self.host_bytes - delta_host)
        self.device_bytes = max(0, self.device_bytes - delta_device)
        prev_chunks = self.request_chunks.get(request_id, 0)
        released_chunks = min(prev_chunks, max(0, chunk_count))
        self.chunk_count = max(0, self.chunk_count - released_chunks)
        new_chunks = prev_chunks - released_chunks
        if new_chunks <= 0 and remaining.total_bytes == 0:
            self.request_bytes.pop(request_id, None)
            self.request_chunks.pop(request_id, None)
        else:
            self.request_bytes[request_id] = remaining
            self.request_chunks[request_id] = new_chunks

    def release_request(
        self, request_id: str, *, evicted: bool = False
    ) -> StreamPayloadBytes:
        released = self.request_bytes.pop(request_id, StreamPayloadBytes())
        released_chunks = self.request_chunks.pop(request_id, 0)
        self.host_bytes = max(0, self.host_bytes - released.host_bytes)
        self.device_bytes = max(0, self.device_bytes - released.device_bytes)
        self.chunk_count = max(0, self.chunk_count - released_chunks)
        if evicted:
            self.evicted_request_count += 1
            self.evicted_bytes += released.total_bytes
        else:
            pass
        return released

    def is_over_budget(self) -> bool:
        if self.max_host_bytes is not None and self.host_bytes > self.max_host_bytes:
            return True
        elif (
            self.max_device_bytes is not None
            and self.device_bytes > self.max_device_bytes
        ):
            return True
        else:
            return False

    def is_over_high_watermark(self, ratio: float = 0.8) -> bool:
        if not 0.0 < ratio <= 1.0:
            raise ValueError("High watermark ratio must be in (0, 1]")
        else:
            pass
        if (
            self.max_host_bytes is not None
            and self.host_bytes >= self.max_host_bytes * ratio
        ):
            return True
        elif (
            self.max_device_bytes is not None
            and self.device_bytes >= self.max_device_bytes * ratio
        ):
            return True
        else:
            return False

    def snapshot(self) -> StreamIngressStats:
        return StreamIngressStats(
            request_count=len(self.request_bytes),
            chunk_count=self.chunk_count,
            host_bytes=self.host_bytes,
            device_bytes=self.device_bytes,
            peak_host_bytes=self.peak_host_bytes,
            peak_device_bytes=self.peak_device_bytes,
            evicted_request_count=self.evicted_request_count,
            evicted_bytes=self.evicted_bytes,
        )


__all__ = [
    "StreamIngressByteBudget",
    "StreamIngressStats",
    "StreamPayloadBytes",
    "measure_payload_bytes",
    "measure_stream_item_bytes",
]
