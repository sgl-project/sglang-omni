# SPDX-License-Identifier: Apache-2.0
"""One graph pool and capture stream for the vocoder's graphs: the Flow's Euler solves
and HiFT's decode."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol

import numpy as np
import torch
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
from sglang.srt.utils import get_available_gpu_memory, is_pin_memory_available

from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph

logger = logging.getLogger(__name__)

CAPTURE_WARMUP_RUNS = 2


def row_tiers(max_rows: int) -> list[int]:
    """The decode ladder (1, 2, 3, 4, 6, 8, 12, then steps of 8) up to max_rows, which is
    always a tier."""
    return sorted(
        {
            rows
            for rows in (1, 2, 3, 4, 6, 8, 12, *range(16, max_rows + 1, 8))
            if rows <= max_rows
        }
        | {max_rows}
    )


class GraphSolve(Protocol):
    def __call__(self) -> torch.Tensor: ...


class SolveGraphCapture:
    """Captures the Flow's solve graphs and HiFT's decode graphs into one pool. They share
    it because a stream step replays one graph at a time, under the scheduler's state
    lock, and consumes its output on this stream (a clone or a host copy) first."""

    def __init__(
        self,
        backend: DeviceGraphBackend,
        *,
        device: torch.device,
        autocast_dtype: torch.dtype | None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.device_module = torch.get_device_module(device)
        self.autocast_dtype = autocast_dtype
        self.pool = backend.graph_pool_handle()
        self.stream = self.device_module.Stream(device=device)

    @contextmanager
    def capture_session(self, name: str, tier_frames: Sequence[int]) -> Iterator[None]:
        """One runner's captures with the collector frozen, their time and memory
        logged."""
        started = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device.type, self.device.index)
        # note (ratish): a collection during capture can free what a reference cycle
        # holds, an onnxruntime session among them, and invalidate the graph.
        with freeze_gc(enable_cudagraph_gc=False):
            yield
        after_mem = get_available_gpu_memory(self.device.type, self.device.index)
        logger.info(
            f"Fun-CosyVoice3 {name} graphs captured: tiers={list(tier_frames)} "
            f"frames, elapsed={time.perf_counter() - started:.2f} s, "
            f"mem usage={before_mem - after_mem:.2f} GB, avail mem={after_mem:.2f} GB."
        )

    def capture(
        self, solve: GraphSolve, *, autocast: bool = True
    ) -> tuple[ReplayableGraph, torch.Tensor]:
        """solve warmed on the capture stream, then captured into the shared pool, under
        the Flow's autocast or, for HiFT's float32 decode, none. Returns the graph and
        the output its replays write."""
        current_stream = self.device_module.current_stream(self.device)
        self.stream.wait_stream(current_stream)
        with (
            self.device_module.stream(self.stream),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=autocast,
            ),
        ):
            for _ in range(CAPTURE_WARMUP_RUNS):
                solve()
        current_stream.wait_stream(self.stream)
        self.device_module.synchronize(self.device)
        with (
            self.backend.capture(
                pool=self.pool, stream=self.stream, thread_local_errors=True
            ) as graph,
            torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=autocast,
            ),
        ):
            output = solve()
        self.device_module.synchronize(self.device)
        return graph, output


class StagedUploads:
    """Host vectors filled in turn and copied to one device vector. A vector is reused
    after its copy has run, which the stream does before the graph that reads it."""

    # note (XXXXRT): inference tensors, as the prefix warmup's are; others would compile the Flow's solve again at its first capture.
    @torch.inference_mode()
    def __init__(self, size: int, device: torch.device) -> None:
        self.device_vector = torch.zeros(size, dtype=torch.int64, device=device)
        self.host_vectors = [
            torch.empty(
                size, dtype=torch.int64, pin_memory=is_pin_memory_available(device)
            )
            for _ in range(2)
        ]
        device_module = torch.get_device_module(device)
        self.copy_done = [device_module.Event() for _ in self.host_vectors]
        self.turn = 0

    def next_host_vector(self) -> np.ndarray:
        self.turn = 1 - self.turn
        self.copy_done[self.turn].synchronize()
        return self.host_vectors[self.turn].numpy()

    @torch.inference_mode()
    def upload(self, size: int) -> None:
        self.device_vector[:size].copy_(
            self.host_vectors[self.turn][:size], non_blocking=True
        )
        self.copy_done[self.turn].record()
