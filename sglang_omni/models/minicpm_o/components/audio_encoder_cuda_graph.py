# SPDX-License-Identifier: Apache-2.0
"""Bucketed device graphs for the MiniCPM-o offline audio encoder, captured at startup and replayed with padding to the nearest (rows, mel frames) bucket."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import torch

from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)
from sglang_omni.utils.device import has_device_streams

logger = logging.getLogger(__name__)

# note (Jiaxuan Huang): five one-second attention chunks per step keeps a full 30-second window at six frame buckets.
MEL_FRAME_BUCKET_STEP = 500
# note (Jiaxuan Huang): capture runs after the thinker sizes its KV pool, so this headroom is what stays free for runtime activations.
CAPTURE_MIN_FREE_BYTES = 3 * 1024**3
CAPTURE_WARMUP_ITERATIONS = 3


class PaddedAudioEncoder(Protocol):
    def __call__(
        self,
        wavforms: torch.Tensor,
        lens: torch.Tensor,
        original_mel_frame_counts: torch.Tensor | None,
        chunk_mask: torch.Tensor,
    ) -> torch.Tensor: ...


@dataclass(kw_only=True)
class CapturedGraph:
    graph: ReplayableGraph
    static_mel: torch.Tensor
    static_lens: torch.Tensor
    static_mel_frame_counts: torch.Tensor
    static_out: torch.Tensor


def batch_buckets(max_batch_size: int) -> tuple[int, ...]:
    """Powers of two below max_batch_size, then max_batch_size itself."""
    limit = max(max_batch_size, 1)
    buckets: list[int] = []
    size = 1
    while size < limit:
        buckets.append(size)
        size *= 2
    buckets.append(limit)
    return tuple(buckets)


def mel_frame_buckets(max_mel_frames: int) -> tuple[int, ...]:
    """Frame buckets every MEL_FRAME_BUCKET_STEP up to one encoder window."""
    buckets = list(
        range(MEL_FRAME_BUCKET_STEP, max_mel_frames + 1, MEL_FRAME_BUCKET_STEP)
    )
    if not buckets or buckets[-1] != max_mel_frames:
        buckets.append(max_mel_frames)
    else:
        pass
    return tuple(buckets)


def fit_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    """Smallest bucket that holds value, or None."""
    if value < 1:
        return None
    else:
        pass
    for bucket in buckets:
        if bucket >= value:
            return bucket
        else:
            pass
    return None


class MiniCPMOAudioEncoderCudaGraphRunner:
    """Replays the padded encoder forward per captured bucket; shapes outside the buckets return None and stay eager."""

    def __init__(
        self,
        encode_padded: PaddedAudioEncoder,
        chunk_masks: dict[int, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
        num_mel_bins: int,
        max_batch_size: int,
        max_mel_frames: int,
        max_batch_mel_frames: int | None,
    ) -> None:
        self.encode_padded: PaddedAudioEncoder = encode_padded
        self.chunk_masks: dict[int, torch.Tensor] = chunk_masks
        self.device: torch.device = device
        self.dtype: torch.dtype = dtype
        self.num_mel_bins: int = num_mel_bins
        self.batch_buckets: tuple[int, ...] = batch_buckets(max_batch_size)
        self.mel_frame_buckets: tuple[int, ...] = mel_frame_buckets(max_mel_frames)
        self.max_batch_mel_frames: int | None = max_batch_mel_frames
        self.graph_backend: DeviceGraphBackend | None = (
            current_platform.get_device_graph_backend(device)
            if has_device_streams(device)
            else None
        )
        self.graphs: dict[tuple[int, int], CapturedGraph] = {}

    @property
    def captured_buckets(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted(self.graphs))

    def capture(
        self, rows: int, frames: int, pool: DeviceGraphPool, warmup: torch.Stream
    ) -> CapturedGraph:
        assert self.graph_backend is not None
        device_module = torch.get_device_module(self.device)
        static_mel = torch.zeros(
            rows, self.num_mel_bins, frames, device=self.device, dtype=self.dtype
        )
        static_lens = torch.full((rows,), frames, device=self.device, dtype=torch.long)
        static_mel_frame_counts = static_lens.clone()
        chunk_mask = self.chunk_masks[(frames - 1) // 2 + 1]

        warmup.wait_stream(device_module.current_stream(self.device))
        with device_module.stream(warmup):
            for _ in range(CAPTURE_WARMUP_ITERATIONS):
                self.encode_padded(
                    static_mel, static_lens, static_mel_frame_counts, chunk_mask
                )
        warmup.synchronize()

        capture_entry_stream = device_module.current_stream(self.device)
        try:
            with self.graph_backend.capture(
                pool=pool, thread_local_errors=True
            ) as graph:
                static_out = self.encode_padded(
                    static_mel, static_lens, static_mel_frame_counts, chunk_mask
                )
        finally:
            device_module.set_stream(capture_entry_stream)
        return CapturedGraph(
            graph=graph,
            static_mel=static_mel,
            static_lens=static_lens,
            static_mel_frame_counts=static_mel_frame_counts,
            static_out=static_out,
        )

    @torch.no_grad()
    def capture_all(self) -> None:
        """Capture every bucket inside the batch frame budget; a bucket that does not fit in memory stays eager."""
        if self.graph_backend is None:
            return
        else:
            pass
        device_module = torch.get_device_module(self.device)
        pool = self.graph_backend.graph_pool_handle()
        warmup = device_module.Stream(device=self.device)
        # note (Jiaxuan Huang): largest first, so every later capture fits in the shared pool the first one sized.
        keys = [
            (rows, frames)
            for frames in reversed(self.mel_frame_buckets)
            for rows in reversed(self.batch_buckets)
            if self.max_batch_mel_frames is None
            or rows * frames <= self.max_batch_mel_frames
        ]
        skipped: list[tuple[int, int]] = []
        with device_module.device(self.device):
            for rows, frames in keys:
                free_bytes, _ = device_module.mem_get_info(self.device)
                if free_bytes < CAPTURE_MIN_FREE_BYTES:
                    skipped.append((rows, frames))
                    continue
                else:
                    pass
                try:
                    self.graphs[(rows, frames)] = self.capture(
                        rows, frames, pool, warmup
                    )
                except torch.OutOfMemoryError as exc:
                    logger.warning(
                        f"MiniCPM-o audio encoder graph rows={rows} frames={frames} ran out of memory during capture and stays eager: {exc}"
                    )
                    skipped.append((rows, frames))
        logger.info(
            f"MiniCPM-o audio encoder graphs: {len(self.graphs)} captured, {len(skipped)} eager {skipped} (rows={self.batch_buckets}, frames={self.mel_frame_buckets})"
        )

    @torch.no_grad()
    def run(
        self,
        mel: torch.Tensor,
        lens: torch.Tensor,
        mel_frame_counts: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Pooled embeddings [rows, pooled, hidden] for mel [rows, bins, frames], padded along pooled to the bucket; None when no captured bucket fits."""
        rows, num_mel_bins, frames = mel.shape
        rows_bucket = fit_bucket(rows, self.batch_buckets)
        frames_bucket = fit_bucket(frames, self.mel_frame_buckets)
        entry = (
            self.graphs.get((rows_bucket, frames_bucket))
            if rows_bucket is not None and frames_bucket is not None
            else None
        )
        if entry is None or num_mel_bins != self.num_mel_bins:
            return None
        else:
            pass
        # note (Jiaxuan Huang): the encoder stage runs batches serially on one thread, so the static buffers need no lock.
        entry.static_mel.zero_()
        entry.static_mel[:rows, :, :frames].copy_(mel)
        # note (Jiaxuan Huang): padded rows keep one valid zero frame so no attention row is fully masked; their outputs are dropped.
        entry.static_lens.fill_(1)
        entry.static_lens[:rows].copy_(lens)
        entry.static_mel_frame_counts.fill_(1)
        if mel_frame_counts is None:
            entry.static_mel_frame_counts[:rows].fill_(frames)
        else:
            entry.static_mel_frame_counts[:rows].copy_(mel_frame_counts)
        entry.graph.replay()
        return entry.static_out[:rows].clone()
