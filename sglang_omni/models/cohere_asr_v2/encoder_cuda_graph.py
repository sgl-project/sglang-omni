# SPDX-License-Identifier: Apache-2.0
"""Replay the Cohere ASR v2 encoder and projector from CUDA graphs bucketed by batch and length."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import torch
from torch import nn

from sglang_omni.models.cohere_asr_v2.encoder import CohereAsrV2Encoder
from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)

logger = logging.getLogger(__name__)

BATCH_BUCKETS = (1, 2, 4, 8)
# A multiple of the 8x subsampling, so every bucket maps to whole encoder frames.
MEL_FRAME_BUCKET = 256
# note (0xjeffro): a capture needs room for the bucket's activations; below this
# the bucket stays eager rather than failing the request.
CAPTURE_HEADROOM_BYTES = 1024**3
WARMUP_ITERATIONS = 2


@dataclass(kw_only=True)
class CapturedEncoderGraph:
    graph: ReplayableGraph
    mel_features: torch.Tensor
    mel_lengths: torch.Tensor
    encoder_states: torch.Tensor


class CohereAsrV2EncoderCudaGraphRunner:
    """The encoder forward launches a few thousand small kernels; one replay replaces them."""

    def __init__(
        self,
        encoder: CohereAsrV2Encoder,
        encoder_bridge: nn.Linear,
        *,
        graph_backend: DeviceGraphBackend,
        max_batch_size: int,
        max_mel_frames: int,
    ) -> None:
        self.encoder = encoder
        self.encoder_bridge = encoder_bridge
        self.graph_backend = graph_backend
        self.device = encoder_bridge.weight.device
        self.dtype = encoder_bridge.weight.dtype
        self.device_module = torch.get_device_module(self.device)
        self.batch_buckets = tuple(
            bucket for bucket in BATCH_BUCKETS if bucket <= max_batch_size
        )
        self.max_mel_frames = max_mel_frames
        self.graphs: dict[tuple[int, int], CapturedEncoderGraph] = {}
        self.eager_buckets: set[tuple[int, int]] = set()
        self.pool: DeviceGraphPool | None = None
        # note (0xjeffro): the encoder service worker and an inline prefill can both
        # reach a bucket's static buffers; one lock orders captures and replays.
        self.lock = threading.Lock()
        self.output_copied = self.device_module.Event()
        self.has_output_copy = False

    def bucket(self, batch_size: int, mel_frames: int) -> tuple[int, int] | None:
        """The captured shape a batch pads up to, or None when it is larger than any bucket."""
        batch_bucket = next(
            (bucket for bucket in self.batch_buckets if bucket >= batch_size), None
        )
        if batch_bucket is None or mel_frames > self.max_mel_frames:
            return None
        else:
            mel_bucket = -(-mel_frames // MEL_FRAME_BUCKET) * MEL_FRAME_BUCKET
            return batch_bucket, mel_bucket

    def project(
        self, mel_features: torch.Tensor, mel_lengths: torch.Tensor
    ) -> torch.Tensor:
        return self.encoder_bridge(self.encoder(mel_features, mel_lengths))

    def capture(
        self, batch_bucket: int, mel_bucket: int, mel_bins: int
    ) -> CapturedEncoderGraph:
        mel_features = torch.zeros(
            batch_bucket, mel_bucket, mel_bins, device=self.device, dtype=self.dtype
        )
        mel_lengths = torch.full(
            (batch_bucket,), mel_bucket, device=self.device, dtype=torch.long
        )
        warmup_stream = self.device_module.Stream(device=self.device)
        warmup_stream.wait_stream(self.device_module.current_stream(self.device))
        with self.device_module.stream(warmup_stream):
            for _ in range(WARMUP_ITERATIONS):
                self.project(mel_features, mel_lengths)
        self.device_module.current_stream(self.device).wait_stream(warmup_stream)
        self.device_module.synchronize(self.device)
        if self.pool is None:
            self.pool = self.graph_backend.graph_pool_handle()
        else:
            pass
        entry_stream = self.device_module.current_stream(self.device)
        try:
            with self.graph_backend.capture(
                pool=self.pool, thread_local_errors=True
            ) as graph:
                encoder_states = self.project(mel_features, mel_lengths)
        finally:
            self.device_module.set_stream(entry_stream)
        logger.info(
            f"Captured Cohere ASR v2 encoder graph batch={batch_bucket} "
            f"mel_frames={mel_bucket} ({len(self.graphs) + 1} cached)"
        )
        return CapturedEncoderGraph(
            graph=graph,
            mel_features=mel_features,
            mel_lengths=mel_lengths,
            encoder_states=encoder_states,
        )

    def encode(
        self, mel_features: torch.Tensor, mel_lengths: torch.Tensor
    ) -> torch.Tensor | None:
        """Projected encoder states for right-padded [batch, mel_frames, mel_bins] input.

        Returns None when the batch fits no captured bucket; the caller runs it eager.
        """
        batch_size, mel_frames, mel_bins = mel_features.shape
        key = self.bucket(batch_size, mel_frames)
        if key is None or key in self.eager_buckets:
            return None
        else:
            pass
        with self.lock:
            captured = self.graphs.get(key)
            if captured is None:
                free_bytes, _ = self.device_module.mem_get_info(self.device)
                if free_bytes < CAPTURE_HEADROOM_BYTES:
                    logger.warning(
                        f"Cohere ASR v2 encoder graph batch={key[0]} "
                        f"mel_frames={key[1]} stays eager: "
                        f"{free_bytes / 1024**3:.1f} GiB free"
                    )
                    self.eager_buckets.add(key)
                    return None
                else:
                    pass
                try:
                    captured = self.capture(*key, mel_bins)
                except RuntimeError as error:
                    logger.warning(
                        f"Cohere ASR v2 encoder graph batch={key[0]} "
                        f"mel_frames={key[1]} stays eager: capture failed: {error}"
                    )
                    self.eager_buckets.add(key)
                    return None
                self.graphs[key] = captured
            else:
                pass
            stream = self.device_module.current_stream(self.device)
            if self.has_output_copy:
                self.output_copied.wait(stream)
            else:
                pass
            captured.mel_features.zero_()
            captured.mel_features[:batch_size, :mel_frames].copy_(mel_features)
            # Padding rows get one valid frame: an all-masked row would turn to NaN.
            captured.mel_lengths.fill_(1)
            captured.mel_lengths[:batch_size].copy_(mel_lengths)
            captured.graph.replay()
            encoder_states = captured.encoder_states[:batch_size].clone()
            self.output_copied.record(stream)
            self.has_output_copy = True
            return encoder_states
