# SPDX-License-Identifier: Apache-2.0
"""Replay the Cohere ASR v2 encoder and projector from CUDA graphs bucketed by batch and length."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.utils import is_pin_memory_available
from torch import nn
from torch.backends.cuda import cuFFTPlanCache

from sglang_omni.models.cohere_asr_v2.encoder import CohereAsrV2Encoder
from sglang_omni.models.cohere_asr_v2.mel_features import CohereAsrV2MelFrontend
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
# A waveform graph reads four lengths per batch row: audio samples, normalization
# frames, kept frames and encoder frames. A padding row has no samples and keeps
# no frames; normalizing over two frames and encoding one keep its divisions finite.
WAVEFORM_PADDING_ROW_LENGTHS = (0, 2, 0, 1)


class EncoderGraphForward(Protocol):
    def __call__(self) -> torch.Tensor: ...


@dataclass(kw_only=True)
class CapturedEncoderGraph:
    graph: ReplayableGraph
    mel_features: torch.Tensor
    mel_lengths: torch.Tensor
    encoder_states: torch.Tensor


@dataclass(kw_only=True)
class CapturedWaveformEncoderGraph:
    graph: ReplayableGraph
    encoder_states: torch.Tensor


class CohereAsrV2EncoderCudaGraphRunner:
    """The encoder forward launches a few thousand small kernels; one replay replaces them.

    With a mel frontend, encode_waveforms replays graphs that also compute the log-mel features from the waveforms.
    """

    def __init__(
        self,
        encoder: CohereAsrV2Encoder,
        encoder_bridge: nn.Linear,
        *,
        graph_backend: DeviceGraphBackend,
        max_batch_size: int,
        max_mel_frames: int,
        mel_frontend: CohereAsrV2MelFrontend | None = None,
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
        self.mel_frontend = mel_frontend
        self.waveform_graphs: dict[tuple[int, int], CapturedWaveformEncoderGraph] = {}
        self.waveform_eager_buckets: set[tuple[int, int]] = set()
        if mel_frontend is None:
            self.waveforms: torch.Tensor | None = None
            self.waveform_lengths: torch.Tensor | None = None
            self.fft_plan_cache: cuFFTPlanCache | None = None
        else:
            assert (
                mel_frontend.preemphasis is not None
            ), "waveform graphs mask stale samples after preemphasis"
            max_batch_bucket = self.batch_buckets[-1]
            max_mel_bucket = self.bucket(max_batch_bucket, max_mel_frames)[1]
            # Each waveform graph reads the leading rows and samples of these.
            self.waveforms = torch.zeros(
                max_batch_bucket,
                mel_frontend.waveform_samples(max_mel_bucket),
                device=self.device,
                dtype=torch.float32,
            )
            self.waveform_lengths = torch.zeros(
                len(WAVEFORM_PADDING_ROW_LENGTHS),
                max_batch_bucket,
                device=self.device,
                dtype=torch.int64,
            )
            # note (0xjeffro): a captured STFT reads its plan's device twiddles, so
            # the plan must outlive the graph; the cache evicts its least recently
            # used plan only when full, and replays never touch the cache.
            self.fft_plan_cache = (
                torch.backends.cuda.cufft_plan_cache[self.device]
                if self.device.type == "cuda"
                else None
            )
        self.pin_memory = is_pin_memory_available(self.device)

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

    def waveform_project(self, batch_bucket: int, mel_bucket: int) -> torch.Tensor:
        """Projected encoder states of the waveform buffers' first batch_bucket rows."""
        lengths = self.waveform_lengths[:, :batch_bucket]
        mel_features = self.mel_frontend.encoder_input(
            self.waveforms[
                :batch_bucket, : self.mel_frontend.waveform_samples(mel_bucket)
            ],
            lengths[0],
            lengths[1],
            lengths[2],
            mel_bucket,
            self.dtype,
        )
        return self.project(mel_features, lengths[3])

    def capture_forward(
        self, forward: EncoderGraphForward
    ) -> tuple[ReplayableGraph, torch.Tensor]:
        """Warm forward up on a side stream, then record it into the shared pool."""
        warmup_stream = self.device_module.Stream(device=self.device)
        warmup_stream.wait_stream(self.device_module.current_stream(self.device))
        with self.device_module.stream(warmup_stream):
            for _ in range(WARMUP_ITERATIONS):
                forward()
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
                encoder_states = forward()
        finally:
            self.device_module.set_stream(entry_stream)
        return graph, encoder_states

    def capture(
        self, batch_bucket: int, mel_bucket: int, mel_bins: int
    ) -> CapturedEncoderGraph:
        mel_features = torch.zeros(
            batch_bucket, mel_bucket, mel_bins, device=self.device, dtype=self.dtype
        )
        mel_lengths = torch.full(
            (batch_bucket,), mel_bucket, device=self.device, dtype=torch.long
        )
        graph, encoder_states = self.capture_forward(
            lambda: self.project(mel_features, mel_lengths)
        )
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

    def capture_waveform(
        self, batch_bucket: int, mel_bucket: int
    ) -> CapturedWaveformEncoderGraph:
        # The warmup runs build the bucket's FFT plan ahead of the capture.
        self.waveform_lengths[0, :batch_bucket].fill_(
            self.mel_frontend.waveform_samples(mel_bucket)
        )
        self.waveform_lengths[1:, :batch_bucket].fill_(mel_bucket)
        graph, encoder_states = self.capture_forward(
            lambda: self.waveform_project(batch_bucket, mel_bucket)
        )
        logger.info(
            f"Captured Cohere ASR v2 encoder graph with its log-mel frontend "
            f"batch={batch_bucket} mel_frames={mel_bucket} "
            f"({len(self.waveform_graphs) + 1} cached)"
        )
        return CapturedWaveformEncoderGraph(graph=graph, encoder_states=encoder_states)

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

    def stage_waveforms(
        self, waveforms: list[torch.Tensor], frame_counts: list[int]
    ) -> None:
        """Write a batch and its lengths into the waveform graphs' inputs, with padding rows after it.

        Samples past each clip and in padding rows keep an earlier batch's values, which the graphs mask out.
        """
        for row, waveform in enumerate(waveforms):
            self.waveforms[row, : waveform.shape[0]].copy_(waveform)
        padding_rows = self.waveform_lengths.shape[1] - len(waveforms)
        row_lengths = (
            [int(waveform.shape[0]) for waveform in waveforms],
            frame_counts,
            frame_counts,
            frame_counts,
        )
        # One copy writes every row; each graph reads only its leading columns.
        host_lengths = torch.tensor(
            [
                lengths + [padding_length] * padding_rows
                for lengths, padding_length in zip(
                    row_lengths, WAVEFORM_PADDING_ROW_LENGTHS
                )
            ],
            dtype=torch.int64,
            pin_memory=self.pin_memory,
        )
        self.waveform_lengths.copy_(host_lengths, non_blocking=self.pin_memory)

    def encode_waveforms(
        self, waveforms: list[torch.Tensor], frame_counts: list[int]
    ) -> torch.Tensor | None:
        """Projected encoder states for 1-D dithered device waveforms of frame_counts mel frames each.

        Returns None when the batch fits no bucket or its bucket stays eager; the caller then computes the log-mel features itself.
        """
        batch_size = len(waveforms)
        key = self.bucket(batch_size, max(frame_counts))
        if key is None or key in self.waveform_eager_buckets:
            return None
        else:
            pass
        with self.lock:
            # Captures write the shared input buffers too.
            stream = self.device_module.current_stream(self.device)
            if self.has_output_copy:
                self.output_copied.wait(stream)
            else:
                pass
            captured = self.waveform_graphs.get(key)
            if captured is None:
                if (
                    self.fft_plan_cache is None
                    or self.fft_plan_cache.size >= self.fft_plan_cache.max_size // 2
                ):
                    logger.warning(
                        f"Cohere ASR v2 encoder graph with its log-mel frontend "
                        f"batch={key[0]} mel_frames={key[1]} stays eager: "
                        f"no room to keep its FFT plan cached"
                    )
                    self.waveform_eager_buckets.add(key)
                    return None
                else:
                    pass
                free_bytes, _ = self.device_module.mem_get_info(self.device)
                if free_bytes < CAPTURE_HEADROOM_BYTES:
                    logger.warning(
                        f"Cohere ASR v2 encoder graph with its log-mel frontend "
                        f"batch={key[0]} mel_frames={key[1]} stays eager: "
                        f"{free_bytes / 1024**3:.1f} GiB free"
                    )
                    self.waveform_eager_buckets.add(key)
                    return None
                else:
                    pass
                try:
                    captured = self.capture_waveform(*key)
                except RuntimeError as error:
                    logger.warning(
                        f"Cohere ASR v2 encoder graph with its log-mel frontend "
                        f"batch={key[0]} mel_frames={key[1]} stays eager: "
                        f"capture failed: {error}"
                    )
                    self.waveform_eager_buckets.add(key)
                    return None
                self.waveform_graphs[key] = captured
            elif self.fft_plan_cache.size >= self.fft_plan_cache.max_size:
                # A full cache may have evicted a plan that a captured graph reads.
                logger.warning(
                    "Cohere ASR v2 encoder graphs with their log-mel frontend stay "
                    "eager: the FFT plan cache is full"
                )
                self.waveform_eager_buckets.update(self.waveform_graphs)
                return None
            else:
                pass
            self.stage_waveforms(waveforms, frame_counts)
            captured.graph.replay()
            encoder_states = captured.encoder_states[:batch_size].clone()
            self.output_copied.record(stream)
            self.has_output_copy = True
            return encoder_states
