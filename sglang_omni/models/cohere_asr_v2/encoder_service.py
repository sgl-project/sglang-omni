# SPDX-License-Identifier: Apache-2.0
"""Encode Cohere ASR v2 audio on a worker stream before the request reaches the decoder."""

from __future__ import annotations

import concurrent.futures
import contextlib
import queue
import threading
import time
from collections.abc import Iterator

import torch
from sglang.srt.managers.schedule_batch import MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat

from sglang_omni.models.cohere_asr_v2.sglang_model import (
    CohereAsrV2ForConditionalGeneration,
)
from sglang_omni.scheduling.pre_lm_encoder import (
    PreLMEncoderService,
    QueueEntry,
    QueueSignal,
)
from sglang_omni.scheduling.stage_cache import is_view_of_larger_storage
from sglang_omni.utils.device import supports_device_streams


class CohereAsrV2PreLMEncoderService(
    PreLMEncoderService[MultimodalDataItem, list[torch.Tensor], torch.Tensor]
):
    """Batch queued clips through the encoder so prefill only writes their cross-attention keys."""

    def __init__(
        self,
        model: CohereAsrV2ForConditionalGeneration,
        *,
        max_batch_size: int,
        max_batch_wait_ms: float,
    ) -> None:
        self.model = model
        self.device = model.encoder_bridge.weight.device
        self.device_module = torch.get_device_module(self.device)
        self.stream = (
            self.device_module.Stream(device=self.device)
            if supports_device_streams(self.device)
            else None
        )
        # Named here because attach_embedding runs with the encoder stream current.
        self.consumer_stream: torch.Stream | None = (
            self.device_module.current_stream(self.device)
            if self.stream is not None
            else None
        )
        self.max_batch_size = max_batch_size
        self.max_batch_wait_s = max_batch_wait_ms / 1000.0
        self.lifecycle_lock = threading.Lock()
        self.closed = False
        super().__init__(worker_name="cohere-asr-v2-audio-encode")

    def close(self) -> None:
        """Join the worker so a batch still on the device cannot outlive the encoder stream."""
        with self.lifecycle_lock:
            if self.closed:
                return
            else:
                pass
            self.closed = True
            self.queue.put(QueueSignal.SHUTDOWN)
        self.thread.join()

    def enqueue(
        self,
        item: MultimodalDataItem,
        future: concurrent.futures.Future[torch.Tensor],
    ) -> None:
        with self.lifecycle_lock:
            if self.closed:
                raise RuntimeError("Cohere ASR v2 pre-LM encoder service is closed")
            else:
                pass
            self.queue.put(QueueEntry(item=item, future=future))

    def next_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        first = self.queue.get()
        if first is QueueSignal.SHUTDOWN:
            return [], True
        else:
            pass
        batch = [first]
        deadline = time.monotonic() + self.max_batch_wait_s
        shutdown = False
        while len(batch) < self.max_batch_size:
            remaining_s = deadline - time.monotonic()
            try:
                queued = (
                    self.queue.get(timeout=remaining_s)
                    if remaining_s > 0
                    else self.queue.get_nowait()
                )
            except queue.Empty:
                break
            if queued is QueueSignal.SHUTDOWN:
                shutdown = True
                break
            else:
                batch.append(queued)
        return batch, shutdown

    @contextlib.contextmanager
    def batch_context(self) -> Iterator[None]:
        with torch.inference_mode():
            if self.stream is None:
                yield
            else:
                with self.device_module.stream(self.stream):
                    yield

    def encode_batch(self, items: list[MultimodalDataItem]) -> list[torch.Tensor]:
        audio_features = [torch.as_tensor(item.feature).squeeze(0) for item in items]
        sample_rates = [
            item.model_specific_data.get("audio_sample_rate") for item in items
        ]
        dither_noises = [item.model_specific_data.get("audio_dither") for item in items]
        graph_runner = self.model.encoder_graph_runner
        if (
            graph_runner is not None
            and graph_runner.mel_frontend is not None
            and all(features.dim() == 1 for features in audio_features)
        ):
            return self.model.encode_waveforms(
                audio_features, sample_rates, dither_noises
            )
        else:
            return self.model.encode_audio(
                self.model.mel_features(audio_features, sample_rates, dither_noises)
            )

    def split_embeddings(
        self, items: list[MultimodalDataItem], encoded: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        # note (shichangs): Each clip can outlive the rest of its padded encoder batch.
        return [
            embedding.clone() if is_view_of_larger_storage(embedding) else embedding
            for embedding in encoded
        ]

    def retry_batch(
        self,
        batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]],
        exc: Exception,
    ) -> bool:
        """Retry a failed batch clip by clip, so one bad clip fails only its own request."""
        return len(batch) > 1

    def attach_embedding(
        self, item: MultimodalDataItem, embedding: torch.Tensor
    ) -> None:
        if self.consumer_stream is not None:
            # note (0xjeffro): the encoder stream allocates these states but the decoder
            # reads them on the default stream; without this the allocator could reuse
            # the memory for the next encoder batch before the decoder has read it.
            embedding.record_stream(self.consumer_stream)
        else:
            pass
        item.precomputed_embeddings = embedding
        item.feature = None
        # The waveform's dither noise went to the device with it.
        item.model_specific_data.pop("audio_dither", None)
        item.format = MultimodalInputFormat.PRECOMPUTED_EMBEDDING

    def synchronize_batch(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        else:
            pass
