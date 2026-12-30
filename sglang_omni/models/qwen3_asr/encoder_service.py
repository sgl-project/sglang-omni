# SPDX-License-Identifier: Apache-2.0
"""Precompute and cache complete LM-ready Qwen3-ASR audio embeddings.

Issue #1324 Q-PR4 moved the audio tower off the LM forward path onto a
dedicated worker thread and CUDA stream. Request building submits encode
and admits only after the future completes with the LM-ready embedding
attached.

A cache hit is still resolved before mel extraction in the request builder,
so repeated audio never enters this queue.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import logging
import queue
import threading
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

import torch
from sglang.srt.managers.schedule_batch import MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat
from sglang.srt.utils import create_device_stream, device_stream_context
from transformers import WhisperFeatureExtractor

from sglang_omni.scheduling.pre_lm_encoder import (
    PreLMEncoderService,
    QueueEntry,
    QueueSignal,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache

if TYPE_CHECKING:
    from sglang_omni.models.qwen3_asr.sglang_model import (
        Qwen3ASRForConditionalGeneration,
    )
else:
    pass

logger = logging.getLogger(__name__)

_CACHE_MAX_ENTRIES = 4096
_CACHE_MAX_BYTES = 2 * 1024**3
# note (luojiaxuan): WhisperFeatureExtractor identity fields; a change to any
# of these changes the mel features and therefore the embedding.
_FRONTEND_CONFIG_FIELDS = (
    "feature_size",
    "sampling_rate",
    "hop_length",
    "chunk_length",
    "n_fft",
    "nb_max_frames",
    "padding_value",
)


@dataclass(frozen=True)
class DetachedFailure:
    exception: Exception
    formatted_traceback: str


def build_cache_namespace(
    model: Qwen3ASRForConditionalGeneration,
    *,
    model_path: str,
    feature_extractor: WhisperFeatureExtractor | None,
    mm_attention_backend: str | None,
) -> str:
    """Digest identifying this process's encoder pipeline for cache keying."""
    config = getattr(model, "config", None)
    if hasattr(config, "to_dict"):
        model_config: dict[str, object] | str = config.to_dict()
    else:
        model_config = repr(config)
    reference = next(model.audio_tower.parameters())
    payload = {
        "model_path": model_path,
        "model_config": model_config,
        "frontend": {
            field: getattr(feature_extractor, field, None)
            for field in _FRONTEND_CONFIG_FIELDS
        },
        "dtype": str(reference.dtype),
        "mm_attention_backend": mm_attention_backend or "default",
        "device_type": reference.device.type,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.blake2b(blob, digest_size=8).hexdigest()


def expected_audio_tokens(item: MultimodalDataItem) -> int | None:
    """Audio placeholder token count for an item (rows the LM expects)."""
    num_tokens = getattr(item, "num_audio_tokens", None)
    return int(num_tokens) if num_tokens is not None else None


def text_hidden_size(model: Qwen3ASRForConditionalGeneration) -> int:
    config = model.config
    thinker_config = getattr(config, "thinker_config", None)
    text_config = getattr(thinker_config or config, "text_config", None)
    hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is None:
        raise RuntimeError("Qwen3-ASR config does not expose text hidden_size")
    else:
        pass
    return int(hidden_size)


class Qwen3ASRPreLMEncoderService(
    PreLMEncoderService[MultimodalDataItem, torch.Tensor, torch.Tensor]
):
    """Encode before admission with single-flight deduplication and a CPU LRU."""

    USE_DEFAULT_CUDA_STREAM = False
    ENCODE_TIMEOUT_S = 300.0
    MODEL_NAME = "Qwen3-ASR"
    WORKER_NAME = "qwen3-asr-audio-encode"

    def __init__(
        self,
        model: Qwen3ASRForConditionalGeneration,
        *,
        cache_namespace: str,
        cache_max_entries: int = _CACHE_MAX_ENTRIES,
        cache_max_bytes: int = _CACHE_MAX_BYTES,
        max_batch_size: int = 8,
        max_batch_wait_ms: int = 0,
        no_speech_head_path: str | None = None,
    ) -> None:
        self.model = model
        reference = next(self.encoder_module(model).parameters())
        self.device = reference.device
        self.dtype = reference.dtype
        self.hidden_size = self.output_hidden_size(model)
        # Keep encoder submissions off the generation lane on Ascend, where the
        # decode graph replay and update threads can otherwise stall behind it.
        if self.device.type == "cuda" and self.USE_DEFAULT_CUDA_STREAM:
            self.stream = torch.cuda.default_stream(self.device)
        elif self.device.type in {"cuda", "npu"}:
            self.stream = create_device_stream(self.device)
        else:
            self.stream = None
        self.cache = StageOutputCache(
            max_size=cache_max_entries,
            max_bytes=cache_max_bytes,
            cache_device="cpu",
            name="pre_lm_audio_embeddings",
            counter_source=self.stats,
            can_clear=self.can_clear_cache,
        )
        self.namespace = cache_namespace
        self.max_batch_size = max(int(max_batch_size), 1)
        self.max_batch_wait_s = max(float(max_batch_wait_ms), 0.0) / 1000.0
        self.lock = threading.Lock()
        self.lifecycle_lock = threading.Lock()
        self.closed = False
        self.inflight: dict[str, concurrent.futures.Future[torch.Tensor]] = {}
        self.inflight_items: dict[str, MultimodalDataItem] = {}
        self.hits = 0
        self.misses = 0
        self.merged = 0
        self.failed = 0
        self.batch_count = 0
        self.item_count = 0
        self.queue_wait_count = 0
        self.queue_wait_total_s = 0.0
        self.queue_wait_max_s = 0.0
        self.no_speech_head: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self.no_speech_head_cpu: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        if no_speech_head_path is not None:
            if not no_speech_head_path.strip():
                raise ValueError(
                    "no_speech_head_path must be a non-empty file path when set"
                )
            else:
                pass
            checkpoint = torch.load(
                no_speech_head_path, map_location=self.device, weights_only=True
            )
            weight = checkpoint["weight"].float().to(self.device)
            bias = checkpoint["bias"].float().to(self.device)
            mean_vector = checkpoint["mu"].float().to(self.device).squeeze(0)
            standard_deviation_vector = (
                checkpoint["sd"].float().to(self.device).squeeze(0)
            )
            expected_feature_dimension = self.hidden_size * 2
            if (
                weight.shape != (1, expected_feature_dimension)
                or bias.numel() != 1
                or mean_vector.shape != (expected_feature_dimension,)
                or standard_deviation_vector.shape != (expected_feature_dimension,)
            ):
                raise ValueError(
                    f"no_speech_head dimension mismatch: expected feature dim {expected_feature_dimension}, "
                    f"got weight={tuple(weight.shape)}, bias={tuple(bias.shape)}, "
                    f"mu={tuple(mean_vector.shape)}, sd={tuple(standard_deviation_vector.shape)}"
                )
            elif not (
                torch.isfinite(weight).all()
                and torch.isfinite(bias).all()
                and torch.isfinite(mean_vector).all()
                and torch.isfinite(standard_deviation_vector).all()
            ):
                raise ValueError("no_speech_head parameters must be finite")
            elif not (standard_deviation_vector > 0).all():
                raise ValueError("no_speech_head sd must be finite and positive")
            else:
                pass
            self.no_speech_head = (
                weight,
                bias,
                mean_vector,
                standard_deviation_vector,
            )
            self.no_speech_head_cpu = (
                weight.cpu(),
                bias.cpu(),
                mean_vector.cpu(),
                standard_deviation_vector.cpu(),
            )
        else:
            pass
        self.encoder_time_s = 0.0
        super().__init__(worker_name=self.WORKER_NAME)

    @staticmethod
    def encoder_module(model: Qwen3ASRForConditionalGeneration) -> torch.nn.Module:
        return model.audio_tower

    @staticmethod
    def output_hidden_size(model: Qwen3ASRForConditionalGeneration) -> int:
        return text_hidden_size(model)

    def close(self) -> None:
        """Stop the encoder worker after all queued requests finish."""
        with self.lifecycle_lock:
            if self.closed:
                return
            else:
                pass
            self.closed = True
            self.queue.put(QueueSignal.SHUTDOWN)
        self.thread.join(timeout=5)

    def enqueue(
        self,
        item: MultimodalDataItem,
        future: concurrent.futures.Future[torch.Tensor],
    ) -> None:
        with self.lifecycle_lock:
            if self.closed:
                raise RuntimeError(
                    f"{self.MODEL_NAME} pre-LM encoder service is closed"
                )
            else:
                pass
            self.queue.put(
                QueueEntry(
                    item=item,
                    future=future,
                    enqueued_at=time.perf_counter(),
                )
            )

    def submit_item(
        self, item: MultimodalDataItem
    ) -> concurrent.futures.Future[torch.Tensor]:
        """Queue the item for LM-ready encoding and return its future."""
        expected_tokens = expected_audio_tokens(item)
        if expected_tokens is None:
            raise RuntimeError(
                f"{self.MODEL_NAME} pre-LM encode requires the item's num_audio_tokens"
            )
        else:
            pass
        key = self.cache_key(item)

        if key is None:
            return self.count_failed(self.submit(item))
        else:
            pass

        cached = self.lookup_cached_embedding(
            getattr(item, "audio_fingerprint", None), expected_tokens
        )
        if cached is not None:
            self.attach_embedding(item, cached)
            done: concurrent.futures.Future[torch.Tensor] = concurrent.futures.Future()
            done.set_result(cached)
            return done
        else:
            pass

        follower_of: concurrent.futures.Future[torch.Tensor] | None = None
        leader_item: MultimodalDataItem | None = None
        leader = False
        with self.lock:
            future = self.inflight.get(key)
            if future is None:
                # note (luojiaxuan): re-check under the single-flight lock so a
                # stale miss cannot start work after the prior leader cached.
                cached = self.cache.get(key)
                if cached is not None and self.is_valid(cached, expected_tokens):
                    self.hits += 1
                else:
                    cached = None
                    future = concurrent.futures.Future()
                    self.inflight[key] = future
                    self.inflight_items[key] = item
                    leader = True
                    self.misses += 1
            else:
                self.merged += 1
                follower_of = future
                leader_item = self.inflight_items.get(key)
        if cached is not None:
            self.attach_embedding(item, cached)
            completed: concurrent.futures.Future[torch.Tensor] = (
                concurrent.futures.Future()
            )
            completed.set_result(cached)
            return completed
        else:
            pass
        if leader:
            future.add_done_callback(
                lambda done, cache_key=key: self.clear_inflight(cache_key, done)
            )
            self.count_failed(future)
            try:
                self.submit(item, future)
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)
                else:
                    pass
                raise
            return future
        else:
            pass

        item.feature = None
        completion: concurrent.futures.Future[torch.Tensor] = (
            concurrent.futures.Future()
        )

        def attach_follower(done: concurrent.futures.Future[torch.Tensor]) -> None:
            try:
                embedding = done.result()
                if not self.is_valid(embedding, expected_tokens):
                    raise RuntimeError(
                        f"{self.MODEL_NAME} pre-LM encode leader for {key} returned an "
                        "invalid embedding"
                    )
                else:
                    pass
                leader_prob = (
                    leader_item.model_specific_data.get("no_speech_prob_tensor")
                    if leader_item is not None
                    and leader_item.model_specific_data is not None
                    else None
                )
                self.attach_embedding(
                    item,
                    embedding,
                    precomputed_no_speech_prob=(
                        leader_prob if isinstance(leader_prob, torch.Tensor) else None
                    ),
                )
                completion.set_result(embedding)
            except Exception as exc:
                completion.set_exception(exc)

        follower_of.add_done_callback(attach_follower)
        return self.count_failed(completion)

    def encode_item(self, item: MultimodalDataItem) -> None:
        """Block until the item holds the LM-ready embedding.

        On success the CPU mel tensor is cleared. Raises on encode failure;
        the request must not be admitted without the complete embedding.
        """
        self.submit_item(item).result(timeout=self.ENCODE_TIMEOUT_S)

    def count_failed(
        self, future: concurrent.futures.Future[torch.Tensor]
    ) -> concurrent.futures.Future[torch.Tensor]:
        def finish(done: concurrent.futures.Future[torch.Tensor]) -> None:
            try:
                failed = done.exception() is not None
            except concurrent.futures.CancelledError:
                failed = True
            if failed:
                with self.lock:
                    self.failed += 1
            else:
                pass

        future.add_done_callback(finish)
        return future

    def clear_inflight(
        self,
        key: str,
        future: concurrent.futures.Future[torch.Tensor],
    ) -> None:
        with self.lock:
            if self.inflight.get(key) is future:
                del self.inflight[key]
                self.inflight_items.pop(key, None)
            else:
                pass

    def lookup_cached_embedding(
        self,
        audio_fingerprint: str | None,
        expected_tokens: int,
    ) -> torch.Tensor | None:
        """Return a validated cached embedding without starting an encode."""
        key = self.cache_key_from_fingerprint(audio_fingerprint)
        cached = self.cache.get(key)
        if cached is None:
            return None
        else:
            pass
        if self.is_valid(cached, expected_tokens):
            with self.lock:
                self.hits += 1
            return cached
        else:
            pass
        logger.warning(
            "%s pre-LM cache entry %s failed validation "
            "(shape=%s, dtype=%s); discarding it if unchanged before re-encoding",
            self.MODEL_NAME,
            key,
            getattr(cached, "shape", None),
            getattr(cached, "dtype", None),
        )
        self.cache.remove_if_same(key, cached)
        return None

    def stats(self) -> dict[str, int | float]:
        with self.lock:
            cache_lookups = self.hits + self.misses
            return {
                "hits": self.hits,
                "misses": self.misses,
                "merged": self.merged,
                "failed": self.failed,
                "cache_hit_rate": (self.hits / cache_lookups if cache_lookups else 0.0),
                "batches": self.batch_count,
                "items": self.item_count,
                "queue_depth": self.queue.qsize(),
                "queue_wait_avg_s": (
                    self.queue_wait_total_s / self.queue_wait_count
                    if self.queue_wait_count
                    else 0.0
                ),
                "queue_wait_max_s": self.queue_wait_max_s,
                "encoder_time_s": self.encoder_time_s,
                "cache_entries": len(self.cache),
                "cache_bytes": self.cache.current_bytes,
                "cache_evictions": self.cache.eviction_count,
            }

    def cache_key(self, item: MultimodalDataItem) -> str | None:
        return self.cache_key_from_fingerprint(getattr(item, "audio_fingerprint", None))

    def cache_key_from_fingerprint(self, audio_fingerprint: str | None) -> str | None:
        if audio_fingerprint is None:
            return None
        else:
            pass
        return f"{self.namespace}:{audio_fingerprint}"

    def is_valid(
        self, embedding: object, expected_tokens: int
    ) -> TypeGuard[torch.Tensor]:
        return (
            isinstance(embedding, torch.Tensor)
            and embedding.dim() == 2
            and embedding.shape[0] == expected_tokens
            and embedding.shape[1] == self.hidden_size
            and embedding.dtype == self.dtype
        )

    def compute_no_speech_host_probability(
        self, embedding: torch.Tensor
    ) -> torch.Tensor | None:
        if self.no_speech_head is None or self.no_speech_head_cpu is None:
            return None
        elif embedding.dim() != 2 or embedding.shape[0] <= 0:
            return None
        else:
            pass
        if embedding.device.type == "cpu":
            weight, bias, mean_vector, standard_deviation_vector = (
                self.no_speech_head_cpu
            )
        else:
            weight, bias, mean_vector, standard_deviation_vector = self.no_speech_head
        # note (0xtoward): stage the scalar to host memory without calling item() so the encoder stream finishes the 4-byte DMA inside synchronize_batch() and result_adapter reads CPU memory without syncing async LM decode.
        with torch.no_grad():
            hidden_states = embedding.float()
            pooled_features = torch.cat(
                [hidden_states.mean(dim=0), hidden_states.max(dim=0).values],
                dim=-1,
            )
            if pooled_features.shape[0] != mean_vector.shape[0]:
                return None
            else:
                pass
            logit = (
                torch.matmul(
                    (pooled_features - mean_vector) / standard_deviation_vector,
                    weight.t(),
                ).squeeze()
                + bias.squeeze()
            )
            probability_tensor = torch.sigmoid(logit)
            if probability_tensor.device.type == "cpu":
                return probability_tensor
            elif probability_tensor.is_cuda:
                host_probability = torch.empty((), dtype=torch.float32, pin_memory=True)
                host_probability.copy_(probability_tensor, non_blocking=True)
                return host_probability
            else:
                return probability_tensor.to(device="cpu", non_blocking=True)

    def attach_embedding(
        self,
        item: MultimodalDataItem,
        embedding: torch.Tensor,
        *,
        precomputed_no_speech_prob: torch.Tensor | None = None,
    ) -> None:
        source_embedding = embedding
        embedding = embedding.to(self.device, non_blocking=True)
        if self.stream is not None:
            # note (luojiaxuan): the batch path allocates on the private
            # stream while the LM consumes on the default stream; register
            # the consumer so the allocator cannot recycle the block for a
            # later batch while LM reads are still queued.
            device_module = torch.get_device_module(embedding.device)
            embedding.record_stream(device_module.default_stream(embedding.device))
        else:
            pass
        item.precomputed_embeddings = embedding
        item.feature = None
        item.format = MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        if precomputed_no_speech_prob is not None:
            host_probability: torch.Tensor | None = precomputed_no_speech_prob
        else:
            host_probability = self.compute_no_speech_host_probability(source_embedding)
        if host_probability is not None:
            if item.model_specific_data is None:
                item.model_specific_data = {}
            else:
                pass
            item.model_specific_data["no_speech_prob_tensor"] = host_probability
        else:
            pass

    def drain_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        # note (luojiaxuan): the default window is 0 (greedy drain): items
        # that queued while the previous batch encoded are taken instantly,
        # so batches still form under load, and an idle-arrival request never
        # pays a batching wait -- at concurrency 1 a window is pure latency
        # (same reasoning as the MOSS-TD encoder service).
        first = self.queue.get()
        if first is QueueSignal.SHUTDOWN:
            return [], True
        else:
            pass
        batch = [first]
        deadline = time.monotonic() + self.max_batch_wait_s
        shutdown = False
        while len(batch) < self.max_batch_size:
            try:
                remaining = deadline - time.monotonic()
                queued = (
                    self.queue.get(timeout=remaining)
                    if remaining > 0
                    else self.queue.get_nowait()
                )
            except queue.Empty:
                break
            if queued is QueueSignal.SHUTDOWN:
                shutdown = True
                break
            else:
                pass
            batch.append(queued)
        return batch, shutdown

    def next_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        return self.drain_batch()

    @contextlib.contextmanager
    def batch_context(self) -> Iterator[None]:
        with torch.inference_mode():
            if self.stream is None:
                yield
            else:
                with device_stream_context(self.stream):
                    yield

    def encode_batch(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self.model.get_audio_feature(items)

    def split_embeddings(
        self,
        items: list[MultimodalDataItem],
        embedding: torch.Tensor,
    ) -> list[torch.Tensor]:
        token_counts = []
        for item in items:
            expected = expected_audio_tokens(item)
            if expected is None:
                raise RuntimeError(
                    f"{self.MODEL_NAME} pre-LM encode item is missing its audio token count"
                )
            else:
                pass
            token_counts.append(expected)
        # note (luojiaxuan): get_audio_feature feeds the tower one packed
        # frame stream (per-item lengths via feature_lens), so
        # last_hidden_state comes back as [1, total_tokens, hidden]; drop the
        # unit batch dim before the row-count check splits per item.
        if embedding.dim() == 3 and embedding.shape[0] == 1:
            embedding = embedding.squeeze(0)
        else:
            pass
        if (
            embedding.dim() != 2
            or embedding.shape[0] != sum(token_counts)
            or embedding.shape[1] != self.hidden_size
            or embedding.dtype != self.dtype
        ):
            raise RuntimeError(
                f"{self.MODEL_NAME} encoder output {tuple(embedding.shape)} "
                f"({embedding.dtype}) != expected rows "
                f"{sum(token_counts)}x{self.hidden_size} ({self.dtype})"
            )
        else:
            pass
        parts = torch.split(embedding, token_counts, dim=0)
        return [part.clone() for part in parts]

    def synchronize_batch(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        else:
            pass

    def cache_embedding(
        self,
        item: MultimodalDataItem,
        embedding: torch.Tensor,
        host_copy: torch.Tensor | None = None,
    ) -> None:
        del host_copy
        key = self.cache_key(item)
        if key is not None:
            self.cache.put(key, embedding)
        else:
            pass

    def retry_batch(
        self, batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]], _exc: Exception
    ) -> bool:
        return len(batch) > 1

    def handle_batch_failure(
        self,
        batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]],
        exc: Exception,
    ) -> Exception:
        failure = self.detach_failure(exc)
        if len(batch) == 1:
            logger.error(
                "%s audio encode failed:\n%s",
                self.MODEL_NAME,
                failure.formatted_traceback,
            )
        else:
            logger.error(
                "%s batched audio encode failed for %d items, "
                "retrying per item:\n%s",
                self.MODEL_NAME,
                len(batch),
                failure.formatted_traceback,
            )
        self.recover_after_failure(failure.exception)
        return failure.exception

    def handle_item_failure(
        self,
        _entry: QueueEntry[MultimodalDataItem, torch.Tensor],
        exc: Exception,
    ) -> Exception:
        failure = self.detach_failure(exc)
        logger.error(
            "%s per-item audio encode retry failed:\n%s",
            self.MODEL_NAME,
            failure.formatted_traceback,
        )
        self.recover_after_failure(failure.exception)
        return failure.exception

    @staticmethod
    def detach_failure(exc: Exception) -> DetachedFailure:
        # note (luojiaxuan): keep the formatted traceback for logs but drop
        # frame references from the propagated exception; a future holding a
        # traceback would pin encoder tensors after an OOM.
        formatted_traceback = "".join(traceback.format_exception(exc)).rstrip()
        message = str(exc)
        traceback.clear_frames(exc.__traceback__)
        exc.__traceback__ = None
        exc.__cause__ = None
        exc.__context__ = None
        if isinstance(exc, torch.OutOfMemoryError):
            detached: Exception = torch.OutOfMemoryError(message)
        elif isinstance(exc, ValueError):
            detached = ValueError(message)
        else:
            detached = RuntimeError(f"{type(exc).__name__}: {message}")
        return DetachedFailure(
            exception=detached,
            formatted_traceback=formatted_traceback,
        )

    def recover_after_failure(self, exc: Exception) -> None:
        if not isinstance(exc, torch.OutOfMemoryError):
            return
        else:
            pass
        if self.stream is not None:
            try:
                self.stream.synchronize()
            except Exception:
                logger.warning(
                    "%s encoder stream cleanup failed after OOM",
                    self.MODEL_NAME,
                    exc_info=True,
                )
        else:
            pass
        try:
            device_module = torch.get_device_module(self.device)
            with device_module.device(self.device):
                device_module.empty_cache()
        except Exception:
            logger.warning(
                "%s device cache cleanup failed after OOM",
                self.MODEL_NAME,
                exc_info=True,
            )

    def on_batch_start(
        self, batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]]
    ) -> None:
        dequeue_time = time.perf_counter()
        queue_waits = [
            dequeue_time - entry.enqueued_at
            for entry in batch
            if entry.enqueued_at is not None
        ]
        with self.lock:
            self.queue_wait_count += len(queue_waits)
            self.queue_wait_total_s += sum(queue_waits)
            self.queue_wait_max_s = max(
                self.queue_wait_max_s,
                max(queue_waits, default=0.0),
            )

    def on_batch_finished(
        self,
        batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]],
        batch_exc: Exception | None,
        retry_recovered: int | None,
        elapsed_s: float,
    ) -> None:
        with self.lock:
            self.encoder_time_s += elapsed_s
            if batch_exc is not None:
                if retry_recovered is not None:
                    # note (luojiaxuan): retried items are single-item batches.
                    self.batch_count += retry_recovered
                    self.item_count += retry_recovered
                else:
                    pass
                return
            else:
                pass
            self.batch_count += 1
            self.item_count += len(batch)
            batch_count = self.batch_count
            item_count = self.item_count
        if batch_count % 50 == 1:
            logger.info(
                f"{self.MODEL_NAME} pre-LM encoder stage: {batch_count} batches, "
                f"{item_count} items (avg "
                f"{item_count / batch_count:.2f} items/batch, "
                f"last batch: {len(batch)}), cache: {self.stats()}"
            )
        else:
            pass


__all__ = [
    "Qwen3ASRPreLMEncoderService",
    "build_cache_namespace",
]
