# SPDX-License-Identifier: Apache-2.0
"""Precompute and cache complete LM-ready ARK-ASR audio embeddings.

A-PR2. Today ArkasrForConditionalGeneration.get_audio_feature runs inside
multimodal embedding construction on the LM forward path, so every admission
stalls the running decode batch for the whole audio-encoder forward on the
scheduler thread and the default stream. This service mirrors the shared
pre-LM encoder pattern (Qwen3-ASR / Fun-ASR): complete audio-encoder execution
happens at request-build time on a dedicated worker thread and device stream, and
the request is admitted with MultimodalDataItem.precomputed_embeddings
already attached.

Batching composes with A-PR4 (#1411) rather than duplicating it. This service
decides *how many queued requests are handed to one* get_audio_feature
call (max_batch_size, drained from the request-build queue);
get_audio_feature then pads-and-masks that group and splits it into
sequential microbatches of encoder_max_batch_size to bound activation
memory. Both default to 8, so one drained group is exactly one encoder
microbatch. Raising max_batch_size above encoder_max_batch_size is
what turns the group into several bounded forwards; it does not widen any
single forward.

The pre_lm_max_batch_size / pre_lm_max_batch_wait_ms knob names follow
Fun-ASR and Qwen3-ASR. Note the difference from those models: Fun-ASR's
pad+mask encoder has no internal bound, so there its one knob sets the actual
encoder width, whereas for ARK it only sets how many requests reach the call.
(MOSS-TD spells its drain size encoder_max_batch_size; that name is
already ARK's model-internal bound, so it is deliberately not reused here.)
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
    from sglang_omni.models.arkasr.sglang_model import ArkasrForConditionalGeneration
else:
    pass

logger = logging.getLogger(__name__)

_CACHE_MAX_ENTRIES = 4096
_CACHE_MAX_BYTES = 2 * 1024**3
# WhisperFeatureExtractor identity fields; a change to any of these changes the
# mel features and therefore the embedding.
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
    model: ArkasrForConditionalGeneration,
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
    reference = next(model.audio_encoder.parameters())
    payload = {
        "model_path": model_path,
        # ArkasrConfig.to_dict carries merge_factor and the nested
        # whisper_config, so an adapter or tower change re-keys the cache.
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


def text_hidden_size(model: ArkasrForConditionalGeneration) -> int:
    # ArkasrConfig subclasses Qwen2Config, so the LM hidden size is top level;
    # it is also the adapter's output dim (ArkAudioMLPAdapter.adapting).
    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        raise RuntimeError("ARK-ASR config does not expose hidden_size")
    else:
        pass
    return int(hidden_size)


class ArkasrPreLMEncoderService(
    PreLMEncoderService[MultimodalDataItem, torch.Tensor, torch.Tensor]
):
    """Encode before admission with single-flight deduplication and a CPU LRU."""

    ENCODE_TIMEOUT_S = 300.0

    def __init__(
        self,
        model: ArkasrForConditionalGeneration,
        *,
        cache_namespace: str,
        cache_max_entries: int = _CACHE_MAX_ENTRIES,
        cache_max_bytes: int = _CACHE_MAX_BYTES,
        max_batch_size: int = 8,
        max_batch_wait_ms: int = 0,
        max_queue_size: int = 0,
    ) -> None:
        self.model = model
        reference = next(model.audio_encoder.parameters())
        self.device = reference.device
        self.dtype = reference.dtype
        self.hidden_size = text_hidden_size(model)
        self.stream = (
            create_device_stream(self.device)
            if self.device.type in {"cuda", "npu"}
            else None
        )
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
        self.hits = 0
        self.early_hits = 0
        self.misses = 0
        self.merged = 0
        self.failed = 0
        self.batch_count = 0
        self.item_count = 0
        self.submitted = 0
        self.pending = 0
        self.queue_full_waits = 0
        self.queue_depth_max = 0
        self.queue_wait_count = 0
        self.queue_wait_total_s = 0.0
        self.queue_wait_max_s = 0.0
        self.encoder_time_s = 0.0
        super().__init__(
            worker_name="arkasr-audio-encode",
            max_queue_size=max_queue_size,
        )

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
        queue_was_full = False
        entry = QueueEntry(
            item=item,
            future=future,
            enqueued_at=time.perf_counter(),
        )
        while True:
            with self.lifecycle_lock:
                if self.closed:
                    raise RuntimeError("ARK-ASR pre-LM encoder service is closed")
                else:
                    pass
                try:
                    self.queue.put_nowait(entry)
                    break
                except queue.Full:
                    queue_was_full = True
            with self.worker_state_lock:
                if self.worker_error is not None:
                    raise RuntimeError(
                        "pre-LM encoder worker has failed"
                    ) from self.worker_error
                else:
                    pass
            time.sleep(0.01)
        queue_depth = self.queue.qsize()
        with self.lock:
            if queue_was_full:
                self.queue_full_waits += 1
            else:
                pass
            self.queue_depth_max = max(self.queue_depth_max, queue_depth)

    def submit_item(
        self, item: MultimodalDataItem
    ) -> concurrent.futures.Future[torch.Tensor]:
        """Return when the item has been queued for LM-ready encoding."""
        expected_tokens = expected_audio_tokens(item)
        if expected_tokens is None:
            raise RuntimeError(
                "ARK-ASR pre-LM encode requires the item's num_audio_tokens"
            )
        else:
            pass
        key = self.cache_key(item)

        if key is None:
            return self.track_submission(self.submit(item))
        else:
            pass

        cached = self.lookup_cached_embedding(
            getattr(item, "audio_fingerprint", None),
            expected_tokens,
        )
        if cached is not None:
            return self.submit_cache_hit(item, cached, early=False)
        else:
            pass

        follower_of: concurrent.futures.Future[torch.Tensor] | None = None
        leader = False
        with self.lock:
            future = self.inflight.get(key)
            if future is None:
                cached = self.cache.get(key)
                if cached is None or not self.is_valid(cached, expected_tokens):
                    cached = None
                    future = concurrent.futures.Future()
                    self.inflight[key] = future
                    leader = True
                    self.misses += 1
                else:
                    pass
            else:
                self.merged += 1
                follower_of = future
        if cached is not None:
            return self.submit_cache_hit(item, cached, early=False)
        else:
            pass
        if leader:
            future.add_done_callback(
                lambda done, cache_key=key: self.clear_inflight(cache_key, done)
            )
            try:
                self.submit(item, future)
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)
                else:
                    pass
                raise
        else:
            pass
        if follower_of is None:
            return self.track_submission(future)
        else:
            pass

        item.feature = None
        completion: concurrent.futures.Future[torch.Tensor] = (
            concurrent.futures.Future()
        )
        self.track_submission(completion)

        def attach_follower(done: concurrent.futures.Future[torch.Tensor]) -> None:
            try:
                embedding = done.result()
                if not self.is_valid(embedding, expected_tokens):
                    raise RuntimeError(
                        f"ARK-ASR pre-LM encode leader for {key} returned an "
                        "invalid embedding"
                    )
                else:
                    pass
                self.attach_ready_embedding(item, embedding)
                completion.set_result(embedding)
            except Exception as exc:
                completion.set_exception(exc)

        follower_of.add_done_callback(attach_follower)
        return completion

    def submit_cached_item(
        self,
        item: MultimodalDataItem,
        embedding: torch.Tensor,
    ) -> concurrent.futures.Future[torch.Tensor]:
        return self.submit_cache_hit(item, embedding, early=True)

    def submit_cache_hit(
        self,
        item: MultimodalDataItem,
        embedding: torch.Tensor,
        *,
        early: bool,
    ) -> concurrent.futures.Future[torch.Tensor]:
        future: concurrent.futures.Future[torch.Tensor] = concurrent.futures.Future()
        self.track_submission(future)
        try:
            self.attach_ready_embedding(item, embedding)
        except Exception as exc:
            future.set_exception(exc)
            return future
        with self.lock:
            self.hits += 1
            if early:
                self.early_hits += 1
            else:
                pass
        future.set_result(embedding)
        return future

    def attach_ready_embedding(
        self, item: MultimodalDataItem, embedding: torch.Tensor
    ) -> None:
        expected_tokens = expected_audio_tokens(item)
        if expected_tokens is None or not self.is_valid(embedding, expected_tokens):
            raise RuntimeError("ARK-ASR embedding attachment failed validation")
        else:
            pass
        try:
            if self.device.type == "cuda":
                with torch.cuda.stream(torch.cuda.default_stream(self.device)):
                    self.attach_embedding(item, embedding)
            else:
                self.attach_embedding(item, embedding)
        except Exception as exc:
            failure = self.detach_failure(exc)
            logger.error(
                f"ARK-ASR embedding attachment failed:\n{failure.formatted_traceback}"
            )
            self.recover_after_failure(failure.exception)
            raise failure.exception from None

    def encode_item(self, item: MultimodalDataItem) -> None:
        """Block until item.precomputed_embeddings holds the LM embedding.

        On success item.feature is cleared to release the CPU mel tensor.
        Raises on encode failure; the request must not be admitted without the
        complete embedding.
        """
        self.submit_item(item).result(timeout=self.ENCODE_TIMEOUT_S)

    def track_submission(
        self, future: concurrent.futures.Future[torch.Tensor]
    ) -> concurrent.futures.Future[torch.Tensor]:
        with self.lock:
            self.submitted += 1
            self.pending += 1

        def finish(done: concurrent.futures.Future[torch.Tensor]) -> None:
            try:
                failed = done.exception() is not None
            except concurrent.futures.CancelledError:
                failed = True
            with self.lock:
                self.pending -= 1
                if failed:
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
            else:
                pass

    def lookup_cached_embedding(
        self,
        audio_fingerprint: str | None,
        expected_tokens: int,
    ) -> torch.Tensor | None:
        """Return a validated cached embedding without starting an encode."""
        key = self.cache_key_from_fingerprint(audio_fingerprint)
        if key is None:
            return None
        else:
            pass
        cached = self.cache.get(key)
        if cached is None:
            return None
        elif self.is_valid(cached, expected_tokens):
            return cached
        else:
            pass
        logger.warning(
            f"ARK-ASR pre-LM cache entry {key} failed validation "
            f"(shape={getattr(cached, 'shape', None)}, "
            f"dtype={getattr(cached, 'dtype', None)}); discarding it if unchanged "
            "before re-encoding"
        )
        self.cache.remove_if_same(key, cached)
        return None

    def stats(self) -> dict[str, int | float]:
        with self.lock:
            cache_lookups = self.hits + self.misses
            return {
                "hits": self.hits,
                "early_hits": self.early_hits,
                "misses": self.misses,
                "merged": self.merged,
                "failed": self.failed,
                "submitted": self.submitted,
                "pending": self.pending,
                "queue_full_waits": self.queue_full_waits,
                "queue_depth_max": self.queue_depth_max,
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

    def attach_embedding(
        self, item: MultimodalDataItem, embedding: torch.Tensor
    ) -> None:
        embedding = embedding.to(self.device, non_blocking=True)
        if self.stream is not None:
            # the batch path allocates on the private stream while the LM
            # consumes on the default stream; register the consumer so the
            # allocator cannot recycle the block for a later batch while LM
            # reads are still queued.
            device_module = torch.get_device_module(embedding.device)
            embedding.record_stream(device_module.default_stream(embedding.device))
        else:
            pass
        item.precomputed_embeddings = embedding
        item.feature = None
        item.format = MultimodalInputFormat.PRECOMPUTED_EMBEDDING

    def drain_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        # the default window is 0 (greedy drain): items that queued while the
        # previous batch encoded are taken instantly, so groups still form
        # under load, and an idle-arrival request never pays a batching wait --
        # at concurrency 1 a window is pure latency.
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
                    "ARK-ASR pre-LM encode item is missing its audio token count"
                )
            else:
                pass
            token_counts.append(expected)
        # get_audio_feature concatenates each item's [tokens_i, hidden] block
        # along the token axis, so the result is already flat.
        if (
            embedding.dim() != 2
            or embedding.shape[0] != sum(token_counts)
            or embedding.shape[1] != self.hidden_size
            or embedding.dtype != self.dtype
        ):
            raise RuntimeError(
                f"ARK-ASR encoder output {tuple(embedding.shape)} "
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
                "ARK-ASR audio encode failed:\n%s",
                failure.formatted_traceback,
            )
        else:
            logger.error(
                "ARK-ASR batched audio encode failed for %d items; "
                "retrying per item:\n%s",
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
            "ARK-ASR per-item audio encode retry failed:\n%s",
            failure.formatted_traceback,
        )
        self.recover_after_failure(failure.exception)
        return failure.exception

    @staticmethod
    def detach_failure(exc: Exception) -> DetachedFailure:
        # keep the formatted traceback for logs but drop frame references from
        # the propagated exception; a future holding a traceback would pin
        # encoder tensors after an OOM.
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
                    "ARK-ASR encoder stream cleanup failed after OOM",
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
                "ARK-ASR device cache cleanup failed after OOM", exc_info=True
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
                    # retried items are single-item batches.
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
                f"ARK-ASR pre-LM encoder stage: {batch_count} batches, "
                f"{item_count} items (avg "
                f"{item_count / batch_count:.2f} items/batch, "
                f"last batch: {len(batch)}), cache: {self.stats()}"
            )
        else:
            pass


__all__ = [
    "ArkasrPreLMEncoderService",
    "build_cache_namespace",
]
