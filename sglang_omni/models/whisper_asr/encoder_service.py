# SPDX-License-Identifier: Apache-2.0
"""Precompute and cache Whisper encoder hidden states before LM admission."""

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
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

import torch
from sglang.srt.managers.schedule_batch import MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat
from transformers.models.whisper.feature_extraction_whisper import (
    WhisperFeatureExtractor,
)

from sglang_omni.scheduling.pre_lm_encoder import (
    PreLMEncoderService,
    QueueEntry,
    QueueSignal,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache

if TYPE_CHECKING:

    from sglang_omni.models.whisper_asr.sglang_model import (
        WhisperForConditionalGeneration,
    )
else:
    pass

logger = logging.getLogger(__name__)

# Note(Jeffro): Whisper encoder states are fixed-size ([encoder_token_count, d_model] in the
# encoder dtype), so the cache is sized in entries and the byte budget is
# derived from that: 1024 entries is ~3.9 GB of host memory for large-v3
# (3.84 MB per entry) and ~1.5 GB for base.
_CACHE_MAX_ENTRIES = 1024


def build_cache_namespace(
    model: WhisperForConditionalGeneration,
    *,
    model_path: str,
    feature_extractor: WhisperFeatureExtractor,
) -> str:
    """Digest identifying this process's encoder pipeline for cache keying."""
    config = model.config
    try:
        model_config: dict[str, object] | str = config.to_dict()
    except AttributeError:
        model_config = repr(config)
    reference = next(model.model.encoder.parameters())
    payload = {
        "model_path": model_path,
        "model_config": model_config,
        "frontend": {
            "feature_size": feature_extractor.feature_size,
            "sampling_rate": feature_extractor.sampling_rate,
            "hop_length": feature_extractor.hop_length,
            "chunk_length": feature_extractor.chunk_length,
            "n_fft": feature_extractor.n_fft,
            "nb_max_frames": feature_extractor.nb_max_frames,
            "padding_value": feature_extractor.padding_value,
        },
        "dtype": str(reference.dtype),
        "device_type": reference.device.type,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.blake2b(blob, digest_size=8).hexdigest()


def expected_audio_tokens(item: MultimodalDataItem) -> int | None:
    num_tokens = item.num_audio_tokens
    return int(num_tokens) if num_tokens is not None else None


@dataclass(kw_only=True)
class LaunchedEncoderBatch:
    """An encoder batch queued on the encoder stream but not yet delivered."""

    batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]]
    embeddings: list[torch.Tensor]
    host_copies: list[torch.Tensor | None]
    done: torch.cuda.Event | None
    started_s: float
    error: Exception | None = None


class WhisperPreLMEncoderService(
    PreLMEncoderService[MultimodalDataItem, torch.Tensor, torch.Tensor]
):
    """Encode before admission with single-flight deduplication and a CPU LRU."""

    ENCODE_TIMEOUT_S = 300.0

    def __init__(
        self,
        model: WhisperForConditionalGeneration,
        *,
        cache_namespace: str,
        encoder_token_count: int,
        cache_max_entries: int = _CACHE_MAX_ENTRIES,
        cache_max_bytes: int | None = None,
        max_batch_size: int = 8,
        max_batch_wait_ms: int = 0,
        pin_host_memory: bool = True,
        pipeline_batches: bool = False,
    ) -> None:
        if encoder_token_count < 1:
            raise ValueError(
                f"encoder_token_count must be >= 1, got {encoder_token_count}"
            )
        else:
            pass
        if cache_max_entries < 0:
            raise ValueError(f"cache_max_entries must be >= 0, got {cache_max_entries}")
        else:
            pass
        if cache_max_bytes is not None and cache_max_bytes < 0:
            raise ValueError(f"cache_max_bytes must be >= 0, got {cache_max_bytes}")
        else:
            pass
        self.pipeline_batches = pipeline_batches
        self.model = model
        reference = next(model.model.encoder.parameters())
        self.device = reference.device
        self.dtype = reference.dtype
        self.hidden_size = int(model.config.d_model)
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )

        self.encoder_token_count = int(encoder_token_count)
        self._entry_bytes = (  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.encoder_token_count * self.hidden_size * self.dtype.itemsize
        )
        derived_bytes = (
            int(cache_max_entries) * self._entry_bytes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self._cache_max_bytes = (  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            derived_bytes
            if cache_max_bytes is None
            else min(derived_bytes, int(cache_max_bytes))
        )
        self._cache_capacity_entries = min(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            int(cache_max_entries),
            self._cache_max_bytes
            // self._entry_bytes,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        )
        self._pin_host_memory = (
            pin_host_memory and self.device.type == "cuda"
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.cache = StageOutputCache(
            max_size=cache_max_entries,
            max_bytes=self._cache_max_bytes,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            cache_device="cpu",
            pin_memory=self._pin_host_memory,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            name="pre_lm_audio_embeddings",
            counter_source=self.stats,
            can_clear=self.can_clear_cache,
        )
        self.pin_failures = 0
        self.prewarm_s = 0.0
        if (
            self._pin_host_memory
        ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.prewarm_pinned_pool(
                self._cache_capacity_entries
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        else:
            pass
        self.namespace = cache_namespace
        self.max_batch_size = max(int(max_batch_size), 1)
        self.max_batch_wait_s = max(float(max_batch_wait_ms), 0.0) / 1000.0
        self.lock = threading.Lock()
        self.lifecycle_lock = threading.Lock()
        self.closed = False
        self.inflight: dict[str, concurrent.futures.Future[torch.Tensor]] = {}
        self.hits = 0
        self.misses = 0
        self.merged = 0
        self.failed = 0
        self.batch_count = 0
        self.item_count = 0
        self.queue_wait_count = 0
        self.queue_wait_total_s = 0.0
        self.queue_wait_max_s = 0.0
        self.encoder_time_s = 0.0
        super().__init__(worker_name="whisper-asr-audio-encode")

    @property
    def entry_bytes(self) -> int:
        """Bytes of one cached encoder state."""
        return (
            self._entry_bytes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    @property
    def cache_max_bytes(self) -> int:
        """Effective byte budget after applying the optional cap."""
        return (
            self._cache_max_bytes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    @property
    def cache_capacity_entries(self) -> int:
        """How many encoder states the cache can hold at once."""
        return (
            self._cache_capacity_entries
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    @property
    def pin_host_memory(self) -> bool:
        """Whether cached states are held in page-locked host memory."""
        return (
            self._pin_host_memory
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def new_pinned_host(self, tokens: int) -> torch.Tensor:
        return torch.empty(
            (tokens, self.hidden_size),
            dtype=self.dtype,
            device="cpu",
            pin_memory=True,
        )

    def prewarm_pinned_pool(self, entries: int) -> None:
        """Pay the one-off cudaHostAlloc cost for the whole cache at start-up.

        Freed pinned blocks stay in PyTorch's caching host allocator, so
        allocating the full capacity once and dropping it means the first
        cache fill reuses warm blocks instead of paying ~1 ms per entry on
        the encoder worker.
        """
        if entries <= 0:
            return
        else:
            pass
        started = time.perf_counter()
        blocks: list[torch.Tensor] = []
        try:
            for _ in range(int(entries)):
                blocks.append(self.new_pinned_host(self.encoder_token_count))
        except RuntimeError as exc:
            logger.warning(
                "Whisper pre-LM cache: pinned host pool prewarm stopped after "
                "%d/%d entries (%s); remaining entries will pin lazily or fall "
                "back to pageable memory",
                len(blocks),
                entries,
                exc,
            )
        finally:
            warmed = len(blocks)
            blocks.clear()
            self.prewarm_s = time.perf_counter() - started
        logger.info(
            "Whisper pre-LM cache: prewarmed %d pinned host entries (%.1f MB) in %.2fs",
            warmed,
            warmed
            * self._entry_bytes
            / 1e6,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.prewarm_s,
        )

    def disable_pinning(self, exc: Exception) -> None:
        if (
            not self._pin_host_memory
        ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            return
        else:
            pass
        self._pin_host_memory = False  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.cache.pin_memory = False
        logger.warning(
            "Whisper pre-LM cache: pinned host allocation failed (%s); "
            "switching this cache to pageable host memory",
            exc,
        )

    def close(self) -> None:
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
                raise RuntimeError("Whisper ASR pre-LM encoder service is closed")
            else:
                pass
            self.queue.put(
                QueueEntry(
                    item=item,
                    future=future,
                    enqueued_at=time.perf_counter(),
                )
            )

    def encode_item(self, item: MultimodalDataItem) -> None:
        """Block until item.precomputed_embeddings holds encoder states."""
        expected_tokens = expected_audio_tokens(item)
        if expected_tokens is None:
            raise RuntimeError(
                "Whisper pre-LM encode requires the item's num_audio_tokens"
            )
        else:
            pass
        key = self.cache_key(item)

        if key is None:
            future = self.submit(item)
            future.result(timeout=self.ENCODE_TIMEOUT_S)
            return
        else:
            pass

        cached = self.lookup_cached_embedding(item.audio_fingerprint, expected_tokens)
        if cached is not None:
            self.attach_embedding(item, cached)
            return
        else:
            pass

        leader = False
        with self.lock:
            future = self.inflight.get(key)
            if future is None:
                cached = self.cache.get(key)
                if cached is not None and self.is_valid(cached, expected_tokens):
                    self.hits += 1
                else:
                    cached = None
                    future = concurrent.futures.Future()
                    self.inflight[key] = future
                    leader = True
                    self.misses += 1
                    try:
                        self.submit(item, future)
                    except Exception:
                        del self.inflight[key]
                        raise
            else:
                self.merged += 1
        if cached is not None:
            self.attach_embedding(item, cached)
            return
        else:
            pass
        try:
            embedding = future.result(timeout=self.ENCODE_TIMEOUT_S)
        except Exception:
            with self.lock:
                self.failed += 1
            raise
        finally:
            if leader:
                # note (shichangs): The worker can outlive the caller's timeout.
                def clear_inflight(
                    completed: concurrent.futures.Future[torch.Tensor],
                ) -> None:
                    with self.lock:
                        if self.inflight.get(key) is completed:
                            self.inflight.pop(key)
                        else:
                            pass

                future.add_done_callback(clear_inflight)
            else:
                pass
        if leader:
            return
        else:
            pass
        if not self.is_valid(embedding, expected_tokens):
            with self.lock:
                self.failed += 1
            raise RuntimeError(
                f"Whisper pre-LM encode leader for {key} returned an invalid embedding"
            )
        else:
            pass
        self.attach_embedding(item, embedding)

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
            f"Whisper pre-LM cache entry {key} failed validation "
            f"(shape={tuple(cached.shape)}, dtype={cached.dtype}); "
            f"discarding it if unchanged before re-encoding"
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
                "cache_capacity_entries": self._cache_capacity_entries,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                "cache_bytes": self.cache.current_bytes,
                "cache_evictions": self.cache.eviction_count,
                "pin_host_memory": self._pin_host_memory,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                "pin_failures": self.pin_failures,
                "pin_prewarm_s": self.prewarm_s,
            }

    def cache_key(self, item: MultimodalDataItem) -> str | None:
        return self.cache_key_from_fingerprint(item.audio_fingerprint)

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
        if self.stream is not None and embedding.is_cuda:
            embedding.record_stream(torch.cuda.default_stream(self.device))
        else:
            pass
        item.precomputed_embeddings = embedding
        item.feature = None
        item.format = MultimodalInputFormat.PRECOMPUTED_EMBEDDING

    def drain_batch(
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

    def drain_queued_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        """Take what is already queued (up to a batch) without blocking."""
        batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]] = []
        while len(batch) < self.max_batch_size:
            try:
                queued = self.queue.get_nowait()
            except queue.Empty:
                break
            if queued is QueueSignal.SHUTDOWN:
                return batch, True
            else:
                pass
            batch.append(queued)
        return batch, False

    def next_batch(
        self,
    ) -> tuple[list[QueueEntry[MultimodalDataItem, torch.Tensor]], bool]:
        return self.drain_batch()

    @contextlib.contextmanager
    def batch_context(self) -> Generator[None, None, None]:
        with torch.inference_mode():
            if self.stream is None:
                yield
            else:
                with torch.cuda.stream(self.stream):
                    yield

    def encode_batch(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self.model.encode_audio_features(items)

    def split_embeddings(
        self,
        items: list[MultimodalDataItem],
        encoded: torch.Tensor,
    ) -> list[torch.Tensor]:
        if encoded.dim() != 3:
            raise RuntimeError(
                f"Whisper encoder output rank {encoded.dim()} != 3 (expected [B, T, H])"
            )
        else:
            pass
        if encoded.shape[0] != len(items):
            raise RuntimeError(
                f"Whisper encoder batch {encoded.shape[0]} != {len(items)} items"
            )
        else:
            pass
        if encoded.shape[2] != self.hidden_size or encoded.dtype != self.dtype:
            raise RuntimeError(
                f"Whisper encoder output {tuple(encoded.shape)} ({encoded.dtype}) "
                f"!= expected hidden {self.hidden_size} ({self.dtype})"
            )
        else:
            pass
        parts: list[torch.Tensor] = []
        for index, item in enumerate(items):
            expected = expected_audio_tokens(item)
            if expected is None:
                raise RuntimeError(
                    "Whisper pre-LM encode item is missing its audio token count"
                )
            else:
                pass
            if encoded.shape[1] < expected:
                raise RuntimeError(
                    f"Whisper encoder T={encoded.shape[1]} < expected {expected}"
                )
            else:
                pass
            parts.append(encoded[index, :expected].clone())
        return parts

    def stage_host_copy(
        self, item: MultimodalDataItem | None, embedding: torch.Tensor
    ) -> torch.Tensor | None:
        """Copy embedding GPU->CPU into a pinned buffer without waiting.

        We are still on the encoder stream here, so the copy runs on the GPU
        right after the encoder kernels and the CPU thread returns at once.
        synchronize_batch (called next by the base class) waits for it, so by
        the time cache_embedding gets this tensor the data is complete.
        Returns None when pinning is off or the item has no cache key.
        """
        if (
            not self._pin_host_memory or self.cache_key(item) is None
        ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            return None
        else:
            pass
        try:
            host = self.new_pinned_host(int(embedding.shape[0]))
        except RuntimeError as exc:
            self.pin_failures += 1
            self.disable_pinning(exc)
            return None
        host.copy_(embedding, non_blocking=True)
        return host

    def synchronize_batch(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        else:
            pass

    def launch_batch(
        self, batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]]
    ) -> LaunchedEncoderBatch:
        """Queue one batch on the encoder stream without waiting for it."""
        self.notify_batch_start(batch)
        items = [entry.item for entry in batch]
        started_s = time.perf_counter()
        host_copies: list[torch.Tensor | None] = []
        try:
            with self.batch_context():
                embeddings = self.split_embeddings(items, self.encode_batch(items))
                if len(embeddings) != len(items):
                    raise RuntimeError(
                        "Encoder output count does not match request batch"
                    )
                else:
                    pass
                for item, embedding in zip(items, embeddings):
                    host_copies.append(self.stage_host_copy(item, embedding))
                    self.attach_embedding(item, embedding)
                done = torch.cuda.Event()
                done.record(self.stream)
        except Exception as exc:
            return LaunchedEncoderBatch(
                batch=batch,
                embeddings=[],
                host_copies=[],
                done=None,
                started_s=started_s,
                error=exc,
            )
        return LaunchedEncoderBatch(
            batch=batch,
            embeddings=embeddings,
            host_copies=host_copies,
            done=done,
            started_s=started_s,
        )

    def finish_batch(self, launched: LaunchedEncoderBatch) -> None:
        """Wait for a launched batch and hand its embeddings to the waiters."""
        error = launched.error
        if error is None:
            try:
                assert launched.done is not None
                launched.done.synchronize()
                for entry, embedding, host_copy in zip(
                    launched.batch, launched.embeddings, launched.host_copies
                ):
                    self.cache_embedding(entry.item, embedding, host_copy)
            except Exception as exc:
                error = exc
            else:
                pass
        else:
            pass
        elapsed_s = time.perf_counter() - launched.started_s
        if error is None:
            for entry, embedding in zip(launched.batch, launched.embeddings):
                self.set_result(entry, embedding)
        else:
            error = self.handle_batch_failure(launched.batch, error)
            if self.retry_batch(launched.batch, error):
                recovered = 0
                for entry in launched.batch:
                    try:
                        self.set_result(entry, self.execute_batch([entry.item])[0])
                        recovered += 1
                    except Exception as exc:
                        self.set_exception(entry, self.handle_item_failure(entry, exc))
                self.notify_batch_finished(launched.batch, error, recovered, elapsed_s)
                return
            else:
                for entry in launched.batch:
                    self.set_exception(entry, error)
        self.notify_batch_finished(launched.batch, error, None, elapsed_s)

    def worker(self) -> None:
        """Keep one batch in flight so the encoder stream never waits on the host.

        Batch k+1 is drained and launched while batch k still runs, so the
        stream goes straight from one encoder graph to the next instead of
        idling through the result hand-off and the next drain.
        """
        if not self.pipeline_batches or self.stream is None:
            super().worker()
            return
        else:
            pass
        in_flight: LaunchedEncoderBatch | None = None
        launched: LaunchedEncoderBatch | None = None
        batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]] = []
        try:
            shutdown = False
            while not shutdown:
                if in_flight is None:
                    batch, shutdown = self.drain_batch()
                else:
                    batch, shutdown = self.drain_queued_batch()
                launched = self.launch_batch(batch) if batch else None
                batch = []
                if launched is not None and launched.error is not None:
                    # note (shichangs): The next batch can launch before the failed one is retried.
                    traceback.clear_frames(launched.error.__traceback__)
                else:
                    pass
                if in_flight is not None:
                    self.finish_batch(in_flight)
                else:
                    pass
                in_flight = launched
            if in_flight is not None:
                self.finish_batch(in_flight)
            else:
                pass
        except Exception as worker_exc:
            logger.exception("pre-LM encoder worker failed")
            pending = list(batch)
            if in_flight is not None:
                pending.extend(in_flight.batch)
            else:
                pass
            if launched is not None and launched is not in_flight:
                pending.extend(launched.batch)
            else:
                pass
            self.fail_worker(worker_exc, pending)

    def cache_embedding(
        self,
        item: MultimodalDataItem,
        embedding: torch.Tensor,
        host_copy: torch.Tensor | None = None,
    ) -> None:
        key = self.cache_key(item)
        if key is None:
            return
        else:
            pass
        # note (Jeffro): host_copy is complete here (synchronize_batch ran in
        # between) and already pinned, so the cache stores it without another copy.
        self.cache.put(key, host_copy if host_copy is not None else embedding)

    def retry_batch(
        self, batch: list[QueueEntry[MultimodalDataItem, torch.Tensor]], _exc: Exception
    ) -> bool:
        if len(batch) == 1:
            return False
        else:
            pass
        logger.exception(
            "Whisper batched audio encode failed for %d items; retrying per item",
            len(batch),
        )
        return True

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
                f"Whisper pre-LM encoder stage: {batch_count} batches, "
                f"{item_count} items (avg "
                f"{item_count / batch_count:.2f} items/batch, "
                f"last batch: {len(batch)}), cache: {self.stats()}"
            )
        else:
            pass


__all__ = [
    "WhisperPreLMEncoderService",
    "build_cache_namespace",
]
