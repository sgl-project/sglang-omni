# SPDX-License-Identifier: Apache-2.0
"""Shared mechanics for pre-LM encoder services."""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from typing_extensions import Generic, TypeVar

if TYPE_CHECKING:
    import torch
else:
    pass

ItemT = TypeVar("ItemT")
EncodedT = TypeVar("EncodedT")
EmbeddingT = TypeVar("EmbeddingT")
ResultT = TypeVar("ResultT")

logger = logging.getLogger(__name__)


class QueueSignal(Enum):
    SHUTDOWN = auto()


@dataclass(slots=True)
class QueueEntry(Generic[ItemT, ResultT]):
    item: ItemT
    future: concurrent.futures.Future[ResultT]
    enqueued_at: float | None = None
    settled: bool = False


class PreLMEncoderServiceBase(ABC, Generic[ItemT, EncodedT, EmbeddingT, ResultT]):
    """Run model-owned encoder hooks on a queue-backed worker thread."""

    pending_items: int = 0

    def __init__(self, *, worker_name: str, max_queue_size: int = 0) -> None:
        if max_queue_size < 0:
            raise ValueError(f"max_queue_size must be >= 0, got {max_queue_size}")
        else:
            pass
        self.queue: queue.Queue[QueueEntry[ItemT, ResultT] | QueueSignal] = queue.Queue(
            maxsize=max_queue_size
        )
        self.worker_state_lock = threading.Lock()
        self.worker_error: Exception | None = None
        self.pending_items = 0
        self.thread = threading.Thread(
            target=self.worker,
            name=worker_name,
            daemon=True,
        )
        self.thread.start()

    def enqueue(
        self,
        item: ItemT,
        future: concurrent.futures.Future[ResultT],
    ) -> None:
        entry = QueueEntry(item=item, future=future)
        while True:
            try:
                self.queue.put(entry, timeout=0.1)
                return
            except queue.Full:
                with self.worker_state_lock:
                    if self.worker_error is not None:
                        raise RuntimeError(
                            "pre-LM encoder worker has failed"
                        ) from self.worker_error
                    else:
                        pass

    def submit(
        self,
        item: ItemT,
        future: concurrent.futures.Future[ResultT] | None = None,
    ) -> concurrent.futures.Future[ResultT]:
        if future is None:
            future = concurrent.futures.Future()
        else:
            pass
        with self.worker_state_lock:
            if self.worker_error is not None:
                raise RuntimeError(
                    "pre-LM encoder worker has failed"
                ) from self.worker_error
            else:
                pass
            self.pending_items += 1
        try:
            self.enqueue(item, future)
        except Exception:
            with self.worker_state_lock:
                self.pending_items = max(0, self.pending_items - 1)
            raise
        with self.worker_state_lock:
            worker_error = self.worker_error
            if worker_error is not None:
                self.pending_items = 0
            else:
                pass
        if worker_error is not None and not future.done():
            future.set_exception(worker_error)
        else:
            pass
        return future

    def can_clear_cache(self) -> bool:
        """Report whether all queued and in-flight encoder work has settled."""
        with self.worker_state_lock:
            return self.worker_error is not None or self.pending_items == 0

    def mark_entry_settled(self, entry: QueueEntry[ItemT, ResultT]) -> None:
        with self.worker_state_lock:
            if entry.settled:
                return
            else:
                entry.settled = True
                self.pending_items = max(0, self.pending_items - 1)

    @abstractmethod
    def next_batch(self) -> tuple[list[QueueEntry[ItemT, ResultT]], bool]:
        raise NotImplementedError

    def batch_context(self) -> AbstractContextManager[None]:
        return contextlib.nullcontext()

    @abstractmethod
    def encode_batch(self, items: list[ItemT]) -> EncodedT:
        raise NotImplementedError

    @abstractmethod
    def split_embeddings(
        self,
        items: list[ItemT],
        encoded: EncodedT,
    ) -> list[EmbeddingT]:
        raise NotImplementedError

    @abstractmethod
    def attach_embedding(self, item: ItemT, embedding: EmbeddingT) -> None:
        raise NotImplementedError

    def attach_before_synchronize(self) -> bool:
        return True

    def synchronize_batch(self) -> None:
        pass

    def stage_host_copy(
        self, item: ItemT, embedding: EmbeddingT
    ) -> torch.Tensor | None:
        """Optionally copy embedding from GPU to CPU for the cache.

        Called for each item right after split_embeddings, while the encoder
        stream is still the current stream and before synchronize_batch. A
        subclass can therefore do a non-blocking GPU->CPU copy here; the copy
        queues behind the encoder kernels and synchronize_batch waits for it,
        so no extra synchronization is needed. The returned object is passed
        unchanged to cache_embedding as host_copy. The default returns None,
        which means cache_embedding receives host_copy=None and copies on its
        own (synchronously) if it wants to cache.
        """
        del item, embedding
        return None

    def cache_embedding(
        self,
        item: ItemT,
        # TODO(Jeffro): once every service stages its own host copy via
        # stage_host_copy, drop this device-side embedding and cache host_copy only.
        embedding: EmbeddingT,
        host_copy: torch.Tensor | None = None,
    ) -> None:
        pass

    def execute_batch(self, items: list[ItemT]) -> list[EmbeddingT]:
        attach_before_synchronize = self.attach_before_synchronize()
        with self.batch_context():
            encoded = self.encode_batch(items)
            embeddings = self.split_embeddings(items, encoded)
            if len(embeddings) != len(items):
                raise RuntimeError(
                    f"split_embeddings returned {len(embeddings)} embeddings "
                    f"for {len(items)} items"
                )
            else:
                pass
            host_copies = [
                self.stage_host_copy(item, embedding)
                for item, embedding in zip(items, embeddings)
            ]
            if attach_before_synchronize:
                for item, embedding in zip(items, embeddings):
                    self.attach_embedding(item, embedding)
            else:
                pass
        self.synchronize_batch()
        if not attach_before_synchronize:
            for item, embedding in zip(items, embeddings):
                self.attach_embedding(item, embedding)
        else:
            pass
        for item, embedding, host_copy in zip(items, embeddings, host_copies):
            self.cache_embedding(item, embedding, host_copy)
        return embeddings

    def handle_batch_failure(
        self,
        batch: list[QueueEntry[ItemT, ResultT]],
        exc: Exception,
    ) -> Exception:
        return exc

    def handle_item_failure(
        self,
        entry: QueueEntry[ItemT, ResultT],
        exc: Exception,
    ) -> Exception:
        return exc

    def retry_batch(
        self,
        batch: list[QueueEntry[ItemT, ResultT]],
        exc: Exception,
    ) -> bool:
        return False

    @abstractmethod
    def future_result(self, embedding: EmbeddingT) -> ResultT:
        raise NotImplementedError

    def on_batch_start(self, batch: list[QueueEntry[ItemT, ResultT]]) -> None:
        pass

    def on_batch_finished(
        self,
        batch: list[QueueEntry[ItemT, ResultT]],
        batch_exc: Exception | None,
        retry_recovered: int | None,
        elapsed_s: float,
    ) -> None:
        pass

    def set_exception(self, entry: QueueEntry[ItemT, ResultT], exc: Exception) -> None:
        self.mark_entry_settled(entry)
        if entry.future.done():
            return
        else:
            pass
        try:
            entry.future.set_exception(exc)
        except concurrent.futures.InvalidStateError:
            logger.warning("pre-LM encoder future completed before exception dispatch")

    def set_result(
        self, entry: QueueEntry[ItemT, ResultT], embedding: EmbeddingT
    ) -> None:
        if entry.future.done():
            self.mark_entry_settled(entry)
            return
        else:
            pass
        try:
            result = self.future_result(embedding)
            self.mark_entry_settled(entry)
            entry.future.set_result(result)
        except concurrent.futures.InvalidStateError:
            logger.warning("pre-LM encoder future completed before result dispatch")
        except Exception as exc:
            self.set_exception(entry, exc)

    def notify_batch_start(self, batch: list[QueueEntry[ItemT, ResultT]]) -> None:
        try:
            self.on_batch_start(batch)
        except Exception:
            logger.exception("pre-LM encoder batch-start hook failed")

    def notify_batch_finished(
        self,
        batch: list[QueueEntry[ItemT, ResultT]],
        batch_exc: Exception | None,
        retry_recovered: int | None,
        elapsed_s: float,
    ) -> None:
        try:
            self.on_batch_finished(
                batch,
                batch_exc,
                retry_recovered,
                elapsed_s,
            )
        except Exception:
            logger.exception("pre-LM encoder batch-finished hook failed")

    def fail_worker(
        self,
        exc: Exception,
        current_batch: list[QueueEntry[ItemT, ResultT]],
    ) -> None:
        with self.worker_state_lock:
            self.worker_error = exc
            self.pending_items = 0
            pending = list(current_batch)
            while True:
                try:
                    queued = self.queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(queued, QueueEntry):
                    pending.append(queued)
                else:
                    pass
        for entry in pending:
            self.set_exception(entry, exc)

    def worker(self) -> None:
        batch: list[QueueEntry[ItemT, ResultT]] = []
        try:
            while True:
                batch, shutdown = self.next_batch()
                if not batch:
                    return
                else:
                    pass
                self.notify_batch_start(batch)
                items = [entry.item for entry in batch]
                encode_start = time.perf_counter()
                try:
                    embeddings = self.execute_batch(items)
                except Exception as batch_exc:
                    batch_exc = self.handle_batch_failure(batch, batch_exc)
                    if not self.retry_batch(batch, batch_exc):
                        for entry in batch:
                            self.set_exception(entry, batch_exc)
                        self.notify_batch_finished(
                            batch,
                            batch_exc,
                            None,
                            time.perf_counter() - encode_start,
                        )
                        if shutdown:
                            return
                        else:
                            pass
                        batch = []
                        continue
                    else:
                        pass
                    recovered = 0
                    for entry in batch:
                        try:
                            embedding = self.execute_batch([entry.item])[0]
                            self.set_result(entry, embedding)
                            recovered += 1
                        except Exception as item_exc:
                            item_exc = self.handle_item_failure(entry, item_exc)
                            self.set_exception(entry, item_exc)
                    self.notify_batch_finished(
                        batch,
                        batch_exc,
                        recovered,
                        time.perf_counter() - encode_start,
                    )
                    if shutdown:
                        return
                    else:
                        pass
                    batch = []
                    continue
                for entry, embedding in zip(batch, embeddings):
                    self.set_result(entry, embedding)
                self.notify_batch_finished(
                    batch,
                    None,
                    None,
                    time.perf_counter() - encode_start,
                )
                if shutdown:
                    return
                else:
                    pass
                batch = []
        except Exception as worker_exc:
            logger.exception("pre-LM encoder worker failed")
            self.fail_worker(worker_exc, batch)


class PreLMEncoderService(
    PreLMEncoderServiceBase[ItemT, EncodedT, EmbeddingT, EmbeddingT],
    Generic[ItemT, EncodedT, EmbeddingT],
):
    def future_result(self, embedding: EmbeddingT) -> EmbeddingT:
        return embedding


__all__ = [
    "PreLMEncoderService",
    "PreLMEncoderServiceBase",
    "QueueEntry",
    "QueueSignal",
]
