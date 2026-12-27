# SPDX-License-Identifier: Apache-2.0
"""Threaded scheduler for simple CPU-bound pipeline stages."""

from __future__ import annotations

import asyncio
import inspect
import logging
import queue as _queue_mod
import threading
from collections.abc import Coroutine
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Generic, Protocol, TypeVar

from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.utils.process import name_native_thread

logger = logging.getLogger(__name__)

_ABORTED_REQUEST_ID_LIMIT = 10000
_ABORTED_REQUEST_ID_RETAINED = 5000


class CountingInbox(_queue_mod.Queue[IncomingMessage]):
    """Track queued and claimed new_request ids."""

    def _init(self, maxsize: int) -> None:
        super()._init(maxsize)
        self.request_counts: dict[str, int] = {}
        self.claimed_counts: dict[str, int] = {}

    def _put(self, item: IncomingMessage) -> None:
        super()._put(item)
        if item.type != "new_request":
            return
        else:
            pass
        request_id = item.request_id
        self.request_counts[request_id] = self.request_counts.get(request_id, 0) + 1

    def _get(self) -> IncomingMessage:
        item = super()._get()
        if item.type != "new_request":
            return item
        else:
            pass
        request_id = item.request_id
        remaining = self.request_counts.get(request_id, 0) - 1
        if remaining > 0:
            self.request_counts[request_id] = remaining
        else:
            self.request_counts.pop(request_id, None)
        self.claimed_counts[request_id] = self.claimed_counts.get(request_id, 0) + 1
        return item

    def is_reachable(self, request_id: str) -> bool:
        with self.mutex:
            return (
                request_id in self.request_counts or request_id in self.claimed_counts
            )

    def release_claim(self, request_id: str) -> None:
        with self.mutex:
            remaining = self.claimed_counts.get(request_id, 0) - 1
            if remaining > 0:
                self.claimed_counts[request_id] = remaining
            else:
                self.claimed_counts.pop(request_id, None)


ComputeInput = TypeVar("ComputeInput")
ComputeResult = TypeVar("ComputeResult")


class ThreadInitializer(Protocol):
    """Prepare a new pool thread before it runs any compute."""

    def __call__(self) -> None: ...


class ThreadedSimpleScheduler(Generic[ComputeInput, ComputeResult]):
    """Run per-request work concurrently while preserving scheduler IO shape.

    This is meant for CPU-bound or blocking simple stages that previously used
    async workers plus asyncio.to_thread. GPU stages should usually prefer
    true tensor batching through SimpleScheduler(batch_compute_fn=...).

    A stage that wraps an asynchronous engine passes dispatch_fn instead of
    running compute_fn on a worker thread. The dispatcher returns a
    concurrent.futures.Future for the request (for example from
    asyncio.run_coroutine_threadsafe), so no thread is held per request and
    max_concurrency=None lets the engine own admission through its own
    running and queue limits.

    Request ids cannot be reused while an earlier lifecycle remains in the pipeline.
    """

    def __init__(
        self,
        compute_fn: (
            Callable[
                [ComputeInput], ComputeResult | Coroutine[None, None, ComputeResult]
            ]
            | None
        ),
        *,
        max_concurrency: int | None = 8,
        abort_callback: Callable[[str], None] | None = None,
        dispatch_fn: Callable[[ComputeInput], Future[ComputeResult]] | None = None,
        thread_initializer: ThreadInitializer | None = None,
    ):
        self.lock = threading.Lock()
        self.capacity_freed = threading.Condition(self.lock)
        self.inbox: CountingInbox = CountingInbox()
        self.outbox: _queue_mod.Queue[OutgoingMessage] = _queue_mod.Queue()
        self.requires_tp_work_fanout: bool = True
        self.fn = compute_fn
        self.dispatch_fn = dispatch_fn
        self.thread_initializer = thread_initializer
        if dispatch_fn is None:
            if compute_fn is None:
                raise ValueError(
                    "ThreadedSimpleScheduler requires compute_fn or dispatch_fn"
                )
            else:
                pass
            if max_concurrency is None:
                raise ValueError("Threaded compute requires a positive max_concurrency")
            else:
                pass
        else:
            pass
        self.max_concurrency = (
            None if max_concurrency is None else max(int(max_concurrency), 1)
        )
        self.executor = (
            None
            if dispatch_fn is not None
            else ThreadPoolExecutor(
                max_workers=self.max_concurrency,
                initializer=self.initialize_worker,
                thread_name_prefix="compute-pool",
            )
        )
        self.pending: dict[str, Future] = {}
        self.queued_aborts: set[str] = set()
        self.speculative_aborts: dict[str, None] = {}
        self.aborted_futures: set[Future] = set()
        self.running = False
        self.stopped = False
        self.abort_callback = abort_callback

    def initialize_worker(self) -> None:
        name_native_thread()
        if self.thread_initializer is not None:
            self.thread_initializer()
        else:
            pass

    def warm_up_serving_thread(self) -> None:
        pass

    def start(self) -> None:
        try:
            with self.capacity_freed:
                if self.stopped:
                    return
                else:
                    self.running = True
            while self.running:
                self.wait_for_capacity()
                if not self.running:
                    break
                else:
                    pass
                msg = self.inbox.get()
                if msg.type != "new_request":
                    continue
                else:
                    pass
                request_id = msg.request_id
                with self.lock:
                    try:
                        if not self.running:
                            break
                        elif self.consume_reachable_tombstone(request_id):
                            continue
                        else:
                            pass
                        if self.dispatch_fn is not None:
                            future = self.dispatch_fn(msg.data)
                        else:
                            future = self.executor.submit(self.run_one, msg.data)
                        self.pending[request_id] = future
                    finally:
                        self.inbox.release_claim(request_id)
                future.add_done_callback(
                    lambda fut, request_id=request_id: self.finish(request_id, fut)
                )
        finally:
            with self.capacity_freed:
                self.running = False
                self.capacity_freed.notify_all()
            if self.executor is not None:
                self.executor.shutdown(wait=False, cancel_futures=True)
            else:
                pass

    def stop(self) -> None:
        with self.capacity_freed:
            self.stopped = True
            self.running = False
            self.capacity_freed.notify_all()
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def enqueue(self, msg: IncomingMessage) -> None:
        """Promote speculative aborts atomically with enqueue (scheduler lock first)."""
        if msg.type != "new_request":
            self.inbox.put(msg)
            return
        else:
            pass
        with self.lock:
            if msg.request_id in self.speculative_aborts:
                self.speculative_aborts.pop(msg.request_id, None)
                self.queued_aborts.add(msg.request_id)
            else:
                pass
            self.inbox.put(msg)

    def abort(self, request_id: str) -> None:
        """Cancel running work or suppress it before dispatch."""
        with self.lock:
            future = self.pending.pop(request_id, None)
            if future is not None:
                self.aborted_futures.add(future)
                self.capacity_freed.notify()
            elif self.inbox.is_reachable(request_id):
                self.queued_aborts.add(request_id)
            else:
                self.record_speculative_abort(request_id)
        if future is not None:
            future.cancel()
        else:
            pass
        self.run_abort_callback(request_id)

    def has_pending_cache_writes(self) -> bool:
        """Report in-flight compute that can still write a cache."""
        with self.lock:
            return bool(self.pending or self.aborted_futures)

    def run_abort_callback(self, request_id: str) -> None:
        if self.abort_callback is None:
            return
        else:
            pass
        try:
            self.abort_callback(request_id)
        except Exception:
            logger.exception(
                "ThreadedSimpleScheduler: abort_callback failed for %s", request_id
            )

    def consume_reachable_tombstone(self, request_id: str) -> bool:
        if request_id in self.queued_aborts:
            self.queued_aborts.discard(request_id)
            self.speculative_aborts.pop(request_id, None)
            return True
        else:
            pass
        if request_id in self.speculative_aborts:
            self.speculative_aborts.pop(request_id, None)
            return True
        else:
            pass
        return False

    def record_speculative_abort(self, request_id: str) -> None:
        if request_id in self.speculative_aborts:
            return
        else:
            pass
        if len(self.speculative_aborts) >= _ABORTED_REQUEST_ID_LIMIT:
            while len(self.speculative_aborts) >= _ABORTED_REQUEST_ID_RETAINED:
                self.speculative_aborts.pop(next(iter(self.speculative_aborts)), None)
        else:
            pass
        self.speculative_aborts[request_id] = None

    def has_tombstone(self, request_id: str) -> bool:
        return request_id in self.queued_aborts or request_id in self.speculative_aborts

    def wait_for_capacity(self) -> None:
        if self.max_concurrency is None:
            return
        else:
            pass
        with self.capacity_freed:
            self.capacity_freed.wait_for(
                lambda: not self.running or len(self.pending) < self.max_concurrency
            )

    def run_one(self, payload: ComputeInput) -> ComputeResult:
        result = self.fn(payload)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        else:
            pass
        return result

    def log_failure(self, request_id: str, exc: BaseException) -> None:
        """Log a failed request from inside the handler of exc."""
        del exc
        logger.exception(
            "ThreadedSimpleScheduler: compute_fn failed for %s", request_id
        )

    def finish(self, request_id: str, future: Future) -> None:
        with self.lock:
            if self.pending.get(request_id) is future:
                self.pending.pop(request_id, None)
                self.capacity_freed.notify()
            else:
                pass
            aborted = future in self.aborted_futures
        if aborted or future.cancelled():
            # Note: (Jiaxin Deng) a compute that finished after the abort may
            # have registered side effects the abort-time callback ran too
            # early to see.
            try:
                self.run_abort_callback(request_id)
            finally:
                with self.lock:
                    self.aborted_futures.discard(future)
            return
        else:
            pass

        try:
            result = future.result()
        except BaseException as exc:
            self.log_failure(request_id, exc)
            self.outbox.put(
                OutgoingMessage(request_id=request_id, type="error", data=exc)
            )
            return

        self.outbox.put(
            OutgoingMessage(request_id=request_id, type="result", data=result)
        )
