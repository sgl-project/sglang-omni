# SPDX-License-Identifier: Apache-2.0
"""SimpleScheduler — lightweight scheduler for non-AR stages.

For stages that just run a function (preprocessing, encoders, decode, code2wav).
No KV cache, no batching. Just: inbox.get() → run function → outbox.put().

Same inbox/outbox interface as OmniScheduler so Stage doesn't need branching.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import inspect
import logging
import queue as _queue_mod
import threading
import time
from collections.abc import Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Awaitable, Callable, Generic, Protocol

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.threaded_simple_scheduler import ComputeInput, ComputeResult

logger = logging.getLogger(__name__)


class RequestArrivalHook(Protocol):
    def __call__(self, payload: StagePayload) -> None: ...


class SimpleScheduler(Generic[ComputeInput, ComputeResult]):
    """Process requests one at a time via a callable.

    Supports sync and async callables for new_request messages only.
    A batch_compute_fn may return a BaseException in an item's
    result slot to fail only that request while preserving the rest of the batch.
    Streaming stages should provide a dedicated scheduler implementation
    (for example Code2WavScheduler) rather than rely on SimpleScheduler.
    """

    def __init__(
        self,
        compute_fn: Callable[
            [ComputeInput], ComputeResult | Coroutine[None, None, ComputeResult]
        ],
        *,
        batch_compute_fn: (
            Callable[
                [list[ComputeInput]],
                Sequence[ComputeResult]
                | Coroutine[None, None, Sequence[ComputeResult]],
            ]
            | None
        ) = None,
        max_batch_size: int = 1,
        max_batch_wait_ms: int = 0,
        batch_wait_when_idle: bool = True,
        request_cost_fn: Callable[[StagePayload], int] | None = None,
        max_batch_cost: int | None = None,
        max_concurrency: int = 1,
        abort_callback: Callable[[str], None] | None = None,
        shutdown_callback: Callable[[], None] | None = None,
        request_arrival_hook: RequestArrivalHook | None = None,
    ):
        self.inbox: _queue_mod.Queue[IncomingMessage] = _queue_mod.Queue()
        self.outbox: _queue_mod.Queue[OutgoingMessage] = _queue_mod.Queue()
        self.requires_tp_work_fanout: bool = True
        self.fn = compute_fn
        self.batch_fn = batch_compute_fn
        self.max_batch_size = max(int(max_batch_size), 1)
        self.max_batch_wait_s = max(float(max_batch_wait_ms), 0.0) / 1000.0
        self.batch_wait_when_idle = bool(batch_wait_when_idle)
        self.request_cost_fn = request_cost_fn
        self.max_batch_cost = (
            max(int(max_batch_cost), 0) if max_batch_cost is not None else None
        )
        # Note (Chenchen, Chenyang):
        # max_concurrency > 1 spawns N worker coroutines that dispatch compute_fn
        # to a pool of N threads so synchronous chunks do not pin the event loop.
        # Requires compute_fn to be re-entrant. Mutually exclusive with the
        # batch_compute_fn path (set one or the other, not both).
        self.max_concurrency = max(int(max_concurrency), 1)
        if self.max_concurrency > 1 and batch_compute_fn is not None:
            raise ValueError(
                "max_concurrency > 1 and batch_compute_fn are mutually exclusive"
            )
        else:
            pass
        self.abort_callback = abort_callback
        self.shutdown_callback = shutdown_callback
        self.request_arrival_hook = request_arrival_hook
        self.shutdown_lock = threading.Lock()
        self.stop_requested = False
        self.aborted: collections.OrderedDict[str, None] = collections.OrderedDict()
        self.abort_lock = threading.Lock()
        self.active_work = 0
        self.running = False
        self.pending_messages: collections.deque[IncomingMessage] = collections.deque()

    def cleanup_aborted_request(self, request_id: str) -> None:
        if self.abort_callback is None:
            return
        else:
            pass
        try:
            self.abort_callback(request_id)
        except Exception:
            logger.exception("SimpleScheduler: abort cleanup failed for %s", request_id)

    def is_aborted(self, request_id: str) -> bool:
        with self.abort_lock:
            return request_id in self.aborted

    def consume_if_aborted(self, request_id: str) -> bool:
        with self.abort_lock:
            if request_id not in self.aborted:
                return False
            else:
                pass
            self.aborted.pop(request_id, None)
        self.cleanup_aborted_request(request_id)
        return True

    def has_pending_cache_writes(self) -> bool:
        """Report in-flight compute that can still write a cache."""
        with self.abort_lock:
            return self.active_work > 0

    def enqueue(self, message: IncomingMessage) -> None:
        """Runs on the stage event loop, so the arrival hook must not block."""
        if message.type == "new_request" and self.request_arrival_hook is not None:
            self.request_arrival_hook(message.data)
        else:
            pass
        self.inbox.put(message)

    def message_cost(self, msg: IncomingMessage) -> int:
        if self.request_cost_fn is None or msg.type != "new_request":
            return 0
        else:
            pass
        return max(int(self.request_cost_fn(msg.data)), 0)

    def next_message(self) -> IncomingMessage:
        if self.pending_messages:
            return self.pending_messages.popleft()
        else:
            pass
        return self.inbox.get()

    def collect_batch(self, first_msg: IncomingMessage) -> list[IncomingMessage]:
        batch = [first_msg]
        if self.batch_fn is None or self.max_batch_size <= 1:
            return batch
        else:
            pass

        batch_cost = self.message_cost(first_msg)
        deadline: float | None = (
            time.monotonic() + self.max_batch_wait_s
            if self.batch_wait_when_idle
            else None
        )
        while len(batch) < self.max_batch_size and not self.stop_requested:
            try:
                msg = self.inbox.get_nowait()
            except _queue_mod.Empty:
                if deadline is None:
                    break
                else:
                    pass
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                else:
                    pass
                try:
                    msg = self.inbox.get(timeout=remaining)
                except _queue_mod.Empty:
                    break

            if msg.type == "new_request":
                if self.max_batch_cost is not None:
                    try:
                        msg_cost = self.message_cost(msg)
                    except Exception as exc:
                        if self.consume_if_aborted(msg.request_id):
                            continue
                        else:
                            logger.exception(
                                f"SimpleScheduler: request cost failed for {msg.request_id}"
                            )
                            self.emit_error(msg.request_id, exc, self.outbox)
                            continue
                    if batch and batch_cost + msg_cost > self.max_batch_cost:
                        self.pending_messages.appendleft(msg)
                        break
                    else:
                        pass
                    batch_cost += msg_cost
                else:
                    pass
                batch.append(msg)
                if deadline is None:
                    deadline = time.monotonic() + self.max_batch_wait_s
                else:
                    pass
            else:
                self.pending_messages.append(msg)
        return batch

    @staticmethod
    def emit_result(
        request_id: str,
        result: object,
        outbox: _queue_mod.Queue[OutgoingMessage],
    ) -> None:
        outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=result,
            )
        )

    @staticmethod
    def emit_error(
        request_id: str, error: BaseException, outbox: _queue_mod.Queue[OutgoingMessage]
    ) -> None:
        outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="error",
                data=error,
            )
        )

    def run_single(self, msg: IncomingMessage, loop: asyncio.AbstractEventLoop) -> None:
        if self.consume_if_aborted(msg.request_id):
            return
        else:
            pass
        try:
            result = self.fn(msg.data)
            if asyncio.iscoroutine(result):
                result = loop.run_until_complete(result)
            else:
                pass
        except Exception:
            if self.consume_if_aborted(msg.request_id):
                return
            else:
                pass
            raise
        if self.consume_if_aborted(msg.request_id):
            return
        else:
            pass
        self.emit_result(msg.request_id, result, self.outbox)

    def run_batch(
        self,
        batch: list[IncomingMessage],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        if self.batch_fn is None or len(batch) <= 1:
            for msg in batch:
                self.run_single(msg, loop)
            return
        else:
            pass

        payloads = [msg.data for msg in batch]
        results = self.batch_fn(payloads)
        if asyncio.iscoroutine(results):
            results = loop.run_until_complete(results)
        else:
            pass
        if len(results) != len(batch):
            raise ValueError(
                f"batch_compute_fn returned {len(results)} results for {len(batch)} requests"
            )
        else:
            pass
        for msg, result in zip(batch, results):
            if self.consume_if_aborted(msg.request_id):
                continue
            else:
                pass
            if isinstance(result, BaseException):
                self.emit_error(msg.request_id, result, self.outbox)
            else:
                self.emit_result(msg.request_id, result, self.outbox)

    @staticmethod
    async def await_result(result: Awaitable[ComputeResult]) -> ComputeResult:
        return await result

    def run_compute_in_thread(self, payload: ComputeInput) -> ComputeResult:
        result = self.fn(payload)
        if inspect.isawaitable(result):
            result = asyncio.run(self.await_result(result))
        else:
            pass
        return result

    def warm_up_serving_thread(self) -> None:
        pass

    def start(self) -> None:
        """Run the processing loop (blocks the thread)."""
        with self.shutdown_lock:
            if self.stop_requested:
                return
            else:
                self.running = True
        if self.max_concurrency > 1:
            self.start_concurrent()
        else:
            self.start_serial()

    def start_serial(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            while self.running:
                msg = self.next_message()
                if not self.running:
                    break
                elif msg.type == "new_request":
                    batch = [msg]
                    with self.abort_lock:
                        self.active_work += 1
                    try:
                        if self.consume_if_aborted(msg.request_id):
                            continue
                        else:
                            pass
                        batch = self.collect_batch(msg)
                        if not self.running:
                            break
                        else:
                            self.run_batch(batch, loop)
                    except Exception as exc:
                        logger.exception(
                            "SimpleScheduler: compute_fn failed for %s", msg.request_id
                        )
                        for failed_msg in batch:
                            if self.consume_if_aborted(failed_msg.request_id):
                                continue
                            else:
                                pass
                            self.emit_error(
                                failed_msg.request_id,
                                exc,
                                self.outbox,
                            )
                    finally:
                        with self.abort_lock:
                            self.active_work -= 1
                else:
                    pass
        finally:
            loop.close()

    def start_concurrent(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self.run_workers(loop))
        finally:
            loop.close()

    async def run_workers(self, loop: asyncio.AbstractEventLoop) -> None:
        async_inbox: asyncio.Queue[IncomingMessage] = asyncio.Queue()

        async def bridge_inbox() -> None:
            while self.running:
                try:
                    msg = await loop.run_in_executor(
                        None, lambda: self.inbox.get(timeout=0.05)
                    )
                except _queue_mod.Empty:
                    continue
                await async_inbox.put(msg)
                del msg

        async def worker() -> None:
            while self.running:
                # note (shichangs): Each idle worker can otherwise pin one input and its consumed output.
                msg = result = None
                try:
                    msg = await asyncio.wait_for(async_inbox.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                if not self.running:
                    return
                elif msg.type != "new_request":
                    continue
                else:
                    pass
                with self.abort_lock:
                    self.active_work += 1
                try:
                    if self.consume_if_aborted(msg.request_id):
                        continue
                    else:
                        pass
                    result = await loop.run_in_executor(
                        compute_executor,
                        contextvars.copy_context().run,
                        self.run_compute_in_thread,
                        msg.data,
                    )
                    if self.consume_if_aborted(msg.request_id):
                        continue
                    else:
                        pass
                    self.emit_result(msg.request_id, result, self.outbox)
                except Exception as exc:
                    if self.consume_if_aborted(msg.request_id):
                        continue
                    else:
                        pass
                    logger.exception(
                        "SimpleScheduler: compute_fn failed for %s", msg.request_id
                    )
                    self.emit_error(msg.request_id, exc, self.outbox)
                finally:
                    with self.abort_lock:
                        self.active_work -= 1

        # note (luojiaxuan): compute owns exactly max_concurrency threads because every thread that runs a CUDA stage keeps its own cuBLAS and cuDNN handles and workspaces for the life of the process; the loop's default executor, shared with the inbox poll, grows toward 32 threads.
        with ThreadPoolExecutor(
            max_workers=self.max_concurrency,
            thread_name_prefix="simple-scheduler-compute",
        ) as compute_executor:
            bridge_task = asyncio.create_task(bridge_inbox())
            worker_tasks = [
                asyncio.create_task(worker()) for _ in range(self.max_concurrency)
            ]
            try:
                await asyncio.gather(bridge_task, *worker_tasks)
            except asyncio.CancelledError:
                # Expected during shutdown/task cancellation; suppress intentionally.
                logger.debug("SimpleScheduler: run_workers cancelled during shutdown")

    def stop(self) -> None:
        with self.shutdown_lock:
            self.stop_requested = True
            self.running = False
            callback = self.shutdown_callback
            self.shutdown_callback = None
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))
        if callback is not None:
            callback()
        else:
            pass

    def abort(self, request_id: str) -> None:
        with self.abort_lock:
            self.aborted[request_id] = None
            self.aborted.move_to_end(request_id)
            if len(self.aborted) > 10000:
                for _ in range(len(self.aborted) - 5000):
                    self.aborted.popitem(last=False)
            else:
                pass
        self.cleanup_aborted_request(request_id)
