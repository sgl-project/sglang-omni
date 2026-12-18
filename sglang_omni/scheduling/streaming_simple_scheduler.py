# SPDX-License-Identifier: Apache-2.0
"""Shared scheduler for simple stages that process streaming chunks.

This keeps SimpleScheduler's inbox/outbox contract, but adds the request
lifecycle needed by stream-processing stages such as vocoders:

1. new_request for both streaming setup and non-streaming compute
2. stream_chunk carrying a StreamItem
3. stream_done that may arrive before the terminal payload
4. non-streaming single and batched compute
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import queue as queue_mod
import threading
import time
from collections.abc import Coroutine, Iterator, Sequence
from typing import Callable

from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import RequestArrivalHook

logger = logging.getLogger(__name__)

ABORTED_REQUEST_ID_LIMIT = 10000
ABORTED_REQUEST_ID_RETAINED = 5000
COMPLETED_NON_STREAMING_REQUEST_ID_LIMIT = 10000
COMPLETED_NON_STREAMING_REQUEST_ID_RETAINED = 5000


class StreamingSimpleScheduler:
    """Scheduler base for simple stages with streaming input.

    Subclasses implement the streaming hooks. Non-streaming requests use
    compute_fn / batch_compute_fn exactly like SimpleScheduler, while
    streaming requests are kept out of the non-streaming batch path.
    """

    can_batch_stream_chunks: bool = False
    stream_chunk_batch_max: int | None = None
    stream_chunk_batch_distinct_requests: bool = False

    def __init__(
        self,
        compute_fn: (
            Callable[
                [StagePayload],
                StagePayload | Coroutine[None, None, StagePayload],
            ]
            | None
        ),
        *,
        batch_compute_fn: (
            Callable[
                [list[StagePayload]],
                Sequence[StagePayload] | Coroutine[None, None, Sequence[StagePayload]],
            ]
            | None
        ) = None,
        max_batch_size: int = 1,
        max_batch_wait_ms: float = 0,
        batch_wait_when_idle: bool = True,
        request_arrival_hook: RequestArrivalHook | None = None,
        request_cost_fn: Callable[[StagePayload], int] | None = None,
        max_batch_cost: int | None = None,
        abort_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.inbox: queue_mod.Queue[IncomingMessage] = queue_mod.Queue()
        self.outbox: queue_mod.Queue[OutgoingMessage] = queue_mod.Queue()
        self.requires_tp_work_fanout: bool = True

        self.compute_fn = compute_fn
        self.batch_fn = batch_compute_fn
        self.max_batch_size = max(int(max_batch_size), 1)
        self.max_batch_wait_s = max(float(max_batch_wait_ms), 0.0) / 1000.0
        self.request_cost_fn = request_cost_fn
        self.max_batch_cost = (
            max(int(max_batch_cost), 0) if max_batch_cost is not None else None
        )
        self.abort_callback = abort_callback
        self.batch_wait_when_idle = batch_wait_when_idle
        self.request_arrival_hook = request_arrival_hook

        self.running = False
        self.pending_messages: collections.deque[IncomingMessage] = collections.deque()
        self.pending_done: set[str] = set()
        self.stream_payloads: dict[str, StagePayload] = {}
        self.aborted_request_ids: set[str] = set()
        self.pending_abort_cleanup: queue_mod.SimpleQueue[str] = queue_mod.SimpleQueue()
        self.serving_thread: threading.Thread | None = None
        self.completed_non_streaming_request_ids: set[str] = set()
        self.completed_stream_request_ids: dict[str, None] = {}
        self.state_lock = threading.RLock()
        self.abort_lock = threading.Lock()
        self.active_work = 0
        self.pending_abort_count = 0

    def enqueue(self, message: IncomingMessage) -> None:
        if message.type == "new_request" and self.request_arrival_hook is not None:
            self.request_arrival_hook(message.data)
        else:
            pass
        self.inbox.put(message)

    def is_streaming_payload(
        self,
        payload: StagePayload,
    ) -> bool:
        return False

    def validate_non_streaming_payload(self, payload: StagePayload) -> None:
        del payload

    def on_streaming_new_request(
        self,
        request_id: str,
        payload: StagePayload,
    ) -> None:
        del request_id, payload

    def on_stream_chunk(
        self, request_id: str, item: StreamItem
    ) -> list[OutgoingMessage]:
        del request_id, item
        return []

    def on_stream_chunk_batch(self, items: list[tuple[str, StreamItem]]) -> None:
        """Caller holds no lock and ignores any return.

        Subclasses own their locking and emit via outbox internally.
        """
        for request_id, item in items:
            if self.is_aborted(request_id):
                continue
            else:
                pass
            try:
                self.handle_stream_chunk(request_id, item)
            except Exception as exc:
                self.emit_error(request_id, exc)
                self.abort(request_id)

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage] | None:
        """Messages that complete the stream, or None to complete it later
        through complete_stream_request."""
        del request_id
        return []

    def on_stream_done_before_payload(self, request_id: str) -> list[OutgoingMessage]:
        """Output a stage owes the client the moment the producer signals EOS.

        stream_done routinely lands before the terminal payload, so the
        rest of on_stream_done is deferred until the payload latches the
        request. Anything already computed must not wait on that latch.
        """
        del request_id
        return []

    def clear_stream_state(self, request_id: str) -> None:
        del request_id

    def has_ready_work(self) -> bool:
        """True when a compute step can run on already-ingested state."""
        return False

    def run_ready_step(self) -> None:
        """One compute step on already-ingested state; runs off the inbox."""

    def service_deferred_work(self, loop: asyncio.AbstractEventLoop) -> bool:
        """Return whether a ready step ran before the next inbox iteration."""
        del loop
        return False

    def warm_up_serving_thread(self) -> None:
        pass

    @contextlib.contextmanager
    def active_work_scope(self) -> Iterator[None]:
        with self.abort_lock:
            self.active_work += 1
        try:
            yield
        finally:
            with self.abort_lock:
                self.active_work -= 1

    def has_pending_cache_writes(self) -> bool:
        """Report in-flight compute or queued abort cleanup that still touches stage caches."""
        with self.abort_lock:
            return self.active_work > 0 or self.pending_abort_count > 0

    def start(self) -> None:
        self.serving_thread = threading.current_thread()
        self.running = True
        loop = asyncio.new_event_loop()
        try:
            while self.running:
                self.drain_abort_cleanup()
                with self.active_work_scope():
                    ran_ready_step = self.service_deferred_work(loop)
                if self.has_ready_work():
                    # note (ratish): drain queued messages into state before a
                    # step, so ranking never sees a stale inbox
                    try:
                        msg = self.get_batch_message()
                    except queue_mod.Empty:
                        if not ran_ready_step:
                            with self.active_work_scope():
                                self.run_ready_step()
                        else:
                            pass
                        continue
                else:
                    msg = self.next_message()
                    if msg is None:
                        continue
                    else:
                        pass
                if msg.type == "wakeup":
                    continue
                else:
                    pass
                with self.active_work_scope():
                    if self.is_aborted(msg.request_id):
                        continue
                    else:
                        pass
                    try:
                        self.handle_message(msg, loop)
                    except Exception as exc:
                        logger.exception(
                            "%s failed for %s",
                            self.__class__.__name__,
                            msg.request_id,
                        )
                        self.emit_error(msg.request_id, exc)
                        self.abort(msg.request_id)
        finally:
            self.serving_thread = None
            self.drain_abort_cleanup()
            loop.close()

    def stop(self) -> None:
        self.running = False

    def abort(self, request_id: str) -> None:
        # note (goldenfox2025): the stage event loop must be able to cancel a decoder that holds state_lock across windows.
        self.record_aborted_request_id(request_id)
        external_abort = (
            self.serving_thread is not None
            and self.serving_thread is not threading.current_thread()
        )
        if external_abort or not self.state_lock.acquire(blocking=False):
            with self.abort_lock:
                self.pending_abort_count += 1
            self.pending_abort_cleanup.put(request_id)
            self.inbox.put(IncomingMessage(request_id="", type="wakeup"))
            return
        else:
            pass
        try:
            self.clear_request_state(request_id)
        finally:
            self.state_lock.release()
        self.cleanup_aborted_request(request_id)

    def drain_abort_cleanup(self) -> None:
        while not self.pending_abort_cleanup.empty():
            request_id = self.pending_abort_cleanup.get_nowait()
            try:
                self.clear_request_state(request_id)
                self.cleanup_aborted_request(request_id)
            finally:
                with self.abort_lock:
                    self.pending_abort_count = max(self.pending_abort_count - 1, 0)

    def abort_state(self, request_id: str) -> None:
        self.record_aborted_request_id(request_id)
        self.clear_request_state(request_id)

    def handle_message(
        self, msg: IncomingMessage, loop: asyncio.AbstractEventLoop
    ) -> None:
        if msg.type == "new_request":
            self.handle_new_request_batch(self.collect_new_request_batch(msg), loop)
            return
        else:
            pass
        if msg.type == "stream_chunk":
            if self.can_batch_stream_chunks:
                self.handle_stream_chunk_batch(self.collect_stream_chunk_batch(msg))
            else:
                self.handle_stream_chunk(msg.request_id, msg.data)
            return
        else:
            pass
        if msg.type == "stream_done":
            self.handle_stream_done(msg.request_id)
            return
        else:
            pass
        if msg.type == "wakeup":
            return
        else:
            pass
        raise ValueError(f"Unsupported streaming scheduler message type: {msg.type}")

    def next_message(self) -> IncomingMessage | None:
        try:
            return self.get_batch_message(timeout=0.1)
        except queue_mod.Empty:
            return None

    def get_batch_message(self, *, timeout: float = 0.0) -> IncomingMessage:
        if self.pending_messages:
            return self.pending_messages.popleft()
        else:
            return self.inbox.get(timeout=timeout)

    def record_aborted_request_id(self, request_id: str) -> None:
        with self.abort_lock:
            self.aborted_request_ids.add(request_id)
            if len(self.aborted_request_ids) <= ABORTED_REQUEST_ID_LIMIT:
                return
            else:
                pass
            excess = len(self.aborted_request_ids) - ABORTED_REQUEST_ID_RETAINED
            for stale_request_id in list(self.aborted_request_ids)[:excess]:
                self.aborted_request_ids.discard(stale_request_id)

    def is_aborted(self, request_id: str) -> bool:
        with self.abort_lock:
            return request_id in self.aborted_request_ids

    def clear_request_state(self, request_id: str) -> None:
        with self.state_lock:
            self.stream_payloads.pop(request_id, None)
            self.pending_done.discard(request_id)
            self.clear_stream_state(request_id)

    def record_completed_non_streaming_request_id(self, request_id: str) -> None:
        with self.state_lock:
            self.completed_non_streaming_request_ids.add(request_id)
            if (
                len(self.completed_non_streaming_request_ids)
                <= COMPLETED_NON_STREAMING_REQUEST_ID_LIMIT
            ):
                return
            else:
                pass
            excess = (
                len(self.completed_non_streaming_request_ids)
                - COMPLETED_NON_STREAMING_REQUEST_ID_RETAINED
            )
            for stale_request_id in list(self.completed_non_streaming_request_ids)[
                :excess
            ]:
                self.completed_non_streaming_request_ids.discard(stale_request_id)

    def cleanup_aborted_request(self, request_id: str) -> None:
        if self.abort_callback is None:
            return
        else:
            pass
        try:
            self.abort_callback(request_id)
        except Exception:
            logger.exception(
                "%s: abort cleanup failed for %s",
                self.__class__.__name__,
                request_id,
            )

    def message_cost(self, msg: IncomingMessage) -> int:
        if self.request_cost_fn is None or msg.type != "new_request":
            return 0
        else:
            pass
        return max(int(self.request_cost_fn(msg.data)), 0)

    def collect_new_request_batch(
        self, first_msg: IncomingMessage
    ) -> list[IncomingMessage]:
        batch = [first_msg]
        if (
            self.batch_fn is None
            or self.max_batch_size <= 1
            or self.is_streaming_payload(first_msg.data)
        ):
            return batch
        else:
            pass

        deferred: list[IncomingMessage] = []
        batch_cost = self.message_cost(first_msg)
        deadline = (
            time.monotonic() + self.max_batch_wait_s
            if self.batch_wait_when_idle
            else None
        )
        while len(batch) < self.max_batch_size:
            try:
                msg = self.get_batch_message()
            except queue_mod.Empty:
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
                    msg = self.get_batch_message(timeout=remaining)
                except queue_mod.Empty:
                    break

            if msg.type == "wakeup":
                continue
            elif self.is_aborted(msg.request_id):
                continue
            else:
                pass
            if msg.type != "new_request":
                if (
                    msg.type == "stream_done"
                    and msg.request_id not in self.stream_payloads
                ):
                    # Note(Chenchen Hong): Done-before-payload only latches state,
                    # so defer it and keep looking for terminal payloads that can batch.
                    deferred.append(msg)
                    continue
                else:
                    pass
                deferred.append(msg)
                break
            else:
                pass
            try:
                is_streaming = self.is_streaming_payload(msg.data)
            except Exception as exc:
                self.emit_error(msg.request_id, exc)
                self.abort(msg.request_id)
                continue
            if is_streaming:
                deferred.append(msg)
                break
            else:
                pass
            if self.max_batch_cost is not None:
                try:
                    msg_cost = self.message_cost(msg)
                except Exception as exc:
                    self.emit_error(msg.request_id, exc)
                    self.abort(msg.request_id)
                    continue
                if batch and batch_cost + msg_cost > self.max_batch_cost:
                    deferred.append(msg)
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
        # note (ratish): restore deferred messages in arrival order ahead of
        # anything still sitting in pending or the inbox
        self.pending_messages.extendleft(reversed(deferred))
        return batch

    def collect_stream_chunk_batch(
        self, first_msg: IncomingMessage
    ) -> list[IncomingMessage]:
        """Front-pushback of the first non-chunk message preserves arrival order; no blocking
        wait, so only already-queued chunks coalesce."""
        batch = [first_msg]
        seen_request_ids = (
            {first_msg.request_id}
            if self.stream_chunk_batch_distinct_requests
            else None
        )
        cap = self.stream_chunk_batch_max or max(self.max_batch_size, 1)
        if cap <= 1:
            return batch
        else:
            pass
        while len(batch) < cap:
            try:
                msg = self.get_batch_message()
            except queue_mod.Empty:
                break
            if msg.type == "wakeup":
                continue
            elif msg.type != "stream_chunk":
                self.pending_messages.appendleft(msg)
                break
            else:
                pass
            if self.is_aborted(msg.request_id):
                continue
            else:
                pass
            if seen_request_ids is not None and msg.request_id in seen_request_ids:
                self.pending_messages.appendleft(msg)
                break
            else:
                pass
            batch.append(msg)
            if seen_request_ids is not None:
                seen_request_ids.add(msg.request_id)
            else:
                pass
        return batch

    def handle_new_request_batch(
        self,
        batch: list[IncomingMessage],
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        owns_loop = loop is None
        if loop is None:
            loop = asyncio.new_event_loop()
        else:
            pass
        try:
            self.handle_new_request_batch_with_loop(batch, loop)
        finally:
            if owns_loop:
                loop.close()
            else:
                pass

    def handle_new_request_batch_with_loop(
        self,
        batch: list[IncomingMessage],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        streaming: list[IncomingMessage] = []
        non_streaming: list[IncomingMessage] = []
        for msg in batch:
            try:
                is_streaming = self.is_streaming_payload(msg.data)
            except Exception as exc:
                self.emit_error(msg.request_id, exc)
                self.abort(msg.request_id)
                continue
            if is_streaming:
                streaming.append(msg)
            else:
                non_streaming.append(msg)

        for msg in streaming:
            if self.is_aborted(msg.request_id):
                continue
            else:
                pass
            self.handle_streaming_new_request(msg.request_id, msg.data)

        if non_streaming:
            self.run_non_streaming_batch(non_streaming, loop)
        else:
            pass

    def run_non_streaming_batch(
        self,
        batch: list[IncomingMessage],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        active = [msg for msg in batch if not self.is_aborted(msg.request_id)]
        if not active:
            return
        else:
            pass
        with self.state_lock:
            for msg in active:
                self.pending_done.discard(msg.request_id)

        valid: list[IncomingMessage] = []
        for msg in active:
            try:
                self.validate_non_streaming_payload(msg.data)
            except Exception as exc:
                self.emit_error(msg.request_id, exc)
                self.record_completed_non_streaming_request_id(msg.request_id)
                continue
            valid.append(msg)
        if not valid:
            return
        else:
            pass

        if self.batch_fn is None or len(valid) <= 1:
            for msg in valid:
                if self.is_aborted(msg.request_id):
                    continue
                else:
                    pass
                try:
                    result = self.run_compute(msg.data, loop)
                except Exception as exc:
                    if not self.is_aborted(msg.request_id):
                        self.emit_error(msg.request_id, exc)
                        self.record_completed_non_streaming_request_id(msg.request_id)
                    else:
                        pass
                    continue
                if not self.is_aborted(msg.request_id):
                    self.emit_result(msg.request_id, result)
                    self.record_completed_non_streaming_request_id(msg.request_id)
                else:
                    pass
            return
        else:
            pass

        try:
            results = self.batch_fn([msg.data for msg in valid])
            if asyncio.iscoroutine(results):
                results = loop.run_until_complete(results)
            else:
                pass
        except Exception as exc:
            for msg in valid:
                if not self.is_aborted(msg.request_id):
                    self.emit_error(msg.request_id, exc)
                    self.record_completed_non_streaming_request_id(msg.request_id)
                else:
                    pass
            return
        if len(results) != len(valid):
            exc = ValueError(
                f"batch_compute_fn returned {len(results)} results for "
                f"{len(valid)} requests"
            )
            for msg in valid:
                if not self.is_aborted(msg.request_id):
                    self.emit_error(msg.request_id, exc)
                    self.record_completed_non_streaming_request_id(msg.request_id)
                else:
                    pass
            return
        else:
            pass
        for msg, result in zip(valid, results):
            if not self.is_aborted(msg.request_id):
                if isinstance(result, BaseException):
                    self.emit_error(msg.request_id, result)
                else:
                    self.emit_result(msg.request_id, result)
                self.record_completed_non_streaming_request_id(msg.request_id)
            else:
                pass

    def run_compute(
        self,
        payload: StagePayload,
        loop: asyncio.AbstractEventLoop,
    ) -> StagePayload:
        if self.compute_fn is None:
            raise RuntimeError(
                f"{self.__class__.__name__} does not support non-streaming compute"
            )
        else:
            pass
        result = self.compute_fn(payload)
        if asyncio.iscoroutine(result):
            result = loop.run_until_complete(result)
        else:
            pass
        return result

    def validate_stream_chunk_item(self, request_id: str, item: object) -> StreamItem:
        if not isinstance(item, StreamItem):
            raise TypeError(
                f"{self.__class__.__name__} expected StreamItem for "
                f"{request_id!r}, got {type(item).__name__}"
            )
        else:
            pass
        return item

    def handle_streaming_new_request(
        self,
        request_id: str,
        payload: StagePayload,
    ) -> None:
        with self.state_lock:
            if self.is_aborted(request_id):
                return
            else:
                pass
            self.completed_non_streaming_request_ids.discard(request_id)
            self.stream_payloads[request_id] = payload
            self.on_streaming_new_request(request_id, payload)
            if request_id in self.pending_done:
                self.pending_done.discard(request_id)
                self.handle_stream_done(request_id)
            else:
                pass

    def handle_stream_chunk(self, request_id: str, item: object) -> None:
        item = self.validate_stream_chunk_item(request_id, item)
        with self.state_lock:
            for out in self.on_stream_chunk(request_id, item):
                if not self.is_aborted(request_id):
                    self.outbox.put(out)
                else:
                    pass

    def handle_stream_chunk_batch(self, batch: list[IncomingMessage]) -> None:
        items: list[tuple[str, StreamItem]] = []
        for msg in batch:
            if self.is_aborted(msg.request_id):
                continue
            else:
                pass
            try:
                item = self.validate_stream_chunk_item(msg.request_id, msg.data)
            except Exception as exc:
                self.emit_error(msg.request_id, exc)
                self.abort(msg.request_id)
                continue
            items.append((msg.request_id, item))
        items = [
            (request_id, item)
            for request_id, item in items
            if not self.is_aborted(request_id)
        ]
        if items:
            self.on_stream_chunk_batch(items)
        else:
            pass

    def handle_stream_done(self, request_id: str) -> None:
        with self.state_lock:
            if self.is_aborted(request_id):
                return
            elif request_id not in self.stream_payloads:
                if (
                    request_id in self.completed_non_streaming_request_ids
                    or request_id in self.completed_stream_request_ids
                ):
                    return
                else:
                    pass
                self.pending_done.add(request_id)
                for out in self.on_stream_done_before_payload(request_id):
                    if not self.is_aborted(request_id):
                        self.outbox.put(out)
                    else:
                        pass
                return
            else:
                pass
            messages = self.on_stream_done(request_id)
            if messages is None:
                return
            else:
                pass
            self.complete_stream_request(request_id, messages)

    def complete_stream_request(
        self, request_id: str, messages: list[OutgoingMessage]
    ) -> None:
        with self.state_lock:
            for out in messages:
                if not self.is_aborted(request_id):
                    self.outbox.put(out)
                else:
                    pass
            if not self.is_aborted(request_id):
                self.clear_request_state(request_id)
            else:
                pass

    def emit_result(self, request_id: str, result: StagePayload) -> None:
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=result,
            )
        )

    def emit_error(self, request_id: str, error: BaseException) -> None:
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="error",
                data=error,
            )
        )
