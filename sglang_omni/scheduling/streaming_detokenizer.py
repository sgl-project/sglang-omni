# SPDX-License-Identifier: Apache-2.0
"""Streaming text detokenizer for a dedicated decode stage.

Consumes per-token stream_chunk messages, emits UTF-8-boundary-safe text
deltas, and asks the model for the terminal result dict via build_result.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage

logger = logging.getLogger(__name__)

DONE_SEEN_MAX = 10000
DONE_SEEN_EVICT_TO = 5000

BuildResultFn = Callable[[StagePayload, bool], dict]


class Tokenizer(Protocol):
    def decode(
        self, token_ids: list[int], skip_special_tokens: bool = False
    ) -> str: ...


class HasItem(Protocol):
    def item(self) -> int: ...


class StreamChunk(Protocol):
    data: int | HasItem


@dataclass(kw_only=True)
class RequestState:
    pending_tokens: list[int] = field(default_factory=list)
    payload: StagePayload | None = None
    done: bool = False


def stream_token_id(data: int | HasItem) -> int:
    if isinstance(data, int):
        return data
    else:
        pass
    return int(data.item())


def record_bounded(seen: OrderedDict[str, None], request_id: str) -> None:
    seen[request_id] = None
    seen.move_to_end(request_id)
    if len(seen) > DONE_SEEN_MAX:
        for _ in range(len(seen) - DONE_SEEN_EVICT_TO):
            seen.popitem(last=False)
    else:
        pass


class StreamingDetokenizeScheduler:
    """Stream-aware decode stage. build_result owns the model-specific final dict."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        eos_token_id: int | None,
        *,
        build_result: BuildResultFn,
        stage_name: str = "decode",
    ) -> None:
        self.inbox: queue.Queue[IncomingMessage] = queue.Queue()
        self.outbox: queue.Queue[OutgoingMessage] = queue.Queue()
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.build_result = build_result
        self.stage_name = stage_name
        self.state_lock = threading.Lock()
        self.is_running = False
        self.stopped = False
        self.request_states: dict[str, RequestState] = {}
        self.done_seen: OrderedDict[str, None] = OrderedDict()
        self.aborted_seen: OrderedDict[str, None] = OrderedDict()
        self.in_flight_request_id: str | None = None
        self.in_flight_aborted = False

    def warm_up_serving_thread(self) -> None:
        pass

    def is_aborted_locked(self, request_id: str) -> bool:
        return request_id in self.aborted_seen or (
            self.in_flight_request_id == request_id and self.in_flight_aborted
        )

    def start(self) -> None:
        with self.state_lock:
            if self.stopped:
                return
            else:
                pass
            self.is_running = True
        while True:
            with self.state_lock:
                if not self.is_running:
                    return
                else:
                    pass
            try:
                msg = self.inbox.get(timeout=0.1)
            except queue.Empty:
                continue
            if msg.type == "wakeup":
                continue
            else:
                pass
            with self.state_lock:
                if msg.request_id in self.aborted_seen:
                    continue
                else:
                    pass
                self.in_flight_request_id = msg.request_id
                self.in_flight_aborted = False
            try:
                if msg.type == "new_request":
                    self.on_new_request(msg.request_id, msg.data)
                elif msg.type == "stream_chunk":
                    self.on_stream_chunk(msg.request_id, msg.data)
                elif msg.type == "stream_done":
                    self.on_stream_done(msg.request_id)
                else:
                    pass
            except Exception as exc:
                # note (Chenyang): isolate one request; escaping start() crashes the stage.
                logger.exception(
                    f"StreamingDetokenizeScheduler failed request {msg.request_id}"
                )
                with self.state_lock:
                    was_aborted = self.is_aborted_locked(msg.request_id)
                    self.record_abort_locked(msg.request_id)
                    if not was_aborted:
                        self.outbox.put(
                            OutgoingMessage(
                                request_id=msg.request_id,
                                type="error",
                                data=exc,
                            )
                        )
                    else:
                        pass
            finally:
                with self.state_lock:
                    self.in_flight_request_id = None
                    self.in_flight_aborted = False

    def stop(self) -> None:
        with self.state_lock:
            self.stopped = True
            self.is_running = False
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def record_abort_locked(self, request_id: str) -> None:
        if self.in_flight_request_id == request_id:
            self.in_flight_aborted = True
        else:
            pass
        self.request_states.pop(request_id, None)
        self.done_seen.pop(request_id, None)
        record_bounded(self.aborted_seen, request_id)

    def abort(self, request_id: str) -> None:
        with self.state_lock:
            self.record_abort_locked(request_id)

    def ensure_request_state(self, request_id: str) -> RequestState:
        request_state = self.request_states.get(request_id)
        if request_state is None:
            request_state = RequestState()
            self.request_states[request_id] = request_state
        else:
            pass
        return request_state

    def emit_text_delta(self, request_id: str, text: str) -> None:
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                target=None,
                data={
                    "text": text,
                    "modality": "text",
                    "stage_name": self.stage_name,
                },
                metadata={"modality": "text"},
            )
        )

    def on_stream_chunk(self, request_id: str, chunk: StreamChunk) -> None:
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
        token_id = stream_token_id(chunk.data)
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            request_state = self.ensure_request_state(request_id)
            request_state.pending_tokens.append(token_id)
            tokens_to_decode = list(request_state.pending_tokens)
        candidate = self.tokenizer.decode(tokens_to_decode, skip_special_tokens=True)
        # note (ratish): emitted tokens leave pending_tokens, so an incomplete UTF-8
        # sequence can only end the candidate; a literal U+FFFD before it streams.
        if candidate.endswith("\ufffd"):
            return
        else:
            pass
        with self.state_lock:
            if (
                self.is_aborted_locked(request_id)
                or self.request_states.get(request_id) is not request_state
            ):
                return
            else:
                pass
            request_state.pending_tokens.clear()
            if candidate:
                self.emit_text_delta(request_id, candidate)
            else:
                pass

    def on_stream_done(self, request_id: str) -> None:
        should_finalize = False
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            request_state = self.request_states.get(request_id)
            if request_state is None:
                record_bounded(self.done_seen, request_id)
                return
            else:
                pass
            request_state.done = True
            should_finalize = request_state.payload is not None
        if should_finalize:
            self.finalize(request_id)
        else:
            pass

    def on_new_request(self, request_id: str, payload: StagePayload) -> None:
        should_finalize = False
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            request_state = self.ensure_request_state(request_id)
            request_state.payload = payload
            if request_id in self.done_seen:
                request_state.done = True
                self.done_seen.pop(request_id, None)
            else:
                pass
            is_streaming = bool((payload.request.params or {}).get("stream", False))
            should_finalize = request_state.done or not is_streaming
        if should_finalize:
            self.finalize(request_id)
        else:
            pass

    def finish_text(self, request_id: str, pending_text: str) -> str:
        """The last text of a request, from what its pending tokens decode to."""
        return pending_text

    def finalize(self, request_id: str) -> None:
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            request_state = self.request_states.pop(request_id, None)
            self.done_seen.pop(request_id, None)
        if request_state is None or request_state.payload is None:
            return
        else:
            pass
        leftover = ""
        if request_state.pending_tokens:
            leftover = self.tokenizer.decode(
                request_state.pending_tokens, skip_special_tokens=True
            )
        else:
            pass
        leftover = self.finish_text(request_id, leftover)
        is_streaming = bool(
            (request_state.payload.request.params or {}).get("stream", False)
        )
        request_state.payload.data = self.build_result(
            request_state.payload, is_streaming
        )
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            if leftover:
                self.emit_text_delta(request_id, leftover)
            else:
                pass
            self.outbox.put(
                OutgoingMessage(
                    request_id=request_id,
                    type="result",
                    data=request_state.payload,
                )
            )
