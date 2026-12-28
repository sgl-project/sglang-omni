# SPDX-License-Identifier: Apache-2.0
"""Streaming text segmenter scheduler for Ming-Omni V1.

Bridges incremental text deltas from the thinker (via the stream channel)
into speakable segments routed to the streaming talker. Uses the pure-logic
SegmenterState from streaming_text.

Wire-up:
- Thinker emits per-token uint8-text-deltas to this stage via stream_to.
- Thinker also fans out its final payload to this stage via next (so we
  know when generation is done and to attach the per-request handle).
- This stage emits per-segment uint8 tensors to talker_stream via
  stream_to, then emits a result payload when both the upstream stream
  is done AND the main payload has arrived.
"""

from __future__ import annotations

import logging
import queue as _queue_mod
import time
from collections import deque
from dataclasses import dataclass

from sglang_omni.models.ming_omni.components.streaming_text import (
    SegmenterConfig,
    SegmenterState,
    TextSegment,
    TokenCountFn,
    text_to_uint8_tensor,
    uint8_tensor_to_text,
)
from sglang_omni.models.ming_omni.pipeline.next_stage import TALKER_STREAM_STAGE
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage

logger = logging.getLogger(__name__)

INBOX_POLL_SECONDS = 0.1


def default_token_count(text: str) -> int:
    # Whitespace tokens for English; codepoint length for CJK fallback.
    return len(text.split()) or len(text)


@dataclass
class RequestState:
    segmenter: SegmenterState
    payload: StagePayload | None = None
    payload_arrived: bool = False
    stream_done: bool = False
    finalized: bool = False
    aborted: bool = False
    segment_count: int = 0


class MingStreamingSegmenterScheduler:
    """Stream-aware scheduler for the Ming streaming TTS segmenter stage.

    Same inbox/outbox contract as SimpleScheduler so the stage runtime can
    drive it without branching. Single-threaded: start() blocks on the
    inbox loop until stop().
    """

    def __init__(
        self,
        *,
        config: SegmenterConfig | None = None,
        token_count_fn: TokenCountFn | None = None,
        target_stage: str = TALKER_STREAM_STAGE,
    ) -> None:
        self.inbox: _queue_mod.Queue[IncomingMessage] = _queue_mod.Queue()
        self.outbox: _queue_mod.Queue[OutgoingMessage] = _queue_mod.Queue()

        self.config = config or SegmenterConfig()
        self.token_count_fn = token_count_fn or default_token_count
        self.target_stage = target_stage
        self.running = False
        self.states: dict[str, RequestState] = {}
        self.first_text_times: deque[tuple[str, int]] = deque()

    # ------------------------------------------------------------------ lifecycle
    def warm_up_serving_thread(self) -> None:
        pass

    def start(self) -> None:
        self.running = True
        while self.running:
            timeout_seconds = self.tick_first_segment_timeouts()
            try:
                msg = self.inbox.get(timeout=timeout_seconds)
            except _queue_mod.Empty:
                continue
            try:
                self.handle_message(msg)
            except Exception as exc:
                logger.exception(
                    "MingStreamingSegmenterScheduler: failed handling %s for %s",
                    msg.type,
                    msg.request_id,
                )
                self.emit_error(msg.request_id, exc)
                self.states.pop(msg.request_id, None)

    def stop(self) -> None:
        self.running = False

    def abort(self, request_id: str) -> None:
        state = self.states.get(request_id)
        if state is None:
            return
        else:
            pass
        state.aborted = True
        # Drop without finalizing — the runtime will close the stream queue.
        self.states.pop(request_id, None)

    # ------------------------------------------------------------------ dispatch
    def handle_message(self, msg: IncomingMessage) -> None:
        if msg.type == "new_request":
            self.on_new_request(msg)
        elif msg.type == "stream_chunk":
            self.on_stream_chunk(msg)
        elif msg.type == "stream_done":
            self.on_stream_done(msg)
        else:
            logger.debug("MingStreamingSegmenter: ignored message type=%s", msg.type)

    # ------------------------------------------------------------------ payload arrival
    def on_new_request(self, msg: IncomingMessage) -> None:
        request_id = msg.request_id
        payload = msg.data
        state = self.states.get(request_id)
        if state is None:
            state = RequestState(
                segmenter=SegmenterState(self.config, self.token_count_fn),
            )
            self.states[request_id] = state
        else:
            pass
        state.payload = payload
        state.payload_arrived = True
        # If the upstream stream already signalled done before the payload
        # arrived, finalize now.
        if state.stream_done and not state.finalized:
            self.finalize(request_id, state)
        else:
            pass

    # ------------------------------------------------------------------ stream chunk
    def on_stream_chunk(self, msg: IncomingMessage) -> None:
        request_id = msg.request_id
        item = msg.data
        state = self.states.get(request_id)
        if state is None:
            # First sight of this request: create state so we can buffer
            # incoming text even before the thinker's main payload arrives.
            state = RequestState(
                segmenter=SegmenterState(self.config, self.token_count_fn),
            )
            self.states[request_id] = state
        else:
            pass
        if state.aborted or state.finalized:
            return
        else:
            pass
        if not isinstance(item, StreamItem):
            return
        else:
            pass

        text = uint8_tensor_to_text(item.data)
        if not text:
            return
        else:
            pass
        now_ms = self.now_ms()
        starts_buffer = state.segmenter.first_text_ms is None
        for segment in state.segmenter.push(text, now_ms=now_ms):
            self.emit_segment(request_id, segment)
            state.segment_count += 1
        if (
            starts_buffer
            and not state.segment_count
            and self.config.first_segment_max_wait_ms
        ):
            self.first_text_times.append((request_id, now_ms))
        else:
            pass

    # ------------------------------------------------------------------ stream done
    def on_stream_done(self, msg: IncomingMessage) -> None:
        request_id = msg.request_id
        state = self.states.get(request_id)
        if state is None:
            return
        else:
            pass
        state.stream_done = True
        if state.payload_arrived and not state.finalized:
            self.finalize(request_id, state)
        else:
            pass

    # ------------------------------------------------------------------ first-seg timer
    def tick_first_segment_timeouts(self) -> float:
        """Emit due first segments and return the maximum inbox wait in seconds."""
        # note (shichangs): All requests share one wait, so first text arrives in deadline order.
        while self.first_text_times:
            request_id, first_text_ms = self.first_text_times[0]
            now_ms = self.now_ms()
            remaining_ms = (
                first_text_ms + self.config.first_segment_max_wait_ms - now_ms
            )
            if remaining_ms > 0:
                return min(INBOX_POLL_SECONDS, remaining_ms / 1000)
            else:
                self.first_text_times.popleft()
            state = self.states.get(request_id)
            if (
                state is None
                or state.aborted
                or state.finalized
                or state.segment_count
                or state.segmenter.first_text_ms != first_text_ms
            ):
                continue
            else:
                pass
            for segment in state.segmenter.push("", now_ms=now_ms):
                self.emit_segment(request_id, segment)
                state.segment_count += 1
        return INBOX_POLL_SECONDS

    # ------------------------------------------------------------------ finalize
    def finalize(self, request_id: str, state: RequestState) -> None:
        if state.finalized:
            return
        else:
            pass
        state.finalized = True

        final_segments = state.segmenter.flush()
        for segment in final_segments:
            self.emit_segment(request_id, segment)
            state.segment_count += 1

        payload = state.payload
        # If we received streams but the payload never arrived (defensive),
        # synthesize an empty payload so the result channel is closed.
        if payload is None:
            payload = StagePayload(request_id=request_id, request=None, data={})
        else:
            pass
        # Strip the upstream tensor-laden state dict; only forward the
        # segmenter's own summary stats. The talker_stream stage doesn't
        # need the thinker_out / prompt / encoder_outs fields, and they
        # carry torch.Tensor instances that downstream msgpack can't
        # serialize when emitting the terminal result.
        payload.data = {
            "segment_count": state.segment_count,
            "aborted": False,
        }
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=payload,
            )
        )
        self.states.pop(request_id, None)

    # ------------------------------------------------------------------ emit helpers
    def emit_segment(self, request_id: str, segment: TextSegment) -> None:
        data = text_to_uint8_tensor(segment.text)
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=data,
                target=self.target_stage,
                metadata={
                    "segment_id": segment.segment_id,
                    "is_final_segment": bool(segment.is_final_segment),
                    "text_len": int(data.numel()),
                },
            )
        )

    def emit_error(self, request_id: str, exc: BaseException) -> None:
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="error",
                data=exc,
            )
        )

    @staticmethod
    def now_ms() -> int:
        return int(time.monotonic() * 1000)
