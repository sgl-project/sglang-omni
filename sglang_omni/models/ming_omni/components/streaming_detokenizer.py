# SPDX-License-Identifier: Apache-2.0
"""Streaming detokenizer scheduler for the Ming-Omni decode stage.

Replaces the one-shot SimpleScheduler-based decode for text-only pipelines.
Consumes per-token stream_chunk IncomingMessages from the thinker (each
carrying a single token id as a torch.LongTensor), incrementally detokenizes
with UTF-8 boundary safety, and emits text deltas as
OutgoingMessage(type="stream", target=None) which the stage runtime
forwards to the Coordinator.

Final result is emitted on new_request (the thinker's terminal payload),
preserving the existing non-streaming result shape. When streaming, text
is stripped from the final result to avoid sending the full response twice.

Incremental decode runs on the held pending_tokens buffer only, which is
equality-safe for suffix-additive tokenizers (byte-level BPE, as Ming uses)
but would drop inter-word spaces with a sentencepiece/metaspace tokenizer.
"""

from __future__ import annotations

import logging
import queue as _queue_mod
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

from transformers import PreTrainedTokenizerBase
from typing_extensions import NotRequired, TypedDict

from sglang_omni.models.ming_omni.io import (
    MingOmniEvent,
    MingOmniEventType,
    MingOmniPipelineState,
)
from sglang_omni.models.ming_omni.pipeline.merge import decode_events
from sglang_omni.models.ming_omni.pipeline.next_stage import THINKER_STAGE
from sglang_omni.models.ming_omni.pipeline.state_io import load_state
from sglang_omni.models.ming_omni.pipeline.usage import build_text_usage
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage

logger = logging.getLogger(__name__)

_DONE_SEEN_MAX = 10000
_DONE_SEEN_EVICT_TO = 5000

# The Stage runtime delivers abort(request_id) whenever a request fails or is
# cancelled, which calls our abort() and removes the entry from _state. This
# cap is a safety net against orphan entries if abort is ever lost (e.g. a
# stream_chunk arrived before new_request, and the request was aborted before
# new_request was delivered to the decode stage). Only entries idle for
# _STATE_ORPHAN_IDLE_S are evicted: live streaming requests receive chunks
# continuously, and done=True entries are awaiting an imminent new_request —
# evicting either would drop tokens or hang an active request.
_STATE_MAX = 10000
_STATE_ORPHAN_IDLE_S = 300.0


@dataclass
class RequestState:
    pending_tokens: list[int] = field(default_factory=list)
    payload: StagePayload | None = None
    done: bool = False
    last_seen: float = 0.0


def record_bounded(seen: OrderedDict[str, None], request_id: str) -> None:
    seen[request_id] = None
    seen.move_to_end(request_id)
    if len(seen) > _DONE_SEEN_MAX:
        for _ in range(len(seen) - _DONE_SEEN_EVICT_TO):
            seen.popitem(last=False)
    else:
        pass


class MingStreamingDetokenizeScheduler:
    """Stream-aware decode stage for Ming-Omni text-only pipelines.

    Public contract (used by Stage):
        inbox, outbox, start(), stop(), abort(request_id)
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        eos_token_id: int | None,
        *,
        stage_name: str = "decode",
    ) -> None:
        self.inbox: _queue_mod.Queue[IncomingMessage] = _queue_mod.Queue()
        self.outbox: _queue_mod.Queue[OutgoingMessage] = _queue_mod.Queue()
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.stage_name = stage_name
        self.running = False
        self.stopped = False
        self.state: dict[str, RequestState] = {}
        self.done_seen: OrderedDict[str, None] = OrderedDict()
        self.aborted_seen: OrderedDict[str, None] = OrderedDict()
        self.in_flight_request_id: str | None = None
        self.in_flight_aborted = False
        # abort() and stop() run on the stage's event-loop thread while start()
        # runs on the scheduler thread; guards all shared scheduler state.
        self.state_lock = threading.Lock()

    def warm_up_serving_thread(self) -> None:
        pass

    def is_aborted_locked(self, request_id: str) -> bool:
        return request_id in self.aborted_seen or (
            self.in_flight_request_id == request_id and self.in_flight_aborted
        )

    def record_abort_locked(self, request_id: str) -> None:
        if self.in_flight_request_id == request_id:
            self.in_flight_aborted = True
        else:
            pass
        self.state.pop(request_id, None)
        self.done_seen.pop(request_id, None)
        record_bounded(self.aborted_seen, request_id)

    def start(self) -> None:
        with self.state_lock:
            if self.stopped:
                return
            else:
                pass
            self.running = True
        while True:
            with self.state_lock:
                if not self.running:
                    return
                else:
                    pass
            try:
                msg = self.inbox.get(timeout=0.1)
            except _queue_mod.Empty:
                continue
            if msg.type == "wakeup":
                continue
            else:
                pass
            with self.state_lock:
                if not self.running:
                    return
                elif msg.request_id in self.aborted_seen:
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
                logger.exception(
                    "MingStreamingDetokenizeScheduler failed request %s",
                    msg.request_id,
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
            self.running = False
        self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def abort(self, request_id: str) -> None:
        with self.state_lock:
            self.record_abort_locked(request_id)

    def log_evicted_orphans(self, count: int) -> None:
        if count:
            logger.warning(
                f"Evicted {count} idle orphan stream states (cap {_STATE_MAX} exceeded)"
            )
        else:
            pass

    def ensure_state_locked(self, request_id: str) -> tuple[RequestState, int]:
        evicted = 0
        s = self.state.get(request_id)
        if s is None:
            s = RequestState(last_seen=time.monotonic())
            self.state[request_id] = s
            if len(self.state) > _STATE_MAX:
                evicted = self.evict_idle_orphans_locked()
            else:
                pass
        else:
            pass
        s.last_seen = time.monotonic()
        return s, evicted

    def ensure_state(self, request_id: str) -> RequestState:
        with self.state_lock:
            s, evicted = self.ensure_state_locked(request_id)
        self.log_evicted_orphans(evicted)
        return s

    def evict_idle_orphans_locked(self) -> int:
        cutoff = time.monotonic() - _STATE_ORPHAN_IDLE_S
        stale = [
            rid
            for rid, st in self.state.items()
            if st.payload is None and not st.done and st.last_seen < cutoff
        ]
        for rid in stale:
            self.state.pop(rid, None)
        return len(stale)

    def evict_idle_orphans(self) -> None:
        with self.state_lock:
            evicted = self.evict_idle_orphans_locked()
        self.log_evicted_orphans(evicted)

    def emit_text_delta(self, request_id: str, text: str) -> None:
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                target=None,  # terminal stream → Coordinator
                data={
                    "text": text,
                    "modality": "text",
                    "stage_name": self.stage_name,
                },
                metadata={"modality": "text"},
            )
        )

    def on_stream_chunk(self, request_id: str, item: StreamItem) -> None:
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
        # item is the StreamItem the runtime wraps around the thinker's
        # torch.tensor([token_id], dtype=torch.long)
        data = item.data
        token_id = int(data.item()) if hasattr(data, "item") else int(data)

        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            s, evicted = self.ensure_state_locked(request_id)
            s.pending_tokens.append(token_id)
            tokens_to_decode = list(s.pending_tokens)
        self.log_evicted_orphans(evicted)

        candidate = self.tokenizer.decode(tokens_to_decode, skip_special_tokens=True)
        # A trailing U+FFFD means an incomplete multi-byte UTF-8 char; hold
        # until the next token. Interior U+FFFD (model emitting a literal
        # replacement char) flushes normally — holding would stall streaming
        # for the rest of the request.
        if candidate.endswith("�"):
            return
        else:
            pass

        with self.state_lock:
            if (
                self.is_aborted_locked(request_id)
                or self.state.get(request_id) is not s
            ):
                return
            else:
                pass
            s.pending_tokens.clear()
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
            s = self.state.get(request_id)
            if s is None:
                # Zero-token generation or late duplicate done — latch for
                # on_new_request to consume.
                record_bounded(self.done_seen, request_id)
                return
            else:
                pass
            s.done = True
            should_finalize = s.payload is not None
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
            s, evicted = self.ensure_state_locked(request_id)
            s.payload = payload
            if request_id in self.done_seen:
                s.done = True
                self.done_seen.pop(request_id, None)
            else:
                pass
            is_streaming = bool((payload.request.params or {}).get("stream", False))
            should_finalize = s.done or not is_streaming
        self.log_evicted_orphans(evicted)
        if should_finalize:
            self.finalize(request_id)
        else:
            pass

    def finalize(self, request_id: str) -> None:
        with self.state_lock:
            if self.is_aborted_locked(request_id):
                return
            else:
                pass
            s = self.state.pop(request_id, None)
            self.done_seen.pop(request_id, None)
        if s is None or s.payload is None:
            return
        else:
            pass

        # Flush any remaining pending tokens (e.g. truncated UTF-8 on max_tokens).
        leftover = ""
        if s.pending_tokens:
            leftover = self.tokenizer.decode(s.pending_tokens, skip_special_tokens=True)
        else:
            pass

        is_streaming = bool((s.payload.request.params or {}).get("stream", False))
        result = self.build_result(s.payload, is_streaming=is_streaming)
        s.payload.data = result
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
                    data=s.payload,
                )
            )

    def build_result(
        self, payload: StagePayload, *, is_streaming: bool = False
    ) -> MingDecodeResult:
        state = load_state(payload)
        thinker_out = state.thinker_out or state.engine_outputs.get(THINKER_STAGE)
        if not isinstance(thinker_out, dict):
            thinker_out = {
                "output_ids": [],
                "step": 0,
                "is_final": True,
                "extra_model_outputs": {},
            }
        else:
            pass

        step = int(thinker_out.get("step") or len(thinker_out.get("output_ids", [])))
        events = list(
            decode_events(
                thinker_out=thinker_out,
                state=state,
                tokenizer=self.tokenizer,
                eos_token_id=self.eos_token_id,
                step=step,
            )
        )

        result: MingDecodeResult = {"events": [event_to_dict(e) for e in events]}
        final_event = next(
            (
                e
                for e in reversed(events)
                if e.is_final or e.type in {"text_final", "final"}
            ),
            None,
        )
        if final_event is not None:
            result.update(final_event.payload)
            result.setdefault("modality", final_event.modality)
        else:
            pass

        # Streaming clients already received the full output as per-token
        # deltas; strip text from the terminal result to prevent
        # double-sending. Must mirror the emission gate in
        # make_text_stream_output_builder: when text output was not requested
        # no deltas were ever emitted, so the final result keeps its text.
        if is_streaming and text_output_requested(payload.request):
            result.pop("text", None)
        elif "text" not in result:
            output_ids = thinker_out.get("output_ids")
            if isinstance(output_ids, list) and output_ids:
                result["text"] = self.tokenizer.decode(
                    output_ids, skip_special_tokens=True
                )
                result.setdefault("modality", "text")
            else:
                pass
        else:
            pass

        attach_decode_final_metadata(result, state, thinker_out)

        return result


class MingOmniEventDict(TypedDict):
    type: MingOmniEventType
    modality: str
    payload: dict[str, str | list[str]]
    is_final: bool


MingDecodeResult = TypedDict(
    "MingDecodeResult",
    {
        "events": list[MingOmniEventDict],
        "text": NotRequired[str | list[str]],
        "modality": NotRequired[str],
        "usage": NotRequired[dict[str, int]],
        "finish_reason": NotRequired[object],
    },
)


def event_to_dict(event: MingOmniEvent) -> MingOmniEventDict:
    return {
        "type": event.type,
        "modality": event.modality,
        "payload": dict(event.payload),
        "is_final": bool(event.is_final),
    }


def text_output_requested(request: OmniRequest) -> bool:
    """Return True if text is among the requested output modalities.

    Reads request.metadata["output_modalities"]; defaults to True when
    the field is absent (text is always produced unless explicitly excluded).
    """
    metadata = request.metadata
    if not isinstance(metadata, dict):
        return True
    else:
        pass
    modalities = metadata.get("output_modalities")
    if modalities is None:
        return True
    else:
        pass
    if isinstance(modalities, str):
        return modalities.lower() == "text"
    else:
        pass
    if isinstance(modalities, (list, tuple, set)):
        return any(str(m).lower() == "text" for m in modalities)
    else:
        pass
    return True


def attach_decode_final_metadata(
    result: MingDecodeResult | dict[str, object],
    state: MingOmniPipelineState,
    thinker_out: Mapping[str, object],
) -> None:
    finish_reason = thinker_out.get("finish_reason")
    if finish_reason is not None:
        result.setdefault("finish_reason", finish_reason)
    else:
        pass
    result.setdefault("usage", build_text_usage(state, thinker_out))


def create_ming_streaming_detokenize_scheduler(
    model_path: str,
    *,
    stage_name: str = "decode",
) -> MingStreamingDetokenizeScheduler:
    from sglang_omni.models.ming_omni.components.common import load_ming_tokenizer

    tokenizer = load_ming_tokenizer(model_path)
    return MingStreamingDetokenizeScheduler(
        tokenizer=tokenizer,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        stage_name=stage_name,
    )
