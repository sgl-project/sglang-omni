# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU unit tests for StreamingDetokenizeScheduler."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

import pytest

from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.streaming_detokenizer import (
    DONE_SEEN_MAX,
    StreamingDetokenizeScheduler,
)


@dataclass
class FakeChunk:
    data: int


class ByteTokenizer:
    def __init__(self, vocab: dict[int, bytes]) -> None:
        self.vocab = vocab

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = b"".join(self.vocab[token_id] for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")


def make_payload(request_id: str, *, stream: bool = True) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs="hi", params={"stream": stream}),
        data={"ok": True},
    )


def default_build_result(payload: StagePayload, is_streaming: bool) -> dict:
    return {"stream": is_streaming, "request_id": payload.request_id}


def drain_outbox(scheduler: StreamingDetokenizeScheduler) -> list[OutgoingMessage]:
    items: list[OutgoingMessage] = []
    while True:
        try:
            items.append(scheduler.outbox.get_nowait())
        except queue.Empty:
            return items


def wait_for_outbox_types(
    scheduler: StreamingDetokenizeScheduler,
    expected_count: int,
    timeout: float = 2.0,
) -> list[OutgoingMessage]:
    items: list[OutgoingMessage] = []
    deadline = time.monotonic() + timeout
    while len(items) < expected_count and time.monotonic() < deadline:
        remaining = max(deadline - time.monotonic(), 0.001)
        try:
            items.append(scheduler.outbox.get(timeout=min(remaining, 0.05)))
        except queue.Empty:
            continue
    return items


def test_queued_chunks_after_abort_do_not_resurrect_state() -> None:
    tok = ByteTokenizer({1: b"he", 2: b"llo"})
    sched = StreamingDetokenizeScheduler(
        tokenizer=tok,
        eos_token_id=None,
        build_result=default_build_result,
    )
    sched.inbox.put(
        IncomingMessage(
            request_id="req-aborted", type="stream_chunk", data=FakeChunk(1)
        )
    )
    sched.inbox.put(
        IncomingMessage(
            request_id="req-aborted", type="stream_chunk", data=FakeChunk(2)
        )
    )
    sched.inbox.put(
        IncomingMessage(request_id="req-aborted", type="stream_done", data=None)
    )
    sched.abort("req-aborted")
    sched.inbox.put(
        IncomingMessage(
            request_id="req-live",
            type="new_request",
            data=make_payload("req-live", stream=False),
        )
    )

    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        out = wait_for_outbox_types(sched, 1)
    finally:
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert [msg.request_id for msg in out] == ["req-live"]
    assert [msg.type for msg in out] == ["result"]
    assert "req-aborted" not in sched.request_states
    assert "req-aborted" not in sched.done_seen


def test_abort_does_not_block_behind_decode_and_drops_inflight_delta() -> None:
    decode_entered = threading.Event()
    allow_decode_finish = threading.Event()
    decode_exited = threading.Event()

    class BlockingTokenizer:
        def decode(
            self, token_ids: list[int], skip_special_tokens: bool = False
        ) -> str:
            if token_ids == [1]:
                decode_entered.set()
                allow_decode_finish.wait(timeout=10.0)
                decode_exited.set()
                return "stale"
            else:
                return "ok"

    sched = StreamingDetokenizeScheduler(
        tokenizer=BlockingTokenizer(),
        eos_token_id=None,
        build_result=default_build_result,
    )
    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        sched.inbox.put(
            IncomingMessage(request_id="req-1", type="stream_chunk", data=FakeChunk(1))
        )
        sched.inbox.put(
            IncomingMessage(request_id="req-1", type="stream_chunk", data=FakeChunk(2))
        )
        assert decode_entered.wait(timeout=2.0)

        sched.abort("req-1")
        assert not decode_exited.is_set()

        allow_decode_finish.set()
        sched.inbox.put(
            IncomingMessage(
                request_id="req-2",
                type="new_request",
                data=make_payload("req-2", stream=False),
            )
        )
        out = wait_for_outbox_types(sched, 1)
    finally:
        allow_decode_finish.set()
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert [msg.request_id for msg in out] == ["req-2"]
    assert [msg.type for msg in out] == ["result"]
    assert "req-1" not in sched.request_states


def test_abort_during_build_result_suppresses_leftover_and_result() -> None:
    build_entered = threading.Event()
    allow_build_finish = threading.Event()
    build_exited = threading.Event()

    def blocking_build_result(payload: StagePayload, is_streaming: bool) -> dict:
        if payload.request_id == "req-1":
            build_entered.set()
            allow_build_finish.wait(timeout=10.0)
            build_exited.set()
        else:
            pass
        return {"request_id": payload.request_id}

    # Incomplete 2-byte UTF-8 sequence stays in pending_tokens until finalize.
    tok = ByteTokenizer({1: b"\xc3"})
    sched = StreamingDetokenizeScheduler(
        tokenizer=tok,
        eos_token_id=None,
        build_result=blocking_build_result,
    )
    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        sched.inbox.put(
            IncomingMessage(request_id="req-1", type="stream_chunk", data=FakeChunk(1))
        )
        sched.inbox.put(
            IncomingMessage(request_id="req-1", type="stream_done", data=None)
        )
        sched.inbox.put(
            IncomingMessage(
                request_id="req-1",
                type="new_request",
                data=make_payload("req-1", stream=True),
            )
        )
        assert build_entered.wait(timeout=2.0)

        sched.abort("req-1")
        assert not build_exited.is_set()

        # Evict req-1 from aborted_seen while build_result is still running;
        # the in-flight RequestState.aborted flag must still suppress emission.
        for idx in range(DONE_SEEN_MAX + 1):
            sched.abort(f"evict-{idx}")

        allow_build_finish.set()
        sched.inbox.put(
            IncomingMessage(
                request_id="req-2",
                type="new_request",
                data=make_payload("req-2", stream=False),
            )
        )
        out = wait_for_outbox_types(sched, 1)
    finally:
        allow_build_finish.set()
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert [msg.request_id for msg in out] == ["req-2"]
    assert [msg.type for msg in out] == ["result"]
    assert "req-1" not in sched.request_states


def test_abort_during_failing_build_result_suppresses_error_even_after_eviction() -> (
    None
):
    build_entered = threading.Event()
    allow_build_finish = threading.Event()

    def failing_build_result(payload: StagePayload, is_streaming: bool) -> dict:
        if payload.request_id == "victim":
            build_entered.set()
            allow_build_finish.wait(timeout=10.0)
            raise RuntimeError("boom after abort")
        else:
            return {"request_id": payload.request_id}

    sched = StreamingDetokenizeScheduler(
        tokenizer=ByteTokenizer({1: b"a"}),
        eos_token_id=None,
        build_result=failing_build_result,
    )
    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        sched.inbox.put(
            IncomingMessage(
                request_id="victim",
                type="new_request",
                data=make_payload("victim", stream=False),
            )
        )
        assert build_entered.wait(timeout=2.0)

        sched.abort("victim")
        for idx in range(DONE_SEEN_MAX + 1):
            sched.abort(f"evict-{idx}")

        allow_build_finish.set()
        sched.inbox.put(
            IncomingMessage(
                request_id="req-ok",
                type="new_request",
                data=make_payload("req-ok", stream=False),
            )
        )
        out = wait_for_outbox_types(sched, 1)
    finally:
        allow_build_finish.set()
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert [(msg.request_id, msg.type) for msg in out] == [("req-ok", "result")]
    assert "victim" not in sched.request_states


def test_chunk_error_isolates_request_and_drops_subsequent_queued_chunks() -> None:
    class FailingTokenizer:
        def decode(
            self, token_ids: list[int], skip_special_tokens: bool = False
        ) -> str:
            if token_ids == [99]:
                raise RuntimeError("bad token")
            else:
                return "ok"

    sched = StreamingDetokenizeScheduler(
        tokenizer=FailingTokenizer(),
        eos_token_id=None,
        build_result=default_build_result,
    )
    sched.inbox.put(
        IncomingMessage(request_id="req-bad", type="stream_chunk", data=FakeChunk(99))
    )
    sched.inbox.put(
        IncomingMessage(request_id="req-bad", type="stream_chunk", data=FakeChunk(1))
    )
    sched.inbox.put(
        IncomingMessage(request_id="req-bad", type="stream_done", data=None)
    )
    sched.inbox.put(
        IncomingMessage(
            request_id="req-good",
            type="new_request",
            data=make_payload("req-good", stream=False),
        )
    )

    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        out = wait_for_outbox_types(sched, 2)
    finally:
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert [(msg.request_id, msg.type) for msg in out] == [
        ("req-bad", "error"),
        ("req-good", "result"),
    ]
    assert "req-bad" not in sched.request_states
    assert "req-bad" not in sched.done_seen


@pytest.mark.parametrize("phase", ["decode", "result", "error"])
def test_stop_during_detokenization_suppresses_late_output(phase: str) -> None:
    """A callback finishing after shutdown must not publish a delta, result or error."""
    callback_entered = threading.Event()
    allow_finish = threading.Event()

    class BlockingTokenizer(ByteTokenizer):
        def decode(
            self, token_ids: list[int], skip_special_tokens: bool = False
        ) -> str:
            callback_entered.set()
            assert allow_finish.wait(timeout=5.0)
            return super().decode(token_ids, skip_special_tokens)

    def build_result(payload: StagePayload, is_streaming: bool) -> dict:
        callback_entered.set()
        assert allow_finish.wait(timeout=5.0)
        if phase == "error":
            raise ValueError("decoder failed during shutdown")
        else:
            return default_build_result(payload, is_streaming)

    scheduler = StreamingDetokenizeScheduler(
        tokenizer=BlockingTokenizer({1: b"late"}),
        eos_token_id=None,
        build_result=build_result,
    )
    payload = make_payload("request", stream=False)
    if phase == "decode":
        scheduler.inbox.put(IncomingMessage("request", "stream_chunk", FakeChunk(1)))
    else:
        scheduler.inbox.put(IncomingMessage("request", "new_request", payload))
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        assert callback_entered.wait(timeout=2.0)
        scheduler.stop()
    finally:
        allow_finish.set()
        worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert drain_outbox(scheduler) == []
    assert payload.data == {"ok": True}
    assert not scheduler.request_states


def test_stop_before_start_exits_promptly() -> None:
    sched = StreamingDetokenizeScheduler(
        tokenizer=ByteTokenizer({1: b"a"}),
        eos_token_id=None,
        build_result=default_build_result,
    )
    sched.stop()
    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    worker.join(timeout=1.0)
    assert not worker.is_alive()


def test_streaming_utf8_split_and_zero_token_done_before_new_request() -> None:
    # "é" is 0xc3 0xa9 in UTF-8; split across two tokens.
    tok = ByteTokenizer({1: b"\xc3", 2: b"\xa9"})
    sched = StreamingDetokenizeScheduler(
        tokenizer=tok,
        eos_token_id=None,
        build_result=default_build_result,
    )
    sched.on_stream_chunk("req-utf8", FakeChunk(1))
    assert drain_outbox(sched) == []
    sched.on_stream_chunk("req-utf8", FakeChunk(2))
    deltas = drain_outbox(sched)
    assert len(deltas) == 1
    assert deltas[0].data["text"] == "\u00e9"
    sched.on_stream_done("req-utf8")
    sched.on_new_request("req-utf8", make_payload("req-utf8", stream=True))
    done_msgs = drain_outbox(sched)
    assert len(done_msgs) == 1
    assert done_msgs[0].type == "result"

    # Zero-token stream: stream_done arrives before new_request.
    sched.on_stream_done("req-zero")
    sched.on_new_request("req-zero", make_payload("req-zero", stream=True))
    zero_msgs = drain_outbox(sched)
    assert len(zero_msgs) == 1
    assert zero_msgs[0].type == "result"
    assert zero_msgs[0].request_id == "req-zero"
