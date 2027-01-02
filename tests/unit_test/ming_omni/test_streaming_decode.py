# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MingStreamingDetokenizeScheduler and make_text_stream_output_builder.

All tests run without a real Ming-Omni model — a mock tokenizer is used.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from sglang_omni.models.ming_omni.bootstrap import make_text_stream_output_builder
from sglang_omni.models.ming_omni.components.streaming_detokenizer import (
    _STATE_MAX,
    MingDecodeResult,
    MingStreamingDetokenizeScheduler,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage

# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


class SimpleTokenizer:
    """Token id → fixed string; no special tokens."""

    def __init__(self, vocab: dict[int, str], eos_token_id: int | None = None):
        self.vocab = vocab
        self.eos_token_id = eos_token_id

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.vocab.get(i, "") for i in ids)


class ByteTokenizer:
    """Token id → fixed bytes; UTF-8 decode with errors='replace'."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        special_token_ids: set[int] | None = None,
        eos_token_id: int | None = None,
    ):
        self.vocab = vocab
        self.special = special_token_ids or set()
        self.eos_token_id = eos_token_id

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        chunks: list[bytes] = []
        for tid in ids:
            if skip_special_tokens and tid in self.special:
                continue
            chunks.append(self.vocab[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")


@dataclass
class StreamItem:
    """Mimics the StreamItem the runtime wraps stream_chunk data in."""

    data: Any


def make_payload(
    request_id: str,
    *,
    stream: bool,
    output_ids: list[int],
    output_modalities: list[str] | None = None,
) -> StagePayload:
    """Build a minimal StagePayload as the thinker would send to decode."""
    metadata: dict[str, Any] = {}
    if output_modalities is not None:
        metadata["output_modalities"] = output_modalities
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(
            inputs={"text": "hi"},
            params={"stream": stream},
            metadata=metadata,
        ),
        data={
            "thinker_out": {
                "output_ids": output_ids,
                "step": len(output_ids),
                "is_final": True,
                "extra_model_outputs": {},
            },
            "engine_outputs": {},
            "stream_state": {},
            "prompt": {},
        },
    )


def drain_outbox(scheduler: MingStreamingDetokenizeScheduler) -> list[OutgoingMessage]:
    msgs = []
    while not scheduler.outbox.empty():
        msgs.append(scheduler.outbox.get_nowait())
    return msgs


def run_scheduler(scheduler: MingStreamingDetokenizeScheduler) -> threading.Thread:
    t = threading.Thread(target=scheduler.start, daemon=True)
    t.start()
    return t


def send(scheduler, msg: IncomingMessage) -> None:
    scheduler.inbox.put(msg)


def collect(
    scheduler: MingStreamingDetokenizeScheduler, *, expect: int, timeout: float = 2.0
) -> list[OutgoingMessage]:
    """Blocking-get the expected number of outbox messages (no sleeps)."""
    return [scheduler.outbox.get(timeout=timeout) for _ in range(expect)]


# ---------------------------------------------------------------------------
# Tests: MingStreamingDetokenizeScheduler (threaded, real start() loop)
# ---------------------------------------------------------------------------


def test_streaming_emits_text_deltas():
    """stream=true: every stream_chunk produces its own delta, then the result."""
    vocab = {1: "A", 2: "B", 3: "C"}
    tok = SimpleTokenizer(vocab, eos_token_id=0)
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=0)
    t = run_scheduler(sched)

    rid = "req-1"
    try:
        for token_id in [1, 2, 3]:
            send(
                sched,
                IncomingMessage(
                    request_id=rid,
                    type="stream_chunk",
                    data=SimpleNamespace(
                        data=torch.tensor([token_id], dtype=torch.long)
                    ),
                ),
            )
        send(sched, IncomingMessage(request_id=rid, type="stream_done", data=None))
        send(
            sched,
            IncomingMessage(
                request_id=rid,
                type="new_request",
                data=make_payload(rid, stream=True, output_ids=[1, 2, 3]),
            ),
        )
        msgs = collect(sched, expect=4)
    finally:
        sched.stop()
        t.join(timeout=2.0)
    assert not t.is_alive()

    # Per-token incrementality: one delta per chunk, result strictly last.
    assert [m.type for m in msgs] == ["stream", "stream", "stream", "result"]
    stream_msgs = msgs[:3]
    assert [m.data["text"] for m in stream_msgs] == ["A", "B", "C"]
    # target=None routes to the Coordinator; data keys are the client contract.
    assert all(m.target is None for m in stream_msgs)
    assert all(set(m.data) == {"text", "modality", "stage_name"} for m in stream_msgs)
    assert all(m.data["modality"] == "text" for m in stream_msgs)
    # Streaming result must NOT contain text (would double-send)
    assert "text" not in msgs[3].data.data


def test_non_streaming_emits_single_result():
    """stream=false: no stream messages, one result with full text."""
    vocab = {1: "H", 2: "i"}
    tok = SimpleTokenizer(vocab, eos_token_id=0)
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=0)
    t = run_scheduler(sched)

    rid = "req-2"
    try:
        send(sched, IncomingMessage(request_id=rid, type="stream_done", data=None))
        send(
            sched,
            IncomingMessage(
                request_id=rid,
                type="new_request",
                data=make_payload(rid, stream=False, output_ids=[1, 2]),
            ),
        )
        msgs = collect(sched, expect=1)
    finally:
        sched.stop()
        t.join(timeout=2.0)
    assert not t.is_alive()

    # First (and only) message is the result — no stream messages preceded it.
    assert msgs[0].type == "result"
    assert msgs[0].data.data.get("text") == "Hi"
    assert drain_outbox(sched) == []


def test_stream_done_before_new_request_without_token_chunks_finalizes():
    """decode must finalize when runtime sends only stream_done before payload."""
    vocab = {1: "A", 2: "B"}
    tok = SimpleTokenizer(vocab)
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)
    t = run_scheduler(sched)

    rid = "req-speech-done-only"
    try:
        send(sched, IncomingMessage(request_id=rid, type="stream_done", data=None))
        send(
            sched,
            IncomingMessage(
                request_id=rid,
                type="new_request",
                data=make_payload(rid, stream=True, output_ids=[1, 2]),
            ),
        )
        msgs = collect(sched, expect=1)
    finally:
        sched.stop()
        t.join(timeout=2.0)
    assert not t.is_alive()

    assert msgs[0].type == "result"
    assert "text" not in msgs[0].data.data


def test_failure_isolation():
    """A malformed request must not prevent subsequent valid requests."""

    call_count = 0

    class ErrorOnFirst:
        def decode(self, ids, skip_special_tokens=False):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("simulated tokenizer error")
            return "ok"

    sched = MingStreamingDetokenizeScheduler(ErrorOnFirst(), eos_token_id=None)
    t = run_scheduler(sched)

    rid_bad = "req-bad"
    rid_good = "req-good"
    try:
        # Bad request: tokenizer raises on first call
        send(
            sched,
            IncomingMessage(
                request_id=rid_bad,
                type="stream_chunk",
                data=SimpleNamespace(data=torch.tensor([1], dtype=torch.long)),
            ),
        )
        err = sched.outbox.get(timeout=2.0)
        assert err.type == "error"
        assert err.request_id == rid_bad
        assert rid_bad not in sched.state
        assert t.is_alive()

        # Good request: should still be processed after the bad one
        send(sched, IncomingMessage(request_id=rid_good, type="stream_done", data=None))
        send(
            sched,
            IncomingMessage(
                request_id=rid_good,
                type="new_request",
                data=make_payload(rid_good, stream=False, output_ids=[2]),
            ),
        )
        ok = sched.outbox.get(timeout=2.0)
        assert ok.type == "result"
        assert ok.request_id == rid_good
    finally:
        sched.stop()
        t.join(timeout=2.0)
    assert not t.is_alive()


# ---------------------------------------------------------------------------
# Tests: detokenization state machine (synchronous, qwen3-test style)
# ---------------------------------------------------------------------------


def test_utf8_multibyte_hold_then_emit():
    """A 3-byte CJK char split across 3 tokens must hold until complete."""
    # "你" is U+4F60 → b'\xe4\xbd\xa0'. Split byte-per-token.
    tok = ByteTokenizer(vocab={1: b"\xe4", 2: b"\xbd", 3: b"\xa0", 99: b"hello"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    sched.on_stream_chunk("req-1", StreamItem(data=1))
    sched.on_stream_chunk("req-1", StreamItem(data=2))
    assert drain_outbox(sched) == [], "should hold until UTF-8 char completes"

    sched.on_stream_chunk("req-1", StreamItem(data=3))
    out = drain_outbox(sched)
    assert len(out) == 1
    assert out[0].type == "stream"
    assert out[0].target is None  # → Coordinator
    assert out[0].data["text"] == "你"

    sched.on_stream_chunk("req-1", StreamItem(data=99))
    out = drain_outbox(sched)
    assert [m.data["text"] for m in out] == ["hello"]


def test_special_tokens_emit_no_delta():
    """A token skipped by skip_special_tokens must not produce a stream chunk."""
    tok = ByteTokenizer(vocab={1: b"hi", 2: b"<eos>"}, special_token_ids={2})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=2)

    sched.on_stream_chunk("req-1", StreamItem(data=1))
    sched.on_stream_chunk("req-1", StreamItem(data=2))
    out = drain_outbox(sched)
    assert len(out) == 1
    assert out[0].data["text"] == "hi"


def test_interior_replacement_char_does_not_stall_stream():
    """Only a TRAILING U+FFFD is held; an interior one must flush normally."""
    # 0x80 is a lone continuation byte → decodes to a permanent U+FFFD.
    tok = ByteTokenizer(vocab={1: b"\x80", 2: b"ok"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    sched.on_stream_chunk("req-1", StreamItem(data=1))
    # Trailing U+FFFD: indistinguishable from an incomplete char — held.
    assert drain_outbox(sched) == []

    sched.on_stream_chunk("req-1", StreamItem(data=2))
    out = drain_outbox(sched)
    assert [m.data["text"] for m in out] == ["�ok"]


def test_finalize_flushes_held_utf8_leftover():
    """Pending tokens held at stream end are flushed exactly once on finalize."""
    tok = ByteTokenizer(vocab={1: b"\xe4", 2: b"\xbd"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    rid = "req-1"
    sched.on_stream_chunk(rid, StreamItem(data=1))
    sched.on_stream_chunk(rid, StreamItem(data=2))
    assert drain_outbox(sched) == []

    sched.on_stream_done(rid)
    sched.on_new_request(rid, make_payload(rid, stream=True, output_ids=[1, 2]))
    out = drain_outbox(sched)

    leftover = b"\xe4\xbd".decode("utf-8", errors="replace")
    stream_msgs = [m for m in out if m.type == "stream"]
    result_msgs = [m for m in out if m.type == "result"]
    assert [m.data["text"] for m in stream_msgs] == [leftover]
    assert len(result_msgs) == 1
    assert rid not in sched.state


def test_interleaved_requests_attribute_deltas_correctly():
    """Two concurrent requests through one loop keep per-request state isolated."""
    tok = SimpleTokenizer({1: "A", 2: "B"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    sched.on_stream_chunk("r1", StreamItem(data=1))
    sched.on_stream_chunk("r2", StreamItem(data=2))
    sched.on_stream_chunk("r1", StreamItem(data=1))
    out = drain_outbox(sched)
    assert [(m.request_id, m.data["text"]) for m in out] == [
        ("r1", "A"),
        ("r2", "B"),
        ("r1", "A"),
    ]


def test_late_stream_done_after_finalize_does_not_recreate_state():
    """A late duplicate done must not allocate a new _RequestState row."""
    tok = SimpleTokenizer({1: "A"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    rid = "req-1"
    sched.on_stream_chunk(rid, StreamItem(data=1))
    sched.on_stream_done(rid)
    sched.on_new_request(rid, make_payload(rid, stream=True, output_ids=[1]))
    drain_outbox(sched)
    assert rid not in sched.state
    assert rid not in sched.done_seen

    sched.on_stream_done(rid)  # duplicate / late
    assert rid not in sched.state, "late done must not re-create state"


def test_abort_clears_state_and_done_seen():
    """abort() removes both the request state and any done latch."""
    tok = SimpleTokenizer({1: "A"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    sched.on_stream_chunk("r1", StreamItem(data=1))
    assert "r1" in sched.state
    sched.abort("r1")
    assert "r1" not in sched.state

    sched.on_stream_done("r2")
    assert "r2" in sched.done_seen
    sched.abort("r2")
    assert "r2" not in sched.done_seen


def test_eviction_spares_live_and_done_entries():
    """Over-cap eviction drops only idle orphans — never live or done entries."""
    sched = MingStreamingDetokenizeScheduler(SimpleTokenizer({}), eos_token_id=None)

    for i in range(_STATE_MAX):
        sched.ensure_state(f"r{i}")
    now = time.monotonic()
    # r0..r4999: idle orphans (evictable). r5000..r5099: idle but done (kept).
    for i in range(5000):
        sched.state[f"r{i}"].last_seen = now - 1000.0
    for i in range(5000, 5100):
        sched.state[f"r{i}"].last_seen = now - 1000.0
        sched.state[f"r{i}"].done = True

    sched.ensure_state("trigger")  # crosses _STATE_MAX → eviction

    assert all(f"r{i}" not in sched.state for i in range(0, 5000, 499))
    assert all(f"r{i}" in sched.state for i in range(5000, 5100))
    assert "r9999" in sched.state  # fresh entries are never evicted
    assert "trigger" in sched.state
    assert len(sched.state) == _STATE_MAX + 1 - 5000


def test_streaming_audio_only_request_keeps_text_in_final():
    """No deltas are emitted for audio-only requests, so the final keeps text."""
    tok = SimpleTokenizer({1: "H", 2: "i"})
    sched = MingStreamingDetokenizeScheduler(tok, eos_token_id=None)

    rid = "req-1"
    sched.on_stream_done(rid)
    sched.on_new_request(
        rid,
        make_payload(rid, stream=True, output_ids=[1, 2], output_modalities=["audio"]),
    )
    out = drain_outbox(sched)
    result_msgs = [m for m in out if m.type == "result"]
    assert len(result_msgs) == 1
    assert result_msgs[0].data.data.get("text") == "Hi"


# ---------------------------------------------------------------------------
# Tests: factory and builder wiring
# ---------------------------------------------------------------------------


def test_create_decode_executor_returns_streaming_scheduler(monkeypatch):
    import sglang_omni.models.ming_omni.components.common as common

    monkeypatch.setattr(
        common,
        "load_ming_tokenizer",
        lambda path: SimpleTokenizer({1: "A"}, eos_token_id=0),
    )
    from sglang_omni.models.ming_omni.stages import create_decode_executor

    sched = create_decode_executor("dummy-path")
    assert isinstance(sched, MingStreamingDetokenizeScheduler)
    for attr in ("inbox", "outbox", "start", "stop", "abort"):
        assert hasattr(sched, attr)
    assert sched.eos_token_id == 0


def test_select_stream_output_builder_branches():
    from sglang_omni.models.ming_omni.bootstrap import select_stream_output_builder

    text_only = select_stream_output_builder(
        False, tokenizer=SimpleTokenizer({}), eos_token_id=None
    )
    msgs = text_only("req-1", make_req_data(stream=True), make_req_output(7))
    assert [m.target for m in msgs] == ["decode"]

    combined = select_stream_output_builder(
        True, tokenizer=SimpleTokenizer({1: "A"}), eos_token_id=None
    )
    msgs = combined("req-1", make_req_data(stream=True), make_req_output(1))
    assert "decode" in [m.target for m in msgs]


# ---------------------------------------------------------------------------
# Tests: make_text_stream_output_builder
# ---------------------------------------------------------------------------


def make_req_data(*, stream: bool) -> Any:
    """Minimal req_data as OmniScheduler would pass to stream_output_builder."""
    payload = OmniRequest(inputs={"text": "hi"}, params={"stream": stream})
    stage_payload = StagePayload(request_id="r", request=payload, data={})
    rd = SimpleNamespace(req=SimpleNamespace(), stage_payload=stage_payload)
    return rd


def make_req_output(token_id: int) -> Any:
    return SimpleNamespace(data=token_id)


def test_text_stream_builder_emits_when_streaming():
    builder = make_text_stream_output_builder()
    msgs = builder("req-1", make_req_data(stream=True), make_req_output(42))
    assert len(msgs) == 1
    assert msgs[0].type == "stream"
    assert msgs[0].target == "decode"
    assert int(msgs[0].data.item()) == 42


def test_text_stream_builder_silent_when_not_streaming():
    builder = make_text_stream_output_builder()
    msgs = builder("req-1", make_req_data(stream=False), make_req_output(42))
    assert msgs == []


def test_queued_messages_after_abort_do_not_resurrect_state_or_emit() -> None:
    """Queued stream_chunk/stream_done/new_request for an aborted id are skipped."""
    tokenizer = SimpleTokenizer({1: "A", 2: "B"})
    scheduler = MingStreamingDetokenizeScheduler(tokenizer, eos_token_id=None)

    aborted_request_id = "req-aborted"
    send(
        scheduler,
        IncomingMessage(
            request_id=aborted_request_id, type="stream_chunk", data=StreamItem(1)
        ),
    )
    send(
        scheduler,
        IncomingMessage(request_id=aborted_request_id, type="stream_done", data=None),
    )
    send(
        scheduler,
        IncomingMessage(
            request_id=aborted_request_id,
            type="new_request",
            data=make_payload(aborted_request_id, stream=True, output_ids=[1]),
        ),
    )
    scheduler.abort(aborted_request_id)

    good_request_id = "req-good"
    send(
        scheduler,
        IncomingMessage(request_id=good_request_id, type="stream_done", data=None),
    )
    send(
        scheduler,
        IncomingMessage(
            request_id=good_request_id,
            type="new_request",
            data=make_payload(good_request_id, stream=False, output_ids=[2]),
        ),
    )

    worker_thread = run_scheduler(scheduler)
    try:
        messages = collect(scheduler, expect=1)
    finally:
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert len(messages) == 1
    assert messages[0].request_id == good_request_id
    assert messages[0].type == "result"
    assert drain_outbox(scheduler) == []
    assert aborted_request_id not in scheduler.state
    assert aborted_request_id not in scheduler.done_seen


def test_abort_during_decode_does_not_block_and_suppresses_delta() -> None:
    """Concurrent abort() while tokenizer.decode() blocks must not deadlock or emit."""
    entered = threading.Event()
    release = threading.Event()
    wait_timed_out = threading.Event()

    class BlockingTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            entered.set()
            if not release.wait(timeout=2.0):
                wait_timed_out.set()
            else:
                pass
            return "late"

    scheduler = MingStreamingDetokenizeScheduler(BlockingTokenizer(), eos_token_id=None)
    worker_thread = run_scheduler(scheduler)
    aborted_request_id = "req-mid-decode"
    try:
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id, type="stream_chunk", data=StreamItem(1)
            ),
        )
        assert entered.wait(timeout=2.0)
        scheduler.abort(aborted_request_id)
        assert not wait_timed_out.is_set()
        release.set()

        good_request_id = "req-after"
        send(
            scheduler,
            IncomingMessage(request_id=good_request_id, type="stream_done", data=None),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=good_request_id,
                type="new_request",
                data=make_payload(good_request_id, stream=False, output_ids=[2]),
            ),
        )
        messages = collect(scheduler, expect=1)
    finally:
        release.set()
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not wait_timed_out.is_set()
    assert messages[0].request_id == "req-after"
    assert messages[0].type == "result"
    assert drain_outbox(scheduler) == []
    assert aborted_request_id not in scheduler.state


def test_abort_during_finalize_suppresses_leftover_and_result() -> None:
    """Concurrent abort() during finalize() drops both leftover delta and result."""
    entered = threading.Event()
    release = threading.Event()
    wait_timed_out = threading.Event()

    class BlockingLeftoverTokenizer(ByteTokenizer):
        def __init__(self, vocab: dict[int, bytes]) -> None:
            super().__init__(vocab=vocab)
            self.block_on_finalize = False

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            if self.block_on_finalize and ids == [1, 2]:
                entered.set()
                if not release.wait(timeout=2.0):
                    wait_timed_out.set()
                else:
                    pass
            else:
                pass
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    tokenizer = BlockingLeftoverTokenizer(vocab={1: b"\xe4", 2: b"\xbd", 3: b"ok"})
    scheduler = MingStreamingDetokenizeScheduler(tokenizer, eos_token_id=None)
    aborted_request_id = "req-finalize-abort"
    scheduler.on_stream_chunk(aborted_request_id, StreamItem(1))
    scheduler.on_stream_chunk(aborted_request_id, StreamItem(2))
    assert drain_outbox(scheduler) == []
    tokenizer.block_on_finalize = True

    worker_thread = run_scheduler(scheduler)
    try:
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id, type="stream_done", data=None
            ),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id,
                type="new_request",
                data=make_payload(aborted_request_id, stream=True, output_ids=[1, 2]),
            ),
        )
        assert entered.wait(timeout=2.0)
        scheduler.abort(aborted_request_id)
        assert not wait_timed_out.is_set()
        release.set()

        good_request_id = "req-after-finalize"
        send(
            scheduler,
            IncomingMessage(request_id=good_request_id, type="stream_done", data=None),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=good_request_id,
                type="new_request",
                data=make_payload(good_request_id, stream=False, output_ids=[3]),
            ),
        )
        messages = collect(scheduler, expect=1)
    finally:
        release.set()
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not wait_timed_out.is_set()
    assert messages[0].request_id == "req-after-finalize"
    assert messages[0].type == "result"
    assert drain_outbox(scheduler) == []
    assert aborted_request_id not in scheduler.state


def test_abort_during_build_result_survives_aborted_seen_eviction() -> None:
    """In-flight abort suppresses result even if aborted_seen evicts the request id."""
    entered = threading.Event()
    release = threading.Event()
    wait_timed_out = threading.Event()

    class BlockingBuildScheduler(MingStreamingDetokenizeScheduler):
        def build_result(
            self, payload: StagePayload, *, is_streaming: bool = False
        ) -> MingDecodeResult:
            if payload.request_id == "req-build-abort":
                entered.set()
                if not release.wait(timeout=2.0):
                    wait_timed_out.set()
                else:
                    pass
            else:
                pass
            return super().build_result(payload, is_streaming=is_streaming)

    scheduler = BlockingBuildScheduler(SimpleTokenizer({1: "A"}), eos_token_id=None)
    worker_thread = run_scheduler(scheduler)
    aborted_request_id = "req-build-abort"
    try:
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id, type="stream_done", data=None
            ),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id,
                type="new_request",
                data=make_payload(aborted_request_id, stream=False, output_ids=[1]),
            ),
        )
        assert entered.wait(timeout=2.0)
        scheduler.abort(aborted_request_id)
        assert not wait_timed_out.is_set()
        for index in range(10005):
            scheduler.abort(f"evict-{index}")
        assert aborted_request_id not in scheduler.aborted_seen
        release.set()

        good_request_id = "req-after-build"
        send(
            scheduler,
            IncomingMessage(request_id=good_request_id, type="stream_done", data=None),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=good_request_id,
                type="new_request",
                data=make_payload(good_request_id, stream=False, output_ids=[1]),
            ),
        )
        messages = collect(scheduler, expect=1)
    finally:
        release.set()
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not wait_timed_out.is_set()
    assert messages[0].request_id == good_request_id
    assert messages[0].type == "result"
    assert drain_outbox(scheduler) == []


def test_abort_during_failing_decode_suppresses_error_message() -> None:
    """If a request is aborted while failing in decode(), suppress spurious error."""
    entered = threading.Event()
    release = threading.Event()
    wait_timed_out = threading.Event()

    class FailingTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            entered.set()
            if not release.wait(timeout=2.0):
                wait_timed_out.set()
            else:
                pass
            raise RuntimeError("boom after abort")

    scheduler = MingStreamingDetokenizeScheduler(FailingTokenizer(), eos_token_id=None)
    worker_thread = run_scheduler(scheduler)
    aborted_request_id = "req-fail-after-abort"
    try:
        send(
            scheduler,
            IncomingMessage(
                request_id=aborted_request_id, type="stream_chunk", data=StreamItem(1)
            ),
        )
        assert entered.wait(timeout=2.0)
        scheduler.abort(aborted_request_id)
        assert not wait_timed_out.is_set()
        release.set()

        good_request_id = "req-good-after-fail"
        send(
            scheduler,
            IncomingMessage(request_id=good_request_id, type="stream_done", data=None),
        )
        send(
            scheduler,
            IncomingMessage(
                request_id=good_request_id,
                type="new_request",
                data=make_payload(good_request_id, stream=True, output_ids=[]),
            ),
        )
        messages = collect(scheduler, expect=1)
    finally:
        release.set()
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not wait_timed_out.is_set()
    assert messages[0].request_id == good_request_id
    assert messages[0].type == "result"
    assert drain_outbox(scheduler) == []


def test_stop_before_start_latches_and_does_not_process_inbox() -> None:
    """stop() called before start() prevents the scheduler loop from starting."""
    scheduler = MingStreamingDetokenizeScheduler(
        SimpleTokenizer({1: "A"}), eos_token_id=None
    )
    send(
        scheduler,
        IncomingMessage(request_id="r1", type="stream_chunk", data=StreamItem(1)),
    )
    scheduler.stop()

    worker_thread = run_scheduler(scheduler)
    worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not scheduler.running
    assert drain_outbox(scheduler) == []


def test_stop_before_dispatch_skips_dequeued_message() -> None:
    """If stop() races with inbox.get(), the dequeued message is not dispatched."""
    waiting = threading.Event()
    resume = threading.Event()
    wait_timed_out = threading.Event()

    class ControlledInbox(queue.Queue):
        def get(
            self, block: bool = True, timeout: float | None = None
        ) -> IncomingMessage:
            waiting.set()
            if not resume.wait(timeout=2.0):
                wait_timed_out.set()
            else:
                pass
            return super().get(block=block, timeout=timeout)

    scheduler = MingStreamingDetokenizeScheduler(
        SimpleTokenizer({1: "A"}), eos_token_id=None
    )
    scheduler.inbox = ControlledInbox()
    worker_thread = run_scheduler(scheduler)
    try:
        assert waiting.wait(timeout=2.0)
        send(
            scheduler,
            IncomingMessage(
                request_id="queued", type="stream_chunk", data=StreamItem(1)
            ),
        )
        scheduler.stop()
        assert not wait_timed_out.is_set()
        resume.set()
        worker_thread.join(timeout=2.0)
    finally:
        resume.set()
        scheduler.stop()
        worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive()
    assert not wait_timed_out.is_set()
    assert drain_outbox(scheduler) == []
    assert "queued" not in scheduler.state


def test_stop_wakes_blocked_inbox_get() -> None:
    """stop() enqueues a wakeup sentinel so a blocked inbox.get() exits without timeout."""
    waiting = threading.Event()

    class BlockingInbox(queue.Queue):
        def get(
            self, block: bool = True, timeout: float | None = None
        ) -> IncomingMessage:
            waiting.set()
            return super().get(block=block, timeout=10.0)

    scheduler = MingStreamingDetokenizeScheduler(SimpleTokenizer({}), eos_token_id=None)
    scheduler.inbox = BlockingInbox()
    worker_thread = run_scheduler(scheduler)
    try:
        assert waiting.wait(timeout=2.0)
        scheduler.stop()
        worker_thread.join(timeout=2.0)
        assert not worker_thread.is_alive()
    finally:
        scheduler.stop()
        worker_thread.join(timeout=2.0)


def test_aborted_seen_evicts_oldest_when_exceeding_cap() -> None:
    """aborted_seen stays bounded and retains the newest aborted request ids."""
    scheduler = MingStreamingDetokenizeScheduler(SimpleTokenizer({}), eos_token_id=None)
    for index in range(10005):
        scheduler.abort(f"aborted-{index}")
    assert len(scheduler.aborted_seen) <= 10000
    assert "aborted-10004" in scheduler.aborted_seen
    assert "aborted-0" not in scheduler.aborted_seen
