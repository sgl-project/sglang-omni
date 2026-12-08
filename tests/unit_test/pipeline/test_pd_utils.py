# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from array import array
from dataclasses import replace
from unittest.mock import Mock

import pytest
from sglang.srt.managers.schedule_batch import CaptureHiddenMode
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

from sglang_omni.admission import QueueFullError
from sglang_omni.comm.kv_transfer import KVPageDestination
from sglang_omni.proto.session import SessionIdentity, SessionOperation
from sglang_omni.scheduling.pd_utils import (
    DECODE_KV_OVERSIZE_ERROR_PREFIX,
    DecodeContinuation,
    DecodeKVReceiver,
    PDAbort,
    PDCommit,
    PDEvent,
    PendingPrealloc,
    continuation_from_req,
    defer_first_token_finish,
    req_from_continuation,
)
from sglang_omni.serve.openai_errors import generation_error_status_code
from tests.unit_test.fixtures.pd_fakes import (
    make_continuation,
    make_message,
    make_slots,
    prefill_req,
    rebuilt_req,
    state_builder,
)


class RecordingEventSink:
    def __init__(self, *, destination: KVPageDestination | None = None) -> None:
        self.events: list[PDEvent] = []
        self.destination = destination

    def enqueue_pd_event(self, event: PDEvent) -> None:
        self.events.append(event)
        if isinstance(event, PendingPrealloc) and self.destination is not None:
            event.future.get_loop().call_soon_threadsafe(
                event.future.set_result,
                self.destination,
            )


def test_continuation_round_trip_rebuilds_prebuilt_request() -> None:
    """Rebuild against SGLang's real request-row ownership contract."""

    continuation = DecodeContinuation.decode(make_continuation().encode())
    req_to_token_pool = ReqToTokenPool(
        size=4,
        max_context_len=32,
        device="cpu",
        enable_memory_saver=False,
    )
    req = req_from_continuation(
        continuation,
        make_slots(),
        req_to_token_pool=req_to_token_pool,
        state_restorer=lambda req, data, resume: setattr(req, "tokenizer", None),
    )

    assert list(req.origin_input_ids) == [10, 11, 12]
    assert list(req.output_ids) == [42]
    assert req.sampling_params.stop_token_ids == {2}
    assert req.prefix_len == 3
    assert req.extend_end == 3
    assert req.kv.req_pool_idx is not None
    assert req_to_token_pool.req_to_token[req.kv.req_pool_idx, :3].tolist() == [7, 8, 9]
    assert req.kv.kv_committed_len == 3
    assert req.kv.kv_allocated_len == 3

    req_to_token_pool.free(req)
    assert req.kv.req_pool_idx is None
    assert req_to_token_pool.available_size() == req_to_token_pool.size


def test_continuation_deduplicates_aliased_origin_input_ids_unpadded() -> None:
    aliased = prefill_req()
    aliased.origin_input_ids_unpadded = aliased.origin_input_ids
    aliased_cont = DecodeContinuation.decode(
        continuation_from_req(aliased, "transfer-1", state_builder).encode()
    )
    assert aliased_cont.origin_input_ids_unpadded is None
    restored_aliased = rebuilt_req(aliased)
    assert list(restored_aliased.origin_input_ids_unpadded) == [10, 11, 12]

    distinct = prefill_req(prompt_ids=(10, 11, 12), unpadded_ids=(10, 11))
    distinct_cont = DecodeContinuation.decode(
        continuation_from_req(distinct, "transfer-2", state_builder).encode()
    )
    assert distinct_cont.origin_input_ids_unpadded == [10, 11]
    restored_distinct = rebuilt_req(distinct)
    assert list(restored_distinct.origin_input_ids_unpadded) == [10, 11]
    assert restored_distinct.origin_input_ids_unpadded != array("q", [10, 11, 12])


def test_continuation_preserves_the_hidden_state_mode() -> None:
    for mode, capture in (
        (False, CaptureHiddenMode.NULL),
        (True, CaptureHiddenMode.FULL),
        ("last", CaptureHiddenMode.LAST),
    ):
        req = rebuilt_req(prefill_req(return_hidden_states=mode))
        assert req.return_hidden_states == mode
        assert req.return_hidden_states_mode is capture


def test_continuation_strips_the_live_req_out_of_custom_params() -> None:
    source = prefill_req(custom_params={"segment_timestamps": True})
    source.sampling_params.custom_params["__req__"] = source
    req = rebuilt_req(source)
    assert req.sampling_params.custom_params["segment_timestamps"] is True
    assert "__req__" not in req.sampling_params.custom_params
    assert source.sampling_params.custom_params["__req__"] is source


def test_decode_receiver_enqueues_prealloc_and_commit_events() -> None:
    async def run() -> None:
        expected = KVPageDestination("decode:kv", (7, 8, 9))
        sink = RecordingEventSink(destination=expected)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            resume_schema="test-v1",
            event_sink=sink,
        )
        message = make_message()

        destination = await receiver.reserve(message, timeout_s=1.0)
        receiver.commit(message, destination)

        assert destination == expected
        assert isinstance(sink.events[0], PendingPrealloc)
        assert sink.events[0].request_id == "request-1"
        assert len(sink.events[0].continuation.origin_input_ids) == 3
        assert isinstance(sink.events[1], PDCommit)
        assert sink.events[1].destination == expected

    asyncio.run(run())


def test_decode_receiver_timeout_enqueues_abort_and_raises_queue_full() -> None:
    async def run() -> None:
        sink = RecordingEventSink(destination=None)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            resume_schema="test-v1",
            event_sink=sink,
        )
        message = make_message()

        with pytest.raises(
            QueueFullError, match="decode prealloc timed out"
        ) as exc_info:
            await receiver.reserve(message, timeout_s=0.02)

        assert generation_error_status_code(exc_info.value) == 503
        assert isinstance(sink.events[0], PendingPrealloc)
        assert isinstance(sink.events[1], PDAbort)
        assert sink.events[1].transfer_id == message.transfer_id

    asyncio.run(run())


def test_decode_receiver_validates_message_before_enqueuing() -> None:
    async def run() -> None:
        sink = RecordingEventSink()
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            resume_schema="test-v1",
            event_sink=sink,
        )
        message = make_message()

        with pytest.raises(ValueError, match="per prompt token"):
            await receiver.reserve(
                replace(message, source_page_indices=(1,)),
                timeout_s=1.0,
            )
        assert sink.events == []

    asyncio.run(run())


def test_decode_kv_oversize_error_maps_to_http_400() -> None:
    err = RuntimeError(f"{DECODE_KV_OVERSIZE_ERROR_PREFIX} (need 10, capacity 8)")
    assert generation_error_status_code(err) == 400


def test_prefill_defers_first_token_stop_policy_to_decode() -> None:
    req = prefill_req(max_new_tokens=1)
    del req.output_ids[:]
    original_max = req.sampling_params.max_new_tokens

    with defer_first_token_finish([req]):
        req.output_ids.append(2)
        req.update_finish_state()
        assert not req.finished()

    assert req.sampling_params.max_new_tokens == original_max
    req.update_finish_state()
    assert req.finished()


@pytest.mark.parametrize("priority", [None, -7, 0, 7])
def test_continuation_preserves_request_priority(priority: int | None) -> None:
    request = prefill_req()
    request.priority = priority
    assert rebuilt_req(request).priority == priority


@pytest.mark.parametrize("priority", [True, 1.5, "7"])
def test_continuation_rejects_invalid_priority(priority: object) -> None:
    request = prefill_req()
    request.priority = priority
    with pytest.raises(ValueError, match="priority"):
        continuation_from_req(request, "transfer", state_builder)


def test_pd_rejects_retained_session_metadata() -> None:
    request = prefill_req()
    request.omni_data.stage_payload.request.metadata["omni_session"] = SessionOperation(
        operation="open",
        session_identity=SessionIdentity("session"),
        stages=("thinker",),
    ).to_dict()
    with pytest.raises(NotImplementedError, match="session"):
        continuation_from_req(request, "transfer", state_builder)


def test_continuation_rejects_native_session_without_metadata() -> None:
    request = prefill_req()
    request.session = Mock()
    with pytest.raises(NotImplementedError, match="retained streaming-session"):
        continuation_from_req(request, "transfer-1", state_builder)


@pytest.mark.parametrize(
    "rollback_parameter",
    ["_asr_streaming_rollback_tokens", "_asr_streaming_rollback_chars"],
)
def test_continuation_allows_asr_refresh_without_retained_kv(
    rollback_parameter: str,
) -> None:
    request = prefill_req()
    parameters = request.omni_data.stage_payload.request.params
    parameters.update(
        {
            "_asr_streaming": True,
            "_asr_streaming_prefix_text": "Previously recognized text",
            rollback_parameter: 5,
        }
    )
    restored = rebuilt_req(request)
    assert restored.session is None
    assert restored.omni_data.stage_payload.request.params == parameters
