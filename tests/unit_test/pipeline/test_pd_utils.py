# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from array import array
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.schedule_batch import CaptureHiddenMode, Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.proto import (
    KVBufferSpec,
    KVPoolLayout,
    KVTransferPrepareMessage,
    OmniRequest,
    StagePayload,
)
from sglang_omni.proto.session import SessionIdentity, SessionOperation
from sglang_omni.scheduling.pd_utils import (
    DecodeContinuation,
    continuation_from_req,
    defer_first_token_finish,
    req_from_continuation,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData


def prefill_req(
    *,
    request_id: str = "request-1",
    max_new_tokens: int = 16,
    custom_params: dict | None = None,
    return_hidden_states: bool | str = False,
) -> Req:
    sampling = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        stop_token_ids={2},
        sampling_seed=17,
        custom_params=custom_params,
    )
    sampling.normalize(None)
    req = Req(
        rid=request_id,
        origin_input_text="",
        origin_input_ids=array("q", [10, 11, 12]),
        sampling_params=sampling,
        vocab_size=128,
        eos_token_ids={2},
        return_hidden_states=return_hidden_states,
    )
    req.output_ids.append(42)
    payload = StagePayload(
        request_id=req.rid,
        request=OmniRequest(inputs=None, params={"stream": True}),
        data={"prompt": [10, 11, 12]},
    )
    req.omni_data = SGLangARRequestData(
        input_ids=torch.tensor([10, 11, 12]),
        output_ids=req.output_ids,
        req=req,
        stage_payload=payload,
    )
    return req


def state_builder(req):
    return req.omni_data.stage_payload.to_dict(), None, list(req.origin_input_ids)


def make_continuation(
    *,
    request_id: str = "request-1",
    transfer_id: str = "transfer-1",
    max_new_tokens: int = 3,
) -> DecodeContinuation:
    req = prefill_req(request_id=request_id, max_new_tokens=max_new_tokens)
    return continuation_from_req(req, transfer_id, state_builder)


def make_message(
    continuation: DecodeContinuation | None = None,
    *,
    source_page_indices: tuple[int, ...] = (1, 2, 3),
) -> KVTransferPrepareMessage:
    continuation = continuation or make_continuation()
    return KVTransferPrepareMessage(
        request_id=continuation.request_id,
        transfer_id=continuation.transfer_id,
        from_stage="prefill",
        to_stage="decode",
        source_pool_id="prefill:kv",
        target_pool_id="decode:kv",
        source_page_indices=source_page_indices,
        source_layout=KVPoolLayout("test", 1, (KVBufferSpec("kv", 4),)),
        metadata={"decode_continuation": continuation.encode()},
    )


def test_continuation_round_trip_rebuilds_prebuilt_request() -> None:
    """Rebuild against SGLang's real request-row ownership contract."""

    continuation = DecodeContinuation.decode(make_continuation().encode())
    req = req_from_continuation(continuation)
    assert req.kv.req_pool_idx is None
    assert list(req.origin_input_ids) == [10, 11, 12]
    assert list(req.output_ids) == [42]
    assert req.sampling_params.stop_token_ids == {2}


def rebuilt_req(source):
    continuation = DecodeContinuation.decode(
        continuation_from_req(source, "transfer-1", state_builder).encode()
    )
    return req_from_continuation(continuation)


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
