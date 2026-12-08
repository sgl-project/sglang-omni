# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio

import httpx
import pytest
from sglang.srt.sampling.sampling_params import (
    MAX_STOP_COUNT,
    MAX_STOP_REGEX_COUNT,
    MAX_STOP_REGEX_LEN,
    SamplingParams,
)

from sglang_omni.models.qwen3_omni.pd_adapters import validate_text_pd_output_modalities
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.preprocessing.resource_connector import media_http_error
from sglang_omni.proto import OmniRequest, SubmitMessage
from sglang_omni.scheduling.pd_utils import continuation_from_req, request_page_indices
from sglang_omni.serve.openai_errors import (
    generation_error_status_code,
    is_bad_request_error,
)
from tests.unit_test.fixtures.pd_fakes import ReqPool, prefill_req
from tests.unit_test.fixtures.pipeline_fakes import (
    RecordingCoordinatorControlPlane,
    make_stage_payload,
)
from tests.unit_test.pipeline.helpers import make_stage


def normalize_error(**kwargs) -> ValueError:
    with pytest.raises(ValueError) as raised:
        SamplingParams(**kwargs).normalize(None)
    return raised.value


def test_too_many_stop_strings_is_a_bad_request() -> None:
    error = normalize_error(stop=["."] * (MAX_STOP_COUNT + 1))

    assert is_bad_request_error(error)


def test_too_many_stop_regexes_is_a_bad_request() -> None:
    error = normalize_error(stop_regex=[r"\."] * (MAX_STOP_REGEX_COUNT + 1))

    assert is_bad_request_error(error)


def test_an_oversized_stop_regex_is_a_bad_request() -> None:
    error = normalize_error(stop_regex=["a" * (MAX_STOP_REGEX_LEN + 1)])

    assert is_bad_request_error(error)


def test_cfg_capacity_rejection_is_a_bad_request() -> None:
    error = RuntimeError(
        "CFG request group requires 3 running requests, but max_running_requests=2"
    )

    assert generation_error_status_code(error) == 400


def test_pd_caller_rejections_are_bad_requests() -> None:
    def dummy_state_builder(req: object) -> tuple[dict[str, object], None, list[int]]:
        return ({}, None, list(req.origin_input_ids))

    # Exercise real exceptions raised by continuation_from_req and text-pd modality guard.
    custom_lp_req = prefill_req(rid="req-lp")
    custom_lp_req.custom_logit_processor = "custom"
    with pytest.raises(NotImplementedError) as lp_exc:
        continuation_from_req(custom_lp_req, "t-lp", dummy_state_builder)
    assert generation_error_status_code(lp_exc.value) == 400

    structured_req = prefill_req(rid="req-struct")
    structured_req.sampling_params.json_schema = '{"type": "object"}'
    with pytest.raises(NotImplementedError) as struct_exc:
        continuation_from_req(structured_req, "t-struct", dummy_state_builder)
    assert generation_error_status_code(struct_exc.value) == 400

    session_req = prefill_req(rid="req-session")
    session_req.session = object()
    with pytest.raises(NotImplementedError) as session_exc:
        continuation_from_req(session_req, "t-session", dummy_state_builder)
    assert generation_error_status_code(session_exc.value) == 400

    empty_req = prefill_req(rid="req-empty", prompt_ids=())
    empty_req.kv.req_pool_idx = 0
    with pytest.raises(ValueError) as empty_exc:
        request_page_indices(ReqPool(), empty_req)
    assert generation_error_status_code(empty_exc.value) == 400

    with pytest.raises(ValueError) as audio_exc:
        validate_text_pd_output_modalities(
            OmniRequest(inputs="hi", metadata={"output_modalities": ["text", "audio"]})
        )
    assert generation_error_status_code(audio_exc.value) == 400


def test_request_id_conflicts_are_bad_requests() -> None:
    async def conflict_messages() -> list[str]:
        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="preprocess"
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.submit_request("req-live", "hello")
        with pytest.raises(ValueError) as duplicate:
            await coordinator.submit_request("req-live", "hello")

        stage = make_stage(name="preprocess")
        stage.record_aborted_request_id("req-retired")
        await stage.on_submit(
            SubmitMessage(
                request_id="req-retired",
                data=make_stage_payload(request_id="req-retired"),
            )
        )
        (retired,) = stage.control_plane.completions
        return [str(duplicate.value), retired.error]

    for message in asyncio.run(conflict_messages()):
        assert is_bad_request_error(RuntimeError(message))


def test_an_unrelated_failure_stays_internal() -> None:
    for message in (
        "CUDA out of memory",
        "AuK generated latent contains NaN/Inf",
        "internal cache size is a server-level setting",
        "index out of range in self",
        "decoder said Media URL returned HTTP 404: internal",
        "Qwen3-TTS CustomVoice requires a checkpoint with configured spk_id",
        "Invalid request: session id s1 does not exist",
    ):
        assert not is_bad_request_error(RuntimeError(message))


@pytest.mark.parametrize(("status_code", "expected_status"), [(404, 400), (500, 500)])
def test_only_a_missing_media_url_is_a_bad_request(
    status_code: int, expected_status: int
) -> None:
    url = "https://example.com/media.mp4"
    response = httpx.Response(status_code, request=httpx.Request("GET", url))
    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    error = media_http_error(raised.value, url)

    assert generation_error_status_code(error) == expected_status
