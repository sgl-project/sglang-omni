# SPDX-License-Identifier: Apache-2.0
"""Client.completion() surfaces RL-rollout artifacts (logprobs, weight_version)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from sglang_omni.client import Client
from sglang_omni.client.client import extract_inputs
from sglang_omni.client.types import GenerateChunk, GenerateRequest, UsageInfo


class SubmitStubCoordinator:
    """Non-streaming coordinator stub: completion() only needs submit()."""

    def __init__(self, result: Any) -> None:
        self.result = result

    async def submit(self, request_id: str, omni_request: Any) -> Any:
        del request_id, omni_request
        return self.result


class StreamStubCoordinator:
    """Streaming coordinator stub: yields the given StreamMessages in order."""

    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages

    async def stream(self, request_id: str, omni_request: Any):
        del request_id, omni_request
        for message in self.messages:
            yield message


@pytest.mark.parametrize("nested_usage", [False, True])
def test_speech_token_counts_survive_client_and_chunk_serialization(
    nested_usage: bool,
) -> None:
    """Speech counts must survive both payload layouts without replacing native usage."""
    usage_counts = {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "speech_input_tokens": 9,
        "speech_output_tokens": 3,
    }
    payload = {"usage": usage_counts} if nested_usage else usage_counts
    chunk = Client.default_result_builder("speech-usage", payload)
    restored_usage = UsageInfo.from_dict(chunk.to_dict()["usage"])

    assert restored_usage is not None
    assert restored_usage.prompt_tokens == 3
    assert restored_usage.completion_tokens == 2
    assert restored_usage.total_tokens == 5
    assert restored_usage.speech_input_tokens == 9
    assert restored_usage.speech_output_tokens == 3


def test_completion_surfaces_logprobs_and_weight_version() -> None:
    result = {
        "text": "hello",
        "finish_reason": "stop",
        "output_token_logprobs": [[-0.1, 11], [-0.2, 22], [-0.3, 33]],
        "weight_version": "v7",
        "completion_tokens": 3,
    }
    client = Client(SubmitStubCoordinator(result))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.output_token_logprobs == [[-0.1, 11], [-0.2, 22], [-0.3, 33]]
    assert out.weight_version == "v7"


@pytest.mark.parametrize("finish_reason", ["length", "stop", None])
def test_speech_preserves_reason_provenance_through_typed_and_serialized_results(
    finish_reason: str | None,
) -> None:
    typed = GenerateChunk(
        request_id="speech-typed",
        audio_data=[0.0, 0.1],
        sample_rate=24000,
        finish_reason=finish_reason,
    )
    raw = {"audio_data": [0.0, 0.1], "sample_rate": 24000}
    if finish_reason is not None:
        raw["finish_reason"] = finish_reason
    else:
        pass
    adapted = Client.default_result_builder("speech-adapted", raw)
    for payload in (typed, typed.to_dict(), adapted, adapted.to_dict()):
        result = asyncio.run(
            Client(SubmitStubCoordinator(payload)).speech(
                GenerateRequest(prompt="hello"),
                request_id="speech-1",
                response_format="pcm",
            )
        )
        assert result.finish_reason == (finish_reason or "unknown")


def test_completion_surfaces_omni_rollout() -> None:
    rollout = {
        "version": 1,
        "model_family": "qwen3_omni",
        "stages": ["talker"],
        "total_action_count": 1,
        "action_streams": [],
    }
    result = {
        "text": "hello",
        "finish_reason": "stop",
        "omni_rollout": rollout,
    }
    client = Client(SubmitStubCoordinator(result))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.omni_rollout == rollout


def test_completion_surfaces_language() -> None:
    client = Client(
        SubmitStubCoordinator(
            {"text": "hello", "language": "English", "finish_reason": "stop"}
        )
    )

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.language == "English"


def test_completion_without_logprobs_leaves_fields_none() -> None:
    result = {"text": "hello", "finish_reason": "stop"}
    client = Client(SubmitStubCoordinator(result))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.output_token_logprobs is None
    assert out.weight_version is None
    assert out.omni_rollout is None


def test_completion_preserves_empty_logprob_list() -> None:
    result = {
        "text": "",
        "finish_reason": "stop",
        "output_token_logprobs": [],
    }
    client = Client(SubmitStubCoordinator(result))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.output_token_logprobs == []


def test_completion_surfaces_rollout_from_multiterminal_decode() -> None:
    result = {
        "decode": {
            "text": "hi",
            "finish_reason": "stop",
            "output_token_logprobs": [[-0.5, 9]],
            "weight_version": "v9",
            "omni_rollout": {"version": 1, "action_streams": []},
        },
        "code2wav": {"audio_data": [0.0, 0.1, -0.1], "sample_rate": 24000},
    }
    client = Client(SubmitStubCoordinator(result))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=False), request_id="r1")
    )

    assert out.text == "hi"
    assert out.audio is not None
    assert out.output_token_logprobs == [[-0.5, 9]]
    assert out.weight_version == "v9"
    assert out.omni_rollout == {"version": 1, "action_streams": []}


def test_completion_concatenates_streamed_logprobs() -> None:
    from sglang_omni.proto import StreamMessage

    messages = [
        StreamMessage(
            request_id="r1",
            from_stage="decode",
            chunk={
                "text": "he",
                "output_token_logprobs": [[-0.1, 11], [-0.2, 22]],
                "weight_version": "v7",
            },
            stage_name="decode",
            modality="text",
        ),
        StreamMessage(
            request_id="r1",
            from_stage="decode",
            chunk={
                "text": "llo",
                "output_token_logprobs": [[-0.3, 33]],
                "finish_reason": "stop",
                "weight_version": "v7",
                "omni_rollout": {"version": 1, "action_streams": []},
            },
            stage_name="decode",
            modality="text",
        ),
    ]
    client = Client(StreamStubCoordinator(messages))

    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=True), request_id="r1")
    )

    assert out.text == "hello"
    assert out.output_token_logprobs == [[-0.1, 11], [-0.2, 22], [-0.3, 33]]
    assert out.weight_version == "v7"
    assert out.omni_rollout == {"version": 1, "action_streams": []}


def test_extract_inputs_rejects_prompt_with_multimodal_train_inputs() -> None:
    request = GenerateRequest(
        prompt="hi",
        multimodal_train_inputs={"version": 1, "tensors": {}},
    )

    with pytest.raises(ValueError, match="requires prompt_token_ids"):
        extract_inputs(request)


def test_extract_inputs_passes_pretokenized_multimodal_train_inputs() -> None:
    bundle: dict[str, object] = {"version": 1, "tensors": {}}
    request = GenerateRequest(
        prompt_token_ids=[1, 2, 3],
        multimodal_train_inputs=bundle,
    )

    assert extract_inputs(request) == {
        "input_ids": [1, 2, 3],
        "multimodal_train_inputs": bundle,
    }


def test_audio_terminal_distinguishes_absent_usage_from_zero_tokens() -> None:
    terminal = {"type": "audio_stream_done"}
    empty = Client.default_result_builder("speech", terminal)
    assert empty.modality == "audio" and empty.speech_generation is None
    assert empty.finish_reason is None and empty.reported_finish_reason == ""

    terminal.update(speech_input_tokens=3, speech_output_tokens=0)
    chunk = Client.default_result_builder("speech", terminal)
    assert chunk.finish_reason is None and chunk.usage is None
    speech = chunk.speech_generation
    assert speech is not None and speech.finish_reason == "unknown"
    assert speech.usage.speech_input_tokens == 3
    assert speech.usage.speech_output_tokens == 0


def test_completion_preserves_text_usage_when_audio_terminal_arrives_last() -> None:
    from sglang_omni.client.types import UsageInfo
    from sglang_omni.proto import CompleteMessage

    class MultimodalCoordinator:
        async def stream(self, request_id: str, request: object):
            yield CompleteMessage(
                request_id=request_id,
                from_stage="decode",
                success=True,
                result={
                    "text": "hello",
                    "finish_reason": "stop",
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                },
            )
            yield CompleteMessage(
                request_id=request_id,
                from_stage="code2wav",
                success=True,
                result={
                    "type": "audio_stream_done",
                    "finish_reason": "stop",
                    "prompt_tokens": 1,
                    "completion_tokens": 4,
                    "speech_input_tokens": 1,
                    "speech_output_tokens": 4,
                },
            )

    client = Client(MultimodalCoordinator())
    out = asyncio.run(
        client.completion(GenerateRequest(prompt="hi", stream=True), request_id="r-mm")
    )
    assert out.text == "hello"
    assert out.finish_reason == "stop"
    assert out.usage == UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5)


def test_audio_terminal_to_dict_serializes_speech_generation() -> None:
    chunk = Client.default_result_builder(
        "speech",
        {
            "type": "audio_stream_done",
            "finish_reason": "stop",
            "prompt_tokens": 2,
            "completion_tokens": 5,
            "speech_input_tokens": 2,
            "speech_output_tokens": 5,
        },
    )
    serialized = chunk.to_dict()
    speech = serialized["speech_generation"]
    assert isinstance(speech, dict)
    assert speech["finish_reason"] == "stop"
    assert speech["usage"]["speech_input_tokens"] == 2
    assert speech["usage"]["speech_output_tokens"] == 5


def test_build_params_keeps_request_stream_authoritative_over_extra_params() -> None:
    from sglang_omni.client.client import build_params

    buffered = build_params(
        GenerateRequest(prompt="hi", stream=False, extra_params={"stream": True})
    )
    streamed = build_params(
        GenerateRequest(prompt="hi", stream=True, extra_params={"stream": False})
    )
    assert buffered["stream"] is False
    assert streamed["stream"] is True
