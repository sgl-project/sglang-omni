# SPDX-License-Identifier: Apache-2.0
"""POST /generate — Miles-compatible RL rollout endpoint."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.client.types import (
    CompletionAudio,
    CompletionResult,
    GenerateRequest,
    UsageInfo,
)
from sglang_omni.serve import create_app
from sglang_omni.serve.openai_api import build_rollout_generate_request
from sglang_omni.serve.protocol import RolloutGenerateRequest as RolloutRequest


class RolloutClient:
    """Captures the converted request and returns a canned CompletionResult."""

    def __init__(self, result: CompletionResult) -> None:
        self.result = result
        self.requests: list[GenerateRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> CompletionResult:
        del request_id, audio_format
        self.requests.append(request)
        return self.result


def text_result() -> CompletionResult:
    return CompletionResult(
        request_id="r1",
        text="hello world",
        finish_reason="stop",
        usage=UsageInfo(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        output_token_logprobs=[[-0.1, 11], [-0.2, 22]],
        weight_version="v3",
    )


def test_generate_returns_miles_meta_info() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "sampling_params": {"temperature": 0.7, "max_new_tokens": 16},
            "stream": False,
            "metadata": {"rollout_id": 42, "group_id": 1},
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "hello world"
    meta = body["meta_info"]
    assert meta["finish_reason"] == {"type": "stop", "length": None}
    assert meta["completion_tokens"] == 2
    assert meta["prompt_tokens"] == 5
    assert meta["cached_tokens"] == 0
    assert meta["weight_version"] == "v3"
    assert meta["output_token_logprobs"] == [[-0.1, 11], [-0.2, 22]]
    assert meta["request_metadata"] == {"rollout_id": 42, "group_id": 1}


def test_generate_returns_omni_rollout_when_present() -> None:
    result = text_result()
    result.output_token_logprobs = None
    result.omni_rollout = {
        "version": 1,
        "model_family": "qwen3_omni",
        "stages": ["talker"],
        "total_action_count": 1,
        "action_streams": [],
    }
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_omni_rollout": True,
        },
    )

    assert resp.status_code == 200
    assert resp.json()["meta_info"]["omni_rollout"] == result.omni_rollout


def test_generate_omits_omni_rollout_when_not_requested() -> None:
    result = text_result()
    result.omni_rollout = {"version": 1, "action_streams": []}
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_omni_rollout": False,
        },
    )

    assert resp.status_code == 200
    assert resp.json()["meta_info"]["omni_rollout"] is None


def test_generate_rejects_missing_omni_rollout_when_requested() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_omni_rollout": True,
        },
    )

    assert resp.status_code == 501
    assert "omni_rollout" in resp.text


def test_generate_omits_logprobs_when_not_requested() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_logprob": False,
        },
    )

    assert resp.status_code == 200
    assert resp.json()["meta_info"]["output_token_logprobs"] is None


def test_generate_preserves_empty_logprob_list_when_requested() -> None:
    result = text_result()
    result.output_token_logprobs = []
    result.usage = UsageInfo(prompt_tokens=5, completion_tokens=0, total_tokens=5)
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_logprob": True,
        },
    )

    assert resp.status_code == 200
    assert resp.json()["meta_info"]["output_token_logprobs"] == []


def test_generate_rejects_missing_logprobs_when_requested() -> None:
    result = text_result()
    result.output_token_logprobs = None
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_logprob": True,
        },
    )

    assert resp.status_code == 501
    assert "output_token_logprobs" in resp.text


def test_generate_rejects_logprob_length_mismatch() -> None:
    result = text_result()
    result.output_token_logprobs = [[-0.1, 11]]
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "return_logprob": True,
        },
    )

    assert resp.status_code == 500
    assert "completion_tokens=2" in resp.text


def test_generate_echoes_null_weight_version_without_failing() -> None:
    result = text_result()
    result.weight_version = None
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
        },
    )

    assert resp.status_code == 200
    assert resp.json()["meta_info"]["weight_version"] is None


def test_generate_emits_audio_block_when_present() -> None:
    result = text_result()
    result.audio = CompletionAudio(id="a1", data="QUJD", transcript="hello world")
    client = RolloutClient(result)
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "messages": [{"role": "user", "content": "say hi"}],
            "sampling_params": {},
            "output_modalities": ["audio"],
        },
    )

    assert resp.status_code == 200
    audio = resp.json()["audio"]
    assert audio is not None
    assert audio["data"] == "QUJD"
    assert audio["format"] == "wav"


def test_generate_rejects_ambiguous_prompt_inputs() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={"prompt": "hi", "input_ids": [1, 2, 3], "sampling_params": {}},
    )

    assert resp.status_code == 400


def test_generate_rejects_streaming_rollout_until_supported() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {},
            "stream": True,
        },
    )

    assert resp.status_code == 400
    assert "stream=true" in resp.text
    assert client.requests == []


def test_generate_rejects_unknown_sampling_param() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {"temprature": 0.7},
        },
    )

    assert resp.status_code == 422
    assert "temprature" in resp.text
    assert client.requests == []


def test_generate_rejects_invalid_stop_type() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hi",
            "sampling_params": {"stop": 12},
        },
    )

    assert resp.status_code == 422
    assert "stop" in resp.text
    assert client.requests == []


@pytest.mark.parametrize("seed", [-(2**63) - 1, 2**63, 2**64])
def test_generate_rejects_seed_outside_int64(seed: int) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={"prompt": "hi", "sampling_params": {"seed": seed}},
    )

    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "sampling_params", "seed"]
    assert client.requests == []


def test_generate_forwards_int64_boundary_seed() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={"prompt": "hi", "sampling_params": {"seed": 2**63 - 1}},
    )

    assert resp.status_code == 200
    assert client.requests[0].sampling.seed == 2**63 - 1


@pytest.mark.parametrize("architecture", ["voxcpm", "voxcpm2"])
@pytest.mark.parametrize("seed", [-(2**63), 2**63, 2**64 - 1])
@pytest.mark.parametrize("stage", [False, True])
def test_generate_voxcpm_preserves_uint64_seed(
    architecture: str, seed: int, stage: bool
) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(
        create_app(client, model_name="custom-name", architectures=[architecture])
    )
    body: dict[str, Any] = {"prompt": "hello"}
    if stage:
        body["stage_sampling"] = {"tts": {"seed": seed}}
    else:
        body["sampling_params"] = {"seed": seed}

    resp = tc.post("/generate", json=body)

    assert resp.status_code == 200
    if stage:
        assert client.requests[0].stage_sampling["tts"].seed == seed
    else:
        assert client.requests[0].sampling.seed == seed


@pytest.mark.parametrize(
    "architecture,seed",
    [
        ("voxcpm", 2**64),
        ("voxcpm2", -(2**63) - 1),
        ("qwen3_omni", 2**63),
    ],
)
def test_generate_rejects_seed_for_served_architecture(
    architecture: str, seed: int
) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, architectures=[architecture]))

    resp = tc.post(
        "/generate",
        json={
            "prompt": "hello",
            "model": "voxcpm2",
            "sampling_params": {"seed": seed},
        },
    )

    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "sampling_params", "seed"]
    assert client.requests == []


@pytest.mark.parametrize("architecture", ["voxcpm", "voxcpm2"])
@pytest.mark.parametrize("seed", [-(2**63), 2**63, 2**64 - 1])
@pytest.mark.parametrize("stage", [False, True])
def test_chat_voxcpm_preserves_uint64_seed(
    architecture: str, seed: int, stage: bool
) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(
        create_app(client, model_name="custom-name", architectures=[architecture])
    )
    body: dict[str, Any] = {"messages": [{"role": "user", "content": "hello"}]}
    if stage:
        body["stage_sampling"] = {"tts": {"seed": seed}}
    else:
        body["seed"] = seed

    resp = tc.post("/v1/chat/completions", json=body)

    assert resp.status_code == 200
    assert len(client.requests) == 1
    request = client.requests[0]
    if stage:
        assert request.stage_sampling is not None
        assert request.stage_sampling["tts"].seed == seed
    else:
        assert request.sampling.seed == seed


@pytest.mark.parametrize(
    "architecture,seed",
    [
        ("voxcpm", 2**64),
        ("voxcpm2", -(2**63) - 1),
        ("qwen3_omni", 2**63),
    ],
)
@pytest.mark.parametrize("stage", [False, True])
def test_chat_rejects_seed_for_served_architecture(
    architecture: str, seed: int, stage: bool
) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, architectures=[architecture]))
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": "hello"}],
        "model": "voxcpm2",
    }
    if stage:
        body["stage_sampling"] = {"tts": {"seed": seed}}
    else:
        body["seed"] = seed

    resp = tc.post("/v1/chat/completions", json=body)

    assert resp.status_code == 422
    field = "stage_sampling" if stage else "seed"
    assert resp.json()["detail"][0]["loc"] == ["body", field]
    assert client.requests == []


def test_generate_rejects_message_without_role_or_content() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    missing_role = tc.post(
        "/generate",
        json={
            "messages": [{"content": "hi"}],
            "sampling_params": {},
        },
    )
    missing_content = tc.post(
        "/generate",
        json={
            "messages": [{"role": "user"}],
            "sampling_params": {},
        },
    )

    assert missing_role.status_code == 422
    assert "role" in missing_role.text
    assert missing_content.status_code == 422
    assert "content" in missing_content.text
    assert client.requests == []


@pytest.mark.parametrize(
    "field, value",
    [
        pytest.param("messages", [], id="empty-messages"),
        pytest.param("input_ids", [5, -1], id="negative-id"),
        pytest.param("input_ids", [1 << 63], id="id-above-int64"),
        pytest.param("input_ids", [-1] * 20000, id="long-invalid-list"),
    ],
)
def test_generate_rejects_invalid_prompt_lists(field: str, value: list[int]) -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post("/generate", json={field: value, "sampling_params": {}})

    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert len(detail) == 1
    assert detail[0]["loc"] == ["body", field]
    assert client.requests == []


def test_converter_maps_input_ids_to_prompt_token_ids() -> None:
    req = RolloutRequest(
        input_ids=[0, 2, (1 << 63) - 1],
        sampling_params={"temperature": 0.5, "max_new_tokens": 8},
        return_logprob=True,
    )
    gen = build_rollout_generate_request(req)

    assert gen.prompt_token_ids == [0, 2, (1 << 63) - 1]
    assert gen.prompt is None
    assert gen.messages is None
    assert gen.sampling.temperature == 0.5
    assert gen.sampling.max_new_tokens == 8
    assert gen.stream is False
    assert gen.extra_params["return_logprob"] is True


@pytest.mark.parametrize(
    "sampling_params",
    [{}, {"temperature": None, "top_p": None, "top_k": None, "seed": None}],
)
def test_converter_leaves_unset_sampling_fields_out_of_params(
    sampling_params: dict[str, None],
) -> None:
    req = RolloutRequest(
        prompt="hi",
        sampling_params=sampling_params,
        stage_sampling={"talker_ar": sampling_params},
    )

    params = Client.build_omni_request(build_rollout_generate_request(req)).params

    sampling_fields = {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "seed",
    }
    assert not sampling_fields & set(params)
    assert not sampling_fields & set(params["stage_sampling"]["talker_ar"])


def test_converter_keeps_every_set_rollout_sampling_value() -> None:
    req = RolloutRequest(
        prompt="hi",
        sampling_params={
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "seed": 7,
        },
    )

    params = Client.build_omni_request(build_rollout_generate_request(req)).params

    assert {
        name: params[name]
        for name in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "seed",
        )
    } == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "seed": 7,
    }


def test_converter_preserves_rollout_metadata() -> None:
    req = RolloutRequest(
        prompt="hi",
        sampling_params={},
        metadata={"rollout_id": 1},
    )

    gen = build_rollout_generate_request(req)

    assert gen.metadata == {"rollout_id": 1}


def test_converter_preserves_prompt_as_raw_rollout_input() -> None:
    from sglang_omni.client import Client

    req = RolloutRequest(prompt="hi", sampling_params={})
    gen = build_rollout_generate_request(req)
    omni = Client.build_omni_request(gen)

    assert gen.prompt == "hi"
    assert gen.prompt_token_ids is None
    assert gen.messages is None
    assert omni.inputs == "hi"


def test_converter_preserves_messages_as_chat_rollout_input() -> None:
    from sglang_omni.client import Client

    req = RolloutRequest(
        messages=[{"role": "user", "content": "hi"}],
        sampling_params={},
    )
    gen = build_rollout_generate_request(req)
    omni = Client.build_omni_request(gen)

    assert gen.prompt is None
    assert gen.prompt_token_ids is None
    assert [msg.to_dict() for msg in gen.messages or []] == [
        {"role": "user", "content": "hi"}
    ]
    assert omni.inputs == [{"role": "user", "content": "hi"}]


def test_converter_defaults_rollout_to_text_output_modality() -> None:
    req = RolloutRequest(prompt="hi", sampling_params={})
    gen = build_rollout_generate_request(req)

    assert gen.output_modalities == ["text"]


def test_converter_preserves_explicit_output_modalities() -> None:
    req = RolloutRequest(
        prompt="hi",
        sampling_params={},
        output_modalities=["text", "audio"],
    )
    gen = build_rollout_generate_request(req)

    assert gen.output_modalities == ["text", "audio"]


def tensor_spec(**overrides: Any) -> dict[str, Any]:
    spec = {
        "dtype": "float32",
        "shape": [1],
        "data": base64.b64encode(b"\x00\x00\x00\x00").decode(),
    }
    spec.update(overrides)
    return spec


def test_generate_accepts_valid_multimodal_train_inputs() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))

    resp = tc.post(
        "/generate",
        json={
            "input_ids": [1, 2],
            "multimodal_train_inputs": {
                "version": 1,
                "tensors": {"pixel_values": tensor_spec()},
            },
        },
    )

    assert resp.status_code == 200
    assert len(client.requests) == 1


def test_generate_rejects_malformed_multimodal_tensor_specs() -> None:
    client = RolloutClient(text_result())
    tc = TestClient(create_app(client, model_name="qwen3-omni"))
    bad_specs = [
        tensor_spec(dtype="foobar"),
        tensor_spec(dtype="load"),
        tensor_spec(shape=[2, 2]),
        tensor_spec(data="!!!not-base64!!!"),
    ]

    for spec in bad_specs:
        resp = tc.post(
            "/generate",
            json={
                "input_ids": [1, 2],
                "multimodal_train_inputs": {
                    "version": 1,
                    "tensors": {"pixel_values": spec},
                },
            },
        )
        assert resp.status_code == 422, spec

    assert client.requests == []
