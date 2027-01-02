# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from fastapi.testclient import TestClient

from sglang_omni.client.types import CompletionResult, GenerateRequest, UsageInfo
from sglang_omni.models.minicpm_o.config import (
    VL_ONLY_DSPARK_AUDIO_INPUT_ERROR,
    MiniCPMOPipelineConfig,
)
from sglang_omni.serve import create_app

VL_ONLY_DRAFT = "openbmb/MiniCPM-o-5_5-VL-only-DSpark"


class RecordingClient:
    def __init__(self) -> None:
        self.requests: list[GenerateRequest] = []

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> CompletionResult:
        del audio_format
        self.requests.append(request)
        return CompletionResult(
            request_id=request_id,
            text="ok",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            output_token_logprobs=[[-0.1, 1]],
        )


def config_with_draft(draft_model_path: str | None) -> MiniCPMOPipelineConfig:
    config = MiniCPMOPipelineConfig(model_path="openbmb/MiniCPM-o-5_5")
    if draft_model_path is None:
        return config
    stage = config.stage_named("thinker")
    assert stage.engine is not None
    stage.engine.speculative_algorithm = "DSPARK"
    stage.engine.speculative_draft_model_path = draft_model_path
    return config


def test_audio_input_error_follows_vl_only_draft() -> None:
    assert config_with_draft(None).audio_input_error() is None
    assert (
        config_with_draft("Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm").audio_input_error()
        is None
    )
    assert (
        config_with_draft(VL_ONLY_DRAFT).audio_input_error()
        == VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
    )
    assert (
        config_with_draft(f"{VL_ONLY_DRAFT}@efff87e9").audio_input_error()
        == VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
    )
    assert (
        config_with_draft("/models/MiniCPM-o-5_5-VL-only-DSpark").audio_input_error()
        == VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
    )


def test_disabled_vl_only_draft_keeps_audio_input() -> None:
    config = config_with_draft(VL_ONLY_DRAFT)
    stage = config.stage_named("thinker")
    assert stage.engine is not None
    stage.engine.disable_speculative_decoding = True

    assert config.audio_input_error() is None


def build_client(audio_input_error: str | None) -> tuple[TestClient, RecordingClient]:
    client = RecordingClient()
    app = create_app(
        client,
        model_name="minicpm-o",
        audio_input_error=audio_input_error,
    )
    return TestClient(app), client


CHAT_AUDIO_BODIES = [
    {
        "messages": [{"role": "user", "content": "listen"}],
        "audios": ["clip.wav"],
    },
    {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": "clip.wav"}}],
            }
        ]
    },
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "AAAA", "format": "wav"},
                    }
                ],
            }
        ]
    },
]

GENERATE_AUDIO_BODIES = [
    {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": "clip.wav"}}],
            }
        ],
        "return_logprob": False,
    },
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "AAAA", "format": "wav"},
                    }
                ],
            }
        ],
        "return_logprob": False,
    },
    {
        "messages": [{"role": "user", "content": "listen"}],
        "metadata": {"audios": ["clip.wav"]},
        "return_logprob": False,
    },
]


def test_chat_rejects_audio_input_with_vl_only_draft() -> None:
    for body in CHAT_AUDIO_BODIES:
        client, backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 400
        assert response.json()["detail"] == VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
        assert backend.requests == []


def test_generate_rejects_audio_input_with_vl_only_draft() -> None:
    for body in GENERATE_AUDIO_BODIES:
        client, backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
        response = client.post("/generate", json=body)
        assert response.status_code == 400
        assert response.json()["detail"] == VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
        assert backend.requests == []


def test_audio_input_is_allowed_without_vl_only_draft() -> None:
    for body in CHAT_AUDIO_BODIES:
        client, backend = build_client(None)
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
        assert len(backend.requests) == 1
    for body in GENERATE_AUDIO_BODIES:
        client, backend = build_client(None)
        response = client.post("/generate", json=body)
        assert response.status_code == 200
        assert len(backend.requests) == 1


def test_text_and_vision_are_allowed_with_vl_only_draft() -> None:
    chat_client, chat_backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
    for body in (
        {"messages": [{"role": "user", "content": "hello"}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "image.png"},
                        }
                    ],
                }
            ]
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "images": ["image.png"],
        },
    ):
        response = chat_client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
    assert len(chat_backend.requests) == 3

    generate_client, generate_backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
    for body in (
        {"prompt": "hello", "return_logprob": False},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "image.png"},
                        }
                    ],
                }
            ],
            "return_logprob": False,
        },
    ):
        response = generate_client.post("/generate", json=body)
        assert response.status_code == 200
    assert len(generate_backend.requests) == 2


def test_output_speech_settings_are_not_audio_input_with_vl_only_draft() -> None:
    chat_client, chat_backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
    for body in (
        {
            "messages": [{"role": "user", "content": "speak"}],
            "audio": {"voice": "default", "format": "wav"},
            "modalities": ["text", "audio"],
        },
        {
            "messages": [{"role": "user", "content": "speak"}],
            "modalities": ["audio"],
        },
    ):
        response = chat_client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
    assert len(chat_backend.requests) == 2

    generate_client, generate_backend = build_client(VL_ONLY_DSPARK_AUDIO_INPUT_ERROR)
    response = generate_client.post(
        "/generate",
        json={
            "prompt": "speak",
            "output_modalities": ["audio"],
            "return_logprob": False,
        },
    )
    assert response.status_code == 200
    assert len(generate_backend.requests) == 1
