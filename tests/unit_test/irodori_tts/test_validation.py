# SPDX-License-Identifier: Apache-2.0
"""Speech request, batch envelope and per-item admission contracts."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sglang_omni.models.irodori_tts.config import IrodoriTTSPipelineConfig
from sglang_omni.models.irodori_tts.validation import SpeechValidator
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.utils.json import JsonValue
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient


@pytest.fixture
def http() -> TestClient:
    return TestClient(
        create_app(
            FixedSpeechClient(np.zeros(16, dtype=np.float32)),
            speech_request_validator_cls=SpeechValidator,
            supported_speech_fields=IrodoriTTSPipelineConfig.supported_speech_fields,
        )
    )


@pytest.mark.parametrize(
    "fields,param",
    [
        ({"stream": True}, "stream"),
        ({"stream_format": "sse"}, "stream"),
        ({"voice": "other"}, "voice"),
        ({"seed": 2**64}, "seed"),
        ({"seed": True}, "seed"),
        ({"ref_text": "語"}, "ref_text"),
        ({"references": [{}]}, "references.0"),
        (
            {"references": [{"data": "", "audio": "data:audio/wav;base64,AA=="}]},
            "references.0",
        ),
        (
            {"references": [{"audio_path": "", "audio": "data:audio/wav;base64,AA=="}]},
            "references.0",
        ),
        ({"references": [{"vq_codes": [1]}]}, "references.0.vq_codes"),
        (
            {"references": [{"speaker_embedding": [0.1]}]},
            "references.0.speaker_embedding",
        ),
        (
            {"references": [{"audio": "data:audio/wav;base64,AA=="}, {"text": "声"}]},
            "references.1.text",
        ),
        ({"stage_params": {"other": {}}}, "stage_params.other"),
    ],
)
def test_http_validation(
    http: TestClient, fields: dict[str, JsonValue], param: str
) -> None:
    response = http.post("/v1/audio/speech", json={"input": "日", **fields})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert not http.app.state.client.requests


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_steps", True),
        ("num_steps", 0),
        ("num_steps", 201),
        ("seconds", 0),
        ("duration_scale", -1),
        ("duration_scale", "1"),
        ("trim_tail", 1),
        ("unknown", 2),
        ("seconds", 1e40),
        ("duration_scale", 1e40),
        ("cfg_scale_text", 1e40),
        ("cfg_scale_speaker", -1e40),
        ("cfg_scale_caption", 1e40),
        ("seconds", float("nan")),
    ],
)
def test_invalid_sampling_option(field: str, value: JsonValue) -> None:
    validator = SpeechValidator(default_model="irodori")
    with pytest.raises(SpeechAPIError) as failure:
        validator.parse_request(
            {"input": "日", "stage_params": {"generation": {field: value}}}
        )
    assert failure.value.status_code == 400
    assert failure.value.param == f"stage_params.generation.{field}"


@pytest.mark.parametrize(
    "field,value", [("seed", -1), ("stream", True), ("ref_text", "声")]
)
def test_invalid_batch_defaults_precede_item_overrides(
    http: TestClient, field: str, value: JsonValue
) -> None:
    response = http.post(
        "/v1/audio/speech/batch",
        json={field: value, "items": [{"input": "日", "seed": 0, "stream": False}]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == field
    assert not http.app.state.client.requests


def test_model_options_apply_after_batch_replacement(http: TestClient) -> None:
    """An item can replace an excessive shared step count without inheriting seconds."""
    override = {"generation": {"trim_tail": False}}
    response = http.post(
        "/v1/audio/speech/batch",
        json={
            "seed": 2**64 - 1,
            "stage_params": {"generation": {"num_steps": 201, "seconds": 2}},
            "items": [
                {"input": "日"},
                {"input": "本", "stage_params": override},
                {"input": "語", "stage_params": {}, "seed": 2**64},
            ],
        },
    )
    assert response.status_code == 200
    first, second, third = response.json()["results"]
    assert first["error"]["code"] == third["error"]["code"] == 400
    assert first["error"]["param"] == "items.0.stage_params.generation.num_steps"
    assert second["status"] == "success"
    assert third["error"]["param"] == "items.2.seed"
    (request,) = http.app.state.client.requests
    assert request.stage_params == override
    assert request.sampling.seed == 2**64 - 1
