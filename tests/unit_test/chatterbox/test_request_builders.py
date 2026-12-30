# SPDX-License-Identifier: Apache-2.0
"""Chatterbox request boundary: parameter lowering, language checks and reference handling."""

from __future__ import annotations

import base64
import io
from unittest import mock

import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, SpeechResult
from sglang_omni.models.chatterbox.config import ChatterboxPipelineConfig
from sglang_omni.models.chatterbox.payload_types import ChatterboxState
from sglang_omni.models.chatterbox.request_builders import (
    ChatterboxPreprocessor,
    parse_request,
)
from sglang_omni.models.chatterbox.stages import drop_invalid_tokens
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.pipeline_state import load_state
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.imports import import_string


def speech_request(**overrides: object) -> OmniRequest:
    params = {
        "temperature": 0.9,
        "top_p": 0.95,
        "repetition_penalty": 1.1,
        "seed": 7,
        "max_new_tokens": 200,
        "stage_params": {
            "engine": {"cfg_weight": 0.6, "exaggeration": 0.7, "min_p": 0.02},
            "vocoder": {"watermark": False},
        },
    }
    params.update(overrides.pop("params", {}))
    metadata = {"task": "tts", "tts_params": {"language": "en"}}
    metadata["tts_params"].update(overrides.pop("tts_params", {}))
    return OmniRequest(
        inputs=overrides.pop("inputs", "Hello there."), params=params, metadata=metadata
    )


def test_defaults_follow_the_upstream_generate_signature() -> None:
    request = OmniRequest(
        inputs="Hello.", params={}, metadata={"task": "tts", "tts_params": {}}
    )
    parsed = parse_request(request)
    assert parsed.cfg_weight == 0.5
    assert parsed.exaggeration == 0.5
    assert parsed.temperature == 0.8
    assert parsed.min_p == 0.05
    assert parsed.top_p == 1.0
    assert parsed.repetition_penalty == 2.0
    assert parsed.seed is None
    assert parsed.watermark is True
    assert parsed.language_id is None
    assert parsed.audio_source is None


def test_overrides_lower_from_the_protocol_fields() -> None:
    parsed = parse_request(speech_request())
    assert parsed.cfg_weight == 0.6
    assert parsed.exaggeration == 0.7
    assert parsed.min_p == 0.02
    assert parsed.temperature == 0.9
    assert parsed.top_p == 0.95
    assert parsed.repetition_penalty == 1.1
    assert parsed.seed == 7
    assert parsed.max_new_tokens == 200
    assert parsed.watermark is False
    assert parsed.language_id == "en"


@pytest.mark.parametrize(
    "params, message",
    [
        ({"stage_params": {"engine": {"cfg_weight": 5.0}}}, "cfg_weight"),
        ({"stage_params": {"engine": {"exaggeration": 1.5}}}, "exaggeration"),
        ({"stage_params": {"engine": {"min_p": 2.0}}}, "min_p"),
        ({"temperature": 0.0}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"repetition_penalty": -1.0}, "repetition_penalty"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"max_new_tokens": 2049}, "max_new_tokens"),
        ({"stage_params": {"vocoder": {"watermark": "yes"}}}, "watermark"),
    ],
)
def test_invalid_parameters_fail_with_named_fields(params: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_request(speech_request(params=params))


def test_unsupported_languages_fail_with_the_whitelist() -> None:
    with pytest.raises(ValueError, match="language must be one of"):
        parse_request(speech_request(tts_params={"language": "aa"}))


def test_parse_request_maps_language_display_names_to_codes() -> None:
    assert (
        parse_request(speech_request(tts_params={"language": "Spanish"})).language_id
        == "es"
    )
    assert (
        parse_request(speech_request(tts_params={"language": "Chinese"})).language_id
        == "zh"
    )
    assert (
        parse_request(speech_request(tts_params={"language": "Auto"})).language_id
        is None
    )


def test_the_shared_http_validator_accepts_display_names_and_two_letter_codes(
    tmp_path,
) -> None:
    """Requests must reach the parser through the HTTP boundary, not just parse_request."""
    pipeline = ChatterboxPipelineConfig(model_path=str(tmp_path))
    seen_language_ids: list[str | None] = []

    async def record_speech(gen_req: GenerateRequest, **kwargs: object) -> SpeechResult:
        seen_language_ids.append(
            (gen_req.metadata or {}).get("tts_params", {}).get("language")
        )
        return SpeechResult(
            audio_bytes=b"RIFF",
            mime_type="audio/wav",
            format="wav",
            sample_rate=24000,
            finish_reason="stop",
        )

    backend = mock.create_autospec(Client, instance=True)
    backend.speech = record_speech
    client = TestClient(
        create_app(
            backend,
            model_name="tts",
            max_speech_input_chars=pipeline.max_speech_input_chars,
            speech_request_validator_cls=import_string(
                pipeline.speech_request_validator_factory
            ),
            additional_speech_languages=pipeline.additional_speech_languages,
        )
    )
    for language in ("Arabic", "ar"):
        response = client.post(
            "/v1/audio/speech", json={"input": "hello", "language": language}
        )
        assert response.status_code == 200, response.text
    assert seen_language_ids == ["Arabic", "ar"]
    assert (
        parse_request(speech_request(tts_params={"language": "Arabic"})).language_id
        == "ar"
    )


def test_at_most_one_reference_audio_is_accepted() -> None:
    request = speech_request(
        inputs={"text": "Hi", "references": [{"audio": "a"}, {"audio": "b"}]}
    )
    with pytest.raises(ValueError, match="at most one reference audio"):
        parse_request(request)


def test_data_uri_references_become_the_audio_source() -> None:
    buffer = io.BytesIO()
    sf.write(buffer, [0.0] * 64, 16000, format="WAV")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    request = speech_request(
        inputs={
            "text": "Hi",
            "references": [{"data": encoded, "media_type": "audio/wav"}],
        }
    )
    parsed = parse_request(request)
    assert parsed.audio_source.startswith("data:audio/wav;base64,")


class FakeTokenizer:
    def text_to_tokens(self, text: str, language_id: str | None = None) -> torch.Tensor:
        return torch.tensor([[5, 6, 7]], dtype=torch.int32)


class FakeVoiceEncoder:
    def embeds_from_wavs(self, wavs, sample_rate: int):
        import numpy as np

        return np.zeros((1, 256), dtype=np.float32)


class FakeS3Gen:
    def __init__(self) -> None:
        self.tokenizer = self

    def __call__(self, wavs, max_len: int):
        return torch.tensor([[1] * min(max_len, 4)], dtype=torch.int64), None

    def embed_ref(self, wav, sample_rate: int, device=None):
        return {
            "prompt_token": torch.zeros(1, 4, dtype=torch.long),
            "prompt_token_len": torch.tensor([4]),
            "prompt_feat": torch.zeros(1, 8, 80),
            "prompt_feat_len": None,
            "embedding": torch.zeros(1, 192),
        }


def preprocessor() -> ChatterboxPreprocessor:
    gen_dict = {
        "prompt_token": torch.zeros(1, 4, dtype=torch.long),
        "prompt_token_len": torch.tensor([4]),
        "prompt_feat": torch.zeros(1, 8, 80),
        "prompt_feat_len": None,
        "embedding": torch.zeros(1, 192),
    }
    return ChatterboxPreprocessor(
        tokenizer=FakeTokenizer(),
        voice_encoder=FakeVoiceEncoder(),
        s3gen=FakeS3Gen(),
        device=torch.device("cpu"),
        conds=(
            {
                "speaker_emb": torch.zeros(1, 256),
                "cond_prompt_speech_tokens": torch.zeros(1, 150, dtype=torch.long),
            },
            gen_dict,
        ),
    )


def test_a_request_without_a_reference_uses_the_packaged_voice() -> None:
    payload = StagePayload(request_id="r1", request=speech_request(), data={})
    state = load_state(preprocessor()(payload), ChatterboxState)
    assert state.text_token_ids == [5, 6, 7]
    assert state.speaker_emb.shape == (1, 256)
    assert state.cond_prompt_speech_tokens.shape == (1, 150)
    assert state.ref_prompt_token.shape == (1, 4)


def test_a_reference_clip_replaces_the_packaged_voice() -> None:
    buffer = io.BytesIO()
    sf.write(buffer, [0.0] * 1600, 16000, format="WAV")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    request = speech_request(
        inputs={
            "text": "Hi",
            "references": [{"data": encoded, "media_type": "audio/wav"}],
        }
    )
    payload = StagePayload(request_id="r2", request=request, data={})
    state = load_state(preprocessor()(payload), ChatterboxState)
    assert state.speaker_emb.shape == (1, 256)
    assert state.cond_prompt_speech_tokens.shape == (1, 4)


def test_the_consumed_request_drops_the_reference() -> None:
    buffer = io.BytesIO()
    sf.write(buffer, [0.0] * 1600, 16000, format="WAV")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    request = speech_request(
        inputs={
            "text": "Hi",
            "references": [{"data": encoded, "media_type": "audio/wav"}],
        }
    )
    payload = StagePayload(request_id="r3", request=request, data={})
    result = preprocessor()(payload)
    references = (
        result.request.inputs.get("references")
        if isinstance(result.request.inputs, dict)
        else None
    )
    assert references is None


def test_drop_invalid_tokens_matches_upstream_vocab_limit() -> None:
    tokens = [6561, 10, 7742, 6560, 6562, 3]
    assert drop_invalid_tokens(tokens) == [10, 6560]
    assert drop_invalid_tokens([6561, 7742, 6562]) == []


def test_http_ref_audio_mirrored_into_references_and_tts_params_is_accepted() -> None:
    uri = "data:audio/wav;base64,UklGRg=="
    request = speech_request(
        inputs={"text": "Hi", "references": [{"audio": uri, "text": "Hi"}]},
        tts_params={"ref_audio": uri},
    )
    parsed = parse_request(request)
    assert parsed.audio_source == uri


def test_benchmark_default_max_new_tokens_is_accepted() -> None:
    parsed = speech_request(params={"max_new_tokens": 2048})
    assert parse_request(parsed).max_new_tokens == 2048
