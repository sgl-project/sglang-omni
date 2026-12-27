# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import ipaddress
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from sglang_omni.client import audio as client_audio
from sglang_omni.client.client import build_params
from sglang_omni.config import CustomVoiceConfig
from sglang_omni.preprocessing import resource_connector
from sglang_omni.serve import speech_service
from sglang_omni.serve.protocol import (
    CreateSpeechBatchRequest,
    CreateSpeechRequest,
    SpeechStreamSessionConfig,
)
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.utils.json import JsonValue


class MockHTTPConnection:
    def __init__(self, handler) -> None:
        self.client = httpx.Client(transport=httpx.MockTransport(handler))

    def get_sync_client(self) -> httpx.Client:
        return self.client


def public_test_addresses(hostname: str) -> tuple[ipaddress.IPv4Address, ...]:
    del hostname
    return (ipaddress.ip_address("93.184.216.34"),)


def test_speech_service_rejects_non_string_input() -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": 123})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "input"


def test_speech_generation_uses_served_model_and_default_voice() -> None:
    service = SpeechRequestValidator(default_model="tts")
    prepared = service.parse_generation_request({"input": "hello"})
    generate_request = service.build_generate_request(prepared.request)

    assert prepared.request.model is None
    assert prepared.request.response_format == "wav"
    assert prepared.request.stream is False
    assert generate_request.stream is False
    assert prepared.request.voice == "default"
    assert generate_request.model == "tts"
    assert isinstance(generate_request.metadata["tts_params"], dict)
    assert generate_request.metadata["tts_params"]["voice"] == "default"


@pytest.mark.parametrize(
    ("options", "required", "supports"),
    [
        ({}, False, True),
        (
            {
                "requires_uploaded_voice_for_named_voice": False,
                "supports_uploaded_voice_references": True,
            },
            False,
            True,
        ),
        (
            {
                "requires_uploaded_voice_for_named_voice": True,
                "supports_uploaded_voice_references": False,
            },
            True,
            True,
        ),
    ],
)
def test_speech_uploaded_voice_options_preserve_behavior(
    options, required, supports
) -> None:
    store = Mock(spec=["get", "resolve_reference"])
    store.resolve_reference.return_value = None
    service = SpeechRequestValidator(default_model="tts", voice_store=store, **options)
    assert service.requires_uploaded_voice_for_named_voice is required
    assert service.supports_uploaded_voice_references is supports
    if required:
        with pytest.raises(SpeechAPIError) as exc:
            service.parse_request({"input": "hello", "voice": "missing"})
        assert exc.value.param == "voice"
    else:
        request = service.parse_request({"input": "hello", "voice": "missing"})
        assert request.voice == "missing"
    assert store.resolve_reference.call_count == int(supports)
    store.get.assert_not_called()


@pytest.mark.parametrize(
    ("voice", "requires_uploaded_voice"), [("default", False), ("ViViAn", True)]
)
def test_custom_voice_config_preserves_model_owned_defaults(
    voice, requires_uploaded_voice
) -> None:
    config = CustomVoiceConfig(speakers=("vivian", "ryan"), task_type="CustomVoice")
    store = Mock(spec=["get", "resolve_reference"])
    service = SpeechRequestValidator(
        default_model="tts",
        custom_voice_config=config,
        requires_uploaded_voice_for_named_voice=requires_uploaded_voice,
        voice_store=store,
    )
    prepared = service.parse_generation_request(
        {
            "input": "hello",
            "speaker": voice,
            "instructions": "Calm and clear.",
            "references": [],
        }
    )
    generated = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )
    params = generated.metadata["tts_params"]
    assert isinstance(params, dict)
    assert service.custom_voice_config is config
    assert service.requires_uploaded_voice_for_named_voice is False
    assert service.supports_uploaded_voice_references is False
    assert params["voice"] == voice
    assert params["instructions"] == "Calm and clear."
    assert "task_type" not in params and "language" not in params
    assert generated.prompt == "hello"
    assert prepared.reference_descriptors == []
    assert store.mock_calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("voice", "missing"),
        ("task_type", "Base"),
        ("ref_audio", "https://example.com/reference.wav"),
        ("ref_text", ""),
        ("x_vector_only_mode", False),
        ("references", [{"audio": "https://example.com/reference.wav"}]),
    ],
)
def test_custom_voice_config_rejects_invalid_inputs_before_io(
    monkeypatch, field, value
) -> None:
    config = CustomVoiceConfig(speakers=("speaker",), task_type="CustomVoice")
    store = Mock(spec=["get", "resolve_reference"])
    service = SpeechRequestValidator(
        default_model="tts", custom_voice_config=config, voice_store=store
    )
    load = Mock(side_effect=AssertionError("Reference I/O must not run"))
    monkeypatch.setattr(service.reference_connector, "load_resource", load)
    payload = {"input": "hello"}
    payload[field] = value
    with pytest.raises(SpeechAPIError) as exc:
        service.parse_generation_request(payload)
    assert exc.value.status_code == 400
    assert exc.value.param == field
    load.assert_not_called()
    assert store.mock_calls == []


SPEAKER_EMBEDDING = [0.01] * 1024
REFERENCE_DATA_URL = f"data:audio/wav;base64,{base64.b64encode(b'RIFF').decode()}"


EMBEDDING_PARAM = "references.0.speaker_embedding"


@pytest.mark.parametrize(
    ("fields", "speaker_embedding_size", "param"),
    [
        ({"references": [{"speaker_embedding": []}]}, 1024, EMBEDDING_PARAM),
        ({"references": [{"speaker_embedding": [0.01, "x"]}]}, 1024, EMBEDDING_PARAM),
        (
            {"references": [{"speaker_embedding": [True] * 1024}]},
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {"references": [{"speaker_embedding": SPEAKER_EMBEDDING[:-1]}]},
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {
                "references": [
                    {"speaker_embedding": [float("nan"), *SPEAKER_EMBEDDING[1:]]}
                ]
            },
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {"references": [{"speaker_embedding": [1e39, *SPEAKER_EMBEDDING[1:]]}]},
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {
                "references": [
                    {
                        "speaker_embedding": SPEAKER_EMBEDDING,
                        "audio": REFERENCE_DATA_URL,
                    }
                ]
            },
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {
                "references": [
                    {"speaker_embedding": SPEAKER_EMBEDDING},
                    {"audio": REFERENCE_DATA_URL},
                ]
            },
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {
                "references": [{"speaker_embedding": SPEAKER_EMBEDDING}],
                "ref_audio": REFERENCE_DATA_URL,
            },
            1024,
            EMBEDDING_PARAM,
        ),
        (
            {
                "references": [{"speaker_embedding": SPEAKER_EMBEDDING}],
                "x_vector_only_mode": False,
            },
            1024,
            "x_vector_only_mode",
        ),
        (
            {
                "references": [{"speaker_embedding": SPEAKER_EMBEDDING}],
                "task_type": "CustomVoice",
            },
            1024,
            "task_type",
        ),
        (
            {"references": [{"speaker_embedding": SPEAKER_EMBEDDING}]},
            None,
            EMBEDDING_PARAM,
        ),
    ],
)
def test_speaker_embedding_rejects_invalid_requests(
    fields: dict[str, object], speaker_embedding_size: int | None, param: str
) -> None:
    """NaN, Infinity or a value past float32 once reached the talker, which answered
    with babble to the length cap and a success status."""
    service = SpeechRequestValidator(
        default_model="tts", speaker_embedding_size=speaker_embedding_size
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_generation_request({"input": "hello", **fields})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == param


def test_batch_default_speaker_embedding_is_refused_before_any_item() -> None:
    service = SpeechRequestValidator(default_model="tts", speaker_embedding_size=1024)

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_batch_request(
            {
                "references": [{"speaker_embedding": SPEAKER_EMBEDDING[:-1]}],
                "items": [{"input": "first"}, {"input": "second"}],
            }
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == EMBEDDING_PARAM


def test_speaker_embedding_reference_lowers_into_the_prompt() -> None:
    service = SpeechRequestValidator(default_model="tts", speaker_embedding_size=1024)
    prepared = service.parse_generation_request(
        {"input": "hello", "references": [{"speaker_embedding": SPEAKER_EMBEDDING}]}
    )
    generated = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )

    assert generated.prompt == {
        "text": "hello",
        "references": [{"speaker_embedding": SPEAKER_EMBEDDING}],
    }


def test_speech_generation_accepts_seedtts_reference_payload_without_voice() -> None:
    service = SpeechRequestValidator(default_model="served-model")
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    prepared = service.parse_generation_request(
        {
            "model": "seedtts",
            "input": "hello",
            "ref_audio": f"data:audio/wav;base64,{ref_audio}",
            "ref_text": "reference transcript",
            "response_format": "wav",
            "stream": False,
        }
    )
    generate_request = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )

    assert generate_request.model == "seedtts"
    assert generate_request.stream is False
    assert isinstance(generate_request.metadata["tts_params"], dict)
    assert generate_request.metadata["tts_params"]["voice"] == "default"
    assert isinstance(generate_request.prompt, dict)
    assert generate_request.prompt["references"] == [
        {"data": ref_audio, "media_type": "audio/wav", "text": "reference transcript"}
    ]


def test_speech_service_rejects_reference_text_with_instructions_when_configured() -> (
    None
):
    service = SpeechRequestValidator(
        default_model="cosyvoice",
        required_speech_reference_count=1,
        speech_reference_text_excludes_instructions=True,
    )
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {
                "input": "hello",
                "ref_audio": f"data:audio/wav;base64,{ref_audio}",
                "ref_text": "reference transcript",
                "instructions": "speak warmly",
            }
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "instructions"
    assert "reference transcript" in exc_info.value.message


def test_speech_service_allows_reference_text_with_instructions_by_default() -> None:
    service = SpeechRequestValidator(default_model="tts")
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    request = service.parse_request(
        {
            "input": "hello",
            "ref_audio": f"data:audio/wav;base64,{ref_audio}",
            "ref_text": "reference transcript",
            "instructions": "speak warmly",
        }
    )

    assert request.ref_text == "reference transcript"
    assert request.instructions == "speak warmly"


@pytest.mark.parametrize(
    "request_fields",
    [
        {"stream": True, "response_format": "mp3"},
        {"stream_format": "sse", "response_format": "flac"},
    ],
)
def test_speech_service_rejects_unsupported_stream_formats(
    request_fields: dict[str, object],
) -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", **request_fields})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "response_format"
    assert exc_info.value.message == (
        "Streaming requires response_format='pcm' or 'wav'"
    )


@pytest.mark.parametrize("stream_format", ["audio", "sse"])
@pytest.mark.parametrize(
    ("response_format", "speed"), [(None, 0.25), ("wav", 2.0), ("pcm", 4.0)]
)
def test_http_stream_accepts_audio_formats_and_speed_without_file_encoder(
    stream_format: Literal["audio", "sse"],
    response_format: Literal["wav", "pcm"] | None,
    speed: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audio and SSE streaming accept WAV or PCM without optional file encoders."""
    service = SpeechRequestValidator(default_model="tts")
    monkeypatch.setattr(
        speech_service,
        "audio_encoding_unavailable_reason",
        Mock(return_value="File encoder is unavailable"),
    )
    payload: dict[str, object] = {
        "input": "hello",
        "stream_format": stream_format,
        "speed": speed,
    }
    if stream_format == "audio":
        payload["stream"] = True
    else:
        pass
    if response_format is not None:
        payload["response_format"] = response_format
    else:
        pass

    request = service.parse_request(payload)
    generated = service.build_generate_request(request)
    expected_format = response_format or "wav"

    assert request.stream is True
    assert request.response_format == expected_format
    assert request.speed == speed
    assert generated.stream is True
    tts_params = generated.metadata["tts_params"]
    assert isinstance(tts_params, dict)
    assert tts_params["response_format"] == expected_format


def test_speech_service_reports_missing_encoder_dependency_as_capability_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable_reason(response_format: str) -> str | None:
        if response_format == "mp3":
            return "mp3 encoder is unavailable"
        return None

    monkeypatch.setattr(
        speech_service,
        "audio_encoding_unavailable_reason",
        unavailable_reason,
    )
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "response_format": "mp3"})

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_type == "server_error"
    assert exc_info.value.param == "response_format"


def test_speech_service_accepts_pyav_compressed_encoder_without_pydub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def find_spec(name: str):
        if name == "av":
            return object()
        if name == "pydub":
            return None
        if name == "soundfile":
            return object()
        return object()

    monkeypatch.setattr(client_audio.importlib.util, "find_spec", find_spec)
    client_audio.audio_encoding_unavailable_reason.cache_clear()

    try:
        service = SpeechRequestValidator(default_model="tts")
        request = service.parse_request({"input": "hello", "response_format": "mp3"})
    finally:
        client_audio.audio_encoding_unavailable_reason.cache_clear()

    assert request.response_format == "mp3"


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"references": [{"vq_codes": [1, 2**64]}]}, "references.0.vq_codes"),
        (
            {"references": [{"vq_codes": [[0], [-(2**63) - 1]]}]},
            "references.0.vq_codes",
        ),
        ({"condition_buckets": {"pitch": str(2**64)}}, "condition_buckets.pitch"),
    ],
)
def test_speech_rejects_nested_integer_overflow(
    fields: dict[str, JsonValue], param: str
) -> None:
    """Out-of-range reference codes and buckets caused server errors when submitting speech requests."""
    service = SpeechRequestValidator(default_model="tts")
    with pytest.raises(SpeechAPIError) as single:
        service.parse_request({"input": "hello", **fields})
    with pytest.raises(SpeechAPIError) as batch:
        service.parse_batch_request({"items": [{"input": "hello"}], **fields})
    assert single.value.status_code == batch.value.status_code == 400
    assert single.value.param == batch.value.param == param


@pytest.mark.parametrize("seed", [True, 2**64])
def test_speech_service_rejects_invalid_seed(seed: int) -> None:
    """Oversized seeds failed during serialization instead of returning a client error."""
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "seed": seed})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "seed"


@pytest.mark.parametrize(
    ("payload", "expected_param"),
    [
        ({"input": "hello", "response_format": "gif"}, "response_format"),
        ({"input": "hello", "speed": 0.24}, "speed"),
        ({"input": "hello", "speed": 4.01}, "speed"),
        ({"input": "hello", "language": "Klingon"}, "language"),
        ({"input": "hello", "task_type": "Narration"}, "task_type"),
        ({"input": "hello", "max_new_tokens": 0}, "max_new_tokens"),
        ({"input": "hello", "token_count": 0}, "token_count"),
        ({"input": "hello", "duration_tokens": 0}, "duration_tokens"),
        ({"input": "hello", "max_new_tokens": 2**64}, "max_new_tokens"),
        ({"input": "hello", "inference_timesteps": 2**64}, "inference_timesteps"),
        ({"input": "hello", "min_len": 2**64}, "min_len"),
        ({"input": "hello", "streaming_prefix_len": 2**64}, "streaming_prefix_len"),
        ({"input": "hello", "top_k": -(2**63) - 1}, "top_k"),
    ],
)
def test_speech_service_rejects_invalid_boundary_values(
    payload: dict[str, object], expected_param: str
) -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == expected_param


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("token_count", "5"), ("duration_tokens", "5")],
)
def test_speech_service_rejects_invalid_duration_field_types(
    field_name: str, value: object
) -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", field_name: value})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == field_name


def test_speech_service_normalizes_tts_extension_fields_into_tts_params() -> None:
    service = SpeechRequestValidator(default_model="tts")
    request = CreateSpeechRequest.model_validate(
        {
            "input": "hello",
            "speaker": "alloy",
            "response_format": "WAV",
            "task_type": "voice-design",
            "language": "english",
            "instructions": "calm",
            "x_vector_only_mode": True,
            "initial_codec_chunk_frames": 8,
            "max_new_tokens": 128,
        }
    )

    gen_req = service.build_generate_request(request)
    tts_params = gen_req.metadata["tts_params"]

    assert isinstance(tts_params, dict)
    assert gen_req.model == "tts"
    assert tts_params["voice"] == "alloy"
    assert tts_params["response_format"] == "wav"
    assert tts_params["task_type"] == "VoiceDesign"
    assert tts_params["language"] == "English"
    assert tts_params["instructions"] == "calm"
    assert tts_params["x_vector_only_mode"] is True
    assert tts_params["initial_codec_chunk_frames"] == 8
    assert gen_req.extra_params == {"initial_codec_chunk_frames": 8}
    assert gen_req.sampling.max_new_tokens == 128


GENERATION_FIELD_VALUES: dict[str, int | float] = {
    "max_new_tokens": 1,
    "temperature": 0.8,
    "top_p": 0.8,
    "top_k": 30,
    "repetition_penalty": 1.1,
    "seed": 0,
}


def lowered_speech_params(payload: dict[str, object]) -> dict[str, object]:
    """The pipeline params a raw speech payload lowers to."""
    service = SpeechRequestValidator(default_model="tts")
    return build_params(
        service.build_generate_request(
            service.parse_raw_request({"input": "hello", **payload})
        )
    )


@pytest.mark.parametrize("field_name", sorted(GENERATION_FIELD_VALUES))
def test_null_generation_field_lowers_like_an_omitted_one(field_name: str) -> None:
    omitted = lowered_speech_params({})

    assert lowered_speech_params({field_name: None}) == omitted
    assert field_name not in omitted


@pytest.mark.parametrize(
    ("field_name", "value"), sorted(GENERATION_FIELD_VALUES.items())
)
def test_generation_field_given_a_value_reaches_the_params(
    field_name: str, value: int | float
) -> None:
    assert lowered_speech_params({field_name: value})[field_name] == value


SUPPORTED_SPEECH_FIELDS = frozenset(
    {"input", "voice", "response_format", "references", "temperature"}
)
REFUSED_SPEECH_FIELDS: dict[str, tuple[dict[str, object], str]] = {
    "unknown-null": ({"stage_sampling": None}, "stage_sampling"),
    "unknown-false": ({"infill": False}, "infill"),
    "unsupported-false": ({"x_vector_only_mode": False}, "x_vector_only_mode"),
    "unknown-reference-field": (
        {"references": [{"text": "hi", "vq_codes": [[1]], "speaker": 0}]},
        "references.0.speaker",
    ),
}


@pytest.mark.parametrize(
    ("fields", "path"), list(REFUSED_SPEECH_FIELDS.values()), ids=REFUSED_SPEECH_FIELDS
)
def test_supported_speech_fields_refuse_dropped_and_unsupported_fields(
    fields: dict[str, object], path: str
) -> None:
    service = SpeechRequestValidator(
        default_model="tts", supported_speech_fields=SUPPORTED_SPEECH_FIELDS
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_raw_request({"input": "hello", **fields})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == path
    assert path in exc_info.value.message


def test_speech_fields_without_a_supported_set_keep_ignoring_extras() -> None:
    service = SpeechRequestValidator(default_model="tts")

    request = service.parse_raw_request({"input": "hello", "infill": False})

    assert request.input == "hello"


def test_supported_speech_fields_treat_null_protocol_fields_as_unset() -> None:
    service = SpeechRequestValidator(
        default_model="tts", supported_speech_fields=SUPPORTED_SPEECH_FIELDS
    )

    request = service.parse_raw_request(
        {
            "input": "hello",
            "speaker": "default",
            "seed": None,
            "stage_params": None,
            "instructions": None,
            "references": [{"text": "hi", "vq_codes": [[1]]}],
        }
    )

    assert request.voice == "default"
    assert request.seed is None
    assert request.references is not None


def test_file_reference_requires_allowlist() -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "file:///tmp/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


@pytest.mark.parametrize(
    ("ref_audio", "expected_param"),
    [
        ("ftp://example.com/reference.wav", "ref_audio"),
        ("data:audio/wav;base64", "ref_audio"),
        ("data:audio/wav,AAAA", "ref_audio"),
        ("data:audio/wav;base64,not@@base64", "ref_audio"),
    ],
)
def test_reference_audio_rejects_unsupported_sources(
    ref_audio: str, expected_param: str
) -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "ref_audio": ref_audio})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == expected_param


def test_reference_audio_accepts_allowed_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["example.com"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "audio/wav"},
            content=b"RIFF",
        )
    )

    prepared = service.parse_generation_request(
        {
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "ref_audio": "https://example.com/reference.wav",
        }
    )
    gen_req = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )
    encoded = base64.b64encode(b"RIFF").decode("ascii")

    assert prepared.request.ref_audio == f"data:audio/wav;base64,{encoded}"
    assert gen_req.prompt == {
        "text": "hello",
        "references": [{"data": encoded, "media_type": "audio/wav"}],
    }


def test_reference_audio_accepts_public_https_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(default_model="tts")
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "audio/wav"},
            content=b"RIFF",
        )
    )

    request = service.parse_request(
        {"input": "hello", "ref_audio": "https://example.com/reference.wav"}
    )

    assert request.ref_audio == "data:audio/wav;base64,UklGRg=="


def test_reference_audio_accepts_local_path_by_default(tmp_path: Path) -> None:
    ref_audio = tmp_path / "reference.wav"
    ref_audio.write_bytes(b"RIFF")
    service = SpeechRequestValidator(default_model="tts")

    prepared = service.parse_generation_request(
        {
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "ref_audio": str(ref_audio),
            "ref_text": "reference text",
        }
    )
    gen_req = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )

    assert prepared.request.ref_audio == str(ref_audio.resolve())
    assert gen_req.prompt == {
        "text": "hello",
        "references": [
            {"audio_path": str(ref_audio.resolve()), "text": "reference text"}
        ],
    }


def test_reference_audio_accepts_relative_local_path_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref_audio = tmp_path / "relative" / "reference.wav"
    ref_audio.parent.mkdir()
    ref_audio.write_bytes(b"RIFF")
    monkeypatch.chdir(tmp_path)
    service = SpeechRequestValidator(default_model="tts")

    prepared = service.parse_generation_request(
        {
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "references": [
                {"audio_path": "relative/reference.wav", "text": "reference text"}
            ],
        }
    )
    gen_req = service.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )

    assert prepared.request.references is not None
    assert prepared.request.references[0].audio_path == str(ref_audio.resolve())
    assert gen_req.prompt == {
        "text": "hello",
        "references": [
            {"audio_path": str(ref_audio.resolve()), "text": "reference text"}
        ],
    }


def test_reference_audio_rejects_http_status_with_speech_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["example.com"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(404)
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://example.com/missing.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "BadRequestError"
    assert exc_info.value.code == 400
    assert exc_info.value.param == "ref_audio"
    assert "HTTP 404" in exc_info.value.message


def test_reference_audio_honors_allowed_media_domains() -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["allowed.example"],
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://blocked.example/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_reference_audio_rejects_private_remote_addresses() -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["127.0.0.1"],
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://127.0.0.1/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"
    assert "loopback" in exc_info.value.message


def test_reference_audio_revalidates_redirect_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["allowed.example"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(
            302,
            headers={"location": "https://blocked.example/reference.wav"},
        )
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://allowed.example/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_reference_audio_allows_configured_domain_suffix_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["huggingface.co", ".hf.co"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: (
            httpx.Response(
                302,
                headers={"location": "https://us.aws.cdn.hf.co/reference.wav"},
            )
            if request.url.host == "huggingface.co"
            else httpx.Response(
                200,
                content=b"RIFF",
                headers={"content-type": "audio/wav"},
            )
        )
    )

    request = service.parse_request(
        {"input": "hello", "ref_audio": "https://huggingface.co/reference.wav"}
    )

    assert request.ref_audio is not None
    assert request.ref_audio.startswith("data:audio/wav;base64,")


def test_reference_audio_revalidates_redirect_addresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def resolve_addresses(
        hostname: str,
    ) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, ...]:
        if hostname == "private.example":
            return (ipaddress.ip_address("10.0.0.1"),)
        return public_test_addresses(hostname)

    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["allowed.example", "private.example"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        resolve_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(
            302,
            headers={"location": "https://private.example/reference.wav"},
        )
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://allowed.example/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"
    assert "private" in exc_info.value.message


def test_reference_audio_rejects_oversized_https_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_media_domains=["example.com"],
    )
    monkeypatch.setattr(
        resource_connector,
        "resolve_remote_addresses",
        public_test_addresses,
    )
    service.reference_connector.connection = MockHTTPConnection(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "audio/wav"},
            content=b"RIFF",
        )
    )
    monkeypatch.setattr(speech_service, "MAX_REFERENCE_AUDIO_BYTES", 3)

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "https://example.com/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_reference_audio_rejects_oversized_data_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SpeechRequestValidator(default_model="tts")
    monkeypatch.setattr(speech_service, "MAX_REFERENCE_AUDIO_BYTES", 3)
    encoded = base64.b64encode(b"RIFF").decode("ascii")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": f"data:audio/wav;base64,{encoded}"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_speech_service_rejects_oversized_input() -> None:
    service = SpeechRequestValidator(default_model="tts", max_speech_input_chars=5)

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello world"})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "input"


def test_speech_service_keeps_default_input_limit() -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "x" * (speech_service.MAX_SPEECH_INPUT_CHARS + 1)}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "input"


@pytest.mark.parametrize("max_speech_input_chars", [0, True, 1.5])
def test_speech_service_rejects_invalid_input_limit(
    max_speech_input_chars: object,
) -> None:
    with pytest.raises(ValueError, match="positive integer or None"):
        SpeechRequestValidator(
            default_model="tts",
            max_speech_input_chars=max_speech_input_chars,
        )


def test_speech_service_can_defer_input_length_to_model_context() -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        max_speech_input_chars=None,
    )

    request = service.parse_request({"input": "x" * 5000})

    assert len(request.input) == 5000


def test_reference_list_accepts_raw_local_path(tmp_path: Path) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    service = SpeechRequestValidator(default_model="tts")

    request = service.parse_request(
        {
            "input": "hello",
            "references": [{"audio_path": str(audio_path)}],
        }
    )
    gen_req = service.build_generate_request(request, validate=False)

    assert gen_req.prompt == {
        "text": "hello",
        "references": [{"audio_path": str(audio_path.resolve())}],
    }


def test_reference_list_rejects_invalid_base64_data_url() -> None:
    service = SpeechRequestValidator(default_model="tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {
                "input": "hello",
                "references": [{"audio_path": "data:audio/wav;base64,not@@base64"}],
            }
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "references.audio_path"


@pytest.mark.parametrize("field_name", ["audio_path", "ref_audio", "audio"])
def test_reference_list_canonicalizes_audio_aliases(
    tmp_path: Path, field_name: str
) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    request = service.parse_request(
        {
            "input": "hello",
            "references": [{field_name: audio_path.as_uri(), "text": "reference"}],
        }
    )
    gen_req = service.build_generate_request(request, validate=False)

    assert gen_req.prompt == {
        "text": "hello",
        "references": [{"audio_path": str(audio_path.resolve()), "text": "reference"}],
    }


def test_reference_list_canonicalizes_data_url() -> None:
    service = SpeechRequestValidator(default_model="tts")
    encoded = base64.b64encode(b"RIFF").decode("ascii")

    request = service.parse_request(
        {
            "input": "hello",
            "references": [
                {
                    "audio": f"data:audio/wav;base64,{encoded}",
                    "text": "reference",
                }
            ],
        }
    )
    gen_req = service.build_generate_request(request, validate=False)

    assert gen_req.prompt == {
        "text": "hello",
        "references": [
            {"data": encoded, "media_type": "audio/wav", "text": "reference"}
        ],
    }


def test_allowed_local_media_path_must_be_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(
        ValueError, match="allowed local media path must be a directory"
    ):
        SpeechRequestValidator(default_model="tts", allowed_local_media_path=missing)


def test_file_reference_resolves_inside_allowlist(tmp_path: Path) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    request = service.parse_request(
        {"input": "hello", "ref_audio": audio_path.as_uri()}
    )
    gen_req = service.build_generate_request(request, validate=False)

    assert request.ref_audio == str(audio_path.resolve())
    assert gen_req.prompt == {
        "text": "hello",
        "references": [{"audio_path": str(audio_path.resolve())}],
    }

    prepared_again = service.prepare_request(request)
    assert prepared_again.ref_audio == str(audio_path.resolve())


def test_relative_file_reference_resolves_inside_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    monkeypatch.chdir(tmp_path)
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    request = service.parse_request({"input": "hello", "ref_audio": "reference.wav"})

    assert request.ref_audio == str(audio_path.resolve())


def test_file_reference_accepts_localhost_file_url(tmp_path: Path) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    request = service.parse_request(
        {"input": "hello", "ref_audio": f"file://localhost{audio_path}"}
    )

    assert request.ref_audio == str(audio_path.resolve())


def test_file_reference_rejects_remote_file_netloc(tmp_path: Path) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {"input": "hello", "ref_audio": "file://remotehost/reference.wav"}
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_file_reference_rejects_oversized_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    monkeypatch.setattr(speech_service, "MAX_REFERENCE_AUDIO_BYTES", 3)
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "ref_audio": audio_path.as_uri()})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_file_reference_rejects_missing_file_inside_allowlist(tmp_path: Path) -> None:
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )
    missing_path = tmp_path / "missing.wav"

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "ref_audio": missing_path.as_uri()})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_file_reference_rejects_directory_inside_allowlist(tmp_path: Path) -> None:
    audio_dir = tmp_path / "reference-dir"
    audio_dir.mkdir()
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=tmp_path,
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "ref_audio": audio_dir.as_uri()})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_reference_audio_rejects_outside_allowlist_bare_path(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"RIFF")
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=allowed,
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request({"input": "hello", "ref_audio": str(outside)})

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "ref_audio"


def test_reference_list_rejects_outside_allowlist_bare_path(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"RIFF")
    service = SpeechRequestValidator(
        default_model="tts",
        allowed_local_media_path=allowed,
    )

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_request(
            {
                "input": "hello",
                "references": [{"audio_path": str(outside)}],
            }
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "references.audio_path"


def test_output_sample_rate_stays_in_serving_layer() -> None:
    """Output resampling must not change the model's generation parameters."""
    service = SpeechRequestValidator(default_model="tts")
    request = service.parse_request({"input": "Hello.", "sample_rate": 16000})
    generate_request = service.build_generate_request(request)
    assert "sample_rate" not in generate_request.metadata["tts_params"]


@pytest.mark.parametrize(
    "request_type",
    [CreateSpeechRequest, CreateSpeechBatchRequest, SpeechStreamSessionConfig],
)
@pytest.mark.parametrize(
    ("supported_sample_rate", "unsupported_sample_rate"),
    [(7350, 7349), (192000, 192001)],
)
def test_output_sample_rate_limit(
    request_type: type[
        CreateSpeechRequest | CreateSpeechBatchRequest | SpeechStreamSessionConfig
    ],
    supported_sample_rate: int,
    unsupported_sample_rate: int,
) -> None:
    """Every request schema must reject rates outside the speech encoding range."""
    payload = {"input": "Hello.", "items": [{"input": "Hello."}]}
    request = request_type.model_validate(
        {**payload, "sample_rate": supported_sample_rate}
    )
    assert request.sample_rate == supported_sample_rate
    with pytest.raises(ValidationError) as error:
        request_type.model_validate({**payload, "sample_rate": unsupported_sample_rate})
    assert error.value.errors()[0]["loc"] == ("sample_rate",)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    ("response_format", "sample_rate"),
    [("opus", 8000), ("mp3", 12345), ("mp3", 96000)],
)
def test_speech_rejects_unsupported_encoder_sample_rates(
    batch: bool, response_format: str, sample_rate: int
) -> None:
    """Unsupported encoder rates must fail before model generation instead of changing the requested rate."""
    service = SpeechRequestValidator(default_model="tts")
    payload = {"response_format": response_format, "sample_rate": sample_rate}
    with pytest.raises(SpeechAPIError) as error:
        if batch:
            service.parse_batch_request({**payload, "items": [{"input": "Hello."}]})
        else:
            service.parse_request({**payload, "input": "Hello."})
    assert error.value.status_code == 400
    assert error.value.param == "sample_rate"
