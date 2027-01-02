# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import logging
import struct
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sglang_omni.client import ClientError
from sglang_omni.client.audio import DEFAULT_SAMPLE_RATE, encode_wav
from sglang_omni.client.types import SpeechResult
from sglang_omni.config import CustomVoiceConfig
from sglang_omni.serve import create_app
from sglang_omni.serve.openai_api import create_speech_batch_with_disconnect_watch
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.serve.speech_voices import SpeakerSampleStore
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient

CONTEXT_LENGTH_ERROR = (
    "Requested token count exceeds the model's maximum context length"
)


class RecordingBatchSpeechClient:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request_id, speed, allow_format_fallback
        self.requests.append(request)
        return SpeechResult(
            audio_bytes=f"audio:{request.prompt}".encode(),
            mime_type=f"audio/{response_format}",
            format=response_format,
            finish_reason="length" if request.prompt == "third" else "stop",
        )


class BlockingBatchSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request, request_id, response_format, speed, allow_format_fallback
        self.started.set()
        await asyncio.Future()
        raise AssertionError("unreachable")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class FailingAbortBatchSpeechClient(BlockingBatchSpeechClient):
    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)
        raise RuntimeError("abort failed")


class DisconnectingBatchRequest:
    def __init__(self, client_impl: BlockingBatchSpeechClient) -> None:
        self.client_impl = client_impl

    async def is_disconnected(self) -> bool:
        return self.client_impl.started.is_set()


class MixedBatchSpeechClient:
    def __init__(self) -> None:
        self.requests: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request_id, speed, allow_format_fallback
        self.requests.append(request.prompt)
        if request.prompt == "slow":
            await asyncio.sleep(0.01)
        if request.prompt == "fail":
            raise ClientError("model failed")
        if request.prompt == "context":
            raise RuntimeError(CONTEXT_LENGTH_ERROR)
        return SpeechResult(
            audio_bytes=f"audio:{request.prompt}".encode(),
            mime_type=f"audio/{response_format}",
            format=response_format,
        )


def reference_pairs(
    request: CreateSpeechRequest,
) -> list[tuple[str | None, str | None]]:
    pairs = [
        (reference.audio_path, reference.text) for reference in request.references or []
    ]
    if request.ref_audio is not None or request.ref_text is not None:
        pairs.append((request.ref_audio, request.ref_text))
    else:
        pass
    return pairs


class CountingReferenceSpeechRequestValidator(SpeechRequestValidator):
    def __init__(self) -> None:
        super().__init__(default_model="tts")
        self.reference_loads: list[str] = []

    def load_media_reference_descriptor(
        self, value: str, *, param: str
    ) -> dict[str, str]:
        self.reference_loads.append(value)
        return {"data": "UklGRg==", "media_type": "audio/wav"}


def test_custom_voice_batch_validates_each_item_before_io(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("SPEAKER_SAMPLES_DIR", str(tmp_path))
    client_impl = RecordingBatchSpeechClient()
    app = create_app(
        client_impl,
        custom_voice_config=CustomVoiceConfig(
            speakers=("speaker",), task_type="CustomVoice"
        ),
    )
    load = Mock(side_effect=AssertionError("Invalid reference must not be read"))
    monkeypatch.setattr(
        app.state.speech_service.reference_connector, "load_resource", load
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/speech/batch",
            json={
                "voice": "speaker",
                "items": [
                    {"input": "valid"},
                    {"input": "bad voice", "voice": "missing"},
                    {"input": "bad task", "task_type": "Base"},
                    {
                        "input": "bad reference",
                        "ref_audio": "https://example.com/ref.wav",
                    },
                ],
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert (body["succeeded"], body["failed"]) == (1, 3)
    assert [
        item["error"]["param"] for item in body["results"] if item["status"] == "error"
    ] == ["items.1.voice", "items.2.task_type", "items.3.ref_audio"]
    assert [request.prompt for request in client_impl.requests] == ["valid"]
    load.assert_not_called()


def test_batch_speech_voxcpm_controls() -> None:
    """Batch speech dropped shared VoxCPM controls and treated True as one solver step."""
    client_impl = RecordingBatchSpeechClient()
    defaults = dict(
        cfg_value=1.3, inference_timesteps=4, min_len=2, streaming_prefix_len=3
    )
    overrides = dict(
        cfg_value=0, inference_timesteps=10, min_len=0, streaming_prefix_len=1
    )
    with TestClient(create_app(client_impl, model_name="voxcpm2")) as client:
        response = client.post(
            "/v1/audio/speech/batch",
            json={
                **defaults,
                "items": [
                    {"input": "first"},
                    {"input": "second", **overrides},
                    {"input": "invalid", "inference_timesteps": True},
                ],
            },
        )
    assert response.status_code == 200, response.text
    assert (
        response.json()["results"][2]["error"]["param"] == "items.2.inference_timesteps"
    )
    controls = {
        request.prompt: request.metadata["tts_params"]
        for request in client_impl.requests
    }
    assert controls.keys() == {"first", "second"}
    assert defaults.items() <= controls["first"].items()
    assert overrides.items() <= controls["second"].items()


def test_batch_speech_preserves_order_and_item_errors() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(client_impl, model_name="tts", tts_batch_max_items=5)
    )

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "response_format": "wav",
            "items": [
                {"input": "first"},
                {"input": "   "},
                {"input": "third", "response_format": "pcm"},
                {"input": 123},
                {"response_format": "wav"},
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 5
    assert body["succeeded"] == 2
    assert body["failed"] == 3
    assert [item["index"] for item in body["results"]] == [0, 1, 2, 3, 4]
    assert body["results"][0]["status"] == "success"
    assert body["results"][0]["finish_reason"] == "stop"
    assert "success" not in body["results"][0]
    assert body["results"][1]["status"] == "error"
    assert "success" not in body["results"][1]
    assert body["results"][1]["error"]["param"] == "items.1.input"
    assert body["results"][2]["media_type"] == "audio/pcm"
    assert body["results"][2]["finish_reason"] == "length"
    assert body["results"][3]["error"]["param"] == "items.3.input"
    assert body["results"][4]["error"]["param"] == "items.4.input"
    assert [request.prompt for request in client_impl.requests] == ["first", "third"]


BATCH_SUPPORTED_SPEECH_FIELDS = frozenset(
    {"input", "voice", "response_format", "references"}
)
MIXED_BATCH_ITEMS: list[dict[str, object]] = [
    {"input": "unknown", "infill": True},
    {"input": "unknown null", "stage_sampling": None},
    {
        "input": "reference speaker",
        "references": [{"text": "hi", "vq_codes": [[1]], "speaker": 1}],
    },
    {"input": "normal"},
]


def test_supported_speech_fields_fail_only_the_offending_batch_items() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(
            client_impl,
            model_name="tts",
            supported_speech_fields=BATCH_SUPPORTED_SPEECH_FIELDS,
        )
    )

    response = client.post("/v1/audio/speech/batch", json={"items": MIXED_BATCH_ITEMS})

    assert response.status_code == 200
    body = response.json()
    assert (body["succeeded"], body["failed"]) == (1, 3)
    assert [result["status"] for result in body["results"]] == [
        "error",
        "error",
        "error",
        "success",
    ]
    assert [result["error"]["param"] for result in body["results"][:3]] == [
        "items.0.infill",
        "items.1.stage_sampling",
        "items.2.references.0.speaker",
    ]
    assert [request.prompt for request in client_impl.requests] == ["normal"]


def test_batch_items_without_a_supported_set_keep_ignoring_extras() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post("/v1/audio/speech/batch", json={"items": MIXED_BATCH_ITEMS})

    assert response.status_code == 200
    assert response.json()["succeeded"] == len(MIXED_BATCH_ITEMS)


@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"input": "a single-request field"}, "input"),
        ({"seed": 0}, "seed"),
    ],
)
def test_supported_speech_fields_refuse_batch_envelope_fields(
    fields: dict[str, object], path: str
) -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(
            client_impl,
            model_name="tts",
            supported_speech_fields=BATCH_SUPPORTED_SPEECH_FIELDS,
        )
    )

    response = client.post(
        "/v1/audio/speech/batch", json={**fields, "items": [{"input": "normal"}]}
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == path
    assert client_impl.requests == []


def test_batch_speech_rejects_invalid_envelope_before_item_work() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(client_impl, model_name="tts", tts_batch_max_items=1)
    )

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [{"input": "one"}, {"input": "two"}],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "items"
    assert client_impl.requests == []


def test_batch_speech_rejects_unencodable_seed_before_item_work() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={"seed": 2**64, "items": [{"input": "one"}]},
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "seed"
    assert client_impl.requests == []


def test_batch_speech_isolates_unencodable_item_seed() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "items": [
                {"input": "one", "seed": 2**64},
                {"input": "two", "seed": 2**64 - 1},
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["failed"], body["succeeded"]) == (1, 1)
    assert body["results"][0]["error"]["param"] == "items.0.seed"
    assert [request.prompt for request in client_impl.requests] == ["two"]
    assert client_impl.requests[0].sampling.seed == 2**64 - 1


def test_batch_speech_applies_pipeline_reference_requirements() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(
            client_impl,
            model_name="audar-tts",
            required_speech_reference_count=1,
            speech_reference_text_required=True,
        )
    )

    response = client.post(
        "/v1/audio/speech/batch",
        json={"items": [{"input": "missing reference"}]},
    )

    assert response.status_code == 200
    assert response.json()["results"][0]["error"]["param"] == "items.0.ref_audio"
    assert client_impl.requests == []


def test_batch_speech_applies_reference_text_instruction_exclusion() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(
        create_app(
            client_impl,
            model_name="cosyvoice",
            required_speech_reference_count=1,
            speech_reference_text_excludes_instructions=True,
        )
    )
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "items": [
                {
                    "input": "hello",
                    "ref_audio": f"data:audio/wav;base64,{ref_audio}",
                    "ref_text": "reference transcript",
                    "instructions": "speak warmly",
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["results"][0]["error"]["param"] == ("items.0.instructions")
    assert client_impl.requests == []


def test_batch_speech_items_inherit_the_batch_defaults() -> None:
    """A null item voice takes the default voice, and the prompt fields set on the batch reach each item unless it sets its own; the batch once dropped prepend_silence and the condition fields."""
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "prepend_silence": False,
            "condition_buckets": {"loudness": 3},
            "condition_values": {"fmax": 6000.0},
            "items": [
                {"input": "one", "voice": None},
                {"input": "two", "condition_buckets": {"loudness": 5}},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["succeeded"] == 2
    assert [request.prompt for request in client_impl.requests] == ["one", "two"]
    first_params, second_params = (
        request.metadata["tts_params"] for request in client_impl.requests
    )
    assert first_params["voice"] == "default"
    assert first_params["prepend_silence"] is False
    assert first_params["condition_buckets"] == {"loudness": 3}
    assert first_params["condition_values"] == {"fmax": 6000.0}
    assert second_params["condition_buckets"] == {"loudness": 5}
    assert second_params["condition_values"] == {"fmax": 6000.0}


@pytest.mark.parametrize(
    "default_reference",
    [
        {"ref_audio": "data:audio/wav;base64,AAAA", "ref_text": "default words"},
        {
            "references": [
                {"audio_path": "data:audio/wav;base64,AAAA", "text": "default words"}
            ]
        },
    ],
    ids=["ref_audio", "references"],
)
@pytest.mark.parametrize(
    ("item_reference", "expected_text"),
    [
        ({"ref_audio": "data:audio/wav;base64,BBBB"}, None),
        (
            {"ref_audio": "data:audio/wav;base64,BBBB", "ref_text": "item words"},
            "item words",
        ),
        (
            {
                "references": [
                    {"audio_path": "data:audio/wav;base64,BBBB", "text": "item words"}
                ]
            },
            "item words",
        ),
    ],
    ids=["clip", "clip_and_text", "references"],
)
def test_batch_speech_item_reference_replaces_the_whole_default_reference(
    default_reference: dict[str, Any],
    item_reference: dict[str, Any],
    expected_text: str | None,
) -> None:
    """An item's clip was paired with the default clip's transcript, which the model then spoke before the item's text."""
    service = SpeechRequestValidator(default_model="tts")
    batch = service.parse_batch_request(
        {
            **default_reference,
            "items": [{"input": "one", **item_reference}, {"input": "two"}],
        }
    )

    replaced, inherited = (
        service.build_batch_item_request(batch, item, index=index)
        for index, item in enumerate(batch.items)
    )

    assert reference_pairs(replaced) == [("data:audio/wav;base64,BBBB", expected_text)]
    assert reference_pairs(inherited) == [
        ("data:audio/wav;base64,AAAA", "default words")
    ]


def test_batch_speech_items_share_a_default_transcript_without_a_clip() -> None:
    service = SpeechRequestValidator(default_model="tts")
    batch = service.parse_batch_request(
        {
            "ref_text": "the same words",
            "items": [{"input": "one", "ref_audio": "data:audio/wav;base64,BBBB"}],
        }
    )

    request = service.build_batch_item_request(batch, batch.items[0], index=0)

    assert reference_pairs(request) == [
        ("data:audio/wav;base64,BBBB", "the same words")
    ]


@pytest.mark.parametrize(
    ("defaults", "item", "expected"),
    [
        (
            {"ref_audio": "data:audio/wav;base64,AAAA", "ref_text": "default words"},
            {"references": []},
            ("data:audio/wav;base64,AAAA", "default words"),
        ),
        (
            {"references": [], "ref_text": "the same words"},
            {"ref_audio": "data:audio/wav;base64,BBBB"},
            ("data:audio/wav;base64,BBBB", "the same words"),
        ),
    ],
    ids=["item", "default"],
)
def test_batch_speech_empty_references_are_not_a_reference(
    defaults: dict[str, Any],
    item: dict[str, Any],
    expected: tuple[str, str],
) -> None:
    """Clients that serialize unset lists as [] must not lose the default clip or transcript."""
    service = SpeechRequestValidator(default_model="tts")
    batch = service.parse_batch_request(
        {**defaults, "items": [{"input": "one", **item}]}
    )

    request = service.build_batch_item_request(batch, batch.items[0], index=0)

    assert reference_pairs(request) == [expected]


def test_batch_speech_item_uploaded_voice_replaces_the_default_reference(
    tmp_path: Path,
) -> None:
    """An item that named an uploaded voice was spoken in the default clip's voice, with a success status."""
    store = SpeakerSampleStore(root_dir=tmp_path)
    store.upload(
        name="bob",
        consent="consent",
        audio_bytes=encode_wav(
            np.full(DEFAULT_SAMPLE_RATE, 0.1, dtype=np.float32), DEFAULT_SAMPLE_RATE
        ),
        filename="bob.wav",
        content_type="audio/wav",
        ref_text="bob words",
    )
    service = SpeechRequestValidator(default_model="tts", voice_store=store)
    batch = service.parse_batch_request(
        {
            "ref_audio": "data:audio/wav;base64,AAAA",
            "ref_text": "default words",
            "items": [
                {"input": "one", "voice": "bob"},
                {"input": "two", "voice": "default"},
                {"input": "three"},
            ],
        }
    )

    named, *inherited = (
        service.build_generate_request(
            service.build_batch_item_request(batch, item, index=index)
        ).metadata["tts_params"]
        for index, item in enumerate(batch.items)
    )

    assert named["uploaded_voice_name"] == "bob"
    assert named["ref_text"] == "bob words"
    for tts_params in inherited:
        assert "uploaded_voice_name" not in tts_params
        assert tts_params["ref_text"] == "default words"


@pytest.mark.parametrize("voice", ["alloy", "not a stored name"])
def test_batch_speech_unknown_voice_keeps_the_default_reference(
    tmp_path: Path, voice: str
) -> None:
    """Clients that always send a voice name must not lose the default clip on models that ignore unknown names."""
    service = SpeechRequestValidator(
        default_model="tts", voice_store=SpeakerSampleStore(root_dir=tmp_path)
    )
    batch = service.parse_batch_request(
        {
            "ref_audio": "data:audio/wav;base64,AAAA",
            "ref_text": "default words",
            "items": [{"input": "one", "voice": voice}],
        }
    )

    request = service.build_batch_item_request(batch, batch.items[0], index=0)

    assert reference_pairs(request) == [("data:audio/wav;base64,AAAA", "default words")]


def test_batch_speech_reports_an_unknown_voice_where_names_must_be_uploaded(
    tmp_path: Path,
) -> None:
    """The default clip hid a mistyped voice name: the item succeeded in the default voice."""
    service = SpeechRequestValidator(
        default_model="tts",
        requires_uploaded_voice_for_named_voice=True,
        voice_store=SpeakerSampleStore(root_dir=tmp_path),
    )
    batch = service.parse_batch_request(
        {
            "ref_audio": "data:audio/wav;base64,AAAA",
            "ref_text": "default words",
            "items": [{"input": "one", "voice": "bob"}],
        }
    )
    request = service.build_batch_item_request(batch, batch.items[0], index=0)

    with pytest.raises(SpeechAPIError, match="Unknown voice 'bob'"):
        service.build_generate_request(request)


def test_batch_speech_rejects_stringified_default_types() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "x_vector_only_mode": "true",
            "items": [{"input": "one"}],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "x_vector_only_mode"
    assert client_impl.requests == []


@pytest.mark.parametrize(
    ("field_name", "value"), [("token_count", 0), ("duration_tokens", 0)]
)
def test_batch_speech_rejects_non_positive_default_duration_fields(
    field_name: str, value: int
) -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            field_name: value,
            "items": [{"input": "one"}],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == field_name
    assert client_impl.requests == []


def test_batch_speech_rejects_stringified_item_integer_overrides() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [{"input": "one", "token_count": "5"}],
        },
    )

    assert response.status_code == 200
    item = response.json()["results"][0]
    assert item["status"] == "error"
    assert item["error"]["param"] == "items.0.token_count"
    assert client_impl.requests == []


@pytest.mark.parametrize(
    ("field_name", "value"), [("token_count", 0), ("duration_tokens", 0)]
)
def test_batch_speech_rejects_non_positive_item_duration_fields(
    field_name: str, value: int
) -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [{"input": "one", field_name: value}],
        },
    )

    assert response.status_code == 200
    item = response.json()["results"][0]
    assert item["status"] == "error"
    assert item["error"]["param"] == f"items.0.{field_name}"
    assert client_impl.requests == []


@pytest.mark.parametrize(
    ("stream_fields", "error_param"),
    [
        ({"stream": True}, "stream"),
        ({"stream_format": "sse"}, "stream_format"),
    ],
)
def test_batch_speech_rejects_streaming_items(
    stream_fields: dict[str, str | bool], error_param: str
) -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "response_format": "pcm",
            "items": [
                {"input": "one", **stream_fields},
                {"input": "two"},
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["succeeded"], body["failed"]) == (1, 1)
    item = body["results"][0]
    assert item["status"] == "error"
    assert item["error"]["param"] == f"items.0.{error_param}"
    assert item["error"]["message"] == (
        "stream is not supported for batch speech requests"
    )
    assert body["results"][1]["status"] == "success"
    assert [request.prompt for request in client_impl.requests] == ["two"]
    assert client_impl.requests[0].stream is False


def test_batch_speech_ignores_non_sse_item_stream_format() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={"items": [{"input": "one", "stream_format": "audio"}]},
    )

    assert response.status_code == 200
    assert response.json()["succeeded"] == 1
    assert [request.prompt for request in client_impl.requests] == ["one"]
    assert client_impl.requests[0].stream is False


def test_batch_speech_accepts_item_model_override() -> None:
    client_impl = RecordingBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [
                {"input": "first"},
                {
                    "input": "wrong model",
                    "model": "other-tts",
                    "unknown_field": "ignored",
                },
                {"input": "third"},
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["succeeded"] == 3
    assert body["failed"] == 0
    assert [request.prompt for request in client_impl.requests] == [
        "first",
        "wrong model",
        "third",
    ]
    assert client_impl.requests[1].model == "other-tts"


def test_batch_speech_isolates_runtime_failures_and_preserves_order() -> None:
    client_impl = MixedBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [{"input": "slow"}, {"input": "fail"}, {"input": "fast"}],
        },
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["index"] for item in results] == [0, 1, 2]
    assert [item["status"] for item in results] == ["success", "error", "success"]
    assert all("success" not in item for item in results)
    assert results[1]["error"]["type"] == "server_error"
    assert set(client_impl.requests) == {"slow", "fail", "fast"}


def test_batch_speech_maps_context_rejection_to_bad_request() -> None:
    client_impl = MixedBatchSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "model": "tts",
            "voice": "default",
            "items": [{"input": "context"}, {"input": "fast"}],
        },
    )

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["status"] == "error"
    assert result["error"] == {
        "message": CONTEXT_LENGTH_ERROR,
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }


def test_batch_speech_cancellation_aborts_started_items() -> None:
    async def run() -> None:
        service = SpeechRequestValidator(default_model="tts")
        batch = service.parse_batch_request(
            {"model": "tts", "voice": "default", "items": [{"input": "one"}]}
        )
        client_impl = BlockingBatchSpeechClient()

        task = asyncio.create_task(
            service.create_speech_batch(client_impl, batch, request_id="batch")
        )
        await client_impl.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert client_impl.aborted == ["batch-0"]

    asyncio.run(run())


def test_batch_speech_logs_abort_failures(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        service = SpeechRequestValidator(default_model="tts")
        batch = service.parse_batch_request(
            {"model": "tts", "voice": "default", "items": [{"input": "one"}]}
        )
        client_impl = FailingAbortBatchSpeechClient()

        with caplog.at_level(logging.WARNING):
            task = asyncio.create_task(
                service.create_speech_batch(client_impl, batch, request_id="batch")
            )
            await client_impl.started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert client_impl.aborted == ["batch-0"]
        assert "Failed to abort speech batch item request batch-0" in caplog.text

    asyncio.run(run())


def test_batch_speech_request_disconnect_aborts_started_items() -> None:
    async def run() -> None:
        service = SpeechRequestValidator(default_model="tts")
        batch = service.parse_batch_request(
            {"model": "tts", "voice": "default", "items": [{"input": "one"}]}
        )
        client_impl = BlockingBatchSpeechClient()
        request = DisconnectingBatchRequest(client_impl)

        with pytest.raises(asyncio.CancelledError):
            await create_speech_batch_with_disconnect_watch(
                request,
                client=client_impl,
                speech_service=service,
                batch=batch,
                request_id="batch",
            )

        assert client_impl.aborted == ["batch-0"]

    asyncio.run(run())


def test_batch_speech_reuses_shared_default_reference_loads() -> None:
    async def run() -> None:
        service = CountingReferenceSpeechRequestValidator()
        client_impl = RecordingBatchSpeechClient()
        batch = service.parse_batch_request(
            {
                "model": "tts",
                "voice": "default",
                "ref_audio": "data:audio/wav;base64,AAAA",
                "items": [
                    {"input": "first"},
                    {"input": "second", "speed": 1.1, "temperature": 0.7},
                    {"input": "override", "ref_audio": "data:audio/wav;base64,BBBB"},
                ],
            }
        )

        response = await service.create_speech_batch(
            client_impl,
            batch,
            request_id="batch",
        )

        assert response.succeeded == 3
        assert service.reference_loads == [
            "data:audio/wav;base64,AAAA",
            "data:audio/wav;base64,BBBB",
        ]
        assert client_impl.requests[1].metadata["tts_params"]["speed"] == 1.1
        assert client_impl.requests[1].sampling.temperature == 0.7

    asyncio.run(run())


def test_batch_speech_resamples_defaults_and_item_overrides() -> None:
    """A sample-rate override must affect only its own audio and result metadata."""
    output_sample_rate = 44100
    speech_client = FixedSpeechClient(np.zeros(24000, dtype=np.float32))
    client = TestClient(create_app(speech_client, model_name="tts"))
    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "sample_rate": 8000,
            "items": [
                {"input": "Hello."},
                {"input": "Hello.", "sample_rate": output_sample_rate},
                {"input": "Hello.", "sample_rate": 192001},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["succeeded"], body["failed"]) == (2, 1)
    for result, sample_rate in zip(
        body["results"][:2], (8000, output_sample_rate), strict=True
    ):
        audio_bytes = base64.b64decode(result["audio_data"])
        assert result["sample_rate"] == sample_rate
        assert struct.unpack("<I", audio_bytes[24:28]) == (sample_rate,)
        assert len(audio_bytes) == 44 + sample_rate * 2
    assert body["results"][2]["status"] == "error"
    assert len(speech_client.requests) == 2
