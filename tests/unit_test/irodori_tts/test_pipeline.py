# SPDX-License-Identifier: Apache-2.0
"""CPU speech requests through the real client, stage factories and audio encoder."""

import base64
import errno
import io
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient

from sglang_omni.client.audio import encode_wav
from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, SamplingParams
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.irodori_tts import stages
from sglang_omni.models.irodori_tts.config import (
    GenerationStage,
    IrodoriTTSPipelineConfig,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils.imports import import_string
from sglang_omni.utils.json import JsonValue

SPEECH = "/v1/audio/speech"


def build_test_client(
    snapshot: Path,
    codec_directory: Path,
    tmp_path: Path,
    *,
    max_reference_seconds: float = 120.0,
) -> TestClient:
    pipeline = IrodoriTTSPipelineConfig(model_path=str(snapshot))
    stage = pipeline.stage_named("generation")
    assert isinstance(stage, GenerationStage)
    stage.factory.device = "cpu"
    stage.factory.codec_path = str(codec_directory)
    stage.factory.max_num_steps = 2
    stage.factory.max_reference_seconds = max_reference_seconds
    prepare = stages.preprocessing(str(snapshot)).fn
    generate = stages.generation(**resolve_stage_factory_args(stage, pipeline)).fn

    def submit(request_id: str, request: OmniRequest) -> dict[str, JsonValue | bytes]:
        return generate(prepare(StagePayload(request_id, request, {}))).data

    coordinator = Mock(submit=AsyncMock(side_effect=submit))
    return TestClient(
        create_app(
            Client(coordinator),
            speech_request_validator_cls=import_string(
                pipeline.speech_request_validator_factory
            ),
            max_speech_generation_steps=pipeline.max_speech_generation_steps,
            supported_speech_fields=pipeline.supported_speech_fields,
            allowed_local_media_path=str(tmp_path),
        )
    )


@pytest.fixture
def http(snapshot: Path, codec_directory: Path, tmp_path: Path) -> TestClient:
    return build_test_client(snapshot, codec_directory, tmp_path)


def synthesize(http: TestClient, **fields: JsonValue) -> bytes:
    request = {
        "input": "日本語😊",
        "seed": 0,
        "stage_params": {
            "generation": {"num_steps": 1, "seconds": 0.517, "trim_tail": False}
        },
        **fields,
    }
    response = http.post(SPEECH, json=request)
    assert response.status_code == 200, response.text
    assert response.headers["X-Sample-Rate"] == "48000"
    return response.content


def test_seeded_audio_formats_and_caption(http: TestClient) -> None:
    original = synthesize(http)
    with wave.open(io.BytesIO(original)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
        assert (wav.getframerate(), wav.getnframes()) == (48000, 24816)
        pcm = wav.readframes(wav.getnframes())
    assert synthesize(http, seed=1) != original
    assert synthesize(http, response_format="pcm") == pcm
    assert synthesize(http, instructions="声") != original
    assert len(synthesize(http, response_format="pcm", speed=2)) == len(pcm) // 2


def test_ordered_local_and_inline_references(http: TestClient, tmp_path: Path) -> None:
    """Append ref_audio after references and stop codec encoding once 15 frames are full."""
    local = tmp_path / "first clip.wav"
    local.write_bytes(encode_wav(np.full(3840, 0.5, dtype=np.float32), 24000))
    second = encode_wav(np.full(23040, -0.5, dtype=np.float32), 48000)
    inline = "data:audio/wav;base64," + base64.b64encode(second).decode()
    first = {"audio_path": str(local)}
    ordered = [first, {"audio": inline}]
    mixed = synthesize(http, references=[first], ref_audio=inline)
    assert mixed == synthesize(http, references=ordered)
    assert mixed != synthesize(http, references=ordered[::-1])
    assert mixed != synthesize(http, references=ordered, instructions="声")
    assert mixed != synthesize(http, ref_audio=inline)
    single = synthesize(http, ref_audio=str(local))
    assert single != mixed
    assert single != synthesize(http)
    assert single == synthesize(http, ref_audio=local.as_uri())
    extra_valid = {
        "data": base64.b64encode(
            encode_wav(np.full(3840, -0.25, dtype=np.float32), 48000)
        ).decode()
    }
    assert synthesize(http, references=[*ordered, extra_valid]) == mixed
    invalid = {"data": base64.b64encode(b"not audio").decode()}
    bad_response = http.post(
        SPEECH,
        json={
            "input": "日本語😊",
            "seed": 0,
            "references": [*ordered, invalid],
            "stage_params": {
                "generation": {"num_steps": 1, "seconds": 0.517, "trim_tail": False}
            },
        },
    )
    assert bad_response.status_code == 400
    response = http.post(SPEECH, json={"input": "日", "references": [invalid]})
    assert response.status_code == 400
    assert "Could not decode reference audio" in response.json()["error"]["message"]
    ((waveform, rate),) = stages.reference_waveforms(
        {"references": [{"audio_path": local.as_uri()}]}
    )
    assert (waveform.shape, rate) == ((1, 3840), 24000)


def test_meanflow_and_configured_step_admission(
    meanflow_snapshot: Path, codec_directory: Path, tmp_path: Path
) -> None:
    """The configured limit rejects individual requests before the coordinator runs."""
    client = build_test_client(meanflow_snapshot, codec_directory, tmp_path)
    submit = client.app.state.client.coordinator.submit
    excessive = {"generation": {"num_steps": 3}}
    rejected = client.post(SPEECH, json={"input": "日", "stage_params": excessive})
    assert rejected.status_code == 400
    assert rejected.json()["error"]["param"] == "stage_params.generation.num_steps"
    submit.assert_not_called()
    response = client.post(
        f"{SPEECH}/batch",
        json={
            "seed": 7,
            "instructions": "声",
            "response_format": "pcm",
            "stage_params": {
                "generation": {"num_steps": 2, "seconds": 0.5, "trim_tail": False}
            },
            "items": [
                {"input": "日"},
                {"input": "日", "stage_params": excessive},
                {
                    "input": "語",
                    "response_format": "wav",
                    "stage_params": {
                        "generation": {"seconds": 0.6, "trim_tail": False}
                    },
                },
            ],
        },
    )
    assert response.status_code == 200
    batch = response.json()
    assert (batch["total"], batch["succeeded"], batch["failed"]) == (3, 2, 1)
    first, error, last = batch["results"]
    assert first["format"] == "pcm"
    assert len(base64.b64decode(first["audio_data"])) == 48000
    assert error["error"]["code"] == 400
    assert error["error"]["param"] == "items.1.stage_params.generation.num_steps"
    assert last["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(last["audio_data"]))) as wav:
        assert (wav.getframerate(), wav.getnframes()) == (48000, 28800)
    assert submit.await_count == 2


def test_stage_request_errors_are_bad_requests(http: TestClient) -> None:
    short = encode_wav(np.zeros(2000, dtype=np.float32), 48000)
    for fields, reason in (
        ({"input": "[n]"}, "empty after normalization"),
        ({"input": "日" * 8}, "input exceeds the 8-token"),
        ({"instructions": "語" * 5}, "instructions exceed the 5-token"),
        ({"references": [{"data": base64.b64encode(short).decode()}]}, "speaker patch"),
    ):
        response = http.post(SPEECH, json={"input": "日", **fields})
        assert response.status_code == 400
        assert reason in response.json()["error"]["message"]


@pytest.mark.parametrize("failure", ["latents", "audio"])
def test_non_finite_synthesis_fails_before_serialization(
    http: TestClient, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    if failure == "latents":
        invalid = torch.full((1, 13, 4), torch.nan)
        monkeypatch.setattr(stages, "sample", Mock(return_value=invalid))
    else:
        monkeypatch.setattr(
            stages.SpeechCodec, "decode", Mock(return_value=torch.tensor([torch.inf]))
        )
    serialize = Mock(wraps=stages.audio_waveform_payload)
    monkeypatch.setattr(stages, "audio_waveform_payload", serialize)
    response = http.post(SPEECH, json={"input": "日", "seed": 0})
    assert response.status_code == 500
    assert f"non-finite {failure}" in response.json()["error"]["message"]
    serialize.assert_not_called()


@pytest.mark.usefixtures("codec_dependencies")
def test_python_seed_precedence_and_null_fields(snapshot: Path) -> None:
    prepare = stages.preprocessing(str(snapshot)).fn
    maximum = 2**64 - 1
    cases = [(0, 17, 0), (maximum, None, maximum), (None, 9, 9)]
    for seed, fallback, expected in cases:
        request = Client.build_omni_request(
            GenerateRequest(
                prompt="日本語",
                sampling=SamplingParams(seed=seed),
                metadata={"tts_params": {"seed": fallback, "instructions": None}},
            )
        )
        prepared = prepare(StagePayload("seed", request, {})).data
        assert prepared.seed == expected
        assert prepared.caption_token_ids == []
    request = OmniRequest(
        "日", params={"stage_params": None}, metadata={"tts_params": None}
    )
    assert prepare(StagePayload("null", request, {})).data.seed is None


@pytest.mark.usefixtures("codec_dependencies")
def test_python_request_errors(snapshot: Path) -> None:
    """Direct requests previously accepted seeds outside the unsigned range."""
    prepare = stages.preprocessing(str(snapshot)).fn
    for request, reason in (
        (OmniRequest(123), "expected text"),
        (OmniRequest({"text": None}), "text must be a string"),
        (OmniRequest("日", metadata={"tts_params": 1}), "tts_params must be a mapping"),
        (
            OmniRequest("日", metadata={"tts_params": {"instructions": 1}}),
            "instructions must be a string",
        ),
        (OmniRequest("日", params={"seed": True}), "seed must be an integer"),
        (OmniRequest("日", params={"seed": -1}), "unsigned 64-bit"),
        (
            OmniRequest("日", metadata={"tts_params": {"seed": 2**64}}),
            "unsigned 64-bit",
        ),
        (OmniRequest("日", params={"stage_params": 1}), "stage_params must be"),
        (
            OmniRequest("日", params={"stage_params": {"generation": {"unknown": 1}}}),
            "invalid stage_params",
        ),
    ):
        with pytest.raises(ValueError, match=reason) as failure:
            prepare(StagePayload("invalid", request, {}))
        assert generation_error_status_code(failure.value) == 400


@pytest.mark.parametrize(
    "references,reason",
    [
        ("invalid", "references must be a list"),
        ([1], "entry must be a mapping"),
        ([{}], "expected a resolved audio"),
        ([{"data": "!"}], "invalid base64 reference"),
        ([{"audio_path": "data:audio/wav;base64,"}], "Invalid base64 audio data URI"),
    ],
)
def test_invalid_reference_status(references: JsonValue, reason: str) -> None:
    """Malformed inline audio paths used to be classified as internal failures."""
    with pytest.raises(ValueError, match=reason) as failure:
        next(stages.reference_waveforms({"references": references}))
    assert generation_error_status_code(RuntimeError(str(failure.value))) == 400


def test_reference_audio_duration_limit_rejects_before_codec_encoding(
    snapshot: Path,
    codec_directory: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long low-rate WAVs and cumulative references fail with HTTP 400 before encoding."""
    client = build_test_client(
        snapshot, codec_directory, tmp_path, max_reference_seconds=0.5
    )
    long_wav = encode_wav(np.zeros(16000, dtype=np.float32), 8000)
    local_long = tmp_path / "long_8k.wav"
    local_long.write_bytes(long_wav)
    inline_long = {"data": base64.b64encode(long_wav).decode()}
    clip_03s = encode_wav(np.full(2400, 0.25, dtype=np.float32), 8000)
    inline_03s = {"data": base64.b64encode(clip_03s).decode()}

    resample_spy = Mock(side_effect=AssertionError("unexpected resample"))
    with monkeypatch.context() as scoped:
        scoped.setattr("sglang_omni.models.irodori_tts.codec.resample", resample_spy)
        for references in (
            [inline_long],
            [{"audio_path": str(local_long)}],
        ):
            response = client.post(
                SPEECH, json={"input": "日", "references": references}
            )
            assert response.status_code == 400
            assert "exceeds the 0.5s limit" in response.json()["error"]["message"]
    resample_spy.assert_not_called()

    cumulative = client.post(
        SPEECH, json={"input": "日", "references": [inline_03s, inline_03s]}
    )
    assert cumulative.status_code == 400
    assert "exceeds the 0.5s limit" in cumulative.json()["error"]["message"]


def test_direct_step_budget_rejects_before_reference_encoding(
    snapshot: Path,
    codec_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over-budget generation requests fail before reference or condition encoding."""
    preprocess = stages.preprocessing(str(snapshot))
    generate = stages.generation(
        str(snapshot),
        codec_path=str(codec_directory),
        device="cpu",
        min_seconds=0.5,
        max_seconds=5.0,
        max_num_steps=2,
        max_reference_seconds=120.0,
    )
    payload = StagePayload(
        request_id="direct-over-budget",
        request=OmniRequest(
            inputs={
                "text": "日",
                "references": [
                    {
                        "data": base64.b64encode(
                            encode_wav(np.ones(4800, dtype=np.float32), 48000)
                        ).decode()
                    }
                ],
            },
            params={"stage_params": {"generation": {"num_steps": 3}}},
        ),
        data={},
    )
    prepared = preprocess.fn(payload)
    encode_spy = Mock(side_effect=AssertionError("reference encode must not run"))
    monkeypatch.setattr(stages, "reference_waveforms", encode_spy)
    with pytest.raises(ValueError, match="num_steps"):
        generate.fn(prepared)
    encode_spy.assert_not_called()


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError("oom"),
        RuntimeError("decoder crashed"),
        soundfile.LibsndfileError(2, "system: "),
    ],
)
def test_reference_decode_preserves_internal_errors_as_server_faults(
    http: TestClient, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    monkeypatch.setattr(stages, "decode_audio_bytes", Mock(side_effect=exc))
    inline = {"data": base64.b64encode(b"wav").decode()}
    assert (
        http.post(SPEECH, json={"input": "日", "references": [inline]}).status_code
        == 500
    )


def test_local_reference_io_error_returns_http_500(
    http: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "clip.aac"
    clip.write_bytes(b"not-wav")
    monkeypatch.setattr(
        Path, "read_bytes", Mock(side_effect=OSError(errno.EIO, "disk read failed"))
    )
    response = http.post(
        SPEECH, json={"input": "日", "references": [{"audio_path": str(clip)}]}
    )
    assert response.status_code == 500


def test_exact_float32_math_restores_matmul_on_cudnn_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    precision = ["high"]
    cudnn = type(
        "C",
        (),
        {
            "allow_tf32": property(
                lambda _: True,
                lambda _, v: (
                    (_ for _ in ()).throw(RuntimeError("blocked")) if not v else None
                ),
            )
        },
    )()
    monkeypatch.setattr(
        stages.torch, "get_float32_matmul_precision", lambda: precision[0]
    )
    monkeypatch.setattr(
        stages.torch,
        "set_float32_matmul_precision",
        lambda v: precision.__setitem__(0, v),
    )
    monkeypatch.setattr(stages.torch.backends, "cudnn", cudnn)
    with (
        pytest.raises(RuntimeError, match="blocked"),
        stages.exact_float32_math(stages.torch.device("cuda")),
    ):
        pass
    assert precision[0] == "high"
