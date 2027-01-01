# SPDX-License-Identifier: Apache-2.0
"""Spoken replies, public HTTP and stage lifecycle contracts."""

import base64
import ipaddress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pytest
import soundfile
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from fastapi.testclient import TestClient
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.runtime_context import get_context

from sglang_omni.models.moss_speech.codec import MossSpeechCodec
from sglang_omni.models.moss_speech.config import MossSpeechPipelineConfig
from sglang_omni.models.moss_speech.engine_builder import MossSpeechEngineBuilder
from sglang_omni.models.moss_speech.hf_config import MAX_CONTEXT_TOKENS
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechState,
    RequestValidationError,
    build_sglang_moss_request,
    preprocess_request,
)
from sglang_omni.preprocessing.resource_connector import (
    MultiModalResourceConnector,
    global_http_connection,
    resource_connector_scope,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.moss_speech import (
    AUDIO_PAD,
    SPEECH_CONFIG,
    SpeechClient,
    TextTokenizer,
    audio_reference,
    make_codec,
)


def test_native_prompt_preserves_user_question_and_budget() -> None:
    """Questions must reach the model without an injected repetition instruction."""
    payload = StagePayload(
        "request",
        OmniRequest(
            inputs="What is the capital of France?",
            params={"seed": 19, "max_new_tokens": 32},
            metadata={
                "output_modalities": ["audio"],
                "audio_config": {"ref_audio": audio_reference()},
            },
        ),
        {},
    )
    prepared = preprocess_request(
        payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG
    )
    state = MossSpeechState.from_dict(prepared.data)
    assert bytes(state.text_token_ids[:-1]).decode() == (
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
        "<|im_start|>system\nYou are a helpful assistant. Respond with spoken outputs.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert state.text_token_ids[-1] == SPEECH_CONFIG.sosp_token_id
    native = build_sglang_moss_request(prepared, config=SPEECH_CONFIG)
    assert state.reference_tokens is not None
    assert native.effective_seed == 19 and native.max_new_tokens == 32
    assert native.prompt_rows[:, 0].tolist() == state.text_token_ids
    assert native.prompt_rows[:, 1].tolist() == [AUDIO_PAD] * state.prompt_token_count
    assert native.req.sampling_params.max_new_tokens == 32


@pytest.mark.parametrize(
    "reference_seconds,requested_tokens,expected_tokens",
    [(30, None, 3375), (10, 4096, 3625), (30, 3375, 3375), (30, 512, 512)],
)
def test_speech_budget_reserves_flow_space_for_reference(
    reference_seconds: int, requested_tokens: int | None, expected_tokens: int
) -> None:
    """Long replies could overflow the decoder's fixed noise buffer after generation."""
    reference = audio_reference(sample_count=reference_seconds * 24000)
    payload = StagePayload(
        "speech-budget",
        OmniRequest(
            inputs=[{"role": "user", "content": "Hello"}],
            params={"max_new_tokens": requested_tokens},
            metadata={
                "output_modalities": ["audio"],
                "audio_config": {"ref_audio": reference},
            },
        ),
        {},
    )
    prepared = preprocess_request(
        payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG
    )
    native = build_sglang_moss_request(prepared, config=SPEECH_CONFIG)
    assert native.max_new_tokens == expected_tokens
    assert native.req.sampling_params.max_new_tokens == expected_tokens
    native.req.output_ids.extend([7] * expected_tokens)
    native.req.update_finish_state()
    assert native.req.finished_reason.to_json()["type"] == "length"


def test_remaining_context_and_explicit_budget_boundary() -> None:
    payload = StagePayload(
        "boundary",
        OmniRequest(
            inputs="x",
            params={},
            metadata={"output_modalities": ["text"]},
        ),
        {},
    )
    prepared = preprocess_request(
        payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG
    )
    state = MossSpeechState.from_dict(prepared.data)
    assert state.max_new_tokens == MAX_CONTEXT_TOKENS - state.prompt_token_count
    overhead = state.prompt_token_count - 1
    payload.request.inputs = "x" * (MAX_CONTEXT_TOKENS - overhead - 1)
    prepared = preprocess_request(
        payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG
    )
    assert build_sglang_moss_request(prepared, config=SPEECH_CONFIG).max_new_tokens == 1
    payload.request.params["max_new_tokens"] = 2
    with pytest.raises(RequestValidationError, match="budget"):
        preprocess_request(payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG)
    payload.request.params.clear()
    payload.request.inputs += "x"
    with pytest.raises(RequestValidationError, match="budget"):
        preprocess_request(payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG)


@pytest.mark.parametrize(
    "options",
    [
        {"stream": True},
        {"min_p": 0.2},
        {"stop": ["stop"]},
        {"top_k": -2},
        {"temperature": float("nan")},
        {"seed": 2**64},
        {"stage_params": {"ar_engine": {}}},
    ],
)
def test_unsupported_sampling_fails_before_generation(
    options: dict[str, object]
) -> None:
    with pytest.raises(RequestValidationError):
        preprocess_request(
            StagePayload(
                "invalid",
                OmniRequest(
                    inputs="Hello",
                    params=options,
                ),
                {},
            ),
            TextTokenizer(),
            make_codec(),
            config=SPEECH_CONFIG,
        )


def speech_chat(reference: str | None, **overrides: object) -> dict[str, object]:
    return {
        "messages": [{"role": "user", "content": "Hello"}],
        "modalities": ["audio"],
        "audio": {"ref_audio": reference, "format": "wav"},
        "max_tokens": 3,
        "stream": False,
        **overrides,
    }


@pytest.mark.parametrize(
    "body",
    [
        {"audio": {"voice": "other", "ref_audio": audio_reference()}},
        {"audio": {"instructions": "whisper", "ref_audio": audio_reference()}},
        {"max_tokens": 1},
    ],
)
def test_http_rejects_unsupported_or_empty_audio_without_server_error(
    body: dict[str, object]
) -> None:
    with TestClient(
        create_app(SpeechClient(make_codec()), model_name="moss-speech")
    ) as http:
        response = http.post(
            "/v1/chat/completions", json=speech_chat(audio_reference(), **body)
        )
        assert response.status_code == 400, response.text


@pytest.mark.parametrize(
    "reference_audio",
    [None, "", "data:audio/wav;base64,YmFk", audio_reference(sample_count=1)],
)
def test_http_rejects_missing_or_invalid_reference_audio(
    reference_audio: str | None,
) -> None:
    codec = make_codec()
    with (
        TestClient(create_app(SpeechClient(codec), model_name="moss-speech")) as http,
        patch.object(codec, "decode", wraps=codec.decode) as decode,
    ):
        response = http.post("/v1/chat/completions", json=speech_chat(reference_audio))
        assert response.status_code == 400, response.text
        decode.assert_not_called()


def test_http_reference_audio_changes_per_request_without_restarting_codec() -> None:
    codec = make_codec()
    with TestClient(create_app(SpeechClient(codec), model_name="moss-speech")) as http:
        responses = [
            http.post("/v1/chat/completions", json=speech_chat(reference, seed=7))
            for reference in (
                audio_reference(220),
                audio_reference(880),
                audio_reference(220),
            )
        ]
        assert all(response.status_code == 200 for response in responses)
        audio = [
            response.json()["choices"][0]["message"]["audio"]["data"]
            for response in responses
        ]
        assert audio[0] == audio[2]
        assert audio[0] != audio[1]


@pytest.mark.accelerator
@pytest.mark.multi_gpu
def test_decoder_initialization_preserves_other_cuda_rng() -> None:
    """Loading the decoder reset the random stream on other visible GPUs."""
    require_cuda(min_devices=2)

    def build_decoder(**options: Path | torch.device) -> torch.nn.Module:
        torch.cuda.manual_seed_all(0)
        return torch.nn.Identity()

    with (
        torch.random.fork_rng(devices=range(torch.cuda.device_count())),
        patch(
            "sglang_omni.models.moss_speech.codec.get_class_from_dynamic_module",
            return_value=build_decoder,
        ),
    ):
        torch.cuda.manual_seed_all(123)
        other_state = torch.cuda.get_rng_state(1)
        MossSpeechCodec("codec", torch.device("cuda:0"), load_decoder=True)
        assert torch.equal(torch.cuda.get_rng_state(1), other_state)


def test_codec_preserves_usage_rng_and_releases_models() -> None:
    codec = make_codec()
    waveform, tokens = codec.encode_reference(audio_reference())
    state = MossSpeechState(
        reference_waveform=waveform,
        reference_tokens=tokens,
        audio_codes=[3, 4],
        prompt_token_count=12,
        completion_token_count=3,
        effective_seed=7,
        finish_reason="length",
    )
    payload = StagePayload("codec", OmniRequest(inputs="Hello"), state.to_dict())
    generator_state = torch.get_rng_state().clone()
    with (
        patch("torch.cuda.manual_seed_all") as seed_all,
        patch("torch.cuda.get_rng_state") as cuda_state,
    ):
        first, second = codec.decode(payload), codec.decode(payload)
        seed_all.assert_not_called()
        cuda_state.assert_not_called()
    assert first.data == second.data
    assert first.data["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
    }
    assert (
        first.data["sample_rate"] == 24000 and first.data["finish_reason"] == "length"
    )
    assert torch.equal(torch.get_rng_state(), generator_state)
    codec.close()
    assert codec.decoder is None and codec.encoder is None


@pytest.mark.parametrize("sample_rate", [16000, 24000, 44100, 48000])
@pytest.mark.parametrize("transport", ["path", "file-uri", "data-uri", "https"])
def test_conditioning_uses_independent_token_and_speaker_resampling(
    tmp_path: Path, sample_rate: int, transport: str
) -> None:
    """Token conditioning must resample the original audio directly to 16 kHz."""
    seconds = np.arange(sample_rate // 3) / sample_rate
    samples = 0.1 * np.sin(2 * np.pi * 7311 * seconds)
    path = tmp_path / "reference voice.wav"
    soundfile.write(path, samples, sample_rate, subtype="PCM_16")
    sources = {
        "path": str(path),
        "file-uri": path.as_uri(),
        "data-uri": "data:audio/wav;base64,"
        + base64.b64encode(path.read_bytes()).decode(),
        "https": "https://voice.example/reference.wav",
    }
    waveform, _ = torchaudio.load(path)
    expected_token_waveform = torchaudio.transforms.Resample(sample_rate, 16000)(
        waveform
    )
    expected_mel_waveform = torchaudio.transforms.Resample(sample_rate, 24000)(waveform)
    expected_speaker_waveform = torchaudio.transforms.Resample(24000, 16000)(
        expected_mel_waveform
    )
    codec = make_codec()
    codec.feature_extractor = Mock(wraps=codec.feature_extractor)
    codec.feature_extractor.hop_length = 160
    codec.feature_extractor.sampling_rate = 16000
    expected_mel = codec.decoder.feat_extractor(expected_mel_waveform)
    expected_speaker_mel = kaldi.fbank(
        expected_speaker_waveform,
        num_mel_bins=80,
        dither=0,
        sample_frequency=16000,
    )
    expected_speaker_mel -= expected_speaker_mel.mean(dim=0, keepdim=True)
    response = httpx.Response(
        200, content=path.read_bytes(), request=httpx.Request("GET", sources["https"])
    )
    connector = MultiModalResourceConnector(allowed_local_media_path=tmp_path)
    with (
        resource_connector_scope(connector),
        httpx.Client(transport=httpx.MockTransport(lambda request: response)) as client,
        patch.object(global_http_connection, "get_sync_client", return_value=client),
        patch(
            "sglang_omni.preprocessing.resource_connector.resolve_remote_addresses",
            return_value=(ipaddress.ip_address("8.8.8.8"),),
        ),
    ):
        conditioning = codec.voice_conditioning(
            *codec.encode_reference(sources[transport])
        )
    np.testing.assert_array_equal(
        codec.feature_extractor.call_args.args[0][0], expected_token_waveform[0].numpy()
    )
    expected_mel = expected_mel.transpose(1, 2)
    assert torch.equal(
        conditioning["prompt_feat"],
        expected_mel[:, : conditioning["prompt_feat"].shape[1]],
    )
    np.testing.assert_array_equal(
        codec.decoder.campplus_session.run.call_args.args[1]["speech"],
        expected_speaker_mel.unsqueeze(0).numpy(),
    )


@pytest.mark.parametrize(
    "reference,sample_rate,sample_count",
    [
        pytest.param(False, 0, 1600, id="invalid-rate"),
        pytest.param(False, 16001, 1600, id="token-filter"),
        pytest.param(False, 1, 3277, id="token-context"),
        pytest.param(True, 17260, 17260, id="reference-filter"),
        pytest.param(True, 1482, 1482, id="reference-token-filter"),
        pytest.param(True, 8000, 30 * 8000 + 1, id="reference-duration"),
    ],
)
def test_chat_rejects_unsafe_resampling_before_allocation(
    reference: bool, sample_rate: int, sample_count: int
) -> None:
    """Small uploads could allocate an oversized filter or waveform before validation."""
    source = audio_reference()
    if reference:
        body = speech_chat(source)
    else:
        content = [{"type": "audio_url", "audio_url": {"url": source}}]
        body = {
            "messages": [{"role": "user", "content": content}],
            "modalities": ["text"],
            "stream": False,
        }
    app = create_app(SpeechClient(make_codec()), model_name="moss-speech")
    with (
        patch(
            "sglang_omni.models.moss_speech.codec.decode_audio",
            return_value=(torch.zeros(sample_count), sample_rate),
        ),
        patch.object(
            torchaudio.transforms, "Resample", side_effect=AssertionError
        ) as resample,
        TestClient(app) as http,
    ):
        response = http.post("/v1/chat/completions", json=body)
    resample.assert_not_called()
    assert response.status_code == 400, response.text
    assert response.text.count("MOSS-Speech:") == 1


def test_speech_question_can_span_multiple_encoder_segments() -> None:
    question = audio_reference(sample_count=32 * 24000)
    assert len(make_codec().encode_audio(question)) == 400


@pytest.mark.parametrize("sample_count", [1, 31 * 24000])
def test_reference_duration_is_validated(tmp_path: Path, sample_count: int) -> None:
    path = tmp_path / "invalid-duration.wav"
    soundfile.write(path, np.zeros(sample_count), 24000)
    with pytest.raises(RequestValidationError):
        make_codec().encode_reference(str(path))


def test_nonfinite_reference_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.wav"
    soundfile.write(path, np.full(24000, np.nan), 24000, subtype="FLOAT")
    with pytest.raises(RequestValidationError, match="finite"):
        make_codec().encode_reference(str(path))


@pytest.mark.parametrize(
    "output_modality,terminal_stage",
    [("text", "text_decode"), ("audio", "audio_vocoder")],
)
def test_text_replies_do_not_wait_for_the_vocoder(
    output_modality: str, terminal_stage: str
) -> None:
    """Text replies queued behind the serial vocoder while it decoded speech."""
    config = MossSpeechPipelineConfig(model_path="unused")
    request = OmniRequest(inputs=[], metadata={"output_modalities": [output_modality]})
    route = import_string(config.stage_named("ar_engine").route_fn)
    assert route("reply", StagePayload("reply", request, {})) == [terminal_stage]
    assert import_string(config.terminal_stages_fn)(request) == [terminal_stage]
    assert terminal_stage in config.terminal_stages


def test_default_kv_pool_is_not_limited_to_one_context() -> None:
    """One context of KV for the whole engine queued requests on an idle pool."""
    engine = MossSpeechPipelineConfig(model_path="unused").stage_named("ar_engine")
    assert "max_total_tokens" not in engine.engine.overrides()


@pytest.mark.parametrize("prompt_tokens,budget", [(40959, 1), (39960, 1000)])
def test_full_context_survives_scheduler_admission(
    prompt_tokens: int, budget: int
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = SimpleNamespace(
        supports_prefix_sharing=lambda: False,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda: 0,
    )
    scheduler.model_config = SimpleNamespace(context_len=40960)
    scheduler.max_total_num_tokens = 40962
    scheduler.model_runner = Mock()
    scheduler.kv_shard_widening = scheduler.page_size = 1
    scheduler.max_new_tokens_limit = scheduler.sliding_window_size = (
        scheduler.draft_worker
    ) = scheduler.truncation_align_size = None
    scheduler.chunked_prefill_size = -1
    scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        size=40962, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False
    )
    MossSpeechEngineBuilder().post_scheduler_setup(scheduler, scheduler.model_runner)
    state = MossSpeechState(text_token_ids=[12] * prompt_tokens, max_new_tokens=budget)
    request = build_sglang_moss_request(
        StagePayload("window", OmniRequest(inputs="Hello"), state.to_dict()),
        config=SPEECH_CONFIG,
    )
    with get_context().override_server_args():
        assert scheduler.prepare_request_limits(request) is None
    assert (
        request.req.sampling_params.max_new_tokens == request.max_new_tokens == budget
    )
    assert scheduler.request_kv_capacity_error(request.req) is None


@pytest.mark.parametrize("dtype", ["bfloat16", "bf16"])
def test_engine_accepts_bf16_spellings(dtype: str) -> None:
    builder = MossSpeechEngineBuilder()
    builder.server_args_overrides = {"max_running_requests": 4}
    overrides = {"dtype": dtype}
    builder.adjust_overrides(overrides)
    assert overrides["dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="requires dtype"):
        builder.adjust_overrides({"dtype": "float16"})
