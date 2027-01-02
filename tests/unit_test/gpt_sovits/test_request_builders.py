# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS request boundary: parsing, preprocessing composition and the speech validator."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile
import torch

from sglang_omni.models.gpt_sovits.config import (
    ENCODED_REQUESTS,
    GPTSoVITSPipelineConfig,
)
from sglang_omni.models.gpt_sovits.encoders.reference import (
    ReferenceAudio,
    ReferenceEncoder,
    ReferenceFeatures,
)
from sglang_omni.models.gpt_sovits.frontend.text_frontend import (
    FrontendLanguage,
    FrontendResult,
    TextSegment,
)
from sglang_omni.models.gpt_sovits.payload_types import GPTSoVITSState, HandoffEvents
from sglang_omni.models.gpt_sovits.request_builders import (
    EncodedTexts,
    GPTSoVITSPreprocessor,
    build_server_warmup_request,
    parse_request,
)
from sglang_omni.models.gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    V5_FEATURE_FRAME_STRIDE,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.decoder import GENERATOR_FRAME_BUCKET
from sglang_omni.models.gpt_sovits.stages import PreprocessingScheduler
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.utils import audio
from sglang_omni.utils.imports import import_string

REFERENCE_SAMPLE_RATE = 24000
BERT_FEATURE_SIZE = 1024


def reference_data_uri(amplitude: float = 0.0) -> str:
    """A 3.5 s constant 24 kHz WAV as a base64 data URI, silent by default."""
    wav_file = io.BytesIO()
    soundfile.write(
        wav_file,
        np.full(int(3.5 * REFERENCE_SAMPLE_RATE), amplitude, dtype=np.float32),
        REFERENCE_SAMPLE_RATE,
        format="WAV",
    )
    return "data:audio/wav;base64," + base64.b64encode(wav_file.getvalue()).decode()


def speech_request(
    *,
    inputs: object = None,
    language: str | None = None,
    speed: float = 1.0,
    params: dict[str, object] | None = None,
) -> OmniRequest:
    """An OmniRequest shaped as /v1/audio/speech lowers one with a single reference."""
    speech_parameters: dict[str, object] = {"voice": "default", "speed": speed}
    if language is not None:
        speech_parameters["language"] = language
    else:
        pass
    return OmniRequest(
        inputs=(
            {
                "text": "你好, world.",
                "references": [
                    {"audio_path": "/references/speaker.wav", "text": "参考文本。"}
                ],
            }
            if inputs is None
            else inputs
        ),
        params={} if params is None else params,
        metadata={"task": "tts", "tts_params": speech_parameters},
    )


@pytest.mark.parametrize(
    "version,noise_scale,guidance_rate",
    [
        ("v2ProPlus", 0.5, None),
        ("v5dev", None, 1.3),
        ("v5turbo", None, 0.0),
    ],
)
def test_unset_fields_take_each_version_default(
    version: SoVITSVersion,
    noise_scale: float | None,
    guidance_rate: float | None,
) -> None:
    """The vocoder chooses the step count once its device and precision are known."""
    request = parse_request(speech_request(), version)
    assert (
        request.top_k,
        request.top_p,
        request.temperature,
        request.repetition_penalty,
        request.seed,
        request.max_new_tokens,
        request.speed,
        request.noise_scale,
        request.flow_steps,
        request.guidance_rate,
    ) == (15, 1.0, 1.0, 1.35, None, 90_000, 1.0, noise_scale, None, guidance_rate)


@pytest.mark.parametrize("budget", [0, 90_001])
def test_invalid_document_budgets_are_client_errors(budget: int) -> None:
    with pytest.raises(ValueError, match="max_new_tokens must be in") as error:
        parse_request(speech_request(params={"max_new_tokens": budget}), "v2ProPlus")
    assert "[1, 90000]" in str(error.value)
    assert generation_error_status_code(error.value) == 400


def test_caller_values_survive_even_when_falsy() -> None:
    """A set field is the caller's choice: zero temperature, seed, noise scale and guidance must not fall back to defaults."""
    request = parse_request(
        speech_request(
            params={
                "top_k": 1,
                "top_p": 0.8,
                "temperature": 0.0,
                "repetition_penalty": 1.0,
                "seed": 0,
                "max_new_tokens": 40,
                "stage_params": {"vocoder": {"noise_scale": 0.0}},
            }
        ),
        "v2ProPlus",
    )
    assert (
        request.top_k,
        request.top_p,
        request.temperature,
        request.repetition_penalty,
        request.seed,
        request.max_new_tokens,
        request.noise_scale,
    ) == (1, 0.8, 0.0, 1.0, 0, 40, 0.0)
    flow_request = parse_request(
        speech_request(
            params={"stage_params": {"vocoder": {"sample_steps": 1, "cfg_rate": 0}}}
        ),
        "v5dev",
    )
    assert (flow_request.flow_steps, flow_request.guidance_rate) == (1, 0.0)


def vocoder_parameters(values: dict[str, object]) -> dict[str, object]:
    return {"stage_params": {"vocoder": values}}


@pytest.mark.parametrize(
    "version,inputs,language,speed,params,message",
    [
        (
            "v2ProPlus",
            None,
            "Japanese",
            1.0,
            None,
            "language must be one of Auto, Chinese, English",
        ),
        (
            "v2ProPlus",
            "text without a reference",
            None,
            1.0,
            None,
            "exactly one reference",
        ),
        (
            "v2ProPlus",
            {
                "text": "你好",
                "references": [{"audio_path": "/a.wav", "text": "参考"}] * 2,
            },
            None,
            1.0,
            None,
            "exactly one reference",
        ),
        (
            "v5dev",
            {"text": "你好", "references": [{"audio_path": "/a.wav"}]},
            None,
            1.0,
            None,
            "transcript (ref_text) is required",
        ),
        (
            "v2ProPlus",
            {"text": "你好", "references": [{"text": "参考"}]},
            None,
            1.0,
            None,
            "has no audio",
        ),
        ("v2ProPlus", None, None, 1.0, {"top_k": "15"}, "top_k must be an integer"),
        (
            "v2ProPlus",
            None,
            None,
            1.0,
            {"temperature": float("nan")},
            "temperature must be a finite number",
        ),
        (
            "v5turbo",
            None,
            None,
            1.0,
            {"repetition_penalty": float("nan")},
            "repetition_penalty must be a finite number",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            {"temperature": 10**400},
            "temperature must be a finite number",
        ),
        (
            "v2ProPlus",
            None,
            None,
            float("nan"),
            None,
            "speed must be a finite number",
        ),
        (
            "v2ProPlus",
            None,
            None,
            1.0,
            vocoder_parameters({"noise_scale": -0.1}),
            "noise_scale must be >= 0",
        ),
        (
            "v2ProPlus",
            None,
            None,
            1.0,
            vocoder_parameters({"noise_scale": float("nan")}),
            "noise_scale must be a finite number",
        ),
        (
            "v2ProPlus",
            None,
            None,
            1.0,
            vocoder_parameters({"noise_scale": float("inf")}),
            "noise_scale must be a finite number",
        ),
        (
            "v2ProPlus",
            None,
            None,
            1.0,
            vocoder_parameters({"sample_steps": 8, "cfg_rate": 1.0}),
            "v2ProPlus checkpoints do not take stage_params.vocoder sample_steps, cfg_rate",
        ),
        (
            "v2",
            None,
            None,
            1.0,
            vocoder_parameters({"cfg_rate": 0.0}),
            "v2 checkpoints do not take stage_params.vocoder cfg_rate",
        ),
        (
            "v5turbo",
            None,
            None,
            1.0,
            vocoder_parameters({"noise_scale": 0.5}),
            "v5turbo checkpoints do not take stage_params.vocoder noise_scale",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            vocoder_parameters({"sample_steps": 0}),
            "sample_steps must be in [1, 128]",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            vocoder_parameters({"sample_steps": 129}),
            "sample_steps must be in [1, 128]",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            vocoder_parameters({"sample_steps": 8.0}),
            "sample_steps must be an integer",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            vocoder_parameters({"cfg_rate": -0.5}),
            "cfg_rate must be >= 0",
        ),
        (
            "v5turbo",
            None,
            None,
            1.0,
            vocoder_parameters({"cfg_rate": float("nan")}),
            "cfg_rate must be a finite number",
        ),
        (
            "v5dev",
            None,
            None,
            1.0,
            vocoder_parameters({"cfg_rate": "1.3"}),
            "cfg_rate must be a finite number",
        ),
    ],
)
def test_invalid_requests_are_client_errors(
    version: SoVITSVersion,
    inputs: object,
    language: str | None,
    speed: float,
    params: dict[str, object] | None,
    message: str,
) -> None:
    """Each invalid field is a 400 naming it; NaN and infinite numbers used to pass the range checks and return silence or 60 s of noise with HTTP 200."""
    with pytest.raises(ValueError, match="^GPT-SoVITS request:") as error:
        parse_request(
            speech_request(
                inputs=inputs, language=language, speed=speed, params=params
            ),
            version,
        )
    assert message in str(error.value)
    assert generation_error_status_code(error.value) == 400


class StubFrontend:
    """Two phones per character; rejects target text that is only punctuation, as the real frontend does, and records the mode of each text it processes."""

    def __init__(self) -> None:
        self.processed_languages: list[FrontendLanguage] = []

    def prepare_prompt_text(self, text: str) -> str:
        return text

    def process_batch(
        self, texts: list[str], language: FrontendLanguage
    ) -> list[FrontendResult]:
        return [self.process(text, language) for text in texts]

    def prepare_target_text(self, text: str, language: FrontendLanguage) -> str:
        if not any(character.isalnum() for character in text):
            raise ValueError("Text has nothing to speak")
        else:
            return text

    def process(self, text: str, language: FrontendLanguage) -> FrontendResult:
        self.processed_languages.append(language)
        phone_ids = [ord(character) % 300 for character in text for _ in range(2)]
        segment = TextSegment(
            language="zh",
            phone_ids=phone_ids,
            word_to_phone_counts=[2] * len(text),
            normalized_text=text,
        )
        return FrontendResult(
            segments=[segment], phone_ids=phone_ids, normalized_text=text
        )


class StubBertEncoder:
    def phone_features(self, segments: list[TextSegment]) -> torch.Tensor:
        return torch.zeros(
            BERT_FEATURE_SIZE, sum(len(segment.phone_ids) for segment in segments)
        )


class RecordingReferenceEncoder:
    def __init__(self) -> None:
        self.sample_rates: list[int] = []
        self.batch_sizes: list[int] = []
        self.hubert_graphs = {(ENCODED_REQUESTS, 512): Mock()}
        self.reference_mel = torch.ones(1, 100, 8)

    def encode_batch(
        self, clips: list[tuple[torch.Tensor, int]]
    ) -> list[ReferenceFeatures]:
        self.batch_sizes.append(len(clips))
        return [
            replace(self.encode(*clip), prompt_semantic_ids=(clip[0][:1] * 100).round())
            for clip in clips
        ]

    def encode(self, waveform: torch.Tensor, sample_rate: int) -> ReferenceFeatures:
        self.sample_rates.append(sample_rate)
        return ReferenceFeatures(
            prompt_semantic_ids=torch.arange(5),
            reference_spectrogram=torch.zeros(1, 1025, 8),
            speaker_embedding=torch.zeros(1, 20480),
            reference_mel=self.reference_mel,
        )


def test_only_hubert_gets_ten_milliseconds_of_reference_padding() -> None:
    hubert = Mock(dtype=torch.float32)
    hubert.feature_projection.return_value = torch.zeros(1, 150, 768)
    hubert.encoder.return_value.last_hidden_state = torch.zeros(1, 150, 768)
    codec = Mock()
    codec.extract_latent.return_value = torch.zeros(1, 1, 75, dtype=torch.int64)
    encoder = ReferenceEncoder(
        hubert=hubert,
        semantic_codec=codec,
        sovits_config=Mock(
            sampling_rate=32000, filter_length=1024, hop_length=320, win_length=1024
        ),
        speaker_encoder=None,
        device=torch.device("cpu"),
    )
    reference = torch.linspace(-0.5, 0.5, 3 * 16000)
    features = encoder.encode(reference, 16000)
    expected = torch.cat([reference, torch.zeros(160)]).unsqueeze(0)
    torch.testing.assert_close(hubert.feature_extractor.call_args.args[0], expected)
    assert features.reference_spectrogram.shape[-1] == 300


def test_preprocessing_puts_transcript_phones_first_and_releases_the_clip() -> None:
    """The vocoder decodes only the text's phones, found after prompt_phone_count; the consumed clip leaves the request."""
    reference_encoder = RecordingReferenceEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=StubBertEncoder(),
        reference_encoder=reference_encoder,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    data_uri = reference_data_uri()
    request = speech_request(
        inputs={
            "text": "你好世界",
            "references": [
                {
                    "data": data_uri.partition(",")[2],
                    "media_type": "audio/wav",
                    "text": "参考",
                }
            ],
        },
        params={"stage_params": {"vocoder": {"noise_scale": 0.3}}},
    )
    request.metadata["tts_params"]["ref_audio"] = data_uri

    result = preprocessor(StagePayload(request_id="r", request=request, data=None))

    state = result.data
    assert isinstance(state, GPTSoVITSState)
    assert state.prompt_phone_count == 4
    assert (
        state.sentences[0].phone_ids[4:].tolist()
        == StubFrontend().process("你好世界", "zh").phone_ids
    )
    assert tuple(state.sentences[0].bert_features.shape) == (BERT_FEATURE_SIZE, 12)
    assert state.noise_scale == 0.3
    assert reference_encoder.sample_rates == [REFERENCE_SAMPLE_RATE]
    assert result.request.inputs is None
    assert "ref_audio" not in result.request.metadata["tts_params"]
    assert result.request.params == request.params


@pytest.mark.parametrize(
    "language,text_language",
    [(None, "zh"), ("Auto", "zh"), ("Chinese", "zh"), ("English", "en")],
)
def test_the_transcript_is_read_in_chinese_mode_and_the_text_in_the_named_one(
    language: str | None, text_language: FrontendLanguage
) -> None:
    """The transcript is always read in Chinese mode, which keeps English spans English; a request without a language, or with Auto, reads its text that way too."""
    frontend = StubFrontend()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=frontend,
        bert_encoder=StubBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    request = speech_request(
        inputs={
            "text": "延迟200毫秒, about 0.2 s.",
            "references": [
                {
                    "data": reference_data_uri().partition(",")[2],
                    "media_type": "audio/wav",
                    "text": "参考",
                }
            ],
        },
        language=language,
    )

    preprocessor(StagePayload(request_id="r", request=request, data=None))

    assert frontend.processed_languages == ["zh", text_language]


@pytest.mark.parametrize("steps", [None, 16, 32])
def test_v5_preprocessing_carries_the_reference_mel_and_flow_settings(
    steps: int | None,
) -> None:
    """V5 decodes from the reference mel the encoder took and the request's step count and guidance, with no prior noise scale."""
    reference_encoder = RecordingReferenceEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=StubBertEncoder(),
        reference_encoder=reference_encoder,
        sovits_version="v5dev",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    request = speech_request(
        inputs={
            "text": "你好世界",
            "references": [
                {
                    "data": reference_data_uri().partition(",")[2],
                    "media_type": "audio/wav",
                    "text": "参考",
                }
            ],
        },
        params={} if steps is None else vocoder_parameters({"sample_steps": steps}),
    )

    state = preprocessor(StagePayload(request_id="r", request=request, data=None)).data

    assert isinstance(state, GPTSoVITSState)
    assert torch.equal(state.reference_mel, reference_encoder.reference_mel)
    assert (state.flow_steps, state.guidance_rate, state.noise_scale) == (
        steps,
        1.3,
        None,
    )


class PhoneIdBertEncoder:
    """Each phone's feature column holds that phone's id, so a column shows which phone it belongs to."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def phone_features(self, segments: list[TextSegment]) -> torch.Tensor:
        self.batch_sizes.append(len(segments))
        phone_ids = [phone_id for segment in segments for phone_id in segment.phone_ids]
        return (
            torch.tensor(phone_ids, dtype=torch.float32)
            .expand(BERT_FEATURE_SIZE, -1)
            .clone()
        )


def voice_request(text: str, amplitude: float, transcript: str = "参考") -> OmniRequest:
    return speech_request(
        inputs={
            "text": text,
            "references": [
                {
                    "data": reference_data_uri(amplitude).partition(",")[2],
                    "media_type": "audio/wav",
                    "text": transcript,
                }
            ],
        }
    )


@pytest.mark.parametrize(
    "reference_cache,expected_clip_encodes,expected_frontend_runs",
    [(True, 2, 4), (False, 3, 6)],
)
def test_a_repeated_voice_reuses_its_features(
    reference_cache: bool, expected_clip_encodes: int, expected_frontend_runs: int
) -> None:
    """A repeated transcript and clip are encoded once and give the features a fresh encode gives; new clip bytes are encoded again, and a request that changes its tensors in place leaves later requests alone."""
    frontend = StubFrontend()
    reference_encoder = RecordingReferenceEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=frontend,
        bert_encoder=PhoneIdBertEncoder(),
        reference_encoder=reference_encoder,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=reference_cache,
    )
    states: list[GPTSoVITSState] = []
    for request_index, (text, amplitude) in enumerate(
        [("你好", 0.0), ("世界", 0.0), ("你好", 0.5)]
    ):
        state = preprocessor(
            StagePayload(
                request_id=str(request_index),
                request=voice_request(text, amplitude),
                data=None,
            )
        ).data
        assert isinstance(state, GPTSoVITSState)
        states.append(state)
        state.reference_spectrogram.add_(1.0)
        state.sentences[0].bert_features.add_(1.0)

    for state in states:
        assert torch.equal(
            state.sentences[0].bert_features[0] - 1.0,
            state.sentences[0].phone_ids.float(),
        )
        assert torch.equal(
            state.reference_spectrogram, torch.ones_like(state.reference_spectrogram)
        )
    assert torch.equal(
        states[0].sentences[0].phone_ids[:4], states[1].sentences[0].phone_ids[:4]
    )
    assert len(reference_encoder.sample_rates) == expected_clip_encodes
    assert len(frontend.processed_languages) == expected_frontend_runs
    keys = [state.vocoder_reference_key for state in states]
    if reference_cache:
        assert keys[0] is not None and keys[0] == keys[1] != keys[2]
    else:
        assert keys == [None, None, None]


def test_vocoder_reference_key_tracks_transcript_and_audio_eviction() -> None:
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=StubBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v5dev",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    assert preprocessor.reference_cache is not None
    keys = []
    for index, transcript in enumerate(("参考", "改词", "参考")):
        if index == 2:
            preprocessor.reference_cache.cache.clear()
        else:
            pass
        state = preprocessor(
            StagePayload(
                request_id=str(index),
                request=voice_request("你好", 0.5, transcript),
                data=None,
            )
        ).data
        keys.append(state.vocoder_reference_key)
    assert None not in keys and len(set(keys)) == 3


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="The frontend uses a dedicated NVIDIA CUDA stream",
)
def test_frontend_waits_on_host_only_without_a_colocated_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=StubBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v5dev",
        device=torch.device("cuda"),
        reference_cache=False,
    )
    assert preprocessor.stream is not None
    caller = torch.cuda.current_stream()
    ready = torch.cuda.Event()
    prepare = preprocessor.prepare

    def record_completion(payload: StagePayload) -> StagePayload:
        assert torch.cuda.current_stream() == preprocessor.stream != caller
        result = prepare(payload)
        ready.record()
        return result

    monkeypatch.setattr(preprocessor, "prepare", record_completion)
    result = preprocessor(
        StagePayload(request_id="r", request=voice_request("你好", 0.5), data=None)
    )
    assert ready.query() and torch.cuda.current_stream() == caller
    assert result.data.sentences[0].phone_ids.is_cuda

    scheduler = PreprocessingScheduler(preprocessor)
    payload = StagePayload(
        request_id="wav", request=voice_request("你好", 0.5), data=None
    )
    synchronize = Mock(wraps=preprocessor.stream.synchronize)
    monkeypatch.setattr(preprocessor.stream, "synchronize", synchronize)
    scheduler.run_single(
        IncomingMessage("wav", "new_request", payload),
        Mock(spec=asyncio.AbstractEventLoop),
    )
    local = scheduler.outbox.get_nowait().data
    synchronize.assert_not_called()
    assert local.data.stream_event is not None
    local.data.stream_event.wait(caller)
    torch.testing.assert_close(
        local.data.sentences[0].phone_ids, result.data.sentences[0].phone_ids
    )


def test_frontend_drops_a_cancelled_request_before_and_during_its_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request cancelled in the queue must not run the frontend, and one cancelled while it fails must not report the error."""
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    preprocessor = Mock(spec=GPTSoVITSPreprocessor, stream=object())
    scheduler = PreprocessingScheduler(preprocessor)
    payload = StagePayload(
        request_id="request", request=voice_request("你好", 0.5), data=None
    )
    loop = Mock(spec=asyncio.AbstractEventLoop)

    def failing_work(cancelled_request_id: str | None) -> Iterator[StagePayload]:
        if cancelled_request_id is not None:
            scheduler.abort(cancelled_request_id)
        else:
            pass
        raise RuntimeError("reference decode failed")
        yield payload

    scheduler.abort("queued")
    scheduler.run_single(IncomingMessage("queued", "new_request", payload), loop)
    preprocessor.prepare_batches.assert_not_called()
    assert scheduler.outbox.empty() and not scheduler.is_aborted("queued")

    preprocessor.prepare_batches.return_value = failing_work("running")
    scheduler.run_single(IncomingMessage("running", "new_request", payload), loop)
    assert scheduler.outbox.empty() and not scheduler.is_aborted("running")

    preprocessor.prepare_batches.return_value = failing_work(None)
    with pytest.raises(RuntimeError, match="reference decode failed"):
        scheduler.run_single(IncomingMessage("live", "new_request", payload), loop)


def test_one_failing_request_leaves_the_others_encoded_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    preprocessor = Mock(spec=GPTSoVITSPreprocessor, stream=object())
    scheduler = PreprocessingScheduler(preprocessor)
    scheduler.handoff_events = Mock(spec=HandoffEvents)
    encoded = [Mock(spec=EncodedTexts), None, Mock(spec=EncodedTexts)]
    preprocessor.encode_waiting.return_value = encoded
    state = Mock(spec=GPTSoVITSState, stream=None)
    preprocessor.prepare_batches.side_effect = [
        iter([StagePayload(request_id="0", request=None, data=state)]),
        ValueError("bad clip"),
        iter([StagePayload(request_id="3", request=None, data=state)]),
    ]
    for index in range(4):
        request = voice_request("你好", 0.5)
        payload = StagePayload(request_id=str(index), request=request, data=None)
        scheduler.enqueue(IncomingMessage(str(index), "new_request", payload))
    scheduler.abort("2")
    batch = scheduler.collect_batch(scheduler.next_message())
    scheduler.run_batch(batch, Mock(spec=asyncio.AbstractEventLoop))
    waiting = preprocessor.encode_waiting.call_args.args[0]
    assert [payload.request_id for payload in waiting] == ["0", "1", "3"]
    used = [call.kwargs["encoded"] for call in preprocessor.prepare_batches.mock_calls]
    assert used == encoded
    outputs = [scheduler.outbox.get_nowait() for _ in range(3)]
    assert [(output.request_id, output.type) for output in outputs] == [
        ("0", "result"),
        ("1", "error"),
        ("3", "result"),
    ]
    assert scheduler.outbox.empty() and not scheduler.encoded_texts


def test_streams_and_resumed_documents_do_not_wait_for_the_texts_of_later_requests() -> (
    None
):
    scheduler = PreprocessingScheduler(Mock(spec=GPTSoVITSPreprocessor))
    names = "wav 0", "wav 1", "stream 0", "document", "stream 1", "stream 2", "wav 2"
    for name in names:
        request = voice_request("你好", 0.5)
        request.params["stream"] = name.startswith("stream")
        payload = StagePayload(request_id=name, request=request, data=None)
        work = iter([payload]) if name == "document" else payload
        scheduler.enqueue(IncomingMessage(name, "new_request", work))
    batches = []
    while scheduler.pending_messages or not scheduler.inbox.empty():
        batch = scheduler.collect_batch(scheduler.next_message())
        batches.append([message.request_id for message in batch])
    assert batches == [
        ["wav 0", "wav 1"],
        ["stream 0"],
        ["document"],
        ["stream 1", "stream 2"],
        ["wav 2"],
    ]


def test_frontend_rejections_become_client_errors() -> None:
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=StubBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    request = speech_request(
        inputs={
            "text": "。。。",
            "references": [{"audio_path": "/a.wav", "text": "参考"}],
        }
    )
    with pytest.raises(
        ValueError, match="^GPT-SoVITS request: Text has nothing"
    ) as error:
        preprocessor(StagePayload(request_id="r", request=request, data=None))
    assert generation_error_status_code(error.value) == 400


class LengthLimitedBertEncoder:
    """Rejects text past its positions, as BERT does when normalization lengthens Chinese text."""

    def phone_features(self, segments: list[TextSegment]) -> torch.Tensor:
        raise ValueError("Chinese text of 716 tokens exceeds the BERT limit of 512")


def test_bert_rejections_become_client_errors() -> None:
    """Text within the character limit can still normalize past BERT's positions; that is the caller's text, not a server fault."""
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=LengthLimitedBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    request = speech_request(
        inputs={
            "text": "价格是12345元",
            "references": [{"audio_path": "/a.wav", "text": "参考"}],
        }
    )
    with pytest.raises(
        ValueError, match="^GPT-SoVITS request: Chinese text of 716 tokens"
    ) as error:
        preprocessor(StagePayload(request_id="r", request=request, data=None))
    assert generation_error_status_code(error.value) == 400


def test_speech_api_accepts_a_full_document_and_rejects_one_more_character() -> None:
    """The shared speech validator used to reject long documents before preprocessing."""
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    validator = import_string(config.speech_request_validator_factory)(
        default_model="gpt-sovits", max_speech_input_chars=config.max_speech_input_chars
    )
    document = "沿着河岸慢慢走回家。" * 1000
    validator.validate_input_text(document)
    with pytest.raises(SpeechAPIError) as error:
        validator.validate_input_text(document + "好")
    assert error.value.status_code == 400 and error.value.param == "input"


def test_warmup_reference_is_a_supported_synthetic_clip() -> None:
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    request = build_server_warmup_request(config)
    data = base64.b64decode(request.ref_audio.partition(",")[2], validate=True)
    audio, rate = soundfile.read(io.BytesIO(data))
    assert rate == 16000 and len(audio) == 3 * rate
    assert np.max(np.abs(audio)) > 0
    assert request.seed == 0


def test_warmup_leaves_only_v2_below_the_waveform_graph_cutoff() -> None:
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    frames = build_server_warmup_request(config).max_new_tokens * SEMANTIC_FRAME_STRIDE
    assert frames < 2 * GENERATOR_FRAME_BUCKET <= frames * V5_FEATURE_FRAME_STRIDE


def test_only_native_audio_streams_default_to_pcm() -> None:
    validator = import_string(GPTSoVITSPipelineConfig.speech_request_validator_factory)(
        default_model="gpt-sovits"
    )
    raw = {"input": "hello", "stream": True}
    assert validator.parse_request(raw).response_format == "pcm"
    assert (
        validator.parse_request({**raw, "response_format": "wav"}).response_format
        == "wav"
    )
    assert (
        validator.parse_request({**raw, "stream_format": "sse"}).response_format
        == "wav"
    )
    assert validator.parse_request({"input": "hello"}).response_format == "wav"


def test_the_configured_validator_leaves_speed_to_sovits() -> None:
    """SoVITS stretches the speech itself; the encoder applying speed again would change the rate twice."""
    validator_class = import_string(
        GPTSoVITSPipelineConfig.speech_request_validator_factory
    )
    validator = validator_class(default_model="gpt-sovits")
    request = CreateSpeechRequest(input="你好", speed=1.5)
    assert validator.resolve_encode_speed(request) == 1.0


def test_sentences_share_one_reference_and_get_independent_ar_inputs() -> None:
    frontend = StubFrontend()
    reference_encoder = RecordingReferenceEncoder()
    bert = PhoneIdBertEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=frontend,
        bert_encoder=bert,
        reference_encoder=reference_encoder,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=False,
    )
    request = voice_request("这是第一句话。第二句话要更长！", 0.0)
    request.params.update(seed=2**63 - 1, max_new_tokens=120)
    state = preprocessor(StagePayload(request_id="r", request=request, data=None)).data
    first, second = state.sentences
    assert frontend.processed_languages == ["zh"] * 3
    assert bert.batch_sizes == [1, 2]
    assert reference_encoder.sample_rates == [REFERENCE_SAMPLE_RATE]
    assert first.prompt_semantic_ids is second.prompt_semantic_ids
    assert (first.seed, second.seed) == (2**63 - 1, 0)
    assert state.max_new_tokens == 120
    for row, text in zip(
        state.sentences, ["这是第一句话。", "第二句话要更长！"], strict=True
    ):
        assert (
            row.phone_ids.tolist()
            == StubFrontend().process("参考" + text, "zh").phone_ids
        )
        assert torch.equal(row.bert_features[0], row.phone_ids.float())


def test_waiting_requests_share_one_encoder_pass_and_keep_their_own_features() -> None:
    bert = PhoneIdBertEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=bert,
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    payloads = [
        StagePayload(request_id=text, request=voice_request(text, 0.0), data=None)
        for text in (
            "这是第一句话。第二句话要更长！",
            "",
            "流式的一句。",
            "最后一句也要读完。",
        )
    ]
    payloads[2].request.params["stream"] = True
    alone = [preprocessor(payloads[index]).data for index in (0, 2, 3)]
    bert.batch_sizes.clear()
    encoded = preprocessor.encode_waiting(payloads)
    assert bert.batch_sizes == [4]
    assert [texts is None for texts in encoded] == [False, True, False, False]
    for index, expected in zip((0, 2, 3), alone, strict=True):
        work = preprocessor.prepare_batches(
            payloads[index], stream_first=False, encoded=encoded[index]
        )
        for row, other in zip(
            next(work).data.sentences, expected.sentences, strict=True
        ):
            assert torch.equal(row.phone_ids, other.phone_ids)
            assert torch.equal(row.bert_features, other.bert_features)
    assert bert.batch_sizes == [4]


def test_a_long_stream_and_the_requests_behind_it_keep_its_first_sentence_first() -> (
    None
):
    bert = PhoneIdBertEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=bert,
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=False,
    )
    payloads = []
    for text in ("第一句话。", "第二句话。", "这一句话要读完。" * 5, "最后一句话。"):
        request = voice_request(text, 0.0)
        request.params["stream"] = True
        payloads.append(StagePayload(request_id=text, request=request, data=None))
    encoded = preprocessor.encode_waiting(payloads)
    assert bert.batch_sizes == [2]
    assert [texts is None for texts in encoded] == [False, False, True, True]


@pytest.mark.parametrize("reference_cache", [True, False])
def test_waiting_transcripts_share_a_pass_and_keep_their_own_features(
    reference_cache: bool,
) -> None:
    bert = PhoneIdBertEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=bert,
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=reference_cache,
    )
    transcripts = ["甲", "乙丙", "甲", "旧的"]
    payloads = [
        StagePayload(
            request_id=str(index),
            request=voice_request("你好世界", 0.0, transcript),
            data=None,
        )
        for index, transcript in enumerate(transcripts)
    ]
    alone = [preprocessor(payload).data for payload in payloads]
    if preprocessor.prompt_cache is not None:
        preprocessor.prompt_cache.cache.clear()
        preprocessor(payloads[3])
    else:
        pass
    bert.batch_sizes.clear()
    encoded = preprocessor.encode_waiting(payloads)
    assert bert.batch_sizes == [2 if reference_cache else 3, 4]
    for payload, texts, expected in zip(payloads, encoded, alone, strict=True):
        work = preprocessor.prepare_batches(payload, stream_first=False, encoded=texts)
        row, other = next(work).data.sentences[0], expected.sentences[0]
        assert torch.equal(row.phone_ids, other.phone_ids)
        assert torch.equal(row.bert_features, other.bert_features)
    assert len(bert.batch_sizes) == 2


@pytest.mark.parametrize("reference_cache", [True, False])
def test_only_a_full_batch_of_new_clips_is_encoded_together(
    reference_cache: bool,
) -> None:
    reference_encoder = RecordingReferenceEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=PhoneIdBertEncoder(),
        reference_encoder=reference_encoder,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=reference_cache,
    )
    sources = [reference_data_uri(index / 10) for index in range(ENCODED_REQUESTS)]
    assert not preprocessor.encode_waiting_references(sources[:-1])
    assert not preprocessor.encode_waiting_references([*sources[:-1], sources[0]])
    assert not reference_encoder.sample_rates
    payloads = [
        StagePayload(
            request_id=str(index), request=voice_request("你好", index / 10), data=None
        )
        for index in range(ENCODED_REQUESTS)
    ]
    encoded = preprocessor.encode_waiting(payloads)
    states = [
        next(
            preprocessor.prepare_batches(payload, stream_first=False, encoded=texts)
        ).data
        for payload, texts in zip(payloads, encoded, strict=True)
    ]
    assert reference_encoder.batch_sizes == [ENCODED_REQUESTS]
    assert len(reference_encoder.sample_rates) == ENCODED_REQUESTS
    assert [state.sentences[0].prompt_semantic_ids.item() for state in states] == [
        10 * index for index in range(ENCODED_REQUESTS)
    ]
    keys = {state.vocoder_reference_key for state in states}
    if reference_cache:
        assert None not in keys and len(keys) == ENCODED_REQUESTS
        assert not preprocessor.encode_waiting_references(sources)
        assert reference_encoder.batch_sizes == [ENCODED_REQUESTS]
    else:
        assert keys == {None}


def test_an_unreadable_clip_in_a_full_batch_leaves_the_others_to_be_encoded_alone() -> (
    None
):
    reference_encoder = RecordingReferenceEncoder()
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=PhoneIdBertEncoder(),
        reference_encoder=reference_encoder,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=True,
    )
    payloads = [
        StagePayload(
            request_id=str(index), request=voice_request("你好", index / 10), data=None
        )
        for index in range(ENCODED_REQUESTS)
    ]
    broken = payloads[3].request.inputs["references"][0]
    broken["data"] = base64.b64encode(b"not audio").decode("ascii")
    encoded = preprocessor.encode_waiting(payloads)
    assert not reference_encoder.batch_sizes
    for index, (payload, texts) in enumerate(zip(payloads, encoded, strict=True)):
        assert texts is not None and texts.reference is None
        work = preprocessor.prepare_batches(payload, stream_first=False, encoded=texts)
        with pytest.raises(ValueError) if index == 3 else contextlib.nullcontext():
            next(work)


@pytest.mark.parametrize("channels", [1, 2])
def test_wav_references_do_not_start_the_general_decoder(
    channels: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = np.array([[-32768, 32767], [-1, 0], [1, -16384]], dtype=np.int16)
    samples = samples[:, :channels]
    path = tmp_path / "reference.wav"
    soundfile.write(path, samples, REFERENCE_SAMPLE_RATE, subtype="PCM_16")
    monkeypatch.setattr(audio, "load_with_torchaudio", Mock(side_effect=AssertionError))
    for clip in (
        ReferenceAudio(source=str(path), audio_bytes=None),
        ReferenceAudio(source="data:", audio_bytes=path.read_bytes()),
    ):
        waveform, sample_rate = clip.load()
        assert sample_rate == REFERENCE_SAMPLE_RATE
        expected = samples.mean(axis=1, dtype=np.float32) / 32768
        np.testing.assert_allclose(waveform.numpy(), expected, atol=1e-7)


def test_a_reference_that_is_no_local_file_is_not_downloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    download = Mock(side_effect=AssertionError)
    monkeypatch.setattr(audio.httpx, "get", download)
    clip = ReferenceAudio(source="http://127.0.0.1:9/voice.wav", audio_bytes=None)
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        clip.load()
    download.assert_not_called()


@pytest.mark.parametrize("container", ["FLAC", "WAV"])
def test_other_references_reach_the_general_decoder_whole(
    container: str, tmp_path: Path
) -> None:
    samples = np.linspace(-0.5, 0.5, 2400)
    path = tmp_path / "reference"
    soundfile.write(
        path, samples, REFERENCE_SAMPLE_RATE, format=container, subtype="PCM_24"
    )
    waveform, sample_rate = ReferenceAudio(source=str(path), audio_bytes=None).load()
    assert sample_rate == REFERENCE_SAMPLE_RATE
    np.testing.assert_allclose(waveform.numpy().reshape(-1), samples, atol=1e-6)


def test_streamed_first_sentence_keeps_its_seed_and_only_encodes_the_voice_once() -> (
    None
):
    reference = RecordingReferenceEncoder()
    bert = PhoneIdBertEncoder()
    processor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=bert,
        reference_encoder=reference,
        sovits_version="v2ProPlus",
        device=torch.device("cpu"),
        reference_cache=False,
    )
    request = voice_request(
        "这是第一句话。第二句话要更长！第三句话也一样。第四句话紧跟着。最后一句也要读完。",
        0.0,
    )
    request.params.update(stream=True, seed=2**63 - 1, max_new_tokens=120)
    parts = processor.prepare_batches(
        StagePayload(request_id="r", request=request, data=None), stream_first=True
    )
    early = next(parts).data
    assert bert.batch_sizes == [1, 1]
    state = next(parts).data
    assert early.stream is state.stream and state.stream is not None
    assert len(early.sentences) == 1 and state.ready_sentences == 1
    assert early.sentences[0] is state.sentences[0]
    assert [row.seed for row in state.sentences] == [2**63 - 1, 0, 1, 2, 3]
    assert reference.sample_rates == [REFERENCE_SAMPLE_RATE]
    assert bert.batch_sizes == [1, 1, 4]
    assert state.max_new_tokens == 120


def test_sentence_splitting_defaults_on_and_requires_a_boolean() -> None:
    request = voice_request("这是第一句话。第二句话要更长！", 0.0)
    assert parse_request(request, "v5dev").split_sentences
    request.params["stage_params"] = {"preprocessing": {"split_sentences": "false"}}
    with pytest.raises(ValueError, match="split_sentences must be a boolean"):
        parse_request(request, "v5dev")


@pytest.mark.parametrize("split", [False, True])
def test_explicit_sentence_splitting_controls_ar_rows(split: bool) -> None:
    preprocessor = GPTSoVITSPreprocessor(
        frontend=StubFrontend(),
        bert_encoder=PhoneIdBertEncoder(),
        reference_encoder=RecordingReferenceEncoder(),
        sovits_version="v5turbo",
        device=torch.device("cpu"),
        reference_cache=False,
    )
    request = voice_request("这是第一句话。第二句话要更长！", 0.0)
    request.params["stage_params"] = {"preprocessing": {"split_sentences": split}}
    state = preprocessor(StagePayload(request_id="r", request=request, data=None)).data
    assert state.split_sentences is split
    assert len(state.sentences) == (2 if split else 1)
