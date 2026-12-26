# SPDX-License-Identifier: Apache-2.0
"""Exercise the GLM-ASR pipeline without downloading weights."""

import io
import wave
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    GlmAsrConfig,
    GlmAsrProcessor,
    TokenizersBackend,
    WhisperFeatureExtractor,
)

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.glm_asr.config import GlmAsrPipelineConfig
from sglang_omni.models.glm_asr.request_builders import (
    GlmAsrRequestBuilder,
    GlmAsrRequestData,
    GlmAsrTranscript,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.transcription_adapters.base import resolve_adapter


@pytest.fixture
def processor() -> GlmAsrProcessor:
    vocabulary = {"<unk>": 0, "<|pad|>": 1, "default": 2, "custom": 3}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<unk>",
        extra_special_tokens=["<|pad|>", "<|assistant|>"],
    )
    return GlmAsrProcessor(
        feature_extractor=WhisperFeatureExtractor(feature_size=128),
        tokenizer=tokenizer,
        chat_template="<|pad|> {{ messages[0]['content'][1]['text'] }}",
        default_transcription_prompt="default",
    )


def audio_payload(samples: int, prompt: str = "") -> StagePayload:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(samples * 2))
    return StagePayload(
        request_id="file",
        request=OmniRequest(
            inputs={"audio_bytes": buffer.getvalue()}, params={"prompt": prompt}
        ),
        data={},
    )


def test_checkpoint_resolves_stage(tmp_path: Path) -> None:
    GlmAsrConfig(architectures=["GlmAsrForConditionalGeneration"]).save_pretrained(
        tmp_path
    )
    pipeline = resolve_config_cls_for_model_path(str(tmp_path))(
        model_path=str(tmp_path)
    )
    assert isinstance(pipeline, GlmAsrPipelineConfig)
    stage = pipeline.stage_named(pipeline.entry_stage)
    arguments = resolve_stage_factory_args(stage, pipeline)
    assert arguments["model_path"] == str(tmp_path)
    assert stage.terminal
    # Long uploads previously admitted 32 chunks to a 16-slot engine.
    policy = pipeline.resolved_audio_chunking
    slots = arguments["server_args_overrides"]["max_running_requests"]
    assert (
        policy.max_concurrent_long_audio_requests * policy.max_concurrent_chunks
        <= slots // 2
    )
    with pytest.raises(ValueError, match="native clip limit"):
        GlmAsrPipelineConfig(
            model_path=str(tmp_path), audio_chunking={"max_audio_clip_s": 31}
        )


@pytest.mark.parametrize(
    ("samples", "prompt", "expected_tokens", "prompt_id"),
    [(16000, "", 12, 2), (480000, "custom", 375, 3)],
)
def test_processor_span_mask_and_stops(
    processor: GlmAsrProcessor,
    samples: int,
    prompt: str,
    expected_tokens: int,
    prompt_id: int,
) -> None:
    builder = GlmAsrRequestBuilder(processor, GlmAsrConfig(audio_token_id=1), 512)
    request = builder(audio_payload(samples, prompt))
    audio = request.req.multimodal_inputs.mm_items[0]
    assert audio.offsets == [(0, expected_tokens - 1)]
    assert audio.input_features_mask.sum().item() == samples // 160
    assert audio.feature.shape == (1, 128, 3000)
    assert request.input_ids.tolist() == audio.padding_sequence(expected_tokens) + [
        prompt_id
    ]
    assert request.req.sampling_params.stop_token_ids == {59246, 59253, 59255}
    assert request.enforce_request_limits


@pytest.mark.parametrize(
    ("samples", "prompt", "message"),
    [
        (160, "", "too short"),
        (16000, "custom <|pad|>", "placeholder"),
        (16000, "<|assistant|>custom", "special token"),
        (16000, "custom " * 8192, "context length"),
    ],
)
def test_invalid_audio_and_prompt(
    processor: GlmAsrProcessor, samples: int, prompt: str, message: str
) -> None:
    """Invalid uploads and prompts used to surface as HTTP 500."""
    builder = GlmAsrRequestBuilder(processor, GlmAsrConfig(audio_token_id=1), 512)
    with pytest.raises(ValueError, match=message) as error:
        builder(audio_payload(samples, prompt))
    assert generation_error_status_code(error.value) == 400


def test_request_reserves_scheduler_position(processor: GlmAsrProcessor) -> None:
    """The builder accepted one more token than the scheduler could admit."""
    config = GlmAsrConfig(audio_token_id=1)
    config.text_config.max_position_embeddings = 16
    builder = GlmAsrRequestBuilder(processor, config, 512)
    payload = audio_payload(16000)
    payload.request.params.update(
        max_new_tokens=2, temperature=0.3, repetition_penalty=1.2
    )
    sampling = builder(payload).req.sampling_params
    assert sampling.max_new_tokens == 2
    assert sampling.temperature == 0.3
    assert sampling.repetition_penalty == 1.2
    payload.request.params["max_new_tokens"] = 3
    with pytest.raises(ValueError, match="context length"):
        builder(payload)


def test_language_hint_is_not_a_prediction() -> None:
    """Verbose transcription used to report an ignored hint as the spoken language."""
    adapter = resolve_adapter([GlmAsrPipelineConfig.architecture])
    assert adapter.reported_language("zh") is None


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["The", "spoken content of the audio is", '"Hello', 'world".'], "Hello world"),
        (["The", "transcription of the audio is", '"你好。"'], "你好。"),
        (["The", "spoken word."], "The spoken word."),
        (["The"], "The"),
    ],
)
def test_stream_matches_final_text(pieces: list[str], expected: str) -> None:
    backend = Tokenizer(WordLevel({piece: i for i, piece in enumerate(pieces)}))
    transcript = GlmAsrTranscript(TokenizersBackend(tokenizer_object=backend), 0.0)
    payload = audio_payload(16000)
    payload.request.params["stream"] = True
    request = GlmAsrRequestData(
        audio_duration_s=1.0,
        engine_start_s=0.0,
        stage_payload=payload,
        output_ids=list(range(len(pieces))),
    )
    messages = []
    for token_id in request.output_ids:
        messages.extend(
            transcript("file", request, RequestOutput("file", data=token_id))
        )
    messages.extend(transcript.flush("file", request))
    assert "".join(message.data["text"] for message in messages) == expected
    assert transcript.result(request).data["text"] == expected
