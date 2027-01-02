# SPDX-License-Identifier: Apache-2.0
"""Exercise the public speech contract and the two stage boundaries on CPU."""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.client import Client
from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.glm_tts.config import GlmTtsPipelineConfig
from sglang_omni.models.glm_tts.constants import (
    BEGIN_OF_AUDIO,
    END_OF_AUDIO,
    SPEECH_TOKEN_START,
)
from sglang_omni.models.glm_tts.engine import build_request, collect_speech
from sglang_omni.models.glm_tts.flow import GlmTtsFlow
from sglang_omni.models.glm_tts.preprocessing import (
    GlmTtsState,
    preprocess,
    speech_token_limits,
)
from sglang_omni.models.glm_tts.reference import GlmTtsReference
from sglang_omni.models.glm_tts.request import GlmTtsSpeechRequestValidator
from sglang_omni.models.glm_tts.stages import next_segment, synthesize, synthesize_batch
from sglang_omni.models.glm_tts.tokenizer import (
    load_text_tokenizer,
    normalize_sentence,
    split_target,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.speech_errors import SpeechAPIError

MODEL = "zai-org/GLM-TTS"


@pytest.fixture
def validator() -> GlmTtsSpeechRequestValidator:
    pipeline = GlmTtsPipelineConfig(model_path=MODEL)
    return GlmTtsSpeechRequestValidator(
        default_model=MODEL,
        required_speech_reference_count=pipeline.required_speech_reference_count,
        speech_reference_text_required=pipeline.speech_reference_text_required,
        supported_speech_fields=pipeline.supported_speech_fields,
    )


@pytest.fixture
def reference_audio() -> str:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(bytes(3 * 16000 * 2))
    return "data:audio/wav;base64," + base64.b64encode(audio.getvalue()).decode()


def write_tokenizer(directory: Path) -> None:
    tokenizer = directory / "vq32k-phoneme-tokenizer"
    tokenizer.mkdir()
    # note (Haoyang Ping): A byte-level BPE vocabulary makes prompt boundaries observable.
    ranks = [
        f"{base64.b64encode(bytes([index])).decode()} {index}\n" for index in range(256)
    ]
    (tokenizer / "tokenizer.model").write_text("".join(ranks))
    added = {
        "59253": {"content": "<|user|>"},
        "59260": {"content": "<|begin_of_audio|>"},
        "61498": {"content": "<|audio_0|>"},
        "94265": {"content": "<|audio_32767|>"},
    }
    (tokenizer / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": added})
    )


def test_resolve_checkpoint_without_root_config(tmp_path: Path) -> None:
    write_tokenizer(tmp_path)
    for subdirectory in ("llm", "speech_tokenizer"):
        (tmp_path / subdirectory).mkdir()
        (tmp_path / subdirectory / "config.json").write_text("{}")
    for model_path in (str(tmp_path), MODEL, MODEL + "@revision"):
        assert resolve_config_cls_for_model_path(model_path) is GlmTtsPipelineConfig
    pipeline = GlmTtsPipelineConfig(model_path=str(tmp_path))
    restored = GlmTtsPipelineConfig.model_validate(pipeline.model_dump())
    assert restored.stage_named("tts_engine").engine is not None
    assert restored.stage_named("vocoder").terminal
    assert len({stage.process for stage in restored.stages}) == 3
    assert all(stage.gpu == 0 for stage in restored.stages)
    assert sum(stage.gpu_memory_fraction for stage in restored.stages) == pytest.approx(
        1
    )


def test_speech_request_roundtrip(
    tmp_path: Path,
    validator: GlmTtsSpeechRequestValidator,
    reference_audio: str,
) -> None:
    write_tokenizer(tmp_path)
    tokenizer = load_text_tokenizer(str(tmp_path))
    request = validator.parse_request(
        {
            "input": "Go!",
            "ref_audio": reference_audio,
            "ref_text": "Are   you ready???",
            "max_new_tokens": 24,
            "stream": False,
        }
    )
    lowered = Client.build_omni_request(validator.build_generate_request(request))
    codes = torch.tensor([0, 32767])
    mel = torch.randn(3, 80)
    speaker = torch.randn(192)
    encoder = Mock(spec=GlmTtsReference)
    encoder.encode.return_value = codes, mel, speaker
    payload = preprocess(StagePayload("one", lowered, {}), tokenizer, encoder)
    assert encoder.encode.call_args.args[0].shape == (1, 48000)
    assert encoder.encode.call_args.args[1] == 16000
    generation = build_request(StagePayload.from_dict(payload.to_dict()))
    assert generation.req is not None
    assert generation.req.origin_input_ids.tolist() == [
        *b"are you ready? go.",
        BEGIN_OF_AUDIO,
        61498,
        94265,
    ]
    assert generation.min_speech_tokens == 6
    assert generation.max_new_tokens == 24
    assert generation.req.sampling_params.stop_token_ids == {END_OF_AUDIO}
    generation.req.output_ids.extend([61498, 94265, END_OF_AUDIO])
    vocoder_input = collect_speech(generation)
    flow = Mock(spec=GlmTtsFlow)
    flow.synthesize.return_value = torch.linspace(-0.5, 0.5, 1920)
    result = synthesize(StagePayload.from_dict(vocoder_input.to_dict()), flow)
    for actual, expected in zip(
        flow.synthesize.call_args.args, (codes, codes, mel, speaker), strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert result.request_id == "one"
    assert result.data["sample_rate"] == 24000
    assert result.data["audio_waveform_shape"] == [1920]
    assert result.data["usage"]["speech_output_tokens"] == 2
    assert "speaker_embedding" not in result.data


@pytest.mark.parametrize(
    ("fields", "parameter"),
    [
        ({"stream": True}, "stream"),
        ({"seed": 1}, "seed"),
        ({"temperature": -1}, "temperature"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"ref_text": " "}, "ref_text"),
        ({"ref_audio": None}, "ref_audio"),
    ],
)
def test_invalid_request_rejected_before_generation(
    validator: GlmTtsSpeechRequestValidator,
    reference_audio: str,
    fields: dict[str, str | int | bool | None],
    parameter: str,
) -> None:
    with pytest.raises(SpeechAPIError) as error:
        validator.parse_generation_request(
            {"input": "Go", "ref_text": "Ready", "ref_audio": reference_audio, **fields}
        )
    assert error.value.param == parameter
    assert error.value.status_code == 400


def test_context_and_request_limits() -> None:
    assert speech_token_limits(8, 100, None) == (16, 160)
    assert speech_token_limits(8, 100, 10) == (10, 10)
    assert speech_token_limits(8, 8100, 500) == (16, 91)
    assert speech_token_limits(8, 8180, 4) == (4, 4)
    with pytest.raises(ValueError, match="context"):
        speech_token_limits(8, 8190, None)


@pytest.mark.parametrize("invalid", [[END_OF_AUDIO], [1], [SPEECH_TOKEN_START - 1]])
def test_reject_invalid_or_empty_speech(invalid: list[int]) -> None:
    state = GlmTtsState(input_ids=[BEGIN_OF_AUDIO], max_speech_tokens=10)
    request = build_request(StagePayload("test", OmniRequest(""), state.to_dict()))
    request.output_ids.extend(invalid)
    with pytest.raises(RuntimeError, match="speech codes"):
        collect_speech(request)


def test_transcribed_reference_requires_actual_audio(
    validator: GlmTtsSpeechRequestValidator, reference_audio: str
) -> None:
    request = validator.parse_generation_request(
        {"input": "Hello", "references": [{"audio": reference_audio, "text": "Test"}]}
    )
    assert request.reference_descriptors[0]["text"] == "Test"
    for reference in (
        {"text": "Test"},
        {"text": "Test", "vq_codes": [1, 2]},
        {"text": "Test", "audio": reference_audio, "vq_codes": [1]},
    ):
        with pytest.raises(SpeechAPIError, match="audio"):
            validator.parse_generation_request(
                {"input": "Hello", "references": [reference]}
            )


def test_reject_tensor_parallel_generation() -> None:
    stages = GlmTtsPipelineConfig(model_path="test").model_dump()["stages"]
    stages[1].update({"gpu": [0, 1], "tp_size": 2, "process": "generation"})
    with pytest.raises(ValueError, match="tp_size=1"):
        GlmTtsPipelineConfig(model_path="test", stages=stages)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("重3.5公斤,共1,000件", "重3.5公斤，共1,000件。"),
        ("Pi is 3.14,not 2.5!", "pi is 3.14, not 2.5."),
        ("Pay 1,000.50 now.", "pay 1,000.50 now."),
    ],
)
def test_numeric_punctuation(text: str, expected: str) -> None:
    assert normalize_sentence(text) == expected


def test_long_target_rejected_even_with_explicit_output_cap() -> None:
    assert speech_token_limits(64, 100, None) == (128, 1280)
    with pytest.raises(ValueError, match="GLM-TTS request: split input"):
        speech_token_limits(65, 100, 1)


@pytest.mark.parametrize(
    "text", ["Hello there. " * 12, "我们一起去看灯塔。" * 7, "你" * 55, "x" * 511]
)
def test_segment_lengths_and_content(tmp_path: Path, text: str) -> None:
    write_tokenizer(tmp_path)
    tokenizer = load_text_tokenizer(str(tmp_path))
    segments = split_target(tokenizer, text)
    assert len(segments) > 1
    assert all(0 < len(segment) <= 64 for segment in segments)
    spoken = "".join(tokenizer.decode(segment, errors="strict") for segment in segments)
    assert spoken.translate(str.maketrans("", "", " 。.")) == text.lower().translate(
        str.maketrans("", "", " 。.")
    )


def test_target_token_limit(tmp_path: Path) -> None:
    write_tokenizer(tmp_path)
    tokenizer = load_text_tokenizer(str(tmp_path))
    assert len(split_target(tokenizer, "x" * 63)) == 1
    assert len(split_target(tokenizer, "x" * 64)) == 2
    with pytest.raises(ValueError, match="512 target tokens"):
        split_target(tokenizer, "x" * 512)


def test_segments_preserve_budget_and_usage() -> None:
    state = GlmTtsState(
        input_ids=[1, 2],
        prompt_tokens=2,
        min_speech_tokens=2,
        max_speech_tokens=5,
        pending=[([3, 4, 5], 2), ([6, 7], 1)],
    )
    payload = StagePayload(
        "test", OmniRequest("text", params={"max_new_tokens": 5}), state.to_dict()
    )
    request = build_request(payload)
    request.output_ids.extend([SPEECH_TOKEN_START, END_OF_AUDIO])
    output = collect_speech(request)
    assert next_segment("test", output) == "tts_engine"
    second = build_request(StagePayload.from_dict(output.to_dict()))
    assert second.req.origin_input_ids.tolist() == [3, 4, 5]
    assert second.max_new_tokens == 3
    second.output_ids.extend([SPEECH_TOKEN_START + 1] * 3)
    output = collect_speech(second)
    assert next_segment("test", output) == "vocoder"
    assert output.data["previous_codes"] == [[0]]
    assert output.data["speech_codes"] == [1, 1, 1]
    assert output.data["prompt_tokens"] == 5
    assert output.data["completion_tokens"] == 5
    assert output.data["speech_output_tokens"] == 4
    assert output.data["finish_reason"] == "length"


def test_earlier_segment_length_survives_final_stop() -> None:
    state = GlmTtsState(
        input_ids=[1, 2],
        min_speech_tokens=2,
        max_speech_tokens=2,
        pending=[([3, 4], 1)],
    )
    first = build_request(StagePayload("test", OmniRequest("text"), state.to_dict()))
    first.output_ids.extend([SPEECH_TOKEN_START] * 2)
    first.finish_reason = "length"
    second = build_request(StagePayload.from_dict(collect_speech(first).to_dict()))
    second.output_ids.extend([SPEECH_TOKEN_START] * 2 + [END_OF_AUDIO])
    second.finish_reason = "stop"
    output = collect_speech(second)
    assert output.data["finish_reason"] == "length"
    assert next_segment("test", output) == "vocoder"


def test_mixed_segment_batch_keeps_request_order() -> None:
    payloads = []
    for i, previous in enumerate(([[1], [2], [3], [4]], [], [[6]])):
        state = GlmTtsState(
            prompt_codes=torch.tensor([1]),
            prompt_mel=torch.zeros(2, 80),
            speaker_embedding=torch.ones(192),
            previous_codes=previous,
            speech_codes=[10 + i],
        )
        payloads.append(StagePayload(str(i), OmniRequest("text"), state.to_dict()))
    flow = Mock(spec=GlmTtsFlow)
    flow.predict_batch.side_effect = lambda items: [
        item.speech_tokens.float()[None, :] for item in items
    ]
    flow.vocoder = Mock(side_effect=lambda mel: (mel, None))
    results = synthesize_batch(payloads, flow)
    assert flow.predict_batch.call_count == 2
    for i, expected in enumerate(([1, 2, 3, 4, 10], [11], [6, 12])):
        assert results[i].request_id == str(i)
        assert (
            results[i].data["audio_waveform"]
            == torch.tensor(expected, dtype=torch.float32).numpy().tobytes()
        )
