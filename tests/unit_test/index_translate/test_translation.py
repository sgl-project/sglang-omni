# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for Index packages, audio spans, subtitle and translation output."""

import base64
import io
import json
import re
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.sampling_params import SamplingParams
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.index_translate import IndexRequestError
from sglang_omni.models.index_translate.config import IndexTranslatePipelineConfig
from sglang_omni.models.index_translate.frontend import (
    IndexFrontend,
    load_dubbing_audio,
)
from sglang_omni.models.index_translate.media import (
    audio_source,
    decode_clip,
    dubbing_clip,
    subtitle_clip,
)
from sglang_omni.models.index_translate.requests import (
    TranslationOptions,
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import (
    TranslationRunner,
    loop_continuation,
)
from sglang_omni.models.index_translate.sglang_model import language_weights
from sglang_omni.models.index_translate.stages import TranslationResult
from sglang_omni.models.index_translate.subtitles import (
    SubtitleWindows,
    create_subtitles,
    speech_windows,
    stream_done_targets,
    subtitle_prompt,
)
from sglang_omni.models.qwen3_asr.audio_lengths import qwen3_asr_num_audio_tokens
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import RequestOutput, SchedulerRequest
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.transcription_adapters.base import resolve_adapter
from sglang_omni.utils.hf import try_resolve_arch_from_raw_config


def test_native_release_is_distinct_from_audio_tower(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3OmniMoeForConditionalGeneration"]})
    )
    assert (
        resolve_config_cls_for_model_path(str(tmp_path))
        is not IndexTranslatePipelineConfig
    )
    (tmp_path / "release.json").write_text(
        json.dumps(
            {
                "schema": "INDEX_TRANSLATE_OMNI_BYTE_PRESERVING_CHECKPOINT_V1",
                "scale": "9B",
            }
        )
    )
    assert (
        resolve_config_cls_for_model_path(str(tmp_path)) is IndexTranslatePipelineConfig
    )


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [("index_echo_s2tt", "IndexEchoS2TT"), ("dubbing_bridge", "IndexEchoS2ST")],
)
def test_echo_config_without_hf_architectures(
    tmp_path: Path, model_type: str, architecture: str
) -> None:
    components = {
        name: name for name in ("stlm_llm", "stlm_ckpt", "cosyvoice3", "mapper")
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type, "components": components})
    )
    pipeline = resolve_config_cls_for_model_path(str(tmp_path))(
        model_path=str(tmp_path)
    )
    assert pipeline.architecture == architecture
    assert pipeline.stage_named("translate").engine is not None
    if architecture == "IndexEchoS2TT":
        assert pipeline.stage_named("translate").stream_to == ["subtitles"]
        assert pipeline.stage_named("subtitles").can_accept_stream_before_payload
        assert pipeline.stage_named("subtitles").terminal
    else:
        pass


def test_conditional_weights_keep_the_language_head_only() -> None:
    embedding, head = torch.randn(3, 4), torch.randn(3, 4)
    mapped = dict(
        language_weights(
            [
                ("model.language_model.embed_tokens.weight", embedding),
                ("model.visual.blocks.0.weight", torch.randn(4, 4)),
                ("lm_head.weight", head),
                ("mtp.fc.weight", torch.randn(4, 4)),
            ]
        )
    )
    assert set(mapped) == {"model.embed_tokens.weight", "lm_head.weight"}
    assert mapped["model.embed_tokens.weight"] is embedding
    assert mapped["lm_head.weight"] is head


@pytest.mark.parametrize("frames", [1, 8, 9, 99, 100, 101, 799, 800, 843, 30000])
def test_audio_span_matches_three_strided_convolutions(frames: int) -> None:
    signal = torch.ones(1, 1, frames)
    kernel = torch.ones(1, 1, 3)
    expected = 0
    for chunk in signal.split(100, dim=-1):
        for _ in range(3):
            chunk = torch.nn.functional.conv1d(chunk, kernel, stride=2, padding=1)
        expected += chunk.shape[-1]
    assert qwen3_asr_num_audio_tokens(frames) == expected


def test_asr_guard_requires_a_persistent_suffix() -> None:
    assert loop_continuation([]) is None
    assert loop_continuation([1] * 3) is None
    assert loop_continuation([2, 1, 1, 1, 1]) == 1
    assert loop_continuation([1] * 6 + [2]) is None
    assert loop_continuation([1] * 12) == 1
    assert loop_continuation([1, 2] * 5) is None
    assert loop_continuation([7] + [1, 2] * 6) == 1
    assert loop_continuation([1, 2] * 6 + [9]) is None
    assert loop_continuation(list(range(17)) * 3) is None


def test_echo_windows_and_global_offsets() -> None:
    spans = speech_windows([(0.2, 4.0), (9.0, 59.0), (65.3, 72.0)], 73.0)
    assert spans == [(0.0, 59.5), (65.0, 72.5)]
    windows = SubtitleWindows(torch.empty(0), spans)
    windows.append("[00:00.20-00:03.40]\n原文\nSource")
    prompt = subtitle_prompt("en", [], ["原文 → Source"], windows, False)
    windows.append("[00:00.10-00:08.00]\n下一句\nNext")
    assert prompt.startswith(
        "<audio>\n[Context]\n原文\nSource\n\n[Glossary]\n原文 → Source\n\n"
    )
    adapter = resolve_adapter(["IndexEchoS2TT"])
    response = adapter.build_timestamped_response("\n".join(windows.lines), "zh", 73.0)
    assert [(s.start, s.end, s.text) for s in response.segments] == [
        (0.2, 3.4, "原文\nSource"),
        (65.1, 72.5, "下一句\nNext"),
    ]
    assert not resolve_adapter(["IndexTranslateOmni"]).supports_segment_timestamps


def test_single_speech_span_is_cut_before_model_limit() -> None:
    assert speech_windows([], 3.0) == []
    assert speech_windows([(0.0, 134.0)], 134.0) == [
        (0.0, 60.0),
        (60.0, 120.0),
        (120.0, 134.0),
    ]


@pytest.fixture
def processor(tmp_path: Path) -> TranslationProcessor:
    vocabulary = [
        "<unk>",
        "<|audio_pad|>",
        "<|im_end|>",
        "<|endoftext|>",
        "原文\nA\n下句\nB",
        "[00:00.10-00:01.20]\n原文\nTranslation",
        "\n[00:01.20-00:02.40] 下一句\nNext",
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({word: i for i, word in enumerate(vocabulary)}, unk_token="<unk>")
        ),
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        additional_special_tokens=vocabulary[1:3],
    )
    directory = tmp_path / "llm"
    tokenizer.save_pretrained(directory)
    (directory / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text", "hidden_size": 4096})
    )
    return TranslationProcessor(directory, 4096)


def test_translation_keeps_every_translated_line(
    processor: TranslationProcessor,
) -> None:
    result = TranslationResult(processor)
    assert result.decode_translation([4, 2]) == "A\nB"
    assert result.decode_translation([5, 6, 2]) == "Translation\nNext"


def test_window_stream_uses_final_token_ids_and_global_times(
    processor: TranslationProcessor,
) -> None:
    windows = SubtitleWindows(torch.empty(0), [(1.0, 4.0), (5.0, 8.0)])
    payload = StagePayload(
        "sub", OmniRequest(inputs={}, params={"stream": True}), windows
    )
    result = TranslationResult(processor)
    terminal = create_subtitles()
    pieces = []
    for index, _ in enumerate(windows.spans):
        request = TranslationRequest(
            stage_payload=payload, output_ids=[5], input_ids=torch.ones(2)
        )
        assert result("sub", request, RequestOutput(request_id="sub", data=5)) == []
        emitted = result.flush("sub", request)
        assert len(emitted) == 1
        item = StreamItem(index, emitted[0].data, "translate", emitted[0].metadata)
        terminal.handle_stream_chunk("sub", item)
        parts = terminal.outbox.get_nowait()
        assert parts.type == "stream"
        pieces.append(parts.data["text"])
        result.complete(request)
        assert stream_done_targets("sub", payload) == (["subtitles"] if index else [])
    assert "".join(pieces) == "\n".join(windows.lines)
    assert "[00:05.10-00:06.20]" in pieces[-1]


def test_only_invalid_index_inputs_are_client_errors() -> None:
    assert generation_error_status_code(IndexRequestError("Invalid language")) == 400
    assert (
        generation_error_status_code(
            ValueError("Index-Translate checkpoint unavailable")
        )
        == 500
    )


@pytest.mark.parametrize("rate", [16000, 24000])
def test_echo_subtitles_decode_to_mono_pcm16(rate: int) -> None:
    stream = io.BytesIO()
    left = np.sin(2 * np.pi * np.arange(rate) / 27) * 0.00723
    sf.write(stream, np.column_stack((left, left)), rate, format="WAV", subtype="FLOAT")
    signal = subtitle_clip(stream.getvalue())
    assert signal.shape == (16000,) and signal.dtype == np.float32
    np.testing.assert_array_equal(signal * 32768, np.rint(signal * 32768))
    if rate == 16000:
        np.testing.assert_allclose(signal, left, rtol=0, atol=1 / 32768)
    else:
        pass


def test_invalid_subtitle_audio_is_a_client_error() -> None:
    with pytest.raises(ValueError) as caught:
        subtitle_clip(b"invalid media")
    assert generation_error_status_code(RuntimeError(str(caught.value))) == 400


def test_audio_decode_matches_native_resampled_length() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", ""))
        output.writeframes(bytes(2 * 24002))
    raw = buffer.getvalue()
    encoded = base64.b64encode(raw).decode()
    part = {"type": "input_audio", "input_audio": {"format": "wav", "data": encoded}}
    request = OmniRequest(inputs=[{"role": "user", "content": [part]}])
    clip = audio_source(StagePayload("audio", request, {}))
    assert clip == raw
    assert len(decode_clip(clip)) == 16002
    with pytest.raises(ValueError, match="up to 1 seconds"):
        decode_clip(clip, max_seconds=1)


@pytest.mark.parametrize("level", [0.005, 0.25])
def test_dubbing_conditions_only_quiet_inputs_and_preserves_rate(level: float) -> None:
    stream = io.BytesIO()
    samples = level * np.sin(2 * np.pi * np.arange(24000) / 24)
    sf.write(stream, samples, 24000, format="WAV", subtype="FLOAT")
    raw = stream.getvalue()
    reference, speech = dubbing_clip(raw, 30)
    restored, rate = sf.read(io.BytesIO(reference))
    assert rate == 24000 and len(speech) == 16000
    assert np.abs(restored).max() == pytest.approx(0.05 if level < 0.01 else level)
    assert (reference == raw) == (level >= 0.01)
    np.testing.assert_allclose(speech, decode_clip(reference), atol=1e-6)


def test_silence_cannot_condition_dubbing() -> None:
    stream = io.BytesIO()
    sf.write(stream, np.zeros(16000), 16000, format="WAV")
    with pytest.raises(IndexRequestError, match="non-silent"):
        dubbing_clip(stream.getvalue(), 30)


def test_asr_guard_changes_only_the_looping_request(
    processor: TranslationProcessor,
) -> None:
    rows = []
    for index, (guard, repeats) in enumerate(((True, 4), (False, 12), (True, 3))):
        payload = StagePayload(str(index), OmniRequest(inputs={}), {})
        request = TranslationRequest(stage_payload=payload, is_default_asr=guard)
        processor.finish(request, [1], SamplingParams(max_new_tokens=32))
        request.req.output_ids = [4] * repeats
        rows.append(SchedulerRequest(str(index), data=request))
    scores = torch.arange(21, dtype=torch.float32).reshape(3, 7)
    expected = scores.clone()
    expected[0, 4] = -torch.inf
    runner = object.__new__(TranslationRunner)
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=scores), rows
    )
    torch.testing.assert_close(scores, expected)


def test_asr_guard_is_task_local(processor: TranslationProcessor) -> None:
    payload = StagePayload("utterance", OmniRequest(inputs={}), {})
    for language, task in (
        ("en", "transcribe"),
        ("zh", "transcribe"),
        ("en", "translate"),
        ("zh", "translate"),
    ):
        request = TranslationRequest(stage_payload=payload)
        options = TranslationOptions(language=language, task=task)
        prompt = processor.omni_audio_prompt(request, options, [])
        assert request.is_default_asr == (task == "transcribe")
        assert request.only_translation == (task == "translate")
        assert prompt.count("<audio>") == 1
    custom = TranslationRequest(stage_payload=payload)
    processor.omni_audio_prompt(
        custom, TranslationOptions(), [{"role": "user", "content": "<audio> Custom"}]
    )
    assert not custom.is_default_asr


@pytest.mark.parametrize("penalty", [None, 1.1])
def test_english_asr_penalizes_repeated_words_only_on_request(
    processor: TranslationProcessor, penalty: float | None
) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(bytes(2 * 16000))
    request = OmniRequest(
        inputs={"audio_bytes": buffer.getvalue()}, params={"language": "en"}
    )
    if penalty is not None:
        request.params["repetition_penalty"] = penalty
    else:
        pass
    built = processor(StagePayload("utterance", request, {}))
    assert built.req.tokenizer is processor.tokenizer
    assert built.req.sampling_params.repetition_penalty == (penalty or 1.0)


def test_long_transcriptions_use_the_shared_chunk_planner() -> None:
    pipeline = IndexTranslatePipelineConfig(model_path="index-translate")
    policy = pipeline.resolved_audio_chunking
    assert policy.allow_audio_chunking
    assert policy.max_native_clip_s == policy.max_total_audio_s == 300
    assert policy.max_audio_clip_s == 60
    assert policy.max_concurrent_chunks == 2


@pytest.mark.parametrize(
    ("task", "prompt", "language", "scale", "constrained"),
    [
        ("transcribe", "", "zh", "2B", True),
        ("transcribe", "", "zh", "9B", True),
        ("transcribe", "", "en", "2B", True),
        ("transcribe", "", "en", "9B", True),
        ("transcribe", "", "zh", "35B", True),
        ("transcribe", "", "en", "35B", False),
        ("transcribe", "Please use multiple lines.", "zh", "2B", False),
        ("translate", "", "zh", "2B", False),
    ],
)
def test_only_default_asr_restricts_line_breaks(
    processor: TranslationProcessor,
    task: str,
    prompt: str,
    language: str,
    scale: str,
    constrained: bool,
) -> None:
    processor.scale = scale
    wav = io.BytesIO()
    sf.write(wav, np.zeros(16000), 16000, format="WAV")
    req = OmniRequest(
        inputs={"audio_bytes": wav.getvalue()},
        params={"task": task, "language": language, "prompt": prompt},
    )
    translation = processor(StagePayload("sample", req, {}))
    bias = translation.req.sampling_params.logit_bias
    if constrained:
        assert list(bias) == [str(processor.newline_id)]
        assert bias[str(processor.newline_id)] < -100
    else:
        assert bias is None


def test_audio_translation_target_is_unambiguous(
    processor: TranslationProcessor,
) -> None:
    payload = StagePayload("utterance", OmniRequest(inputs={}), {})
    request = TranslationRequest(stage_payload=payload)
    options = TranslationOptions(target_language="zh")
    processor.omni_audio_prompt(request, options, [])
    assert request.language == "zh" and request.only_translation
    with pytest.raises(ValueError, match="opposite"):
        processor.omni_audio_prompt(
            request, TranslationOptions(language="en", target_language="en"), []
        )


def test_padded_stft_equivalence_and_multi_clip_spans(
    processor: TranslationProcessor,
) -> None:
    wave = torch.rand(16001)
    wave[-1] = 1
    request = TranslationRequest()
    ids = processor.encode_audio(request, "<audio> then <audio>", [wave, wave[:160]])
    padded = processor.feature_extractor(
        wave.numpy(),
        max_length=32000,
        sampling_rate=16000,
        return_attention_mask=True,
        return_tensors="pt",
    )
    frames = int(padded.attention_mask.sum())
    assert frames == 101
    torch.testing.assert_close(
        request.audio_features[0], padded.input_features[0, :, :frames]
    )
    assert [clip.shape[1] for clip in request.audio_features] == [101, 1]
    assert len(request.audio_starts) == 2
    assert ids.count(processor.audio_pad_id) == 15
    for start, count in zip(request.audio_starts, (14, 1), strict=True):
        assert ids[start : start + count] == [processor.audio_pad_id] * count


@pytest.mark.parametrize("prompt", ["none", "<audio><audio>", "<audio><|audio_pad|>"])
def test_audio_placeholder_mismatch(
    processor: TranslationProcessor, prompt: str
) -> None:
    with pytest.raises(ValueError, match="placeholder"):
        processor.encode_audio(TranslationRequest(), prompt, [torch.ones(200)])


def test_short_clip_and_trailing_silence() -> None:
    assert speech_windows([(0.0, 59.9)], 61.0) == [(0.0, 60.0)]
    windows = SubtitleWindows(torch.zeros(32000), [(0.5, 1.25)])
    assert windows.current_clip().numel() == 12000
    assert windows.render("[00:00.25-00:01.50]\n原文\nText") == [
        "[00:00.75-00:01.25]\n原文\nText"
    ]
    assert windows.history == []
    windows.append("[00:00.25-00:01.50]\n原文\nText")
    assert windows.history == ["原文\nText"]


@pytest.mark.parametrize(
    ("seconds", "last", "outside"),
    [
        (0.8, "00:00.10", "00:01.00"),
        (23.2, "00:23.01", "00:24.50"),
        (60, "00:59.21", "01:00.00"),
    ],
)
def test_window_stops_at_the_first_impossible_cue(
    seconds: float, last: str, outside: str
) -> None:
    windows = SubtitleWindows(torch.empty(0), [(14.0, 14.0 + seconds)])
    pattern = windows.stop_regex()
    assert len(pattern.encode()) <= 256
    assert re.search(pattern, f"[{last}-01:00.00]") is None
    assert re.search(pattern, f"[{outside}-01:01.00]")
    assert re.search(pattern, "[00:60.15-00:60.96]")
    assert re.search(pattern, f"[{outside}-") is None
    before = f"[{last}-01:00.00]\n最后一句\nLast sentence"
    assert windows.render(before + f"\n[{outside}-01:01.00]") == windows.render(before)


def test_subtitle_prompt_uses_recent_history_and_correct_target_set() -> None:
    windows = SubtitleWindows(
        torch.empty(0), [], history=["two", "three", "four", "five", "six"]
    )
    prompt = subtitle_prompt("pt", ["one"], [], windows, True)
    assert prompt.startswith("<audio>\n[Context]\ntwo\nthree\nfour\nfive\nsix\n\n")
    assert "Portuguese translation" in prompt
    with pytest.raises(ValueError, match="target language"):
        subtitle_prompt("pt", [], [], windows, False)


def test_unknown_dubbing_layout_is_not_an_echo_package(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type":"dubbing_bridge"}')
    assert try_resolve_arch_from_raw_config(str(tmp_path)) is None


def test_unrecognized_dcp_metadata_is_not_loaded(tmp_path: Path) -> None:
    (tmp_path / ".metadata").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="metadata"):
        load_dubbing_audio(tmp_path)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_encoder_keeps_full_clip_boundaries(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=256,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=512,
        downsample_hidden_size=16,
        output_dim=64,
    )
    (tmp_path / "audio_config.json").write_text(config.to_json_string(use_diff=False))
    reference = Qwen3OmniMoeAudioEncoder(config).eval()
    save_file(reference.state_dict(), tmp_path / "audio_tower.safetensors")
    save_file({"proj.weight": torch.eye(64)}, tmp_path / "connector.safetensors")
    model = IndexFrontend(tmp_path, "cuda:0")
    reference.to("cuda:0", torch.bfloat16)
    with torch.inference_mode():
        clips = [torch.randn(128, frames) for frames in (843, 20, 214)]
        result = model.encode_clips(clips)
        for feature, output in zip(clips, result, strict=True):
            frames = feature.shape[1]
            count = qwen3_asr_num_audio_tokens(frames)
            expected = reference(
                input_features=feature.to("cuda:0", torch.bfloat16),
                feature_lens=torch.tensor([frames], device="cuda"),
                cu_seqlens=torch.tensor([0, count], dtype=torch.int32, device="cuda"),
            ).last_hidden_state
            assert output.shape == (count, 64)
            torch.testing.assert_close(output, expected, atol=0.005, rtol=0.01)
        other = model.encode_clips([clips[0], clips[1], torch.zeros_like(clips[2])])
        torch.testing.assert_close(result[0], other[0])
        torch.testing.assert_close(result[1], other[1])
