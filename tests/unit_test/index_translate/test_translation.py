# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for Index packages, audio spans, subtitle and translation output."""

import base64
import io
import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.sampling_params import SamplingParams
from silero_vad import get_speech_timestamps, load_silero_vad
from tokenizers.pre_tokenizers import ByteLevel
from transformers import Qwen2Tokenizer
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.index_translate import IndexRequestError
from sglang_omni.models.index_translate.config import IndexTranslatePipelineConfig
from sglang_omni.models.index_translate.frontend import (
    IndexFrontend,
    load_dubbing_audio,
)
from sglang_omni.models.index_translate.loop_guard import (
    VerifyLoopGuard,
    loop_continuation,
)
from sglang_omni.models.index_translate.media import (
    audio_source,
    decode_clip,
    dubbing_clip,
    prepare_asr_audio,
    recognition_windows,
    subtitle_clip,
)
from sglang_omni.models.index_translate.package import OmniPackage
from sglang_omni.models.index_translate.requests import (
    SpeechTranscript,
    TranslationOptions,
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import TranslationRunner
from sglang_omni.models.index_translate.sglang_model import (
    dequantize_shared_expert_gates,
    language_weights,
)
from sglang_omni.models.index_translate.speech_detection import SpeechDetector
from sglang_omni.models.index_translate.stages import (
    TranslationEngine,
    TranslationResult,
    create_executor,
    next_stage,
)
from sglang_omni.models.index_translate.stages import (
    stream_done_targets as translation_stream_done,
)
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
from sglang_omni.serve.transcription_chunking import plan_audio_chunks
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
    ("architecture", "name"),
    [
        ("Qwen3_5ForConditionalGeneration", "Index-Translate-omni-9B-FP8"),
        ("Qwen3_5MoeForConditionalGeneration", "Index-Translate-omni-35B-FP8"),
    ],
)
def test_fp8_release_is_recognized_by_its_manifest(
    tmp_path: Path, architecture: str, name: str
) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    (tmp_path / "package-manifest.json").write_text(json.dumps({"name": name}))
    assert (
        resolve_config_cls_for_model_path(str(tmp_path)) is IndexTranslatePipelineConfig
    )


def test_fp8_package_finds_visual_shards_next_to_the_language_weights(
    tmp_path: Path,
) -> None:
    manifest = {"model": "35BA3BOMNI", "format": "FP8"}
    (tmp_path / "package-manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.norm.weight": "model-00002-of-00002.safetensors",
                    "model.visual.pos_embed.weight": "model-00001-of-00002.safetensors",
                }
            }
        )
    )
    package = OmniPackage.read(tmp_path)
    assert package is not None
    assert (package.scale, package.language) == ("35B", tmp_path)
    assert package.visual_files == [tmp_path / "model-00001-of-00002.safetensors"]
    (tmp_path / "package-manifest.json").write_text(
        json.dumps({**manifest, "format": "FP4"})
    )
    with pytest.raises(ValueError, match="not FP4"):
        OmniPackage.read(tmp_path)


def test_fp8_shared_expert_gate_applies_its_scale() -> None:
    gate = "model.layers.3.mlp.shared_expert_gate"
    stored = torch.tensor([[0.5, -1.5, 2.0]], dtype=torch.float8_e4m3fn)
    loaded = dict(
        dequantize_shared_expert_gates(
            [
                (f"{gate}.weight", stored),
                (f"{gate}.weight_scale", torch.tensor([[0.25]])),
                ("model.layers.4.mlp.shared_expert_gate.weight", torch.ones(1, 3)),
            ]
        )
    )
    assert loaded[f"{gate}.weight"].tolist() == [[0.125, -0.375, 0.5]]
    assert f"{gate}.weight_scale" not in loaded
    assert loaded["model.layers.4.mlp.shared_expert_gate.weight"].tolist() == [[1] * 3]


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


@pytest.mark.parametrize("width", range(1, 17))
def test_verify_guard_matches_the_host_guard_on_every_row(width: int) -> None:
    """Every verify row sees the committed output and the drafts before it."""
    generator = torch.Generator().manual_seed(width)
    vocabulary, block, digits = 40, 4, frozenset({3, 5})
    guard = VerifyLoopGuard(4, digits, "cpu")
    slots = torch.tensor([3, 1])
    phrases = torch.randint(0, 20, (2, width), generator=generator)
    streams = phrases.repeat(1, 80 // width + 1)[:, :80]
    # A single changed token ends the loop, and the second request repeats a digit.
    streams[0, 55] = 30
    if width == 1:
        streams[1] = 3
    else:
        pass
    outputs = [stream[:1].tolist() for stream in streams]
    guard.restart(slots, [[], []], streams[:, 0])
    looping = 0
    while max(map(len, outputs)) + block <= streams.shape[1]:
        inputs = torch.stack(
            [
                stream[len(output) - 1 : len(output) - 1 + block]
                for stream, output in zip(streams, outputs, strict=True)
            ]
        )
        logits = torch.zeros(2, block, vocabulary)
        guard.block_loops(logits, slots, inputs, torch.tensor([True, True]))
        for row, output in enumerate(outputs):
            for column in range(block):
                prefix = output + inputs[row, 1 : column + 1].tolist()
                token = loop_continuation(prefix, digit_ids=digits)
                expected = torch.zeros(vocabulary)
                if token is not None:
                    expected[token] = -torch.inf
                    looping += 1
                else:
                    pass
                torch.testing.assert_close(logits[row, column], expected)
        lengths = torch.randint(1, block + 1, (2,), generator=generator)
        guard.commit(slots, inputs.roll(-1, 1), lengths.clamp(max=block - 1))
        for row, output in enumerate(outputs):
            output.extend(inputs[row, 1 : 1 + min(int(lengths[row]), block - 1)])
            outputs[row] = [int(token) for token in output]
    assert looping > 0


def test_verify_guard_resumes_a_retracted_request_and_skips_other_rows() -> None:
    guard = VerifyLoopGuard(2, frozenset(), "cpu")
    guard.restart(torch.tensor([1, 0]), [[4] * 3, [4] * 3], torch.tensor([4, 4]))
    logits = torch.zeros(2, 1, 8)
    guard.block_loops(
        logits,
        torch.tensor([1, 0]),
        torch.tensor([[4], [4]]),
        torch.tensor([True, False]),
    )
    assert logits[0, 0, 4] == -torch.inf
    assert torch.isfinite(logits[1]).all()


def test_bundled_mtp_layer_becomes_the_draft(tmp_path: Path) -> None:
    engine = TranslationEngine()
    engine.checkpoint_dir = str(tmp_path)
    plain: dict[str, object] = {}
    engine.adjust_overrides(plain)
    assert plain == {} and not engine.uses_draft
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"model.norm.weight": "a"}}))
    with pytest.raises(ValueError, match="no MTP layer"):
        engine.adjust_overrides({"speculative_algorithm": "NEXTN"})
    index.write_text(json.dumps({"weight_map": {"mtp.fc.weight": "a"}}))
    with pytest.raises(ValueError, match="NEXTN"):
        engine.adjust_overrides({"speculative_algorithm": "DFLASH"})
    overrides: dict[str, object] = {
        "speculative_algorithm": "NEXTN",
        "speculative_num_steps": 2,
    }
    engine.adjust_overrides(overrides)
    assert overrides["speculative_draft_model_path"] == str(tmp_path)
    assert overrides["speculative_num_draft_tokens"] == 3
    assert engine.infra_kwargs() == {
        "supports_speculative_decoding": True,
        "enable_async_decode": True,
    }


@pytest.mark.parametrize("revision", [None, "pinned"])
def test_engine_revision_selects_the_snapshot(
    monkeypatch: pytest.MonkeyPatch, revision: str | None
) -> None:
    """The bundled MTP recipe pins the target, so the stage must load that revision."""
    resolved: list[str] = []
    monkeypatch.setattr(
        "sglang_omni.models.index_translate.stages.resolve_model_path",
        lambda repo, revision: Path(f"/cache/{repo}/{revision}"),
    )
    monkeypatch.setattr(
        TranslationEngine, "build", lambda self, path, **kwargs: resolved.append(path)
    )
    create_executor(
        "repo", dtype="bfloat16", server_args_overrides={"revision": revision}
    )
    assert resolved == ["repo" if revision is None else "/cache/repo/pinned"]


def test_whole_recording_vad_matches_the_streaming_model() -> None:
    """All windows run at once, with the context and recurrent state of the released loop."""
    samples, rate = sf.read(
        Path(__file__).parents[3] / "Voxt/testdata/eval/zh-plain-1.wav", dtype="float32"
    )
    assert rate == 16000
    speech = torch.from_numpy(samples)
    detector, streaming = SpeechDetector(), load_silero_vad()
    for clip in (speech, speech[:700], torch.cat([speech, torch.zeros(48000), speech])):
        expected = get_speech_timestamps(
            clip, streaming, sampling_rate=16000, return_seconds=True
        )
        assert detector.spans(clip) == [(s["start"], s["end"]) for s in expected]
        streaming.reset_states()
        padded = torch.nn.functional.pad(clip, (0, -len(clip) % 512))
        torch.testing.assert_close(
            detector.probabilities(clip),
            torch.cat([streaming(window, 16000)[0] for window in padded.split(512)]),
            atol=1e-4,
            rtol=0,
        )
    assert detector.spans(speech[:0]) == []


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
    tokenizer = Qwen2Tokenizer(
        vocab={char: i for i, char in enumerate(sorted(ByteLevel.alphabet()))},
        extra_special_tokens=["<|audio_pad|>", "<|im_end|>"],
        chat_template="{{ messages[0].content }}",
    )
    directory = tmp_path / "llm"
    tokenizer.save_pretrained(directory)
    (directory / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text", "hidden_size": 4096})
    )
    return TranslationProcessor(directory, 4096, None)


def test_only_omni_coalesces_returning_prefills_during_decode(
    tmp_path: Path, processor: TranslationProcessor
) -> None:
    engine = TranslationEngine()
    engine.result = TranslationResult(processor)
    assert engine.resolve_checkpoint(str(tmp_path)) == str(tmp_path / "llm")
    subtitles = engine.extra_scheduler_kwargs()
    assert not subtitles["prefill_coalesce_after_builds_during_decode"]

    (tmp_path / "release.json").write_text(json.dumps({"scale": "2B"}))
    (tmp_path / "assets/2B").mkdir(parents=True)
    (tmp_path / "assets/2B/runtime-config.json").write_text(
        json.dumps({"visual_file": "visual297.safetensors"})
    )
    assert engine.resolve_checkpoint(str(tmp_path)) == str(tmp_path / "language")
    omni = engine.extra_scheduler_kwargs()
    assert omni["prefill_coalesce_after_builds_during_decode"]
    assert omni["prefill_coalesce_wait_ms"] > subtitles["prefill_coalesce_wait_ms"]


@pytest.mark.parametrize("limit", [12, 1024])
def test_speech_translation_reuses_engine_without_streaming_the_transcript(
    processor: TranslationProcessor,
    limit: int,
) -> None:
    wav = io.BytesIO()
    sf.write(wav, np.ones(16000), 16000, format="WAV")
    payload = StagePayload(
        "speech",
        OmniRequest(
            inputs={"audio_bytes": wav.getvalue()},
            params={
                "language": "zh",
                "task": "translate",
                "stream": True,
                "max_new_tokens": limit,
                "repetition_penalty": 1.15,
            },
        ),
        {},
    )
    result = TranslationResult(processor)
    speech = processor(payload)
    assert speech.is_default_asr and speech.only_translation
    assert speech.max_new_tokens == max(256, limit)
    assert speech.req.sampling_params.repetition_penalty == 1.0
    speech.output_ids = processor.tokenizer.encode("原文")
    assert not result(
        "speech", speech, RequestOutput(request_id="speech", data=speech.output_ids[0])
    )
    assert not result.flush("speech", speech)
    intermediate = result.complete(speech)
    assert isinstance(intermediate.data, SpeechTranscript)
    assert intermediate.data.text == "原文"
    assert intermediate.data.instruction().endswith(intermediate.data.text)
    assert next_stage("speech", intermediate) == "translate"
    assert not translation_stream_done("speech", intermediate)

    text = processor(intermediate)
    assert text.language == "en" and not text.is_default_asr
    assert text.duration_s == 1.0 and text.max_new_tokens == limit
    assert text.req.sampling_params.repetition_penalty == 1.15
    assert text.audio_features == []
    text.output_ids = processor.tokenizer.encode("Source text")
    final = result.complete(text)
    assert next_stage("speech", final) == "text"
    assert translation_stream_done("speech", final) == ["text"]
    assert final.data["text"] == "Source text"
    assert final.data["usage"]["prompt_tokens"] == len(speech.input_ids) + len(
        text.input_ids
    )
    assert final.data["usage"]["completion_tokens"] == len(speech.output_ids) + len(
        text.output_ids
    )


@pytest.mark.parametrize(
    ("language", "parts", "joined"),
    [
        ("en", ("First.", "Second."), "First. Second."),
        ("zh", ("首句。", "次句。"), "首句。次句。"),
    ],
)
@pytest.mark.parametrize("task", ["translate", "transcribe"])
def test_long_speech_preserves_duration_usage_and_stream_boundaries(
    processor: TranslationProcessor,
    language: str,
    parts: tuple[str, str],
    joined: str,
    task: str,
) -> None:
    audio = io.BytesIO()
    sf.write(audio, np.full(70 * 16000, 0.1), 16000, format="WAV")
    payload = StagePayload(
        "clip",
        OmniRequest(
            inputs={"audio_bytes": audio.getvalue()},
            params={
                "language": language,
                "task": task,
                "stream": True,
                "max_new_tokens": 32,
            },
        ),
        {},
    )
    result = TranslationResult(processor)
    prompts = completions = 0
    received = []
    for i, words in enumerate(parts):
        entry = processor(payload)
        assert entry.is_default_asr
        assert 0 < entry.audio_features[0].shape[-1] <= 6000
        assert entry.max_new_tokens == (
            256 if task == "translate" else 32 - completions
        )
        entry.output_ids = processor.tokenizer.encode(words)
        for token in entry.output_ids:
            emitted = result(
                "clip", entry, RequestOutput(request_id="clip", data=token)
            )
            received.extend(part.data["text"] for part in emitted)
        received.extend(part.data["text"] for part in result.flush("clip", entry))
        prompts += len(entry.input_ids)
        completions += len(entry.output_ids)
        payload = result.complete(entry)
        if i == 0:
            assert not translation_stream_done("clip", payload)
            assert next_stage("clip", payload) == "translate"
            payload.request.inputs = {"audio_bytes": b"already decoded"}
        else:
            pass

    if task == "translate":
        assert not received
        assert payload.data.text == joined
        target = processor(payload)
        assert not target.audio_features
        assert target.max_new_tokens == 32
        target.output_ids = processor.tokenizer.encode("Result")
        prompts += len(target.input_ids)
        completions += len(target.output_ids)
        payload = result.complete(target)
        assert payload.data["text"] == "Result"
    else:
        assert "".join(received) == payload.data["text"] == joined
    assert next_stage("clip", payload) == "text"
    assert translation_stream_done("clip", payload) == ["text"]
    assert payload.data["duration_s"] == 70.0
    assert payload.data["usage"]["prompt_tokens"] == prompts
    assert payload.data["usage"]["completion_tokens"] == completions


def test_short_recognition_budget_ends_a_long_stream(
    processor: TranslationProcessor,
) -> None:
    audio = io.BytesIO()
    sf.write(audio, np.full(65 * 16000, 0.1), 16000, format="WAV")
    payload = StagePayload(
        "clip",
        OmniRequest(
            inputs={"audio_bytes": audio.getvalue()},
            params={"language": "en", "stream": True, "max_new_tokens": 3},
        ),
        {},
    )
    entry = processor(payload)
    entry.output_ids = processor.tokenizer.encode("One")
    entry.finish_reason = "length"
    final = TranslationResult(processor).complete(entry)
    assert next_stage("clip", final) == "text"
    assert final.data["finish_reason"] == "length"
    assert final.data["text"] == "One"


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
    ids = processor.tokenizer.encode("[00:00.10-00:01.20]\n原文\nTranslation")
    for index, _ in enumerate(windows.spans):
        request = TranslationRequest(
            stage_payload=payload, output_ids=ids, input_ids=torch.ones(2)
        )
        assert (
            result("sub", request, RequestOutput(request_id="sub", data=ids[0])) == []
        )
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


@pytest.mark.parametrize("level", [0.005, 0.02, 0.25])
def test_dubbing_conditions_only_quiet_inputs_and_preserves_rate(level: float) -> None:
    stream = io.BytesIO()
    samples = level * np.sin(2 * np.pi * np.arange(24000) / 24)
    sf.write(stream, samples, 24000, format="WAV", subtype="FLOAT")
    raw = stream.getvalue()
    reference, speech = dubbing_clip(raw, 30, tail_seconds=0.25)
    restored, rate = sf.read(io.BytesIO(reference))
    assert rate == 24000 and len(speech) == 16000
    assert np.abs(restored).max() == pytest.approx(0.05 if level < 0.01 else level)
    assert (reference == raw) == (level >= 0.01)
    np.testing.assert_allclose(speech, decode_clip(reference), atol=1e-6)


@pytest.mark.parametrize("level", [0.005, 0.25])
@pytest.mark.parametrize("tail_seconds", [0.25, 0.5])
def test_dubbing_keeps_the_same_speech_for_both_stages(
    level: float, tail_seconds: float
) -> None:
    stream = io.BytesIO()
    # A quiet room can have a persistent noise floor around 28 dB below speech.
    quiet = np.full(48000, 0.04 * level)
    speech_block = np.full(24000, level)
    samples = np.concatenate([quiet, speech_block, quiet, speech_block, quiet])
    sf.write(stream, samples, 24000, format="WAV", subtype="FLOAT")
    reference, speech = dubbing_clip(stream.getvalue(), 30, tail_seconds=tail_seconds)
    restored, rate = sf.read(io.BytesIO(reference))
    assert rate == 24000
    active = np.flatnonzero(restored > 0.5 * np.max(restored))
    assert active[0] / rate == pytest.approx(0.25, abs=0.05)
    assert (len(restored) - active[-1]) / rate == pytest.approx(tail_seconds, abs=0.05)
    np.testing.assert_allclose(speech, decode_clip(reference), atol=1e-6)
    assert np.max(restored[rate * 2 : rate * 3]) == pytest.approx(
        0.04 * np.max(restored)
    )
    assert b"PEAK" not in reference[: reference.index(b"data")]
    assert np.max(restored) == pytest.approx(0.05 if level < 0.01 else level)


def test_silence_cannot_condition_dubbing() -> None:
    stream = io.BytesIO()
    sf.write(stream, np.zeros(16000), 16000, format="WAV")
    with pytest.raises(IndexRequestError, match="non-silent"):
        dubbing_clip(stream.getvalue(), 30, tail_seconds=0.25)


def test_pending_decode_cannot_skip_a_speech_loop(
    processor: TranslationProcessor,
) -> None:
    row = TranslationRequest(
        stage_payload=StagePayload("loop", OmniRequest(inputs={}), {}),
        is_default_asr=True,
    )
    processor.finish(row, [1], SamplingParams(max_new_tokens=128))
    row.req.omni_data = row
    batch = SimpleNamespace(reqs=[row.req])
    runner = object.__new__(TranslationRunner)
    for width in range(1, 17):
        pattern = list(range(width))
        sequence = pattern * (4 if width == 1 else max(3, (12 + width - 1) // width))
        row.req.output_ids = sequence[:-2]
        assert runner.lookahead_eligible(batch)
        row.req.output_ids = sequence[:-1]
        assert not runner.lookahead_eligible(batch)
        assert loop_continuation(row.req.output_ids) is None
        row.req.output_ids.append(100)
        assert runner.lookahead_eligible(batch)
        row.req.output_ids = sequence
        assert loop_continuation(row.req.output_ids) == 0
        assert not runner.lookahead_eligible(batch)
    row.is_default_asr = False
    assert runner.lookahead_eligible(batch)
    row.only_translation = True
    assert not runner.lookahead_eligible(batch)
    row.req.output_ids = []
    row.req.sampling_params.repetition_penalty = 1.1
    assert not runner.lookahead_eligible(batch)


@pytest.mark.parametrize("transcribe", [True, False])
def test_speech_guard_changes_only_the_looping_default_request(
    processor: TranslationProcessor, transcribe: bool
) -> None:
    rows = []
    for index, (guard, repeats) in enumerate(((True, 4), (False, 12), (True, 3))):
        payload = StagePayload(str(index), OmniRequest(inputs={}), {})
        request = TranslationRequest(
            stage_payload=payload,
            is_default_asr=guard and transcribe,
            only_translation=guard and not transcribe,
        )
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


@pytest.mark.parametrize(
    "digits,allowed",
    [
        ("10000", True),
        ("99999999999", True),
        ("111111111111", False),
        ("202020202020", False),
    ],
)
@pytest.mark.parametrize("transcribe", [True, False])
def test_speech_loop_guard_preserves_numbers(
    processor: TranslationProcessor, digits: str, allowed: bool, transcribe: bool
) -> None:
    row = TranslationRequest(
        stage_payload=StagePayload("number", OmniRequest(inputs={}), {}),
        is_default_asr=transcribe,
        only_translation=not transcribe,
    )
    processor.finish(row, [1], SamplingParams(max_new_tokens=64))
    row.req.output_ids = processor.tokenizer.encode(digits, add_special_tokens=False)
    blocked = loop_continuation(row.req.output_ids)
    assert blocked is not None
    scores = torch.zeros((1, len(processor.tokenizer)))
    runner = object.__new__(TranslationRunner)
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=scores),
        [SchedulerRequest("number", data=row)],
    )
    expected = torch.zeros_like(scores)
    if not allowed:
        expected[0, blocked] = -torch.inf
    else:
        pass
    torch.testing.assert_close(scores, expected)
    row.req.omni_data = row
    row.req.output_ids = row.req.output_ids[:-1]
    assert runner.lookahead_eligible(SimpleNamespace(reqs=[row.req])) is allowed


@pytest.mark.parametrize("task", ["transcribe", "translate"])
@pytest.mark.parametrize("scale,language", [("2B", "zh"), ("9B", "en"), ("35B", "zh")])
def test_asr_timestamps_only_blocked_at_the_start(
    processor: TranslationProcessor,
    task: str,
    scale: str,
    language: str,
) -> None:
    processor.scale = scale
    rows = []
    for started, prompt in (
        (False, ""),
        (True, ""),
        (False, "Transcribe with timestamps."),
    ):
        payload = StagePayload(
            str(len(rows)),
            OmniRequest(
                inputs={}, params={"language": language, "task": task, "prompt": prompt}
            ),
            {},
        )
        request = TranslationRequest(stage_payload=payload)
        processor.omni_audio_prompt(request, TranslationOptions(), [])
        processor.finish(request, [1], SamplingParams(max_new_tokens=32))
        request.req.output_ids = [1] if started else []
        rows.append(SchedulerRequest(payload.request_id, data=request))
    scores = torch.zeros((3, len(processor.tokenizer)))
    expected = scores.clone()
    expected[0, processor.tokenizer.encode("[")[0]] = -torch.inf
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
        assert request.is_default_asr
        assert request.only_translation == (task == "translate")
        assert prompt.count("<audio>") == 1
    custom = TranslationRequest(stage_payload=payload)
    processor.omni_audio_prompt(
        custom, TranslationOptions(), [{"role": "user", "content": "<audio> Custom"}]
    )
    assert not custom.is_default_asr


@pytest.mark.parametrize(("scale", "factor"), [("9B", 1.02), ("35B", 1.01)])
@pytest.mark.parametrize(
    "language,penalty,automatic",
    [
        ("en", None, False),
        ("en", 1.1, False),
        ("zh", None, True),
        ("zh", 1.0, False),
        ("zh", 1.1, False),
    ],
)
def test_asr_respects_explicit_repetition_penalty(
    processor: TranslationProcessor,
    scale: str,
    factor: float,
    language: str,
    penalty: float | None,
    automatic: bool,
) -> None:
    processor.scale = scale
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(bytes(2 * 16000))
    request = OmniRequest(
        inputs={"audio_bytes": buffer.getvalue()}, params={"language": language}
    )
    if penalty is not None:
        request.params["repetition_penalty"] = penalty
    else:
        pass
    built = processor(StagePayload("utterance", request, {}))
    assert built.req.tokenizer is processor.tokenizer
    assert built.req.sampling_params.repetition_penalty == (penalty or 1.0)
    assert built.asr_penalty == (factor if automatic else None)
    # A draft applies the same penalty through the shared verify rows.
    processor.uses_draft = True
    drafted = processor(StagePayload("utterance", request, {}))
    assert drafted.asr_penalty is None
    assert drafted.req.sampling_params.repetition_penalty == (
        factor if automatic else penalty or 1.0
    )


@pytest.mark.parametrize("factor", [1.02, 1.01])
def test_asr_penalty_follows_the_request_before_host_commit(factor: float) -> None:
    runner = object.__new__(TranslationRunner)
    chinese = SchedulerRequest("zh", data=TranslationRequest(asr_penalty=factor))
    english = SchedulerRequest("en", data=TranslationRequest())
    fresh = SchedulerRequest("new", data=TranslationRequest(asr_penalty=factor))

    def sample(rows: list[SchedulerRequest], ids: list[int]) -> torch.Tensor:
        logits = torch.tensor([[1.0, -2.0, 3.0]] * len(rows))
        tokens = torch.tensor(ids, dtype=torch.int32)
        with patch.object(ModelRunner, "sample_next_token_ids", return_value=tokens):
            runner.sample_next_token_ids(
                LogitsProcessorOutput(next_token_logits=logits),
                SimpleNamespace(),
                None,
                rows,
            )
        return logits

    raw = torch.tensor([1.0, -2.0, 3.0])
    torch.testing.assert_close(sample([chinese, english], [1, 1]), raw.repeat(2, 1))
    batch = sample([english, fresh, chinese], [1, 0, 2])
    torch.testing.assert_close(batch[:2], raw.repeat(2, 1))
    torch.testing.assert_close(batch[2], torch.tensor([1.0, -2 * factor, 3.0]))
    batch = sample([chinese, fresh], [1, 2])
    torch.testing.assert_close(
        batch, torch.tensor([[1.0, -2 * factor, 3 / factor], [1 / factor, -2.0, 3.0]])
    )


def test_long_transcriptions_use_the_shared_chunk_planner() -> None:
    pipeline = IndexTranslatePipelineConfig(model_path="index-translate")
    policy = pipeline.resolved_audio_chunking
    assert policy.allow_audio_chunking
    assert policy.max_native_clip_s == policy.max_total_audio_s == 300
    assert policy.max_audio_clip_s == 60
    assert policy.max_concurrent_chunks == 2
    waveform = np.full(70 * 16000, 0.1, dtype=np.float32)
    waveform[52 * 16000 : 53 * 16000] = 0
    buffer = io.BytesIO()
    sf.write(buffer, waveform, 16000, format="WAV")
    plan = plan_audio_chunks(buffer.getvalue(), policy)
    assert plan is not None
    assert 52 < plan.spans[0].end_s < 53
    assert plan.spans[0].end_sample == len(recognition_windows(waveform)[0])


@pytest.mark.parametrize(
    ("task", "prompt", "language", "scale", "constrained"),
    [
        ("transcribe", "", "zh", "2B", True),
        ("transcribe", "", "zh", "9B", True),
        ("translate", "", "zh", "9B", True),
        ("transcribe", "Transcribe verbatim.", "zh", "9B", False),
        ("transcribe", "", "en", "2B", True),
        ("transcribe", "", "en", "9B", True),
        ("transcribe", "", "zh", "35B", False),
        ("translate", "", "zh", "35B", False),
        ("transcribe", "Please include timestamps.", "zh", "35B", False),
        ("transcribe", "", "en", "35B", False),
        ("transcribe", "Please use multiple lines.", "zh", "2B", False),
        ("translate", "", "zh", "2B", True),
        ("translate", "Translate directly.", "zh", "2B", False),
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
    assert (translation.asr_penalty is not None) == (
        scale in ("9B", "35B") and language == "zh" and not prompt
    )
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


@pytest.mark.parametrize(
    "scale,default,peak,expected",
    [
        ("9B", True, 0.004, 0.1),
        ("35B", True, 0.004, 0.1),
        ("35B", False, 0.004, 0.004),
        ("9B", False, 0.004, 0.004),
        ("2B", True, 0.004, 0.004),
        ("9B", True, 0.1, 0.1),
        ("9B", True, 1e-4, 1e-4),
        ("9B", True, 0.0, 0.0),
    ],
)
def test_quiet_recognition_preserves_silence_and_explicit_prompts(
    processor: TranslationProcessor,
    scale: str,
    default: bool,
    peak: float,
    expected: float,
) -> None:
    processor.scale = scale
    samples = torch.tensor([0.0, 1.0, 0.0, -1.0]).repeat(2000)
    request = TranslationRequest(is_default_asr=default)
    reference = TranslationRequest()
    processor.encode_audio(request, "<audio>", [samples * peak])
    processor.encode_audio(reference, "<audio>", [samples * expected])
    assert request.duration_s == 0.5
    # The scaled float32 samples can differ by one ULP before log-mel extraction.
    torch.testing.assert_close(
        request.audio_features[0], reference.audio_features[0], rtol=1e-5, atol=5e-5
    )


@pytest.mark.parametrize("floor", [0.0, 1e-4])
def test_default_asr_limits_silent_tail_but_keeps_duration(
    processor: TranslationProcessor, floor: float
) -> None:
    clip = torch.full((3 * 16000,), floor)
    clip[:16000] = 0.2
    for default, expected in [(True, 125), (False, 300)]:
        request = TranslationRequest(is_default_asr=default)
        processor.encode_audio(request, "<audio>", [clip])
        assert request.duration_s == 3
        assert request.audio_features[0].shape[1] == expected


@pytest.mark.parametrize(
    "scale,default,spoken_s,frames",
    [
        ("2B", True, 1, 200),
        ("2B", True, 5, 900),
        ("2B", False, 1, 500),
        ("9B", True, 1, 500),
        ("35B", True, 1, 500),
    ],
)
def test_short_phrase_with_long_background_margins(
    processor: TranslationProcessor,
    scale: str,
    default: bool,
    spoken_s: int,
    frames: int,
) -> None:
    processor.scale = scale
    room = torch.full((32000,), 0.003)
    phrase = torch.full((spoken_s * 16000,), 0.2)
    request = TranslationRequest(is_default_asr=default)
    processor.encode_audio(request, "<audio>", [torch.cat([room, phrase, room])])
    assert request.duration_s == spoken_s + 4
    assert request.audio_features[0].shape[1] == pytest.approx(frames, abs=3)


@pytest.mark.parametrize("side", ["start", "end", "both"])
def test_loud_peak_does_not_discard_quieter_words(side: str) -> None:
    path = Path(__file__).parents[3] / "Voxt/testdata/eval/en-2.wav"
    words = decode_clip(path.read_bytes())
    words *= 0.015 / np.max(np.abs(words))
    room = np.full(16000, 0.0003, dtype=np.float32)
    center = np.full(16000, 0.5, dtype=np.float32)
    left = room if side == "end" else words
    right = room if side == "start" else words
    samples = np.concatenate([left, room, center, room, right])

    np.testing.assert_array_equal(prepare_asr_audio(samples, "2B"), samples)
    stream = io.BytesIO()
    sf.write(stream, samples, 16000, format="WAV", subtype="FLOAT")
    reference, speech = dubbing_clip(stream.getvalue(), 30, tail_seconds=0.25)
    np.testing.assert_array_equal(speech, samples)
    np.testing.assert_array_equal(decode_clip(reference), samples)


def test_default_asr_preserves_quiet_speech_after_a_pause(
    processor: TranslationProcessor,
) -> None:
    clip = torch.zeros(3 * 16000)
    clip[:16000] = 0.5
    clip[-8000:] = 0.0003
    request = TranslationRequest(is_default_asr=True)
    processor.encode_audio(request, "<audio>", [clip])
    assert request.audio_features[0].shape[1] == 300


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
