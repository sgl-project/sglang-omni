# SPDX-License-Identifier: Apache-2.0
"""Tests for AmphionLive-1.0 spec, prompt layout, and Stage 0 perception."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import sglang_omni.audio.vad as vad
import sglang_omni.models.amphionlive.perception as perception_module
from sglang_omni.audio.encoder_state_pool import (
    EncoderPoolLayout,
    EncoderStateSlot,
    encode_pooled_encoder_windows,
)
from sglang_omni.models.amphionlive.perception import (
    ACOUSTIC_CACHE_RESET_CONTROL,
    LISTENING_RMS_THRESHOLD,
    TALKING_OVER_RMS_THRESHOLD,
    AmphionLiveEncoderStatePool,
    CapturedEncoderBatch,
    EncoderGraphRunner,
    PerceptionHooks,
    PerceptionSessionState,
    SpeechActivityDetector,
    StreamingMelExtractor,
    create_perception_scheduler,
    load_nemotron_encoder,
    parse_insert_payload,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    DECODE_PRESET_V4_1,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    AmphionLiveSpec,
    DecodePresetSpec,
    FrontendContract,
    ModelArchitectureType,
    PromptLanguage,
    PromptProfile,
    SessionPromptLayout,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoderConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.amphionlive_tokenizer import MinimalChatTokenizer

V5_1_CONTRACT_PATH = (
    Path(__file__).parents[3]
    / "sglang_omni/models/amphionlive/assets/frontend_contract_v5_1.json"
)


def write_synthetic_contract(contract_path: Path) -> str:
    system_prompt = "You are a voice agent."
    qa_system_prompt = "You are a helpful voice assistant."
    tool_schemas = [
        {
            "name": "delegate",
            "description": "Delegate task",
            "parameters": {
                "type": "object",
                "required": ["text", "kind"],
                "properties": {
                    "text": {"type": "string"},
                    "kind": {"type": "string"},
                },
            },
        },
        {
            "name": "memory",
            "description": "Save memory",
            "parameters": {
                "type": "object",
                "required": ["op", "text"],
                "properties": {
                    "op": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        },
    ]
    serialized_tools = json.dumps(
        [{"type": "function", "function": schema} for schema in tool_schemas],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    contract_sha = hashlib.sha256(
        f"{system_prompt}\n{serialized_tools}".encode("utf-8")
    ).hexdigest()
    qa_sha = hashlib.sha256(qa_system_prompt.encode("utf-8")).hexdigest()
    payload = {
        "protocol": "duplex_v5_1",
        "delegate_tool_override": {
            "description": "Steer background agent",
            "required": ["text"],
        },
        "system_prompt": system_prompt,
        "qa_system_prompt": qa_system_prompt,
        "tool_schemas": tool_schemas,
        "sha256": contract_sha,
        "qa_sha256": qa_sha,
        "tool_text_rewrites": [["OldApp", "NewApp"]],
    }
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    return contract_sha


def write_synthetic_manifest(
    model_dir: Path,
    *,
    model_type: ModelArchitectureType,
    hidden_size: int,
    vocab_size: int,
    contract_sha: str,
) -> None:
    manifest = {
        "format": "amphionlive_export_v1",
        "model_type": model_type,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "pad_id": 100,
        "im_start_id": 101,
        "im_end_id": 102,
        "tool_open_id": 103,
        "tool_close_id": 104,
        "speech_delay_frames": 1,
        "user_frame_lag": 1,
        "encoder_prime_frames": 76,
        "att_context_size": [56, 1],
        "encoder_dim": 1024,
        "fusion_dim": 1024,
        "fusion_window_frames": 37,
        "open_user_norm": False,
        "yield_audio_config": {
            "audio_dim": 1024,
            "dim": 1024,
            "window_frames": 37,
            "num_layers": 4,
            "num_heads": 8,
            "ffn_mult": 4,
            "null_hidden": True,
        },
        "yield_audio_banded": True,
        "decode_preset": {
            "yield_readout": "real",
            "yield_threshold": 0.03,
            "yield_window": 3,
            "min_user_speech_frames": 3,
            "start_pad_bias": -1.5,
            "bias_window": [10, 38],
        },
        "frontend_contract_sha256": contract_sha,
    }
    (model_dir / "amphionlive.json").write_text(json.dumps(manifest), encoding="utf-8")


def make_session_context(session_id: str) -> SessionContext:
    return SessionContext(
        session_identity=SessionIdentity(id=session_id),
        cancelled=threading.Event(),
        emit=lambda chunk: None,
    )


def make_audio_chunk(
    pcm_bytes: bytes, sequence: int, *, eos: bool = False
) -> TimedChunk:
    return TimedChunk(
        modality="audio",
        t_start_ms=float(sequence * 80),
        duration_ms=80.0 if pcm_bytes else 0.0,
        seq=sequence,
        payload=pcm_bytes,
        format="pcm16",
        eos=eos,
    )


def make_payload(request_id: str) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs=None, params={}),
        data=None,
    )


def make_speech_like_pcm16(num_frames: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    time_axis = torch.arange(num_frames * FRAME_SAMPLES, dtype=torch.float32) / float(
        INPUT_SAMPLE_RATE_HZ
    )
    freq_primary = 180.0 + float(seed % 5) * 45.0
    freq_secondary = 640.0 + float(seed % 7) * 80.0
    waveform = (
        0.2 * torch.sin(2.0 * np.pi * freq_primary * time_axis)
        + 0.1 * torch.sin(2.0 * np.pi * freq_secondary * time_axis)
        + 0.05 * torch.randn(time_axis.shape, generator=generator)
    )
    return (waveform.clamp(-1.0, 1.0) * 32767.0).to(torch.int16)


@pytest.mark.parametrize(
    ("model_type", "hidden_size", "vocab_size", "expected_hybrid"),
    [
        ("qwen3_5_text", 4096, 248320, True),
        ("qwen3", 2560, 151936, False),
        ("qwen3", 2048, 151936, False),
    ],
)
def test_spec_loads_hybrid_and_full_attention_manifests(
    tmp_path: Path,
    model_type: ModelArchitectureType,
    hidden_size: int,
    vocab_size: int,
    expected_hybrid: bool,
) -> None:
    contract_sha = write_synthetic_contract(tmp_path / "frontend_contract.json")
    write_synthetic_manifest(
        tmp_path,
        model_type=model_type,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        contract_sha=contract_sha,
    )
    spec = AmphionLiveSpec.from_model_dir(tmp_path)
    assert spec.model_type == model_type
    assert spec.is_hybrid_backbone is expected_hybrid
    assert spec.hidden_size == hidden_size
    assert spec.vocab_size == vocab_size
    assert spec.left_context_frames == 56
    assert spec.num_lookahead_tokens == 1
    assert spec.yield_audio is not None
    assert spec.yield_audio.null_hidden is True
    overridden = spec.decode_preset.with_overrides(
        {"yield_threshold": 0.12, "bias_window": [4, 20]}
    )
    assert overridden.yield_threshold == pytest.approx(0.12)
    assert overridden.bias_window == (4, 20)

    # Verify contract integrity check rejects tampered prompt content.
    tampered_path = tmp_path / "frontend_contract.json"
    tampered = json.loads(tampered_path.read_text(encoding="utf-8"))
    tampered["system_prompt"] = "Tampered prompt"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        FrontendContract.from_file(tampered_path, expected_sha256=contract_sha)


@pytest.mark.parametrize(
    "model_type,vocab_size,hidden_size,layers,intermediate_size,profile",
    [
        ("qwen3", 151936, 1024, 28, 3072, "training"),
        ("qwen3", 151936, 2048, 28, 6144, "training"),
        ("qwen3", 151936, 2560, 36, 9728, "training"),
        ("qwen3_5_text", 248320, 4096, 32, 12288, "9b_reproduction"),
        ("qwen3", 151936, 1024, None, None, "9b_reproduction"),
    ],
)
def test_checkpoint_prompt_profile(
    tmp_path: Path,
    model_type: ModelArchitectureType,
    vocab_size: int,
    hidden_size: int,
    layers: int | None,
    intermediate_size: int | None,
    profile: PromptProfile,
) -> None:
    """Only released checkpoint shapes use the training tool contract."""
    contract = json.loads(V5_1_CONTRACT_PATH.read_text(encoding="utf-8"))
    (tmp_path / "frontend_contract.json").write_bytes(V5_1_CONTRACT_PATH.read_bytes())
    write_synthetic_manifest(
        tmp_path,
        model_type=model_type,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        contract_sha=contract["sha256"],
    )
    config = {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
    }
    if layers is not None:
        config.update(num_hidden_layers=layers, intermediate_size=intermediate_size)
    else:
        pass
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    layout = SessionPromptLayout.from_spec(
        MinimalChatTokenizer(), AmphionLiveSpec.from_model_dir(tmp_path)
    )
    assert layout.prompt_profile == profile
    training = profile == "training"
    assert layout.delegate_mode == (None if training else "steer")
    delegate, memory = contract["tool_schemas"]
    if training:
        expected_tools = [delegate, memory]
        assert delegate["parameters"]["required"] == ["text", "kind"]
    else:
        override = contract["delegate_tool_override"]
        delegate["description"] = override["description"]
        delegate["parameters"]["required"] = override["required"]
        expected_tools = [delegate]
    page = {
        "name": "page",
        "description": "Open page",
        "parameters": {"type": "object"},
    }
    context = layout.build_session_context(
        {"session_tools": [page]}, mode="delegation", memories=["note"]
    )
    assert context.memories == (() if training else ("note",))
    assert ("Saved memories:" in context.system_text) == (not training)
    assert layout.tool_block(context.tool_selection) == [
        {"type": "function", "function": schema} for schema in [*expected_tools, page]
    ]
    instructed = layout.build_session_context(
        {"instructions": " X "}, mode="delegation"
    )
    assert instructed.system_text == contract["system_prompt"] + "\n\nX"
    assert layout.tool_block(instructed.tool_selection) == [
        {"type": "function", "function": delegate}
    ]


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("profile", ["training", "9b_reproduction"])
def test_session_prompt_text(profile: PromptProfile, language: PromptLanguage) -> None:
    """Frontend-only sessions must not direct the model to delegate."""
    contract = FrontendContract.from_file(V5_1_CONTRACT_PATH)
    layout = SessionPromptLayout(
        MinimalChatTokenizer(), contract, prompt_profile=profile
    )
    qa = contract.qa_system_prompt
    unified = contract.qa_unified_system_prompt
    if profile == "9b_reproduction":
        delegation = (
            "You are a voice agent. You talk with the user; a background coding agent does the work in their workspace.\n"
            "Use an available frontend tool when it directly and fully satisfies the user's request. Use delegate for workspace tasks, "
            "and for looking things up (the web, live or recent information, specific facts, or anything the user asks to search), "
            "when the available frontend tools cannot fully handle them. Follow each tool's description and input schema."
            if language == "en"
            else "你是一个语音智能体。你负责和用户对话，后台的编程智能体在用户的工作区里完成实际工作。\n"
            "当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前端工具无法完整处理的工作区任务，"
            "以及需要查找的信息（网上、实时或最新的信息、具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述和输入 schema 调用。"
        )
    elif language == "zh":
        qa = "你是一名乐于助人的语音助手。你通过语音与用户交谈，直接回答用户的问题。"
        delegation = (
            "你是一个编程助手的语音。你负责和用户对话，后台的编程智能体在用户的工作区里完成实际工作。\n"
            "输入包括：用户的语音；[USER TEXT #n] 表示用户输入或粘贴的文字，[USER TEXT #n SUMMARY] 表示长粘贴的摘要；"
            "[USER IMAGE #n] 表示图片；[USER TYPING]；以及智能体发来的 <tool_response> 事件：进度，或结果（done、failed 或 stopped）。\n"
            "当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前端工具无法完整处理的工作区任务，"
            "以及需要查找的信息（网上、实时或最新的信息、具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述和输入 schema 调用。"
        )
        unified = (
            "用户通过语音和你交谈，你直接回答他们的问题。\n"
            "输入：用户语音；[USER TEXT #n] 为输入或粘贴的文本，长粘贴为 [USER TEXT #n SUMMARY]；[USER IMAGE #n] 为图片；[USER TYPING]。\n"
            "当某个可用的工具能直接、完整地满足用户的请求时，使用该工具。按照每个工具的描述和输入 schema 调用。"
        )
    else:
        delegation = contract.system_prompt
    assert layout.system_text("qa", language=language) == qa
    assert layout.tool_block(False) is None
    assert layout.system_text("delegation", language=language) == delegation
    context = layout.build_session_context(
        {
            "session_tools": [
                {
                    "name": "page",
                    "description": "Open page",
                    "parameters": {"type": "object"},
                }
            ],
            "without_tools": ["delegate"],
        },
        mode="delegation",
        language=language,
    )
    assert context.system_text == unified
    tools = layout.tool_block(context.tool_selection)
    assert tools is not None
    assert [tool["function"]["name"] for tool in tools] == (
        ["memory", "page"] if profile == "training" else ["page"]
    )


def test_session_prompt_layout_modes_languages_and_tools(tmp_path: Path) -> None:
    contract_sha = write_synthetic_contract(tmp_path / "frontend_contract.json")
    write_synthetic_manifest(
        tmp_path,
        model_type="qwen3_5_text",
        hidden_size=4096,
        vocab_size=248320,
        contract_sha=contract_sha,
    )
    spec = AmphionLiveSpec.from_model_dir(tmp_path)
    tokenizer = MinimalChatTokenizer()
    layout = SessionPromptLayout.from_spec(
        tokenizer, spec, assistant_instructions="Keep answers concise."
    )
    assert layout.delegate_mode == "steer"
    assert layout.system_text(
        "delegation", without_delegate=True
    ) == layout.system_text("qa")
    assert layout.im_end_token_id == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert len(layout.header_ids) > 0

    context = layout.build_session_context(
        {
            "instructions": "You answer phone orders.",
            "base_prompt": False,
            "session_tools": [
                {
                    "name": "order_lookup",
                    "description": "Inspect OldApp orders",
                    "parameters": {"type": "object"},
                }
            ],
            "without_tools": ["delegate"],
        },
        mode="delegation",
        memories=["Prefers concise answers"],
    )
    assert context.system_text == "You answer phone orders."
    assert context.memories == ()
    assert len(context.tool_selection.tools) == 1
    assert context.tool_selection.tools[0].description == "Inspect NewApp orders"
    tool_block = layout.tool_block(context.tool_selection)
    assert tool_block is not None
    rendered_names = [entry["function"]["name"] for entry in tool_block]
    assert rendered_names == ["order_lookup"]

    zh_prompt = layout.system_text("delegation", language="zh")
    assert "delegate" in zh_prompt
    message_ids = layout.message_token_ids("user", "hello")
    assert message_ids == tokenizer("<|im_start|>user\nhello<|im_end|>").input_ids


def test_speech_activity_detector_rms_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RMS-only perception must import and run without the optional Silero package."""
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    runpy.run_path(perception_module.__file__)
    detector = SpeechActivityDetector(use_silero_vad=False)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    quiet_signal = np.full(
        FRAME_SAMPLES,
        (LISTENING_RMS_THRESHOLD + TALKING_OVER_RMS_THRESHOLD) * 0.5,
        dtype=np.float32,
    )
    loud_signal = np.full(
        FRAME_SAMPLES, TALKING_OVER_RMS_THRESHOLD * 2.0, dtype=np.float32
    )

    silence_activity = detector.evaluate_block(silence)
    assert silence_activity.speech_prob is None
    assert not silence_activity.is_listening_speech
    assert not silence_activity.is_talking_over_speech

    quiet_activity = detector.evaluate_block(quiet_signal)
    assert quiet_activity.is_listening_speech
    assert not quiet_activity.is_talking_over_speech

    loud_activity = detector.evaluate_block(loud_signal)
    assert loud_activity.is_listening_speech
    assert loud_activity.is_talking_over_speech


def test_silero_sessions_share_onnx_but_reset_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WindowCountingModel:
        def reset_states(self) -> None:
            self.windows: int = 0

        def __call__(self, samples: torch.Tensor, sample_rate: int) -> torch.Tensor:
            assert samples.shape == (1, 512)
            assert sample_rate == INPUT_SAMPLE_RATE_HZ
            self.windows += 1
            return torch.tensor(self.windows / 10)

    loader = Mock(return_value=WindowCountingModel())
    monkeypatch.setitem(
        sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=loader)
    )
    monkeypatch.setattr(vad, "SILERO_ONNX_BY_LOADER", {})
    first = SpeechActivityDetector(use_silero_vad=True)
    second = SpeechActivityDetector(use_silero_vad=True)
    loader.assert_called_once_with(onnx=True)
    samples = np.full(FRAME_SAMPLES, 0.1, dtype=np.float32)
    assert first.evaluate_block(samples).speech_prob == pytest.approx(0.2)
    assert second.evaluate_block(samples).speech_prob == pytest.approx(0.2)
    first.reset()
    assert first.evaluate_block(samples).speech_prob == pytest.approx(0.2)
    assert second.evaluate_block(samples).is_talking_over_speech


@torch.inference_mode()
def test_capture_failure_preserves_precision_and_releases_clean_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed graph capture used to leave TF32 enabled for other stages."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        encoder = NemotronAsrStreamingEncoder(
            NemotronAsrStreamingEncoderConfig(
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                subsampling_factor=2,
                subsampling_conv_channels=2,
                num_mel_bins=4,
                conv_kernel_size=3,
                sliding_window=5,
            )
        ).eval()
    pool = AmphionLiveEncoderStatePool(EncoderPoolLayout.from_encoder(encoder), 2)
    backend = Mock()
    backend.capture.side_effect = RuntimeError("capture failed")
    monkeypatch.setattr(
        perception_module, "CudaDeviceGraphBackend", Mock(return_value=backend)
    )
    monkeypatch.setattr(torch.cpu, "Stream", Mock(return_value=torch.cpu.Stream()))
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    original_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with pytest.raises(RuntimeError, match="capture failed"):
            EncoderGraphRunner(
                encoder,
                pool,
                subsequent_mel_frames=4,
                num_lookahead_tokens=1,
                max_batch_size=1,
            )
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.set_float32_matmul_precision(original_precision)
    slot = pool.acquire()
    assert slot.slot_id != pool.scratch_slot_id
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.acquire()
    features = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    actual = encode_pooled_encoder_windows(
        encoder,
        features,
        torch.tensor([slot.slot_id]),
        pool,
        is_first_chunk=True,
        num_lookahead_tokens=1,
    )
    expected = encoder(features, num_lookahead_tokens=1).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    pool.close()


def test_parse_insert_payload_contract() -> None:
    parsed = parse_insert_payload({"role": "tool", "text": "done", "spoken": None})
    assert parsed == {"role": "tool", "text": "done", "spoken": None}
    with pytest.raises(ValueError, match="role"):
        parse_insert_payload({"role": "system", "text": "bad"})


def test_decode_preset_defaults_to_real_yield_readout() -> None:
    assert DecodePresetSpec().yield_readout == "real"
    assert DECODE_PRESET_V4_1.yield_readout == "real"


def test_empty_eos_drains_buffered_ready_frame_on_cpu() -> None:
    hooks = object.__new__(PerceptionHooks)
    session_identity = SessionIdentity(id="eos-drain")
    buffered_frame = torch.arange(8, dtype=torch.float32)
    fake_slot = object.__new__(EncoderStateSlot)
    fake_slot.slot_id = 0
    fake_slot.seen_frames = 2
    fake_slot.is_released = False
    state = PerceptionSessionState(
        encoder_slot=fake_slot,
        speech_detector=SpeechActivityDetector(use_silero_vad=False),
        audio_buffer=torch.zeros(0, dtype=torch.float32),
        audio_base_samples=0,
        mel_used_frames=0,
    )
    state.ready_frames.append(buffered_frame)
    state.emitted_frame_count = 3
    hooks.states = {session_identity: state}

    context = make_session_context("eos-drain")
    eos_chunk = make_audio_chunk(b"", sequence=4, eos=True)
    result = hooks.append(eos_chunk, make_payload("eos-4"), context)
    assert isinstance(result.data, dict)
    assert result.data["eos"] is True
    assert result.data["frame_index"] == 3
    assert isinstance(result.data["encoder_frame"], torch.Tensor)
    assert torch.equal(result.data["encoder_frame"], buffered_frame)
    assert state.emitted_frame_count == 4
    assert len(state.ready_frames) == 0


def resolve_test_model_dir() -> Path:
    configured = os.environ.get("AMPHIONLIVE_TEST_MODEL_DIR")
    if not configured:
        pytest.skip(
            "Set AMPHIONLIVE_TEST_MODEL_DIR to run AmphionLive perception GPU tests"
        )
    else:
        model_dir = Path(configured)
        if not (model_dir / "amphionlive.json").is_file():
            pytest.skip(f"AmphionLive model dir not ready at {model_dir}")
        else:
            return model_dir


@pytest.fixture(scope="module")
def gpu_encoder_bundle() -> tuple[
    AmphionLiveSpec,
    torch.device,
    NemotronAsrStreamingEncoder,
    StreamingMelExtractor,
]:
    require_cuda()
    model_dir = resolve_test_model_dir()
    spec = AmphionLiveSpec.from_model_dir(model_dir)
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = load_nemotron_encoder(
        spec.encoder_dir, device=device, dtype=torch.float32
    )
    mel_extractor = StreamingMelExtractor(spec.encoder_dir, device=device)
    return spec, device, encoder, mel_extractor


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_streaming_matches_offline_encoder_with_silence_prime(
    gpu_encoder_bundle: tuple[
        AmphionLiveSpec,
        torch.device,
        NemotronAsrStreamingEncoder,
        StreamingMelExtractor,
    ],
) -> None:
    spec, device, encoder, mel_extractor = gpu_encoder_bundle
    hooks = PerceptionHooks(
        encoder,
        mel_extractor,
        max_open_sessions=4,
        encoder_prime_frames=spec.encoder_prime_frames,
        user_frame_lag=spec.user_frame_lag,
        num_lookahead_tokens=spec.num_lookahead_tokens,
        enable_cuda_graph=True,
        use_silero_vad=True,
    )
    try:
        num_frames = 32
        nemo_ref_path = os.environ.get("AMPHIONLIVE_NEMO_REF_PATH")
        nemo_stream: torch.Tensor | None = None
        if nemo_ref_path and Path(nemo_ref_path).is_file():
            nemo_reference = torch.load(
                nemo_ref_path, map_location="cpu", weights_only=True
            )
            pcm16 = nemo_reference["pcm16"][: num_frames * FRAME_SAMPLES].to(
                torch.int16
            )
            nemo_stream = nemo_reference["nemo_stream"][:num_frames].float()
        else:
            pcm16 = make_speech_like_pcm16(num_frames, seed=42)
        waveform = pcm16.float() / 32768.0
        context = make_session_context("parity-session")
        hooks.open(context.session_identity, OmniRequest(inputs=None, params={}))
        streamed_frames: list[torch.Tensor] = []
        for frame_index in range(num_frames):
            block_bytes = (
                pcm16[frame_index * FRAME_SAMPLES : (frame_index + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            result = hooks.append(
                make_audio_chunk(block_bytes, frame_index),
                make_payload(f"req-{frame_index}"),
                context,
            )
            assert isinstance(result.data, dict)
            assert result.data["frame_index"] == frame_index
            encoder_frame = result.data["encoder_frame"]
            assert isinstance(encoder_frame, torch.Tensor)
            assert encoder_frame.shape == (spec.encoder_dim,)
            assert result.data["speech_prob"] is not None
            streamed_frames.append(encoder_frame)

        streamed = torch.stack(streamed_frames, dim=0)
        # Compare against offline encoder on identical [prime silence | lag silence | audio].
        prefix_samples = (
            spec.encoder_prime_frames + spec.user_frame_lag
        ) * FRAME_SAMPLES
        full_waveform = torch.cat(
            (torch.zeros(prefix_samples, dtype=torch.float32), waveform)
        ).unsqueeze(0)
        with torch.inference_mode():
            offline_mel = mel_extractor.extract_batch(full_waveform, center=True)
            offline_mask = torch.ones(
                (1, offline_mel.shape[1]), dtype=torch.long, device=device
            )
            offline_out = (
                encoder(
                    input_features=offline_mel,
                    attention_mask=offline_mask,
                    num_lookahead_tokens=spec.num_lookahead_tokens,
                )
                .last_hidden_state[0]
                .cpu()
            )
        offline_frames = offline_out[
            spec.encoder_prime_frames : spec.encoder_prime_frames + num_frames
        ]
        cos_similarities = F.cosine_similarity(streamed, offline_frames, dim=-1)
        max_abs_diff = float((streamed - offline_frames).abs().max().item())
        assert float(cos_similarities.min().item()) >= 0.9999
        assert max_abs_diff <= 1e-3

        if nemo_stream is not None:
            nemo_cos = F.cosine_similarity(streamed, nemo_stream, dim=-1)
            mean_cos = float(nemo_cos.mean().item())
            min_cos = float(nemo_cos.min().item())
            mean_abs = float((streamed - nemo_stream).abs().mean().item())
            assert mean_cos >= 0.9995, f"mean_cos={mean_cos:.6f}"
            assert min_cos >= 0.9995, f"min_cos={min_cos:.6f}"
            assert mean_abs <= 1e-3, f"mean_abs={mean_abs:.6f}"
        else:
            pass
    finally:
        hooks.shutdown()


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_silence_prime_matches_explicit_silence_prefix_and_differs_from_unprimed(
    gpu_encoder_bundle: tuple[
        AmphionLiveSpec,
        torch.device,
        NemotronAsrStreamingEncoder,
        StreamingMelExtractor,
    ],
) -> None:
    spec, device, encoder, mel_extractor = gpu_encoder_bundle
    assert device.type == "cuda"
    primed_hooks = PerceptionHooks(
        encoder,
        mel_extractor,
        max_open_sessions=2,
        encoder_prime_frames=spec.encoder_prime_frames,
        user_frame_lag=spec.user_frame_lag,
        num_lookahead_tokens=spec.num_lookahead_tokens,
        enable_cuda_graph=True,
        use_silero_vad=False,
    )
    unprimed_hooks = PerceptionHooks(
        encoder,
        mel_extractor,
        max_open_sessions=2,
        encoder_prime_frames=0,
        user_frame_lag=spec.user_frame_lag,
        num_lookahead_tokens=spec.num_lookahead_tokens,
        enable_cuda_graph=True,
        use_silero_vad=False,
    )
    try:
        speech_frames = 12
        pcm16 = make_speech_like_pcm16(speech_frames, seed=7)
        silence_bytes = np.zeros(FRAME_SAMPLES, dtype="<i2").tobytes()

        primed_ctx = make_session_context("primed")
        primed_hooks.open(
            primed_ctx.session_identity, OmniRequest(inputs=None, params={})
        )
        primed_outputs: list[torch.Tensor] = []
        for idx in range(speech_frames):
            block_bytes = (
                pcm16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            payload = primed_hooks.append(
                make_audio_chunk(block_bytes, idx),
                make_payload(f"primed-{idx}"),
                primed_ctx,
            )
            assert isinstance(payload.data, dict)
            primed_outputs.append(payload.data["encoder_frame"])

        # Explicit 76 silent frames followed by the same speech in an unprimed session.
        explicit_ctx = make_session_context("explicit-prefix")
        unprimed_hooks.open(
            explicit_ctx.session_identity, OmniRequest(inputs=None, params={})
        )
        for idx in range(spec.encoder_prime_frames):
            unprimed_hooks.append(
                make_audio_chunk(silence_bytes, idx),
                make_payload(f"sil-{idx}"),
                explicit_ctx,
            )
        explicit_outputs: list[torch.Tensor] = []
        for idx in range(speech_frames):
            block_bytes = (
                pcm16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            payload = unprimed_hooks.append(
                make_audio_chunk(block_bytes, spec.encoder_prime_frames + idx),
                make_payload(f"exp-{idx}"),
                explicit_ctx,
            )
            assert isinstance(payload.data, dict)
            explicit_outputs.append(payload.data["encoder_frame"])

        # Bare unprimed session (no silence prefix).
        bare_ctx = make_session_context("bare-unprimed")
        unprimed_hooks.open(
            bare_ctx.session_identity, OmniRequest(inputs=None, params={})
        )
        bare_outputs: list[torch.Tensor] = []
        for idx in range(speech_frames):
            block_bytes = (
                pcm16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            payload = unprimed_hooks.append(
                make_audio_chunk(block_bytes, idx),
                make_payload(f"bare-{idx}"),
                bare_ctx,
            )
            assert isinstance(payload.data, dict)
            bare_outputs.append(payload.data["encoder_frame"])

        primed_tensor = torch.stack(primed_outputs, dim=0)
        explicit_tensor = torch.stack(explicit_outputs, dim=0)
        bare_tensor = torch.stack(bare_outputs, dim=0)
        explicit_cos = F.cosine_similarity(primed_tensor, explicit_tensor, dim=-1)
        assert float(explicit_cos.min().item()) >= 0.99999
        assert float((primed_tensor - bare_tensor).abs().max().item()) > 1e-2
    finally:
        primed_hooks.shutdown()
        unprimed_hooks.shutdown()


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_multi_session_isolation_interleaved_batched_and_reset(
    gpu_encoder_bundle: tuple[
        AmphionLiveSpec,
        torch.device,
        NemotronAsrStreamingEncoder,
        StreamingMelExtractor,
    ],
) -> None:
    spec, device, encoder, mel_extractor = gpu_encoder_bundle
    assert device.type == "cuda"
    hooks = PerceptionHooks(
        encoder,
        mel_extractor,
        max_open_sessions=4,
        encoder_prime_frames=spec.encoder_prime_frames,
        user_frame_lag=spec.user_frame_lag,
        num_lookahead_tokens=spec.num_lookahead_tokens,
        enable_cuda_graph=True,
        use_silero_vad=False,
    )
    try:
        num_frames = 16
        waveforms = [
            make_speech_like_pcm16(num_frames, seed=101),
            make_speech_like_pcm16(num_frames, seed=202),
            make_speech_like_pcm16(num_frames, seed=303),
        ]
        # Reference single-session runs.
        reference_outputs: list[torch.Tensor] = []
        for session_idx, pcm16 in enumerate(waveforms):
            ctx = make_session_context(f"ref-{session_idx}")
            hooks.open(ctx.session_identity, OmniRequest(inputs=None, params={}))
            frames: list[torch.Tensor] = []
            for frame_idx in range(num_frames):
                block_bytes = (
                    pcm16[frame_idx * FRAME_SAMPLES : (frame_idx + 1) * FRAME_SAMPLES]
                    .numpy()
                    .astype("<i2")
                    .tobytes()
                )
                result = hooks.append(
                    make_audio_chunk(block_bytes, frame_idx),
                    make_payload(f"ref-{session_idx}-{frame_idx}"),
                    ctx,
                )
                assert isinstance(result.data, dict)
                frames.append(result.data["encoder_frame"])
            hooks.close(ctx.session_identity)
            reference_outputs.append(torch.stack(frames, dim=0))

        # Batched concurrent run across 3 sessions plus an amphionlive_insert passthrough.
        contexts = [make_session_context(f"batch-{idx}") for idx in range(3)]
        for ctx in contexts:
            hooks.open(ctx.session_identity, OmniRequest(inputs=None, params={}))
        batched_outputs: list[list[torch.Tensor]] = [[], [], []]
        for frame_idx in range(num_frames):
            if frame_idx == 5:
                insert_chunk = TimedChunk(
                    modality="text",
                    t_start_ms=400.0,
                    duration_ms=0.0,
                    seq=frame_idx,
                    payload={"role": "user", "text": "hello", "spoken": None},
                    format=AMPHIONLIVE_INSERT_FORMAT,
                    eos=False,
                )
                insert_res = hooks.append(
                    insert_chunk, make_payload("ins-5"), contexts[1]
                )
                assert isinstance(insert_res.data, dict)
                assert insert_res.data["encoder_frame"] is None
                assert insert_res.data["insert"] == {
                    "role": "user",
                    "text": "hello",
                    "spoken": None,
                }
            else:
                pass
            batch_appends: list[SessionAppend] = []
            for session_idx, pcm16 in enumerate(waveforms):
                block_bytes = (
                    pcm16[frame_idx * FRAME_SAMPLES : (frame_idx + 1) * FRAME_SAMPLES]
                    .numpy()
                    .astype("<i2")
                    .tobytes()
                )
                batch_appends.append(
                    SessionAppend(
                        chunk=make_audio_chunk(block_bytes, frame_idx),
                        payload=make_payload(f"b-{session_idx}-{frame_idx}"),
                        context=contexts[session_idx],
                    )
                )
            batch_results = hooks.append_batch(batch_appends)
            for session_idx, payload in enumerate(batch_results):
                assert isinstance(payload.data, dict)
                assert payload.data["frame_index"] == frame_idx
                batched_outputs[session_idx].append(payload.data["encoder_frame"])

        for session_idx in range(3):
            actual = torch.stack(batched_outputs[session_idx], dim=0)
            max_diff = float(
                (actual - reference_outputs[session_idx]).abs().max().item()
            )
            min_cos = float(
                F.cosine_similarity(actual, reference_outputs[session_idx], dim=-1)
                .min()
                .item()
            )
            assert max_diff <= 1e-3, f"session {session_idx} max_diff={max_diff}"
            assert min_cos >= 0.99999, f"session {session_idx} min_cos={min_cos}"

        # Feed 4 silent frames (2 chunks, clearing the audio overlap tail) before resetting acoustic cache.
        reset_ctx = contexts[0]
        silence_block = np.zeros(FRAME_SAMPLES, dtype="<i2").tobytes()
        pre_reset_silence_frames = 4
        for pad_idx in range(pre_reset_silence_frames):
            hooks.append(
                make_audio_chunk(silence_block, num_frames + pad_idx),
                make_payload(f"pre-reset-sil-{pad_idx}"),
                reset_ctx,
            )
        hooks.control(
            reset_ctx.session_identity,
            TimedChunk(
                modality="control",
                t_start_ms=0.0,
                duration_ms=0.0,
                seq=num_frames + pre_reset_silence_frames,
                payload={"type": ACOUSTIC_CACHE_RESET_CONTROL},
                format=ACOUSTIC_CACHE_RESET_CONTROL,
            ),
        )
        post_reset_pcm = make_speech_like_pcm16(8, seed=909)
        post_reset_frames: list[torch.Tensor] = []
        for idx in range(8):
            block_bytes = (
                post_reset_pcm[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            res = hooks.append(
                make_audio_chunk(
                    block_bytes, num_frames + pre_reset_silence_frames + idx
                ),
                make_payload(f"post-{idx}"),
                reset_ctx,
            )
            assert isinstance(res.data, dict)
            assert (
                res.data["frame_index"] == num_frames + pre_reset_silence_frames + idx
            )
            post_reset_frames.append(res.data["encoder_frame"])

        fresh_ctx = make_session_context("fresh-after-reset")
        hooks.open(fresh_ctx.session_identity, OmniRequest(inputs=None, params={}))
        fresh_frames: list[torch.Tensor] = []
        for idx in range(8):
            block_bytes = (
                post_reset_pcm[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            res = hooks.append(
                make_audio_chunk(block_bytes, idx),
                make_payload(f"fresh-{idx}"),
                fresh_ctx,
            )
            assert isinstance(res.data, dict)
            fresh_frames.append(res.data["encoder_frame"])

        reset_cos = F.cosine_similarity(
            torch.stack(post_reset_frames, dim=0),
            torch.stack(fresh_frames, dim=0),
            dim=-1,
        )
        assert float(reset_cos.min().item()) >= 0.9999
    finally:
        hooks.shutdown()


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_scheduler_factory_streams_encoder_frames_and_releases_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_cuda()
    model_dir = resolve_test_model_dir()
    scheduler = create_perception_scheduler(
        str(model_dir),
        dtype="float32",
        device="cuda",
        gpu_id=0,
        max_open_sessions=4,
        enable_cuda_graph=True,
        use_silero_vad=True,
    )
    hooks = scheduler.session_hooks
    assert isinstance(hooks, PerceptionHooks)
    try:
        scheduler.warm_up_serving_thread()
        assert not hooks.states
        assert not hooks.state_pool.active_slots
        ctx = make_session_context("factory-session")
        hooks.open(ctx.session_identity, OmniRequest(inputs=None, params={}))
        assert hooks.usage(ctx.session_identity).bytes > 0
        assert hooks.graph_runner is not None
        replay = Mock(wraps=hooks.graph_runner.replay)
        monkeypatch.setattr(hooks.graph_runner, "replay", replay)
        frame_count = 40
        pcm16 = make_speech_like_pcm16(frame_count, seed=55)
        for idx in range(frame_count):
            block_bytes = (
                pcm16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
                .numpy()
                .astype("<i2")
                .tobytes()
            )
            res = hooks.append(
                make_audio_chunk(block_bytes, idx),
                make_payload(f"lat-{idx}"),
                ctx,
            )
            assert isinstance(res.data, dict)
            assert res.data["frame_index"] == idx
            assert isinstance(res.data["encoder_frame"], torch.Tensor)
            assert res.data["encoder_frame"].shape == (
                hooks.encoder.config.hidden_size,
            )
            assert {"mel_ms", "conformer_graph_ms", "vad_ms", "perception_step_ms"} <= (
                res.data["micro_timings"].keys()
            )
        assert replay.call_count == frame_count // hooks.chunk_encoder_frames
        hooks.close(ctx.session_identity)
        assert hooks.usage(ctx.session_identity).bytes == 0
    finally:
        hooks.shutdown()


def test_encoder_replay_preserves_frames_across_buffer_reuse() -> None:
    runner = object.__new__(EncoderGraphRunner)
    runner.batch_buckets = (2,)
    frames = torch.ones(2, 1, 4)
    captured = CapturedEncoderBatch(
        input_features=torch.zeros(2, 4),
        slot_ids=torch.zeros(2, dtype=torch.long),
        encoded_frames=frames,
        graph=Mock(),
    )
    runner.captured_batches = {2: captured}
    first = runner.replay(torch.zeros(1, 4), torch.tensor([0]), 2)
    frames.zero_()
    assert first is not None and torch.equal(first, torch.ones(1, 1, 4))
    assert runner.replay(torch.zeros(3, 4), torch.arange(3), 3) is None
    captured.graph.replay.assert_called_once()


def test_create_perception_scheduler_resolves_device_before_loading_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str | None, int | None]] = []

    class DeviceProbeError(RuntimeError):
        pass

    def fake_resolve(device: str | None, gpu_id: int | None) -> torch.device:
        calls.append((device, gpu_id))
        raise DeviceProbeError("device resolved first")

    monkeypatch.setattr(perception_module, "resolve_concrete_device", fake_resolve)
    with pytest.raises(DeviceProbeError, match="device resolved first"):
        create_perception_scheduler("unused", device="cuda", gpu_id=2)
    assert calls == [("cuda", 2)]
