# SPDX-License-Identifier: Apache-2.0
"""Public MiniCPM-o vocoder contracts: import, checkpoint decode, speaker ref, placement, seeding."""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, Protocol
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import torch

import sglang_omni.platforms as platforms
from sglang_omni.client.client import build_params
from sglang_omni.config import FactoryArgs, StageConfig
from sglang_omni.config.placement import build_stage_placement_plan
from sglang_omni.models.minicpm_o import native_stages, stages
from sglang_omni.models.minicpm_o.components import code2wav
from sglang_omni.models.minicpm_o.components.code2wav import (
    SAMPLES_PER_CODEC_TOKEN,
    MiniCPMOCode2Wav,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import CausalConditionalCFM
from sglang_omni.models.minicpm_o.components.token2wav.hift import (
    ConvRNNF0Predictor,
    HiFTGenerator,
)
from sglang_omni.models.minicpm_o.components.token2wav.hift_cuda_graph import (
    HiftBodyCudaGraphRunner,
)
from sglang_omni.models.minicpm_o.components.token2wav.hift_layers import (
    SourceModuleHnNSF2,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SpeakerPrompt,
    SpeakerReferenceFeatures,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import MiniCPMOVocoderRuntime
from sglang_omni.models.minicpm_o.config import (
    CODE2WAV_DECODE_STREAM_PRIORITY,
    MiniCPMOSpeechPipelineConfig,
)
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.routing import (
    code2wav_reference_audio,
    payload_with_state,
    project_talker_to_code2wav,
)
from sglang_omni.models.minicpm_o.stages import vocode_code2wav_payloads
from sglang_omni.models.minicpm_o.streaming_vocoder import SpeechVocoderScheduler
from sglang_omni.pipeline.stage.input import AggregatedInput
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope
from sglang_omni.serve.openai_api import (
    ChatCompletionRequest,
    build_chat_generate_request,
)
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.pipeline.helpers import build_compiled_process_topology

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_CODEC_TOKENS = [1498, 1734, 3732, 3726, 3645]
FAKE_UP_RATE = 2
FAKE_MEL_BINS = 80
REFERENCE_ID_SCALE = 1000
CONDITIONING_TENSOR_COUNT = 3
DEFAULT_REFERENCE_AUDIO = b"default"
THREAD_WAIT_SECONDS = 5
BLOCKED_CALL_PROBE_SECONDS = 0.1
SOURCE_MODULE_SAMPLE_RATE = 24000
SOURCE_MODULE_UPSAMPLE_SCALE = 4
SOURCE_MODULE_FREQUENCY_HERTZ = 120.0
SOURCE_MODULE_FRAME_COUNT = 400
SOURCE_MODULE_BATCH_SIZE = 2
SOURCE_MODULE_NOISE_SEED = 7
MILLISECONDS_PER_SECOND = 1000
PACKED_FLOW_COMPILE: dict[str, bool | dict[str, bool]] = {
    "dynamic": True,
    "fullgraph": True,
    "options": {"emulate_precision_casts": True},
}


class Code2WavBuilder(Protocol):
    def __call__(
        self,
        *,
        reference_workers: int = ...,
        prompt_cache_capacity: int = ...,
        enable_flow_variable_length: bool = ...,
        enable_flow_block_compile: bool | None = ...,
    ) -> MiniCPMOCode2Wav: ...


def fake_speaker_prompt(reference_audio: bytes) -> SpeakerPrompt:
    """Prompt as wide as the reference, with every tensor tagged by its first byte."""
    reference_id = reference_audio[0]
    prompt_token_count = len(reference_audio)
    return SpeakerPrompt(
        prompt_tokens=torch.full(
            (1, prompt_token_count), reference_id, dtype=torch.int32
        ),
        prompt_token_lengths=torch.tensor([prompt_token_count], dtype=torch.int32),
        speaker_embedding=torch.full((1, 4), float(reference_id)),
        prompt_mel=torch.full(
            (1, prompt_token_count * FAKE_UP_RATE, FAKE_MEL_BINS), float(reference_id)
        ),
    )


def fake_prepare_prompt(source: str | bytes) -> SpeakerPrompt:
    if isinstance(source, str):
        reference_audio = Path(source).read_bytes()
    else:
        reference_audio = source
    return fake_speaker_prompt(reference_audio)


def fake_reference_features(reference_audio: bytes) -> SpeakerReferenceFeatures:
    """One frame per reference byte, with every tensor tagged by its first byte."""
    reference_id = float(reference_audio[0])
    frame_count = len(reference_audio)
    return SpeakerReferenceFeatures(
        tokenizer_mel=torch.full((1, FAKE_MEL_BINS, frame_count), reference_id),
        speaker_embedding=torch.full((1, 4), reference_id),
        prompt_mel=torch.full(
            (1, frame_count * FAKE_UP_RATE, FAKE_MEL_BINS), reference_id
        ),
    )


def fake_prepare_prompt_from_features(
    features: SpeakerReferenceFeatures,
) -> SpeakerPrompt:
    reference_id = int(features["speaker_embedding"][0, 0])
    frame_count = features["tokenizer_mel"].shape[2]
    return fake_speaker_prompt(bytes([reference_id]) * frame_count)


def fake_flow_inference(
    speech_tokens: torch.Tensor,
    speech_token_lengths: torch.Tensor,
    prompt_tokens: torch.Tensor,
    prompt_token_lengths: torch.Tensor,
    prompt_mels: torch.Tensor,
    speaker_embeddings: torch.Tensor,
    n_timesteps: int,
) -> torch.Tensor:
    # A row that receives another row's conditioning changes this sum.
    reference_ids = (
        prompt_tokens[:, :1] + speaker_embeddings[:, :1] + prompt_mels[:, 0, :1]
    )
    frame_values = speech_tokens + REFERENCE_ID_SCALE * reference_ids
    frames = frame_values.float().repeat_interleave(FAKE_UP_RATE, dim=1)
    return frames.unsqueeze(1).expand(-1, FAKE_MEL_BINS, -1)


class OfflineCudaStream:
    """CUDA stream stand-in. The default unit-test job has no GPU."""

    def __init__(
        self, *, priority: int, device: torch.device | int | None = None
    ) -> None:
        self.priority = priority
        self.device = device
        self.earlier_stream: OfflineCudaStream | None = None

    def wait_stream(self, earlier_stream: OfflineCudaStream) -> None:
        self.earlier_stream = earlier_stream


def current_offline_cuda_stream(
    device: torch.device | int | None = None,
) -> OfflineCudaStream:
    return OfflineCudaStream(priority=0, device=device)


def install_offline_cuda_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "Stream", OfflineCudaStream)
    monkeypatch.setattr(torch.cuda, "current_stream", current_offline_cuda_stream)


class UnwarmedVocoderRuntime(MiniCPMOVocoderRuntime):
    def warm_up(self, reference_audio: bytes, *, chunk_graph_max_streams: int) -> None:
        pass


def capture_flow_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, bool | dict[str, bool]]]:
    compiled_options: list[dict[str, bool | dict[str, bool]]] = []

    def record_compile(
        forward_packed: MagicMock,
        *,
        dynamic: bool,
        fullgraph: bool,
        options: dict[str, bool],
    ) -> MagicMock:
        compiled_options.append(
            {"dynamic": dynamic, "fullgraph": fullgraph, "options": options}
        )
        return forward_packed

    monkeypatch.setattr(torch, "compile", record_compile)
    return compiled_options


def fake_hift(speech_feat: torch.Tensor) -> tuple[torch.Tensor, None]:
    samples_per_frame = SAMPLES_PER_CODEC_TOKEN // FAKE_UP_RATE
    waveform = speech_feat[:, :1].repeat_interleave(samples_per_frame, dim=-1)
    return waveform, None


def boundary_sensitive_hift(speech_feat: torch.Tensor) -> tuple[torch.Tensor, None]:
    """Noncausal smoothing whose last samples change if a row is padded."""
    kernel = speech_feat.new_ones(1, 1, 3)
    hidden = torch.nn.functional.conv1d(speech_feat[:, :1], kernel, padding=1) + 1
    smoothed = torch.nn.functional.conv1d(hidden, kernel, padding=1)
    samples_per_frame = SAMPLES_PER_CODEC_TOKEN // FAKE_UP_RATE
    return smoothed.repeat_interleave(samples_per_frame, dim=-1), None


def expected_waveform(codec_tokens: list[int], reference_audio: bytes) -> np.ndarray:
    reference_value = (
        REFERENCE_ID_SCALE * CONDITIONING_TENSOR_COUNT * reference_audio[0]
    )
    sample_values = np.asarray(codec_tokens, dtype=np.float32) + reference_value
    return np.repeat(sample_values, SAMPLES_PER_CODEC_TOKEN)


@pytest.fixture
def fake_token2wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    (tmp_path / "assets" / "token2wav").mkdir(parents=True)
    token2wav = MagicMock()
    token2wav.device = torch.device("cpu")
    token2wav.dtype = torch.float32
    token2wav.n_timesteps = 1
    token2wav.flow.up_rate = FAKE_UP_RATE
    token2wav.flow.inference.side_effect = fake_flow_inference
    token2wav.hift.side_effect = fake_hift
    token2wav.prepare_prompt.side_effect = fake_prepare_prompt
    monkeypatch.setattr(code2wav, "Token2Wav", MagicMock(return_value=token2wav))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return token2wav


@pytest.fixture
def build_code2wav_model(
    tmp_path: Path, fake_token2wav: MagicMock
) -> Iterator[Code2WavBuilder]:
    default_reference_path = tmp_path / "default.wav"
    default_reference_path.write_bytes(DEFAULT_REFERENCE_AUDIO)
    built_models: list[MiniCPMOCode2Wav] = []

    def build(
        *,
        reference_workers: int = 8,
        prompt_cache_capacity: int = 32,
        enable_flow_variable_length: bool = False,
        enable_flow_block_compile: bool | None = None,
    ) -> MiniCPMOCode2Wav:
        if enable_flow_block_compile is None:
            enable_flow_block_compile = (
                code2wav_stage_factory().enable_flow_block_compile
            )
        else:
            pass
        model = MiniCPMOCode2Wav(
            str(tmp_path),
            prompt_wav=str(default_reference_path),
            enable_flow_variable_length=enable_flow_variable_length,
            enable_flow_cuda_graph=False,
            flow_cuda_graph_capture_shapes=(),
            packed_dit_cuda_graph_capture_shapes=(),
            reference_workers=reference_workers,
            prompt_cache_capacity=prompt_cache_capacity,
            decode_stream_priority=code2wav_stage_factory().decode_stream_priority,
            enable_flow_block_compile=enable_flow_block_compile,
        )
        built_models.append(model)
        return model

    yield build
    for model in built_models:
        model.close_reference_pool()


def test_resolve_token2wav_assets_accepts_the_causal_vocoder_bundle(
    tmp_path: Path,
) -> None:
    assets = tmp_path / "assets"
    causal_directory = assets / "token2wav_causal_vocoder"
    causal_directory.mkdir(parents=True)
    (causal_directory / "hift_original.pt").write_bytes(b"non-causal")
    assert code2wav.resolve_token2wav_assets(str(tmp_path)) == (
        str(causal_directory),
        "hift_original.pt",
    )
    default_directory = assets / "token2wav"
    default_directory.mkdir()
    assert code2wav.resolve_token2wav_assets(str(tmp_path)) == (
        str(default_directory),
        "hift.pt",
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="token2wav assets"):
        code2wav.resolve_token2wav_assets(str(empty))


def test_default_reference_audio_prefers_the_legacy_voice(
    tmp_path: Path,
) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    assert code2wav.default_reference_audio(str(tmp_path)) is None
    english_voice = assets / "ref_audio_en.wav"
    english_voice.write_bytes(b"voice")
    assert code2wav.default_reference_audio(str(tmp_path)) == str(english_voice)
    legacy_voice = assets / "HT_ref_audio.wav"
    legacy_voice.write_bytes(b"voice")
    assert code2wav.default_reference_audio(str(tmp_path)) == str(legacy_voice)


def test_native_vocoder_import_does_not_require_legacy_packages() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "stepaudio2", "s3tokenizer", "minicpmo", "hyperpyyaml"
        }:
            raise ImportError(f"Legacy dependency requested: {fullname}")

sys.meta_path.insert(0, BlockLegacy())
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import Token2Wav
""",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("long_reference", [False, True])
def test_flow_budget_keeps_long_rows_and_references_separate(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    long_reference: bool,
) -> None:
    monkeypatch.setattr(code2wav, "FLOW_BATCH_TOKEN_SQUARE_BUDGET", 128)
    model = build_code2wav_model()
    tokens = [[1, 2], [3, 4], [5, 6]]
    references = [b"a", b"b", b"c"]
    if long_reference:
        references[1] = b"b" * 12
    else:
        tokens[1] = [3] * 12
    waveforms = model.vocode(tokens, references)
    assert fake_token2wav.flow.inference.call_count == 2
    for waveform, row, reference in zip(waveforms, tokens, references, strict=True):
        np.testing.assert_array_equal(waveform, expected_waveform(row, reference))


def test_flow_budget_preserves_one_normal_batch(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    model = build_code2wav_model()
    tokens = [[3, 4], [1], [5, 6, 7]]
    references = [b"a", b"b", b"c"]
    waveforms = model.vocode(tokens, references)
    assert fake_token2wav.flow.inference.call_count == 1
    for waveform, row, reference in zip(waveforms, tokens, references, strict=True):
        np.testing.assert_array_equal(waveform, expected_waveform(row, reference))


def find_checkpoint_dir() -> Path | None:
    env = os.environ.get("MINICPMO_CHECKPOINT")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    candidates = [Path(env)] if env else []
    candidates += [REPO_ROOT / "MiniCPM-o-4_6", REPO_ROOT / "MiniCPM-o-4_5"]
    for hub in (
        hf_home / "hub" / "models--openbmb--MiniCPM-o-4_5" / "snapshots",
        hf_home / "models--openbmb--MiniCPM-o-4_5" / "snapshots",
    ):
        if hub.is_dir():
            candidates.extend(sorted(hub.iterdir(), reverse=True))
        else:
            pass
    for path in candidates:
        if (path / "assets" / "token2wav").is_dir():
            return path
        else:
            pass
    return None


def require_checkpoint_dir() -> Path:
    checkpoint = find_checkpoint_dir()
    if checkpoint is None or resolve_concrete_device(None).type not in (
        "cuda",
        "xpu",
        "npu",
    ):
        pytest.skip(
            "Set MINICPMO_CHECKPOINT and provide CUDA, XPU, or NPU for vocoder validation"
        )
    else:
        pass
    return checkpoint


def speech_stage(stage_name: str) -> StageConfig:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    return next(stage for stage in config.stages if stage.name == stage_name)


def code2wav_stage_factory() -> FactoryArgs:
    return speech_stage("code2wav").factory


def build_code2wav_stage(
    model: MiniCPMOCode2Wav, monkeypatch: pytest.MonkeyPatch
) -> SpeechVocoderScheduler:
    monkeypatch.setattr(stages, "MiniCPMOCode2Wav", MagicMock(return_value=model))
    factory = code2wav_stage_factory()
    return stages.create_code2wav_executor(
        "unused",
        device=None,
        gpu_id=0,
        max_batch_size=factory.max_batch_size,
        max_batch_wait_ms=factory.max_batch_wait_ms,
        batch_wait_when_idle=factory.batch_wait_when_idle,
        enable_dit_torch_compile=factory.enable_dit_torch_compile,
        enable_hift_torch_compile=factory.enable_hift_torch_compile,
        hift_cuda_graph_capture_shapes=factory.hift_cuda_graph_capture_shapes,
        enable_flow_cuda_graph=factory.enable_flow_cuda_graph,
        flow_cuda_graph_capture_shapes=factory.flow_cuda_graph_capture_shapes,
        packed_dit_cuda_graph_capture_shapes=factory.packed_dit_cuda_graph_capture_shapes,
        enable_flow_variable_length=factory.enable_flow_variable_length,
        reference_workers=factory.reference_workers,
        prompt_cache_capacity=factory.prompt_cache_capacity,
        decode_stream_priority=factory.decode_stream_priority,
        enable_flow_block_compile=factory.enable_flow_block_compile,
    )


def load_checkpoint_model(
    checkpoint: Path, *, enable_flow_variable_length: bool = False
) -> MiniCPMOCode2Wav:
    factory = code2wav_stage_factory()
    return MiniCPMOCode2Wav(
        str(checkpoint),
        device=str(resolve_concrete_device(None)),
        enable_flow_variable_length=enable_flow_variable_length,
        enable_flow_cuda_graph=False,
        flow_cuda_graph_capture_shapes=(),
        packed_dit_cuda_graph_capture_shapes=(),
        reference_workers=factory.reference_workers,
        prompt_cache_capacity=factory.prompt_cache_capacity,
        decode_stream_priority=factory.decode_stream_priority,
        enable_flow_block_compile=factory.enable_flow_block_compile,
    )


def relative_rms_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        ((actual - expected).square().mean() / expected.square().mean()).sqrt().item()
    )


def test_source_module_noise_leaves_the_global_generator_unchanged() -> None:
    """HiFT's source module draws both sine noise and residual noise."""
    source_module = SourceModuleHnNSF2(
        sampling_rate=SOURCE_MODULE_SAMPLE_RATE,
        upsample_scale=SOURCE_MODULE_UPSAMPLE_SCALE,
    )
    fundamental_frequency = torch.full(
        (SOURCE_MODULE_BATCH_SIZE, SOURCE_MODULE_FRAME_COUNT, 1),
        SOURCE_MODULE_FREQUENCY_HERTZ,
    )
    noise_generator = torch.Generator().manual_seed(SOURCE_MODULE_NOISE_SEED)
    global_generator_state = torch.get_rng_state()
    seeded_excitation, seeded_residual_noise, _ = source_module(
        fundamental_frequency, noise_generator
    )
    repeated_excitation, repeated_residual_noise, _ = source_module(
        fundamental_frequency,
        torch.Generator().manual_seed(SOURCE_MODULE_NOISE_SEED),
    )
    continued_excitation, continued_residual_noise, _ = source_module(
        fundamental_frequency, noise_generator
    )
    assert torch.equal(global_generator_state, torch.get_rng_state())
    assert torch.equal(seeded_excitation, repeated_excitation)
    assert torch.equal(seeded_residual_noise, repeated_residual_noise)
    assert not torch.equal(seeded_excitation, continued_excitation)
    assert not torch.equal(seeded_residual_noise, continued_residual_noise)


@pytest.mark.accelerator
def test_native_vocoder_with_checkpoint() -> None:
    model = load_checkpoint_model(require_checkpoint_dir())
    device_module = torch.get_device_module(model.token2wav.device)
    if model.token2wav.device.type == "cuda":
        assert (
            model.decode_stream.priority
            == code2wav_stage_factory().decode_stream_priority
        )
    device_generator_state = device_module.get_rng_state(model.token2wav.device)
    output = model(codec_tokens=torch.tensor(CHECKPOINT_CODEC_TOKENS))
    assert torch.equal(
        device_generator_state, device_module.get_rng_state(model.token2wav.device)
    )
    waveform = output["waveform"]
    assert output["sample_rate"] == 24000
    assert waveform.dtype == np.float32
    assert waveform.shape == (len(CHECKPOINT_CODEC_TOKENS) * SAMPLES_PER_CODEC_TOKEN,)
    assert np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) > 1e-5
    assert np.max(np.abs(waveform)) <= 0.99


@pytest.mark.accelerator
def test_native_vocoder_batch_matches_single_request_shapes() -> None:
    model = load_checkpoint_model(require_checkpoint_dir())
    tokens_a = CHECKPOINT_CODEC_TOKENS
    tokens_b = tokens_a + [3645, 3726]
    batched = model.vocode([tokens_a, tokens_b], [None, None])
    single_a = model.vocode([tokens_a], [None])[0]
    single_b = model.vocode([tokens_b], [None])[0]
    assert (
        batched[0].shape == single_a.shape == (len(tokens_a) * SAMPLES_PER_CODEC_TOKEN,)
    )
    assert (
        batched[1].shape == single_b.shape == (len(tokens_b) * SAMPLES_PER_CODEC_TOKEN,)
    )
    assert all(np.isfinite(wave).all() for wave in (*batched, single_a, single_b))


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("enable_flow_variable_length", "max_relative_rms_error"),
    [(False, 1e-3), (True, 2e-2)],
)
def test_mixed_reference_batch_matches_single_row_mels(
    enable_flow_variable_length: bool,
    max_relative_rms_error: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if enable_flow_variable_length and resolve_concrete_device(None).type == "npu":
        pytest.skip("packed flow reaches varlen_attn, which is CUDA-only")
    checkpoint = require_checkpoint_dir()
    model = load_checkpoint_model(
        checkpoint, enable_flow_variable_length=enable_flow_variable_length
    )
    reference_path = checkpoint / "assets" / "HT_ref_audio.wav"
    audio, sample_rate = sf.read(reference_path, dtype="float32", always_2d=True)
    short_reference = io.BytesIO()
    sf.write(short_reference, audio[: audio.shape[0] // 2], sample_rate, format="wav")
    references = [str(reference_path), short_reference.getvalue(), str(reference_path)]
    speech_tokens = model.token2wav.prepare_prompt(str(reference_path)).prompt_tokens
    codec_tokens = speech_tokens.reshape(-1).tolist()
    sequences = [codec_tokens[:60], codec_tokens[10:110], codec_tokens[40:65]]
    generated_mels: list[torch.Tensor] = []
    flow_inference = model.token2wav.flow.inference

    def record_generated_mel(*flow_inputs: torch.Tensor | int) -> torch.Tensor:
        generated_mel = flow_inference(*flow_inputs)
        generated_mels.append(generated_mel)
        return generated_mel

    monkeypatch.setattr(model.token2wav.flow, "inference", record_generated_mel)
    try:
        model.vocode(sequences, references)
        batched_mels = generated_mels.pop()
        for row, (tokens, reference) in enumerate(
            zip(sequences, references, strict=True)
        ):
            model.vocode([tokens], [reference])
            single_mel = generated_mels.pop()[0]
            batched_mel = batched_mels[row, :, : single_mel.shape[-1]]
            assert (
                relative_rms_error(batched_mel, single_mel) < max_relative_rms_error
            ), f"row {row}"
    finally:
        model.close_reference_pool()


@pytest.mark.parametrize(
    "compile_dense,variable_length,enable_graph,streaming,expected_order",
    [
        (True, False, True, True, ["compile", "warmup", "capture"]),
        (False, True, True, False, ["capture"]),
        (True, False, False, False, ["compile", "warmup"]),
    ],
)
def test_flow_graph_capture_follows_compile_warmup(
    tmp_path: Path,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    compile_dense: bool,
    variable_length: bool,
    enable_graph: bool,
    streaming: bool,
    expected_order: list[str],
) -> None:
    order: list[str] = []
    block = MagicMock()
    eager = block.forward
    compiled = MagicMock(wraps=eager)
    fake_token2wav.flow.decoder.estimator.blocks = [block]
    monkeypatch.setattr(
        torch,
        "compile",
        MagicMock(
            side_effect=lambda *args, **kwargs: order.append("compile") or compiled
        ),
    )
    monkeypatch.setattr(torch, "zeros", MagicMock(return_value=torch.empty(1)))
    monkeypatch.setattr(torch, "tensor", MagicMock(return_value=torch.empty(1)))
    monkeypatch.setattr(
        MiniCPMOCode2Wav,
        "flow_mel",
        MagicMock(side_effect=lambda *args: order.append("warmup")),
    )
    fake_token2wav.capture_flow_graphs.side_effect = lambda *args: order.append(
        "capture"
    )
    model = MiniCPMOCode2Wav(
        str(tmp_path),
        request_streaming=streaming,
        enable_dit_torch_compile=compile_dense,
        enable_flow_variable_length=variable_length,
        enable_flow_cuda_graph=enable_graph,
        flow_cuda_graph_capture_shapes=(),
        packed_dit_cuda_graph_capture_shapes=(),
        reference_workers=1,
        prompt_cache_capacity=1,
        decode_stream_priority=0,
        enable_flow_block_compile=False,
    )
    try:
        assert order == expected_order
        if compile_dense and streaming:
            assert fake_token2wav.flow.decoder.estimator.dense_blocks == [compiled]
            assert block.forward is eager
        elif compile_dense:
            assert block.forward is compiled
        assert (
            fake_token2wav.flow.decoder.estimator.enable_variable_length
            is variable_length
        )
    finally:
        model.close_reference_pool()


@pytest.mark.parametrize(
    ("dit_compile", "hift_compile", "expected_limit"),
    [(False, False, 8), (True, False, 8), (False, True, 8), (True, True, 64)],
)
def test_combined_compile_raises_dynamo_cache_limit(
    tmp_path: Path,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    dit_compile: bool,
    hift_compile: bool,
    expected_limit: int,
) -> None:
    import torch._dynamo as torch_dynamo

    # note: torch._dynamo.config serves this name through a module __getattr__,
    # so monkeypatch's undo would delattr it out of the backing store; set and
    # restore it by hand instead.
    original_limit = torch_dynamo.config.cache_size_limit
    torch_dynamo.config.cache_size_limit = 8
    block = MagicMock()
    fake_token2wav.flow.decoder.estimator.blocks = [block]
    monkeypatch.setattr(
        torch,
        "compile",
        MagicMock(side_effect=lambda target, **kwargs: target),
    )
    monkeypatch.setattr(torch, "zeros", MagicMock(return_value=torch.empty(1)))
    monkeypatch.setattr(torch, "tensor", MagicMock(return_value=torch.empty(1)))
    monkeypatch.setattr(MiniCPMOCode2Wav, "flow_mel", MagicMock())
    model = MiniCPMOCode2Wav(
        str(tmp_path),
        enable_dit_torch_compile=dit_compile,
        enable_hift_torch_compile=hift_compile,
        enable_flow_variable_length=False,
        enable_flow_cuda_graph=False,
        flow_cuda_graph_capture_shapes=(),
        packed_dit_cuda_graph_capture_shapes=(),
        reference_workers=1,
        prompt_cache_capacity=1,
        decode_stream_priority=0,
        enable_flow_block_compile=False,
    )
    try:
        assert torch_dynamo.config.cache_size_limit == expected_limit
    finally:
        model.close_reference_pool()
        torch_dynamo.config.cache_size_limit = original_limit


@pytest.fixture(scope="module")
def compiled_vocoder() -> Iterator[MiniCPMOCode2Wav]:
    checkpoint = find_checkpoint_dir()
    device = resolve_concrete_device(None)
    if checkpoint is None or device.type != "cuda":
        pytest.skip("Set MINICPMO_CHECKPOINT and provide CUDA for compiled flow checks")
    else:
        pass
    factory = code2wav_stage_factory()
    model = MiniCPMOCode2Wav(
        str(checkpoint),
        device=str(device),
        dtype=factory.dtype,
        enable_dit_torch_compile=True,
        enable_hift_torch_compile=True,
        enable_flow_variable_length=factory.enable_flow_variable_length,
        enable_flow_cuda_graph=False,
        flow_cuda_graph_capture_shapes=(),
        packed_dit_cuda_graph_capture_shapes=(),
        reference_workers=factory.reference_workers,
        prompt_cache_capacity=factory.prompt_cache_capacity,
        decode_stream_priority=factory.decode_stream_priority,
        enable_flow_block_compile=factory.enable_flow_block_compile,
    )
    yield model
    model.close_reference_pool()


@pytest.mark.accelerator
def test_compiled_flow_serves_new_batches_without_recompiling(
    compiled_vocoder: MiniCPMOCode2Wav,
) -> None:
    tokens = CHECKPOINT_CODEC_TOKENS
    sequences = [tokens * 3, tokens, *([tokens * 7] * 5)]
    with torch.compiler.set_stance("fail_on_recompile"):
        waveforms = compiled_vocoder.vocode(sequences[:2], [None] * 2)
        waveforms += compiled_vocoder.vocode(sequences[2:], [None] * 5)
    assert [wave.shape for wave in waveforms] == [
        (len(sequence) * SAMPLES_PER_CODEC_TOKEN,) for sequence in sequences
    ]
    assert all(np.isfinite(wave).all() for wave in waveforms)


@pytest.mark.accelerator
@pytest.mark.serial
def test_compiled_streaming_and_offline_vocode_do_not_recompile() -> None:
    """Default compiled+graphed streaming (bs=1,2,4) and offline vocoding run without Dynamo recompiles."""
    from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
        StreamChunk,
        clone_stream_caches,
    )

    checkpoint = find_checkpoint_dir()
    device = resolve_concrete_device(None)
    if checkpoint is None or device.type != "cuda":
        pytest.skip(
            "Set MINICPMO_CHECKPOINT and provide CUDA for compiled streaming checks"
        )
    else:
        pass
    factory = code2wav_stage_factory()
    model = MiniCPMOCode2Wav(
        str(checkpoint),
        device=str(device),
        dtype=factory.dtype,
        request_streaming=True,
        enable_dit_torch_compile=True,
        enable_hift_torch_compile=True,
        enable_flow_variable_length=factory.enable_flow_variable_length,
        enable_flow_cuda_graph=True,
        flow_cuda_graph_capture_shapes=factory.flow_cuda_graph_capture_shapes,
        packed_dit_cuda_graph_capture_shapes=factory.packed_dit_cuda_graph_capture_shapes,
        reference_workers=factory.reference_workers,
        prompt_cache_capacity=factory.prompt_cache_capacity,
        decode_stream_priority=factory.decode_stream_priority,
        enable_flow_block_compile=factory.enable_flow_block_compile,
        stream_chunk_graph_max_streams=4,
        stream_codec_chunk_size=25,
    )
    try:
        prompt = model.prefetch_reference("req-0", None).result()
        chunk_tokens = (CHECKPOINT_CODEC_TOKENS * 6)[:28]
        assert len(chunk_tokens) == 28
        tail_tokens = (CHECKPOINT_CODEC_TOKENS * 3)[:12]
        assert len(tail_tokens) == 12
        max_graph_history = max(
            graph.history_capacity
            for graph in model.token2wav.flow.decoder.chunk_graphs
        )
        eager_prompt_tokens = (max_graph_history + 20) // model.token2wav.flow.up_rate
        eager_prompt = SpeakerPrompt(
            prompt_tokens=prompt.prompt_tokens.repeat(
                1, (eager_prompt_tokens // prompt.prompt_tokens.shape[1]) + 1
            )[:, :eager_prompt_tokens].contiguous(),
            prompt_token_lengths=torch.tensor(
                [eager_prompt_tokens], dtype=torch.int32, device=device
            ),
            speaker_embedding=prompt.speaker_embedding,
            prompt_mel=prompt.prompt_mel.repeat(
                1,
                (
                    (eager_prompt_tokens * model.token2wav.flow.up_rate)
                    // prompt.prompt_mel.shape[1]
                )
                + 1,
                1,
            )[:, : eager_prompt_tokens * model.token2wav.flow.up_rate].contiguous(),
        )
        replay_spy = MagicMock(wraps=model.token2wav.flow.decoder.replay_chunk)
        model.token2wav.flow.decoder.replay_chunk = replay_spy
        dense_block_0 = model.token2wav.flow.decoder.estimator.dense_blocks[0]
        dense_spy = MagicMock(wraps=dense_block_0)
        model.token2wav.flow.decoder.estimator.dense_blocks[0] = dense_spy
        hift_spy = MagicMock(wraps=model.token2wav.hift.compiled_decode_body)
        model.token2wav.hift.compiled_decode_body = hift_spy
        # 400 tokens -> 300 prompt + 800 generated = 1100 mel frames (> 1024 max batch-1 Flow graph bucket, CFG batch 2 < MIN_PACKED_BATCH_SIZE=3).
        long_offline_tokens = CHECKPOINT_CODEC_TOKENS * 80
        assert len(long_offline_tokens) == 400
        with torch.compiler.set_stance("fail_on_recompile"):
            with model.device_context, torch.cuda.stream(model.decode_stream):
                base_caches = model.open_stream_caches("req-0", prompt)
                for bs in (1, 2, 4):
                    before_replays = replay_spy.call_count
                    chunks = [
                        StreamChunk(
                            token_ids=chunk_tokens,
                            prompt=prompt,
                            caches=clone_stream_caches(base_caches),
                            is_last_chunk=False,
                            noise_generator=torch.Generator(device=device).manual_seed(
                                i
                            ),
                        )
                        for i in range(bs)
                    ]
                    out1 = model.token2wav.stream_waveforms(chunks)
                    chunks2 = [
                        StreamChunk(
                            token_ids=chunk_tokens,
                            prompt=prompt,
                            caches=out1[i][1],
                            is_last_chunk=False,
                            noise_generator=chunks[i].noise_generator,
                        )
                        for i in range(bs)
                    ]
                    out2 = model.token2wav.stream_waveforms(chunks2)
                    assert replay_spy.call_count == before_replays + 2
                    assert all(np.isfinite(w).all() for w, _ in (*out1, *out2))
                    if bs == 1:
                        tail_replays_before = replay_spy.call_count
                        tail_out = model.token2wav.stream_waveforms(
                            [
                                StreamChunk(
                                    token_ids=tail_tokens,
                                    prompt=prompt,
                                    caches=out2[0][1],
                                    is_last_chunk=True,
                                    noise_generator=chunks[0].noise_generator,
                                )
                            ]
                        )
                        assert replay_spy.call_count == tail_replays_before + 1
                        assert np.isfinite(tail_out[0][0]).all()
                    else:
                        pass
                # Cold eager miss: prompt history strictly exceeds all chunk graph buckets.
                eager_replays_before = replay_spy.call_count
                cold_eager_caches = model.token2wav.open_stream(eager_prompt)
                cold_eager_out = model.token2wav.stream_waveforms(
                    [
                        StreamChunk(
                            token_ids=chunk_tokens,
                            prompt=eager_prompt,
                            caches=cold_eager_caches,
                            is_last_chunk=False,
                            noise_generator=torch.Generator(device=device).manual_seed(
                                9
                            ),
                        )
                    ]
                )
                assert replay_spy.call_count == eager_replays_before
                assert np.isfinite(cold_eager_out[0][0]).all()
            off_graphed = model.vocode(
                [CHECKPOINT_CODEC_TOKENS * 2, CHECKPOINT_CODEC_TOKENS * 3], [None, None]
            )
            assert all(np.isfinite(w).all() for w in off_graphed)
            dense_before = dense_spy.call_count
            hift_before = hift_spy.call_count
            off_compiled = model.vocode([long_offline_tokens], [None])
            assert dense_spy.call_count > dense_before
            assert hift_spy.call_count > hift_before
            assert all(np.isfinite(w).all() for w in off_compiled)
        model.release_reference("req-0")
    finally:
        model.close_reference_pool()


@pytest.mark.accelerator
def test_compiled_flow_matches_eager(compiled_vocoder: MiniCPMOCode2Wav) -> None:
    device = compiled_vocoder.token2wav.device
    tokens = torch.tensor(
        [CHECKPOINT_CODEC_TOKENS * 7], dtype=torch.int32, device=device
    )
    token_lengths = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=device)
    prompts = compiled_vocoder.prepare_references([None])
    compiled = compiled_vocoder.flow_mel(tokens, token_lengths, prompts).float()
    with torch.compiler.set_stance("force_eager"):
        eager = compiled_vocoder.flow_mel(tokens, token_lengths, prompts).float()
    assert relative_rms_error(compiled, eager) < 5e-3


@pytest.mark.accelerator
def test_compiled_hift_matches_eager(compiled_vocoder: MiniCPMOCode2Wav) -> None:
    device = compiled_vocoder.token2wav.device
    tokens = torch.tensor(
        [CHECKPOINT_CODEC_TOKENS * 7], dtype=torch.int32, device=device
    )
    token_lengths = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=device)
    prompts = compiled_vocoder.prepare_references([None])
    hift = compiled_vocoder.token2wav.hift
    with torch.inference_mode():
        mel = compiled_vocoder.flow_mel(tokens, token_lengths, prompts).float()
        _, source = hift(speech_feat=mel)
        compiled = hift.decode(mel, source)
        with torch.compiler.set_stance("force_eager"):
            eager = hift.decode(mel, source)
    assert relative_rms_error(compiled, eager) < 1e-2


@pytest.mark.accelerator
@pytest.mark.serial
@pytest.mark.parametrize("compile_body", [False, True])
def test_hift_graph_matches_decode_across_shapes_and_replays(
    compile_body: bool,
) -> None:
    """Graphs preserve waveform boundaries, new inputs and earlier pooled outputs."""
    require_cuda()
    # note (MayDomine): backend flags are dynamic attributes; restore values instead of monkeypatching them.
    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(
            benchmark=False, deterministic=True, allow_tf32=False
        ):
            torch.manual_seed(7)
            hift = HiFTGenerator(base_channels=32).cuda().eval()
            if compile_body:
                hift.compiled_decode_body = torch.compile(
                    hift.decode_body,
                    dynamic=True,
                    fullgraph=True,
                    options={"triton.cudagraphs": False},
                )
            else:
                pass
            runner = HiftBodyCudaGraphRunner(
                hift.compiled_decode_body or hift.decode_body
            )
            device = hift.stft_window.device
            runner.capture(
                ((1, 4), (2, 6)),
                device=device,
                mel_channels=80,
                samples_per_frame=int(hift.f0_upsamp.scale_factor),
                fft_samples=hift.istft_params["n_fft"],
                hop_samples=hift.istft_params["hop_len"],
            )
            fallback = MagicMock(wraps=runner.decode_body)
            runner.decode_body = fallback
            saved_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
            with torch.inference_mode():
                # note (MayDomine): alternating tails expose stale padding and missing masks.
                for batch_size, mel_frames in (
                    (1, 4),
                    (2, 6),
                    (1, 3),
                    (1, 5),
                    (1, 1),
                    (3, 4),
                    (1, 7),
                    (1, 4),
                ):
                    mel = torch.randn(batch_size, 80, mel_frames, device=device)
                    source = (
                        torch.randn(
                            batch_size,
                            1,
                            mel_frames * int(hift.f0_upsamp.scale_factor),
                            device=device,
                        )
                        * 0.01
                    )
                    hift.body_graph_runner = None
                    expected_waveform = hift.decode(mel, source)
                    hift.body_graph_runner = runner
                    actual_waveform = hift.decode(mel, source)
                    torch.testing.assert_close(
                        actual_waveform, expected_waveform, rtol=1e-4, atol=1e-5
                    )
                    real, imaginary = hift.stft(source.squeeze(1))
                    spectrum = torch.cat((real, imaginary), dim=1)
                    magnitude, phase = runner.run(mel, spectrum)
                    expected_magnitude, expected_phase = hift.decode_body(mel, spectrum)
                    saved_outputs.extend(
                        ((magnitude, expected_magnitude), (phase, expected_phase))
                    )
                for actual, expected in saved_outputs:
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            assert runner.graphs.keys() == {(1, 4), (2, 6)}
            assert fallback.call_count == 4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32


def test_hift_graph_without_capture_preserves_cpu_decode() -> None:
    """An empty graph table keeps the full waveform and its boundary unchanged."""
    torch.manual_seed(7)
    hift = HiFTGenerator(base_channels=32).eval()
    mel = torch.randn(1, 80, 3)
    source = torch.randn(1, 1, 3 * int(hift.f0_upsamp.scale_factor)) * 0.01
    with torch.inference_mode():
        expected = hift.decode(mel, source)
        hift.body_graph_runner = HiftBodyCudaGraphRunner(hift.decode_body)
        actual = hift.decode(mel, source)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dit_torch_compile_rejects_non_cuda_device() -> None:
    with pytest.raises(ValueError, match="CUDA only"):
        MiniCPMOCode2Wav(
            "unused",
            device="xpu:0",
            enable_dit_torch_compile=True,
            enable_flow_variable_length=True,
            enable_flow_cuda_graph=False,
            flow_cuda_graph_capture_shapes=(),
            packed_dit_cuda_graph_capture_shapes=(),
            reference_workers=8,
            prompt_cache_capacity=32,
            decode_stream_priority=0,
            enable_flow_block_compile=False,
        )


def wav_data_uri(audio: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")


def talker_payload(
    *,
    request_id: str = "test",
    codec_tokens: list[int] | None = None,
    params: dict[str, object] | None = None,
    metadata: dict[str, object] | None = None,
) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs=None, params=params or {}, metadata=metadata or {}),
        data=MiniCPMOPipelineState(
            engine_outputs={
                "talker": {"codec_tokens": torch.tensor(codec_tokens or [1, 2])}
            }
        ).to_dict(),
    )


def test_chat_api_forwards_reference_to_vocoder() -> None:
    reference = wav_data_uri(b"reference")
    request = ChatCompletionRequest(
        model="minicpm-o",
        messages=[{"role": "user", "content": "Hello"}],
        modalities=["text", "audio"],
        audio={"format": "wav", "ref_audio": reference},
    )
    generate_request = build_chat_generate_request(request)
    payload = talker_payload(
        params=build_params(generate_request), metadata=generate_request.metadata
    )
    assert code2wav_reference_audio(project_talker_to_code2wav(payload)) == b"reference"


def test_invalid_reference_does_not_silently_use_default() -> None:
    payload = talker_payload(params={"ref_audio": "/tmp/ref.wav"})
    with pytest.raises(ValueError, match="inline audio"):
        code2wav_reference_audio(payload)


@pytest.mark.parametrize(
    "references",
    [[b"a", b"a", b"a"], [b"a", b"a", b"spk-b"]],
    ids=["shared_reference", "mixed_references"],
)
def test_vocode_conditions_each_row_on_its_reference(
    build_code2wav_model: Code2WavBuilder, references: list[bytes]
) -> None:
    sequences = [[1, 2], [3, 4, 5], [6]]
    waveforms = build_code2wav_model().vocode(sequences, references)
    for tokens, reference, waveform in zip(
        sequences, references, waveforms, strict=True
    ):
        np.testing.assert_array_equal(waveform, expected_waveform(tokens, reference))


def test_vocode_prepares_and_decodes_on_its_private_stream(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    """Reference preparation and decoding leave the caller's stream unchanged."""
    flow_streams: list[torch.Stream] = []
    hift_streams: list[torch.Stream] = []
    reference_preparation_streams: list[torch.Stream] = []

    def record_reference_preparation_stream(source: str | bytes) -> SpeakerPrompt:
        reference_preparation_streams.append(torch.cpu.current_stream())
        return fake_prepare_prompt(source)

    def record_flow_stream(
        speech_tokens: torch.Tensor,
        speech_token_lengths: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_token_lengths: torch.Tensor,
        prompt_mels: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        n_timesteps: int,
    ) -> torch.Tensor:
        flow_streams.append(torch.cpu.current_stream())
        return fake_flow_inference(
            speech_tokens,
            speech_token_lengths,
            prompt_tokens,
            prompt_token_lengths,
            prompt_mels,
            speaker_embeddings,
            n_timesteps,
        )

    def record_hift_stream(speech_feat: torch.Tensor) -> tuple[torch.Tensor, None]:
        hift_streams.append(torch.cpu.current_stream())
        return fake_hift(speech_feat)

    fake_token2wav.flow.inference.side_effect = record_flow_stream
    fake_token2wav.hift.side_effect = record_hift_stream
    fake_token2wav.prepare_prompt.side_effect = record_reference_preparation_stream
    references = [b"a", b"b"]
    # note (zhaochenyang20): CPU current-stream state is process-global, so one worker.
    model = build_code2wav_model(reference_workers=1)
    caller_stream = torch.cpu.current_stream()
    model.vocode([[1, 2], [3]], references)
    assert reference_preparation_streams == [model.decode_stream] * len(references)
    assert flow_streams
    assert hift_streams
    assert all(stream == model.decode_stream for stream in flow_streams)
    assert all(stream == model.decode_stream for stream in hift_streams)
    assert model.decode_stream != caller_stream
    assert torch.cpu.current_stream() == caller_stream


@pytest.mark.parametrize(
    ("platform", "stream_priority"),
    [
        (XPUOmniPlatform(), 0),
        (CUDAOmniPlatform(), CODE2WAV_DECODE_STREAM_PRIORITY),
    ],
    ids=["xpu", "cuda"],
)
def test_duplex_speech_decode_stream_uses_the_platform_priority(
    platform: OmniPlatform,
    stream_priority: int,
    tmp_path: Path,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A priority -1 decode stream crashed the duplex speech stage on the first XPU card."""
    reference_audio_path = tmp_path / "reference.wav"
    reference_audio_path.write_bytes(DEFAULT_REFERENCE_AUDIO)
    device_module = torch.get_device_module(platform.device_type)
    fake_token2wav.device = torch.device(platform.device_type, 0)
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(code2wav, "current_platform", platform)
    monkeypatch.setattr(device_module, "Stream", OfflineCudaStream)
    monkeypatch.setattr(device_module, "current_stream", current_offline_cuda_stream)
    monkeypatch.setattr(device_module, "device", lambda device: nullcontext())
    monkeypatch.setattr(native_stages, "MiniCPMOVocoderRuntime", UnwarmedVocoderRuntime)

    scheduler = native_stages.create_speech_scheduler(
        str(tmp_path),
        gpu_id=0,
        reference_audio=str(reference_audio_path),
        batch_sessions=False,
    )
    codec = scheduler.session_hooks.runtime.code2wav
    try:
        assert codec.decode_stream.priority == stream_priority
    finally:
        codec.close_reference_pool()


def test_code2wav_executor_uses_the_stage_batch_window(
    build_code2wav_model: Code2WavBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = code2wav_stage_factory()
    scheduler = build_code2wav_stage(build_code2wav_model(), monkeypatch)
    assert scheduler.max_batch_size == factory.max_batch_size
    assert scheduler.max_batch_wait_s == (
        float(factory.max_batch_wait_ms) / MILLISECONDS_PER_SECOND
    )
    assert scheduler.batch_wait_when_idle is factory.batch_wait_when_idle


def test_speech_pipeline_runs_code2wav_in_its_own_process_on_the_talker_gpu() -> None:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")

    topology = build_compiled_process_topology(config)
    placement = build_stage_placement_plan(config)

    assert (
        topology.stage_to_process["code2wav"] == "code2wav"
    ), "code2wav owns a process"
    assert topology.stage_to_process["talker"] == "talker", "talker keeps its process"
    assert (
        placement.stages["code2wav"].gpu_ids == placement.stages["talker"].gpu_ids
    ), "code2wav shares the talker's GPU"


def test_flow_noise_buffer_repeats_across_global_seeds() -> None:
    first_global_seed = 11
    second_global_seed = 29
    estimator = DiT(
        in_channels=16,
        out_channels=4,
        depth=1,
        num_heads=2,
        head_dim=16,
        hidden_size=32,
    )
    saved_rng_state = torch.get_rng_state()

    try:
        torch.manual_seed(first_global_seed)
        state_before = torch.get_rng_state()
        first_decoder = CausalConditionalCFM(estimator)
        state_after = torch.get_rng_state()
        torch.manual_seed(second_global_seed)
        second_decoder = CausalConditionalCFM(estimator)
    finally:
        torch.set_rng_state(saved_rng_state)

    assert torch.equal(
        first_decoder.rand_noise, second_decoder.rand_noise
    ), "flow noise buffer must match across different global seeds"
    assert torch.equal(
        state_before, state_after
    ), "flow noise setup must leave global RNG state untouched"


def test_hift_forward_repeats_across_global_seeds() -> None:
    first_global_seed = 11
    second_global_seed = 29
    base_channels = 32
    mel_channels = 80
    mel_frames = 3
    saved_rng_state = torch.get_rng_state()

    try:
        torch.manual_seed(first_global_seed)
        first_hift = HiFTGenerator(
            base_channels=base_channels,
            f0_predictor=ConvRNNF0Predictor(cond_channels=base_channels),
        ).eval()
        second_hift = HiFTGenerator(
            base_channels=base_channels,
            f0_predictor=ConvRNNF0Predictor(cond_channels=base_channels),
        ).eval()
        second_hift.load_state_dict(first_hift.state_dict())
        speech_features = torch.randn(1, mel_channels, mel_frames)
        torch.manual_seed(first_global_seed)
        state_before = torch.get_rng_state()
        first_waveform, first_source = first_hift(speech_features)
        state_after = torch.get_rng_state()
        torch.manual_seed(second_global_seed)
        second_waveform, second_source = second_hift(speech_features)
    finally:
        torch.set_rng_state(saved_rng_state)

    assert torch.equal(
        first_source, second_source
    ), "HiFT source signal must match across different global seeds"
    assert torch.equal(
        first_waveform, second_waveform
    ), "HiFT waveform must match across different global seeds"
    assert torch.equal(
        state_before, state_after
    ), "HiFT forward must leave global RNG state untouched"


def test_cuda_flow_blocks_compile_with_packed_precision(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow_blocks = [MagicMock(), MagicMock()]
    fake_token2wav.device = torch.device("cuda")
    fake_token2wav.flow.decoder.estimator.blocks = flow_blocks
    install_offline_cuda_streams(monkeypatch)
    compiled_options = capture_flow_compile(monkeypatch)
    build_code2wav_model(enable_flow_block_compile=True)
    assert compiled_options == [PACKED_FLOW_COMPILE, PACKED_FLOW_COMPILE]


@pytest.mark.parametrize(
    ("device_type", "enable_flow_block_compile"),
    [("cpu", True), ("cuda", False)],
    ids=["cpu_vocoder", "compilation_disabled"],
)
def test_flow_blocks_stay_eager_without_cuda_compilation(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    device_type: Literal["cpu", "cuda"],
    enable_flow_block_compile: bool,
) -> None:
    fake_token2wav.device = torch.device(device_type)
    fake_token2wav.flow.decoder.estimator.blocks = [MagicMock()]
    if device_type == "cuda":
        install_offline_cuda_streams(monkeypatch)
    else:
        pass
    compiled_options = capture_flow_compile(monkeypatch)
    build_code2wav_model(enable_flow_block_compile=enable_flow_block_compile)
    assert compiled_options == []


def test_vocode_mixed_lengths_preserve_hift_boundaries(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    fake_token2wav.hift.side_effect = boundary_sensitive_hift
    model = build_code2wav_model()
    sequences = [[1, 2], [3, 4, 5], [6, 7]]
    batched = model.vocode(sequences, [b"a"] * len(sequences))
    for tokens, waveform in zip(sequences, batched, strict=True):
        np.testing.assert_array_equal(waveform, model.vocode([tokens], [b"a"])[0])


def test_vocode_rejects_empty_sequences(
    build_code2wav_model: Code2WavBuilder,
) -> None:
    model = build_code2wav_model()
    assert model.vocode([], []) == []
    with pytest.raises(ValueError, match="non-empty"):
        model.vocode([[1], []], [b"a", b"a"])


def test_prompt_cache_reuses_references_and_evicts_least_recent(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    model = build_code2wav_model(prompt_cache_capacity=2)
    for reference in (b"a", b"b", b"a", b"c", b"a", b"b"):
        model.prepare_references([reference])
    assert fake_token2wav.prepare_prompt.call_count == 4


@pytest.mark.parametrize("reference_workers", [1])
def test_prepare_references_prepares_identical_rows_once(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    reference_workers: int,
) -> None:
    model = build_code2wav_model(reference_workers=reference_workers)
    prompts = model.prepare_references([b"a"] * 8)
    assert [prompt.prompt_tokens[0, 0].item() for prompt in prompts] == [ord("a")] * 8
    fake_token2wav.prepare_prompt.assert_called_once()


def test_prepare_references_runs_in_parallel_and_restores_row_order(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    both_started = threading.Barrier(2, timeout=THREAD_WAIT_SECONDS)
    second_finished = threading.Event()

    def prepare_out_of_order(reference_audio: bytes) -> SpeakerPrompt:
        both_started.wait()
        if reference_audio == b"a":
            assert second_finished.wait(THREAD_WAIT_SECONDS)
        else:
            second_finished.set()
        return fake_speaker_prompt(reference_audio)

    fake_token2wav.prepare_prompt.side_effect = prepare_out_of_order
    model = build_code2wav_model(reference_workers=2)
    prompts = model.prepare_references([b"a", b"b", b"a", b"b"])
    assert [prompt.prompt_tokens[0, 0].item() for prompt in prompts] == [97, 98, 97, 98]
    assert fake_token2wav.prepare_prompt.call_count == 2


def test_failed_reference_batch_drains_workers_and_can_retry(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    slow_started = threading.Event()
    failed = threading.Event()
    release_slow = threading.Event()

    def fail_while_other_runs(reference_audio: bytes) -> SpeakerPrompt:
        if reference_audio == b"a":
            assert slow_started.wait(THREAD_WAIT_SECONDS)
            failed.set()
            raise ValueError("invalid reference")
        else:
            slow_started.set()
            assert release_slow.wait(THREAD_WAIT_SECONDS)
            return fake_speaker_prompt(reference_audio)

    fake_token2wav.prepare_prompt.side_effect = fail_while_other_runs
    model = build_code2wav_model(reference_workers=2)
    with ThreadPoolExecutor(max_workers=1) as caller:
        preparation = caller.submit(model.prepare_references, [b"a", b"b"])
        try:
            assert failed.wait(THREAD_WAIT_SECONDS)
            with pytest.raises(TimeoutError):
                preparation.result(timeout=BLOCKED_CALL_PROBE_SECONDS)
        finally:
            release_slow.set()
        with pytest.raises(ValueError, match="invalid reference"):
            preparation.result(timeout=THREAD_WAIT_SECONDS)

    fake_token2wav.prepare_prompt.side_effect = fake_prepare_prompt
    prompts = model.prepare_references([b"a", b"b"])
    assert [prompt.prompt_tokens[0, 0].item() for prompt in prompts] == [97, 98]


@pytest.mark.parametrize("reference_workers", [1])
def test_close_reference_pool_waits_for_running_preparation(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    reference_workers: int,
) -> None:
    started = threading.Event()
    closing = threading.Event()
    release = threading.Event()
    preparation_threads: set[threading.Thread] = set()

    def blocking_prepare(reference_audio: bytes) -> SpeakerPrompt:
        preparation_threads.add(threading.current_thread())
        started.set()
        assert release.wait(THREAD_WAIT_SECONDS)
        return fake_speaker_prompt(reference_audio)

    fake_token2wav.prepare_prompt.side_effect = blocking_prepare
    model = build_code2wav_model(reference_workers=reference_workers)

    def close() -> None:
        closing.set()
        model.close_reference_pool()

    with ThreadPoolExecutor(max_workers=2) as callers:
        preparation = callers.submit(model.prepare_references, [b"a", b"b"])
        try:
            assert started.wait(THREAD_WAIT_SECONDS)
            shutdown = callers.submit(close)
            assert closing.wait(THREAD_WAIT_SECONDS)
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=BLOCKED_CALL_PROBE_SECONDS)
        finally:
            release.set()
        assert len(preparation.result(timeout=THREAD_WAIT_SECONDS)) == 2
        shutdown.result(timeout=THREAD_WAIT_SECONDS)
    assert all(not thread.is_alive() for thread in preparation_threads)


def test_stage_stop_rejects_new_reference_preparation(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_code2wav_model()
    scheduler = build_code2wav_stage(model, monkeypatch)
    scheduler.stop()
    with pytest.raises(RuntimeError):
        model.prepare_references([b"a", b"b"])
    fake_token2wav.prepare_prompt.assert_not_called()


@pytest.mark.parametrize(
    ("reference_workers", "prompt_cache_capacity"), [(0, 32), (8, 0)]
)
def test_reference_configuration_rejects_non_positive_values(
    build_code2wav_model: Code2WavBuilder,
    reference_workers: int,
    prompt_cache_capacity: int,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        build_code2wav_model(
            reference_workers=reference_workers,
            prompt_cache_capacity=prompt_cache_capacity,
        )


def test_vocode_payloads_returns_each_row_with_its_reference(
    build_code2wav_model: Code2WavBuilder,
) -> None:
    rows = [
        ("a", [1, 2], b"spk-a"),
        ("b", [3], None),
        ("c", [4, 5, 6], b"spk-a"),
    ]
    payloads = [
        talker_payload(
            request_id=request_id,
            codec_tokens=codec_tokens,
            params={} if reference is None else {"ref_audio": wav_data_uri(reference)},
        )
        for request_id, codec_tokens, reference in rows
    ]
    outputs = vocode_code2wav_payloads(build_code2wav_model(), payloads)
    for (request_id, codec_tokens, reference), output in zip(
        rows, outputs, strict=True
    ):
        assert output.request_id == request_id
        assert output.data["sample_rate"] == 24000
        waveform = np.frombuffer(output.data["audio_waveform"], dtype=np.float32)
        np.testing.assert_array_equal(
            waveform,
            expected_waveform(codec_tokens, reference or DEFAULT_REFERENCE_AUDIO),
        )


def test_vocode_payloads_skip_empty_codec_sequences(
    build_code2wav_model: Code2WavBuilder,
) -> None:
    empty = StagePayload(
        request_id="empty",
        request=OmniRequest(inputs=None, params={}, metadata={}),
        data=MiniCPMOPipelineState(
            engine_outputs={
                "talker": {"codec_tokens": torch.empty(0, dtype=torch.long)}
            }
        ).to_dict(),
    )
    outputs = vocode_code2wav_payloads(
        build_code2wav_model(),
        [empty, talker_payload(request_id="voiced", codec_tokens=[4, 5])],
    )
    assert outputs[0].data["audio_waveform_shape"] == [0]
    np.testing.assert_array_equal(
        np.frombuffer(outputs[1].data["audio_waveform"], dtype=np.float32),
        expected_waveform([4, 5], DEFAULT_REFERENCE_AUDIO),
    )


QUEUED_REFERENCES = (("req-a", b"a"), ("req-b", b"b"))


def drain_reference_worker(model: MiniCPMOCode2Wav) -> None:
    """With one worker, a no-op task runs only after earlier prompts are stored."""
    model.reference_executor.submit(int).result(timeout=THREAD_WAIT_SECONDS)


def enqueue_talker_request(
    scheduler: SpeechVocoderScheduler, request_id: str, reference_audio: str
) -> None:
    payload = talker_payload(
        request_id=request_id, params={"ref_audio": reference_audio}
    )
    scheduler.enqueue(IncomingMessage(request_id, "new_request", payload))


def test_prefetched_reference_serves_its_batch_without_second_preparation(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    model = build_code2wav_model(reference_workers=1)
    first = model.prefetch_reference("req-a", b"a")
    drain_reference_worker(model)
    (prompt,) = model.prepare_references([b"a"])
    assert prompt is first.result() and prompt.prompt_tokens.item() == ord("a")
    cached = model.prefetch_reference("req-b", b"a")
    assert cached.done() and cached.result() is prompt
    model.release_reference("req-a")
    model.release_reference("req-b")
    fake_token2wav.prepare_prompt.assert_called_once()


def test_flush_refuses_reserved_speaker_prompts_then_clears_them_after_release(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        model = build_code2wav_model(reference_workers=1)
    model.prefetch_reference("req-a", b"a")
    drain_reference_worker(model)

    (counters,) = registry.cache_stats().values()
    assert counters == {
        "hits": None,
        "misses": None,
        "merged": None,
        "evictions": None,
        "entries": 1,
        "bytes": None,
    }
    expected_ids = list(registry.cache_stats())
    assert expected_ids == ["prompt_cache:1"]
    assert registry.busy_cache_ids() == expected_ids
    assert registry.clear() == ([], expected_ids)
    model.prepare_references([b"a"])
    fake_token2wav.prepare_prompt.assert_called_once()

    model.release_reference("req-a")
    assert registry.busy_cache_ids() == []
    assert registry.clear() == (expected_ids, [])
    assert tuple(registry.cache_stats().values()) == ({**counters, "entries": 0},)
    model.prepare_references([b"a"])
    assert fake_token2wav.prepare_prompt.call_count == 2


def test_queued_references_survive_cache_overflow(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=1)
    for request_id, reference in QUEUED_REFERENCES:
        model.prefetch_reference(request_id, reference)
    drain_reference_worker(model)
    model.prepare_references([reference for _, reference in QUEUED_REFERENCES])
    assert fake_token2wav.prepare_prompt.call_count == len(QUEUED_REFERENCES)


def test_released_references_become_evictable(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=1)
    for request_id, reference in QUEUED_REFERENCES:
        model.prefetch_reference(request_id, reference)
    drain_reference_worker(model)
    for request_id, _ in QUEUED_REFERENCES:
        model.release_reference(request_id)
    model.prepare_references([b"a"])
    assert fake_token2wav.prepare_prompt.call_count == len(QUEUED_REFERENCES) + 1


def test_failed_prefetch_is_retried_by_its_batch(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    fake_token2wav.prepare_prompt.side_effect = ValueError("invalid reference")
    model = build_code2wav_model(reference_workers=1)
    model.prefetch_reference("req-a", b"a")
    drain_reference_worker(model)
    fake_token2wav.prepare_prompt.side_effect = fake_prepare_prompt
    prompts = model.prepare_references([b"a"])
    assert prompts[0].prompt_tokens[0, 0].item() == ord("a")


def test_code2wav_stage_prepares_reference_on_arrival(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_code2wav_model(reference_workers=1)
    scheduler = build_code2wav_stage(model, monkeypatch)
    enqueue_talker_request(scheduler, "req-a", wav_data_uri(b"a"))
    drain_reference_worker(model)
    fake_token2wav.prepare_prompt.assert_called_once()


def test_late_buffered_payload_does_not_pin_a_retired_reference(
    build_code2wav_model: Code2WavBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale payload could reserve a speaker before the scheduler discarded it."""
    model = build_code2wav_model(reference_workers=1)
    scheduler = build_code2wav_stage(model, monkeypatch)
    first = project_talker_to_code2wav(
        talker_payload(params={"ref_audio": wav_data_uri(b"a")})
    )
    message = IncomingMessage("test", "new_request", first, generation=1)
    scheduler.enqueue(message)
    scheduler.handle_new_request_batch([scheduler.inbox.get_nowait()])
    assert scheduler.outbox.get_nowait().type == "result"
    scheduler.enqueue(message)
    assert not model.reference_reservations
    scheduler.abort("canceled")
    canceled = talker_payload(request_id="canceled", params={"ref_audio": b"b"})
    scheduler.enqueue(IncomingMessage("canceled", "new_request", canceled, 2))
    assert not model.reference_reservations


def test_streaming_reference_is_reserved_once_at_admission(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_code2wav_model(reference_workers=1)
    scheduler = build_code2wav_stage(model, monkeypatch)
    fake_token2wav.prepare_prompt_from_features.side_effect = (
        fake_prepare_prompt_from_features
    )
    request = OmniRequest(inputs=None, params={"ref_audio": b"a", "stream": True})
    seed = StagePayload(
        "clone", request, {"reference_features": fake_reference_features(b"a")}
    )
    scheduler.enqueue(IncomingMessage("clone", "new_request", seed))
    assert not model.reference_reservations
    batch = scheduler.collect_new_request_batch(scheduler.inbox.get_nowait())
    scheduler.handle_new_request_batch(batch)
    drain_reference_worker(model)
    fake_token2wav.prepare_prompt_from_features.assert_called_once()
    fake_token2wav.prepare_prompt.assert_not_called()
    assert list(model.reference_reservations.values()) == [1]
    scheduler.abort("clone")
    assert not model.reference_reservations and not model.prompt_cache


def test_code2wav_stage_queues_invalid_reference_without_preparing_it(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_code2wav_stage(build_code2wav_model(), monkeypatch)
    enqueue_talker_request(scheduler, "req-a", "/tmp/ref.wav")
    assert scheduler.inbox.get_nowait().request_id == "req-a"
    fake_token2wav.prepare_prompt.assert_not_called()


def test_code2wav_stage_abort_releases_queued_reference(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=1)
    scheduler = build_code2wav_stage(model, monkeypatch)
    for request_id, reference in QUEUED_REFERENCES:
        enqueue_talker_request(scheduler, request_id, wav_data_uri(reference))
    drain_reference_worker(model)
    for request_id, _ in QUEUED_REFERENCES:
        scheduler.abort(request_id)
    model.prepare_references([b"a"])
    assert fake_token2wav.prepare_prompt.call_count == len(QUEUED_REFERENCES) + 1


def test_code2wav_stage_batch_releases_its_references(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=1)
    scheduler = build_code2wav_stage(model, monkeypatch)
    for request_id, reference in QUEUED_REFERENCES:
        enqueue_talker_request(scheduler, request_id, wav_data_uri(reference))
    scheduler.batch_fn([scheduler.inbox.get_nowait().data for _ in QUEUED_REFERENCES])
    model.prepare_references([b"a"])
    assert fake_token2wav.prepare_prompt.call_count == len(QUEUED_REFERENCES) + 1


@pytest.mark.parametrize(
    ("params", "metadata", "takes_reference_branch"),
    [
        ({}, {}, False),
        ({"ref_audio": "/tmp/ref.wav"}, {}, False),
        ({"ref_audio": wav_data_uri(b"a")}, {"output_modalities": ["text"]}, False),
        ({"ref_audio": wav_data_uri(b"a")}, {}, True),
    ],
    ids=["default_voice", "invalid_reference", "text_output", "voice_clone"],
)
def test_preprocessing_sends_only_voice_clones_to_the_reference_stage(
    params: dict[str, str],
    metadata: dict[str, list[str]],
    takes_reference_branch: bool,
) -> None:
    route = import_string(speech_stage("preprocessing").route_fn)

    destinations = route("clone", talker_payload(params=params, metadata=metadata))

    assert ("reference" in destinations) == takes_reference_branch, destinations


@pytest.mark.parametrize(
    ("params", "arrival_order"),
    [
        ({}, ["talker"]),
        ({"ref_audio": "/tmp/ref.wav"}, ["talker"]),
        ({"ref_audio": wav_data_uri(b"a")}, ["talker", "reference"]),
        ({"ref_audio": wav_data_uri(b"a")}, ["reference", "talker"]),
    ],
    ids=["default_voice", "invalid_reference", "talker_first", "reference_first"],
)
def test_code2wav_waits_for_the_reference_branch_only_when_it_runs(
    params: dict[str, str], arrival_order: list[str]
) -> None:
    stage = speech_stage("code2wav")
    fan_in = AggregatedInput(
        set(stage.wait_for),
        import_string(stage.merge_fn),
        expected_sources_fn=import_string(stage.wait_for_fn),
    )
    talker = talker_payload(request_id="clone", codec_tokens=[7, 8], params=params)
    features = fake_reference_features(b"a")
    branches = {
        "talker": talker,
        "reference": payload_with_state(
            talker, MiniCPMOPipelineState(reference_features=features)
        ),
    }

    *waiting, joined = [
        fan_in.receive("clone", source, branches[source]) for source in arrival_order
    ]

    assert waiting == [None] * len(waiting), "code2wav starts after every branch"
    state = MiniCPMOPipelineState.from_dict(joined.data)
    expected_features = features if "reference" in arrival_order else None
    assert state.reference_features is expected_features, "reference features"
    assert state.engine_outputs["talker"]["codec_tokens"].tolist() == [7, 8], "codec"


def test_code2wav_stage_skips_cpu_reference_work_for_prepared_features(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_token2wav.prepare_prompt_from_features.side_effect = (
        fake_prepare_prompt_from_features
    )
    scheduler = build_code2wav_stage(build_code2wav_model(), monkeypatch)
    talker = talker_payload(
        request_id="clone", params={"ref_audio": wav_data_uri(b"a")}
    )
    state = MiniCPMOPipelineState.from_dict(talker.data)
    state.reference_features = fake_reference_features(b"a")

    scheduler.enqueue(
        IncomingMessage("clone", "new_request", payload_with_state(talker, state))
    )
    (output,) = scheduler.batch_fn([scheduler.inbox.get_nowait().data])

    fake_token2wav.prepare_prompt.assert_not_called()
    fake_token2wav.prepare_prompt_from_features.assert_called_once()
    np.testing.assert_array_equal(
        np.frombuffer(output.data["audio_waveform"], dtype=np.float32),
        expected_waveform([1, 2], b"a"),
    )


def test_a_stage_prepared_prompt_is_dropped_when_its_requests_finish(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reference stage caches a cloned voice, so Code2Wav keeps its prompt only while a request holds it."""
    fake_token2wav.prepare_prompt_from_features.side_effect = (
        fake_prepare_prompt_from_features
    )
    model = build_code2wav_model()
    scheduler = build_code2wav_stage(model, monkeypatch)
    for request_id in ("clone-first", "clone-second"):
        talker = talker_payload(
            request_id=request_id, params={"ref_audio": wav_data_uri(b"a")}
        )
        state = MiniCPMOPipelineState.from_dict(talker.data)
        state.reference_features = fake_reference_features(b"a")
        scheduler.enqueue(
            IncomingMessage(
                request_id, "new_request", payload_with_state(talker, state)
            )
        )
        scheduler.batch_fn([scheduler.inbox.get_nowait().data])

    assert (
        fake_token2wav.prepare_prompt_from_features.call_count == 2
    ), "each request tokenizes the prompt the stage prepared for it"
    fake_token2wav.prepare_prompt.assert_not_called()
    assert not model.prompt_cache, "a cloned voice leaves no entry in the prompt cache"
    assert not model.prepared_reference_keys, "and no bookkeeping behind it"


def test_an_aborted_clone_leaves_the_request_that_shares_its_reference_alone(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two requests share one prepared reference; aborting one keeps the other's prompt and leaves no state."""
    fake_token2wav.prepare_prompt_from_features.side_effect = (
        fake_prepare_prompt_from_features
    )
    model = build_code2wav_model()
    scheduler = build_code2wav_stage(model, monkeypatch)
    features = fake_reference_features(b"a")
    queued = []
    for request_id in ("clone-keep", "clone-abort"):
        talker = talker_payload(
            request_id=request_id, params={"ref_audio": wav_data_uri(b"a")}
        )
        state = MiniCPMOPipelineState.from_dict(talker.data)
        state.reference_features = features
        scheduler.enqueue(
            IncomingMessage(
                request_id, "new_request", payload_with_state(talker, state)
            )
        )
        queued.append(scheduler.inbox.get_nowait().data)

    scheduler.abort("clone-abort")
    (output,) = scheduler.batch_fn([queued[0]])

    np.testing.assert_array_equal(
        np.frombuffer(output.data["audio_waveform"], dtype=np.float32),
        expected_waveform([1, 2], b"a"),
    )
    fake_token2wav.prepare_prompt_from_features.assert_called_once()
    assert not model.prompt_cache, "the surviving request released the prompt too"
    assert not model.reference_reservations, "the abort left no reservation"


@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
def test_aborted_clone_releases_its_key_when_preparation_settles(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    outcome: str,
) -> None:
    """A failed preparation used to retain the voice key after its last owner left."""
    model = build_code2wav_model(reference_workers=1)
    fake_token2wav.prepare_prompt_from_features.side_effect = (
        ValueError("bad voice")
        if outcome == "error"
        else fake_prepare_prompt_from_features
    )
    release_worker = threading.Event()
    model.reference_executor.submit(release_worker.wait)
    try:
        prompt = model.prefetch_reference(
            "a", b"a", features=fake_reference_features(b"a")
        )
        assert model.prefetch_reference("b", b"a") is prompt
        model.release_reference("a")
        model.release_reference("b")
        if outcome == "cancel":
            assert prompt.cancel()
    finally:
        release_worker.set()
    drain_reference_worker(model)

    if outcome == "error":
        with pytest.raises(ValueError, match="bad voice"):
            prompt.result()
    elif outcome == "success":
        assert prompt.result().prompt_tokens.item() == ord("a")
    else:
        fake_token2wav.prepare_prompt_from_features.assert_not_called()
    assert not model.prompt_cache and not model.prepared_reference_keys
    assert not model.pending_references and not model.reference_reservations


def test_a_reference_the_stage_cannot_encode_fails_in_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reference the CPU encoder rejects fails the request in the reference stage, not in Code2Wav."""

    class RejectingService:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.hits = 0
            self.misses = 0

        def get_or_encode(self, _reference: bytes) -> SpeakerReferenceFeatures:
            raise ValueError("could not decode the uploaded audio")

        def close(self) -> None:
            pass

    monkeypatch.setattr(stages, "SpeakerReferenceEncoder", MagicMock())
    monkeypatch.setattr(stages, "resolve_model_path", lambda path: path)
    monkeypatch.setattr(
        stages, "resolve_token2wav_assets", lambda _path: ("unused", "hift.pt")
    )
    monkeypatch.setattr(stages, "ReferenceEncodeService", RejectingService)
    factory = speech_stage("reference").factory
    scheduler = stages.create_reference_executor(
        "unused",
        max_concurrency=factory.max_concurrency,
        cache_entries=factory.cache_entries,
        cache_bytes=factory.cache_bytes,
    )
    payload = talker_payload(
        request_id="clone-bad", params={"ref_audio": wav_data_uri(b"a")}
    )

    with pytest.raises(ValueError, match="could not decode"):
        scheduler.fn(payload)


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("sample_rate", "channels", "seconds"),
    [(16000, 1, 3.0), (44100, 1, 3.0), (48000, 2, 3.0), (16000, 1, 0.6)],
    ids=["16k_mono", "44k_mono", "48k_stereo", "short"],
)
def test_reference_stage_hooks_build_the_prompt_the_vocoder_prepares_itself(
    sample_rate: int, channels: int, seconds: float
) -> None:
    """The hooks the reference stage calls return host tensors that build the prompt Code2Wav's own call builds."""
    model = load_checkpoint_model(require_checkpoint_dir())
    token2wav = model.token2wav
    generator = torch.Generator().manual_seed(sample_rate + channels)
    samples = (
        torch.randn(int(sample_rate * seconds), channels, generator=generator) * 0.1
    )
    clip = io.BytesIO()
    sf.write(clip, samples.numpy(), sample_rate, format="WAV")
    reference = clip.getvalue()

    encoder = token2wav.reference_encoder
    with model.device_context:
        expected = token2wav.prepare_prompt(reference)
        features = encoder.load_artifact(
            encoder.store_artifact(
                encoder.encode_one(encoder.normalize_input(reference))
            )
        )
        actual = token2wav.prepare_prompt_from_features(features)

    assert set(features) == {"tokenizer_mel", "speaker_embedding", "prompt_mel"}
    assert {tensor.device.type for tensor in features.values()} == {
        "cpu"
    }, "the stage sends host tensors"
    for field in (
        "prompt_tokens",
        "prompt_token_lengths",
        "prompt_mel",
        "speaker_embedding",
    ):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=0, atol=0
        )


def test_open_stream_caches_clones_cached_base_and_clears_on_flush(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    """Default speaker base caches are prefilled once, cloned independently, refused while reserved, and cleared by /flush_cache."""
    fake_token2wav.open_stream.side_effect = lambda prompt: (
        {"estimator_attention_cache": torch.zeros(2, 2)},
        {"mel": torch.zeros(1, 2, 1)},
    )
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)

    prompt_a = model.prefetch_reference("req-a", None).result()
    prompt_b = model.prefetch_reference("req-b", None).result()
    drain_reference_worker(model)

    caches_a = model.open_stream_caches("req-a", prompt_a)
    caches_a[0]["estimator_attention_cache"].fill_(9.0)
    caches_a[1]["mel"].fill_(7.0)

    caches_b = model.open_stream_caches("req-b", prompt_b)
    fake_token2wav.open_stream.assert_called_once()
    assert torch.equal(caches_b[0]["estimator_attention_cache"], torch.zeros(2, 2))
    assert torch.equal(caches_b[1]["mel"], torch.zeros(1, 2, 1))

    assert registry.clear() == ([], ["prompt_cache:1"])
    model.release_reference("req-a")
    model.release_reference("req-b")
    assert registry.clear() == (["prompt_cache:1"], [])

    prompt_c = model.prefetch_reference("req-c", None).result()
    drain_reference_worker(model)
    model.open_stream_caches("req-c", prompt_c)
    assert fake_token2wav.open_stream.call_count == 2
    model.release_reference("req-c")


def test_open_stream_caches_shares_active_clone_then_evicts_on_last_release(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    """Concurrent requests sharing an uploaded clone reuse its base caches, then drop them on release."""
    fake_token2wav.open_stream.side_effect = lambda prompt: (
        {"estimator_attention_cache": torch.ones(2, 2)},
        {"mel": torch.zeros(1, 2, 1)},
    )
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)
    features = fake_reference_features(b"cloned")
    prompt_a = model.prefetch_reference(
        "clone-a", b"cloned", features=features
    ).result()
    prompt_b = model.prefetch_reference(
        "clone-b", b"cloned", features=features
    ).result()
    drain_reference_worker(model)

    model.open_stream_caches("clone-a", prompt_a)
    model.open_stream_caches("clone-b", prompt_b)
    fake_token2wav.open_stream.assert_called_once()

    model.release_reference("clone-a")
    prompt_c = model.prefetch_reference(
        "clone-c", b"cloned", features=features
    ).result()
    drain_reference_worker(model)
    model.open_stream_caches("clone-c", prompt_c)
    fake_token2wav.open_stream.assert_called_once()

    model.release_reference("clone-b")
    model.release_reference("clone-c")
    prompt_d = model.prefetch_reference(
        "clone-d", b"cloned", features=features
    ).result()
    drain_reference_worker(model)
    model.open_stream_caches("clone-d", prompt_d)
    assert fake_token2wav.open_stream.call_count == 2
    assert not model.stream_base_caches, "solo clone does not duplicate base cache"
    model.release_reference("clone-d")


def test_stream_base_cache_bounds_entries_even_while_distinct_voices_are_reserved(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    """Prefilled stream bases stay strictly LRU-bounded even when more distinct voices are concurrently pinned."""
    fake_token2wav.open_stream.side_effect = lambda prompt: (
        {"estimator_attention_cache": torch.ones(1)},
        {"mel": torch.zeros(1)},
    )
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=8)
    prompts: dict[bytes, SpeakerPrompt] = {}
    for voice in (b"v1", b"v2", b"v3"):
        request_id = voice.decode()
        prompts[voice] = model.prefetch_reference(request_id, voice).result()
    drain_reference_worker(model)

    for voice in (b"v1", b"v2", b"v3"):
        model.open_stream_caches(voice.decode(), prompts[voice])
    assert fake_token2wav.open_stream.call_count == 3

    # v2 and v3 remain cached while v1 was evicted despite still being reserved.
    model.open_stream_caches("v2", prompts[b"v2"])
    model.open_stream_caches("v3", prompts[b"v3"])
    assert fake_token2wav.open_stream.call_count == 3
    model.open_stream_caches("v1", prompts[b"v1"])
    assert fake_token2wav.open_stream.call_count == 4
    for voice in (b"v1", b"v2", b"v3"):
        model.release_reference(voice.decode())


def test_aborted_request_does_not_publish_stream_base_cache_entry(
    build_code2wav_model: Code2WavBuilder, fake_token2wav: MagicMock
) -> None:
    """A request released while open_stream runs must not publish into the shared base cache."""
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)
    prompt_a = model.prefetch_reference("req-a", b"voice").result()
    prompt_b = model.prefetch_reference("req-b", b"voice").result()
    drain_reference_worker(model)

    def open_and_release_a(
        prompt: SpeakerPrompt,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if fake_token2wav.open_stream.call_count == 1:
            model.release_reference("req-a")
        else:
            pass
        return (
            {"estimator_attention_cache": torch.ones(1)},
            {"mel": torch.zeros(1)},
        )

    fake_token2wav.open_stream.side_effect = open_and_release_a
    model.open_stream_caches("req-a", prompt_a)
    model.open_stream_caches("req-b", prompt_b)
    assert fake_token2wav.open_stream.call_count == 2
    model.release_reference("req-b")


def test_warm_up_streaming_caches_default_speaker_and_clamps_chunk_graph_width(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming warmup prefills default base caches and stage wiring clamps chunk graphs to serving width."""
    fake_token2wav.open_stream.side_effect = lambda prompt: (
        {"estimator_attention_cache": torch.zeros(1)},
        {"mel": torch.zeros(1)},
    )
    fake_token2wav.flow.up_rate = 2
    fake_token2wav.flow.pre_lookahead_len = 3
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)

    model.warm_up_streaming(codec_chunk_size=25, chunk_graph_max_streams=2)
    fake_token2wav.prepare_prompt.assert_called_once()
    fake_token2wav.open_stream.assert_called_once()
    fake_token2wav.capture_chunk_graphs.assert_called_once()
    _, kwargs = fake_token2wav.capture_chunk_graphs.call_args
    assert kwargs["stream_counts"] == (1, 2)
    assert kwargs["frame_counts"] == (50, 54)
    assert kwargs["extended_history_capacities"]
    assert all(
        cap > model.prompt_cache[next(iter(model.prompt_cache))].prompt_mel.shape[1]
        for cap in kwargs["extended_history_capacities"]
    )

    # First streaming request with default reference reuses the warmed prompt and base caches.
    prompt = model.prefetch_reference("first", None).result()
    model.open_stream_caches("first", prompt)
    fake_token2wav.prepare_prompt.assert_called_once()
    fake_token2wav.open_stream.assert_called_once()
    model.release_reference("first")

    # Stage wiring clamps stream_chunk_graph_max_streams to effective max_stream_batch_size.
    captured_ctor_kwargs: dict[str, object] = {}

    def record_ctor(*args: object, **ctor_kwargs: object) -> MiniCPMOCode2Wav:
        captured_ctor_kwargs.update(ctor_kwargs)
        return model

    monkeypatch.setattr(stages, "MiniCPMOCode2Wav", record_ctor)
    factory = code2wav_stage_factory()
    scheduler = stages.create_code2wav_executor(
        "unused",
        device=None,
        gpu_id=0,
        max_batch_size=factory.max_batch_size,
        max_stream_batch_size=2,
        stream_chunk_graph_max_streams=4,
        max_batch_wait_ms=factory.max_batch_wait_ms,
        batch_wait_when_idle=factory.batch_wait_when_idle,
        enable_dit_torch_compile=factory.enable_dit_torch_compile,
        enable_hift_torch_compile=factory.enable_hift_torch_compile,
        hift_cuda_graph_capture_shapes=factory.hift_cuda_graph_capture_shapes,
        enable_flow_cuda_graph=factory.enable_flow_cuda_graph,
        flow_cuda_graph_capture_shapes=factory.flow_cuda_graph_capture_shapes,
        packed_dit_cuda_graph_capture_shapes=factory.packed_dit_cuda_graph_capture_shapes,
        enable_flow_variable_length=factory.enable_flow_variable_length,
        reference_workers=factory.reference_workers,
        prompt_cache_capacity=factory.prompt_cache_capacity,
        decode_stream_priority=factory.decode_stream_priority,
        enable_flow_block_compile=factory.enable_flow_block_compile,
    )
    assert captured_ctor_kwargs["stream_chunk_graph_max_streams"] == 2
    assert scheduler.max_stream_batch_size == 2


def test_warm_up_streaming_falls_back_to_eager_on_prefill_oom(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
) -> None:
    """OOM during optional streaming warmup prefill falls back to eager without breaking buffered speech."""
    from torch._dynamo.exc import TorchDynamoException

    fake_token2wav.open_stream.side_effect = torch.cuda.OutOfMemoryError(
        "simulated prefill OOM"
    )
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)

    model.warm_up_streaming(codec_chunk_size=25, chunk_graph_max_streams=2)
    fake_token2wav.prepare_prompt.assert_called_once()
    fake_token2wav.open_stream.assert_called_once()
    fake_token2wav.capture_chunk_graphs.assert_not_called()
    assert model.stream_base_caches == {}
    assert model.prompt_cache == {}

    # Buffered speech still works cleanly after streaming warmup OOM fallback.
    (waveform,) = model.vocode([[1, 2, 3]], [None])
    assert waveform.size > 0

    # Dynamo recompile errors are not swallowed by the warmup fallback.
    fake_token2wav.open_stream.side_effect = TorchDynamoException("simulated recompile")
    with pytest.raises(TorchDynamoException):
        model.warm_up_streaming(codec_chunk_size=25, chunk_graph_max_streams=2)


def test_open_stream_caches_at_zero_capacity_skips_publish_and_clone(
    build_code2wav_model: Code2WavBuilder,
    fake_token2wav: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stream_base_cache_capacity=0 returns the exclusive prefill directly without caching or cloning."""
    prefilled = ({"attn": torch.ones(1)}, {"mel": torch.zeros(1)})
    fake_token2wav.open_stream.return_value = prefilled
    monkeypatch.setattr(
        code2wav,
        "clone_stream_caches",
        lambda _caches: (_ for _ in ()).throw(
            AssertionError("must not clone when stream_base_cache_capacity=0")
        ),
    )
    model = build_code2wav_model(reference_workers=1, prompt_cache_capacity=4)
    model.stream_base_cache_capacity = 0
    prompt = model.prefetch_reference("req-zero-cap", None).result()
    result = model.open_stream_caches("req-zero-cap", prompt)
    assert result is prefilled
    assert model.stream_base_caches == {}
    model.release_reference("req-zero-cap")
