# SPDX-License-Identifier: Apache-2.0
"""Pipeline registration and backbone configuration contracts."""

import base64
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs
from torch import nn

from sglang_omni.models.ming3_tts import stages
from sglang_omni.models.ming3_tts.config import Ming3TTSPipelineConfig
from sglang_omni.models.ming3_tts.sglang_model import Ming3TTSConfig
from sglang_omni.models.ming3_tts.stages import (
    PromptConditioning,
    PromptLatentHook,
    PromptLatentInput,
)
from sglang_omni.models.ming3_tts.vocoder import create_vocoder_executor
from sglang_omni.models.model_capabilities import get_model_capabilities
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint

CHECKPOINT_ARCHITECTURE = "LingV3TTSForConditionalGeneration"
HIDDEN_SIZE = 64
LATENT_DIM = 8


def test_checkpoint_architecture_resolves_to_ming3_tts_pipeline() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(CHECKPOINT_ARCHITECTURE)
        is Ming3TTSPipelineConfig
    )
    capabilities = get_model_capabilities(CHECKPOINT_ARCHITECTURE)
    assert capabilities is not None
    assert capabilities.supports_reference_audio is True


def test_default_pipeline_ends_at_vocoder() -> None:
    config = Ming3TTSPipelineConfig(model_path="inclusionAI/Ming-3.0-tts-tiny")
    assert [stage.name for stage in config.stages] == [
        "preprocessing",
        "tts_engine",
        "vocoder",
    ]
    assert config.terminal_stages == ["vocoder"]


def test_backbone_config_flattens_llm_config_and_keeps_speech_sections() -> None:
    config = Ming3TTSConfig(
        llm_config={
            "hidden_size": HIDDEN_SIZE,
            "model_type": "bailing_moe_v3",
        },
        tts_config={"latent_dim": 4},
        flow_config={"depth": 1},
        aggregator_config={"depth": 1},
    )
    assert config.model_type == "lingv3_tts"
    assert config.hidden_size == HIDDEN_SIZE
    assert config.tts_config == {"latent_dim": 4}
    assert config.flow_config == {"depth": 1}
    assert config.aggregator_config == {"depth": 1}


@pytest.mark.parametrize("dense", [True, False])
def test_checkpoint_defaults_preserve_unqualified_tiny_execution(
    tmp_path: Path, dense: bool
) -> None:
    """Dense optimizations once enabled unqualified scheduling and GPU placement for Tiny."""
    tmp_path = tmp_path / "checkpoint@local"
    tmp_path.mkdir()
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dense" if dense else "lingv3_tts",
                "ditar_config": {},
                "audio_tokenizer_config": {},
                "architectures": ["BailingMMNativeForConditionalGeneration"],
            }
        )
    )
    config = Ming3TTSPipelineConfig(model_path=str(tmp_path))
    preprocessing, engine, vocoder = config.stages
    assert preprocessing.gpu == (0 if dense else None)
    assert engine.factory.enable_async_decode is dense
    assert engine.factory.enable_fused_flow_head is dense
    assert bool(engine.factory.prefill_graph_token_counts) is dense
    assert bool(vocoder.factory.graph_latent_steps) is dense
    assert config.mps == "off"
    rebuilt = Ming3TTSPipelineConfig.model_validate(config.model_dump())
    assert rebuilt.model_dump() == config.model_dump()


def test_prompt_cache_respects_content_and_seed_and_matches_fresh_encode() -> None:
    """A prompt cached with another seed must not replace a fresh seeded encode."""
    encodes: list[tuple[bytes, int]] = []

    def encode(reference_audio: bytes, seed: int) -> PromptConditioning:
        encodes.append((reference_audio, seed))
        generator = torch.Generator().manual_seed(seed)
        latents = torch.randn((2, LATENT_DIM), generator=generator)
        return PromptConditioning(prompt_latents=latents, prompt_rows=latents * 2)

    service = ReferenceEncodeService(
        PromptLatentHook(encode, model_identity="test"), max_bytes=1024
    )
    reference = PromptLatentInput(
        reference_key="same-content", reference_audio=b"audio", seed=42
    )
    first = service.get_or_encode(reference)
    repeated = service.get_or_encode(dict(reference))
    changed = service.get_or_encode({**reference, "seed": 43})
    assert encodes == [(b"audio", 42), (b"audio", 43)]
    fresh = encode(b"audio", 42)
    assert torch.equal(first["prompt_latents"], repeated["prompt_latents"])
    assert torch.equal(first["prompt_latents"], fresh["prompt_latents"])
    assert torch.equal(first["prompt_rows"], fresh["prompt_rows"])
    assert not torch.equal(first["prompt_latents"], changed["prompt_latents"])


@pytest.mark.parametrize(
    "disable_flag", ["disable_cuda_graph", "disable_prefill_cuda_graph", None]
)
def test_engine_factory_honors_operator_prefill_and_mixed_chunk_overrides(
    monkeypatch: pytest.MonkeyPatch, disable_flag: str | None
) -> None:
    """Stage defaults once re-enabled graphs and mixed chunk after explicit opt-outs."""
    monkeypatch.setattr(stages, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        stages,
        "load_checkpoint_config",
        lambda path: {
            "model_type": "dense",
            "audio_tokenizer_config": {"enc_kwargs": {"latent_dim": LATENT_DIM}},
        },
    )
    overrides = {
        "enable_mixed_chunk": False,
        "chunked_prefill_size": -1,
        "cuda_graph_config": {
            "decode": {"max_bs": 16},
            "prefill": {"backend": "breakable"},
        },
    }
    if disable_flag:
        overrides[disable_flag] = True
        overrides["cuda_graph_config"]["prefill"].pop("backend")
    else:
        pass
    captured = {}

    class StopBeforeInfrastructure(Exception):
        pass

    def build_server_args(checkpoint: str, **arguments: stages.JsonValue) -> None:
        captured.update(arguments)
        raise StopBeforeInfrastructure

    monkeypatch.setattr(stages, "build_sglang_server_args", build_server_args)
    with pytest.raises(StopBeforeInfrastructure):
        stages.create_tts_engine_executor(
            "checkpoint",
            max_seq_len=4096,
            enable_acoustic_graph=True,
            prefill_graph_token_counts=[64, 128],
            prefill_graph_max_requests=32,
            enable_async_decode=True,
            enable_fused_flow_head=True,
            device="cpu",
            server_args_overrides=overrides,
        )
    assert captured["enable_mixed_chunk"] is False
    assert captured["chunked_prefill_size"] == -1
    assert "cuda_graph_backend_prefill" not in captured
    assert captured["cuda_graph_config"]["decode"] == {"max_bs": 16}
    if disable_flag:
        assert "cuda_graph_bs_prefill" not in captured
    else:
        assert captured["cuda_graph_config"]["prefill"]["backend"] == "breakable"


@pytest.mark.parametrize(
    "attention_backend,expected_backend",
    [
        ("triton", CudaGraphBackend.BREAKABLE),
        ("fa3", CudaGraphBackend.FULL),
    ],
)
def test_engine_factory_picks_the_prefill_backend_the_attention_backend_can_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attention_backend: str,
    expected_backend: str,
) -> None:
    """A prefill attention backend that cannot capture full keeps the breakable ladder."""
    checkpoint = write_mini_llama_checkpoint(tmp_path)
    monkeypatch.setattr(stages, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        stages,
        "load_checkpoint_config",
        lambda path: {
            "model_type": "dense",
            "audio_tokenizer_config": {"enc_kwargs": {"latent_dim": LATENT_DIM}},
        },
    )
    captured: list[ServerArgs] = []

    class StopBeforeInfrastructure(Exception):
        pass

    def create_infrastructure(
        server_args: ServerArgs,
        gpu_id: int,
        *,
        tp_rank: int = 0,
        nccl_port: int | None = None,
        total_gpu_memory_fraction: float | None = None,
    ) -> None:
        captured.append(server_args)
        raise StopBeforeInfrastructure

    monkeypatch.setattr(stages, "create_sglang_infrastructure", create_infrastructure)
    with pytest.raises(StopBeforeInfrastructure):
        stages.create_tts_engine_executor(
            checkpoint,
            max_seq_len=4096,
            enable_acoustic_graph=True,
            prefill_graph_token_counts=[64, 128],
            prefill_graph_max_requests=32,
            enable_async_decode=True,
            enable_fused_flow_head=True,
            device="cpu",
            server_args_overrides={
                "attention_backend": attention_backend,
                "device": "cuda",
            },
        )
    prefill = resolved_view(captured[0]).cuda_graph_config.prefill
    assert prefill.backend == expected_backend
    assert prefill.bs == [64, 128]


@pytest.fixture
def speaker_encodes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    encodes: list[int] = []
    monkeypatch.setattr(stages, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        stages,
        "load_checkpoint_config",
        lambda path: {
            "model_type": "dense",
            "audio_tokenizer_config": {"sample_rate": 44100},
        },
    )
    monkeypatch.setattr(stages, "get_tokenizer", lambda *arguments, **keywords: None)
    monkeypatch.setattr(stages, "validate_dense_tokenizer", lambda tokenizer: None)

    def load_audio_vae(checkpoint, resolved_device, *, component):
        assert resolved_device == torch.device("cpu")
        return None, 44100

    monkeypatch.setattr(stages, "load_audio_vae", load_audio_vae)
    monkeypatch.setattr(
        stages, "load_prompt_aggregator", lambda *arguments: nn.Identity()
    )
    monkeypatch.setattr(
        stages,
        "load_audio",
        lambda *arguments, **keywords: np.zeros(1000, dtype=np.float32),
    )
    monkeypatch.setattr(
        stages, "cached_fbank", lambda *arguments, **keywords: torch.zeros((10, 80))
    )
    monkeypatch.setattr(torch.backends.cuda, "enable_cudnn_sdp", lambda enabled: None)

    class SpeakerSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="audio")]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            encodes.append(1)
            return [np.ones(192, dtype=np.float32)]

    monkeypatch.setattr(
        stages.onnxruntime,
        "InferenceSession",
        lambda *arguments, **keywords: SpeakerSession(),
    )
    return encodes


def test_failed_prompt_skips_queued_speaker_encoding(
    monkeypatch: pytest.MonkeyPatch, speaker_encodes: list[int]
) -> None:
    """A rejected prompt still sent its reference through the speaker encoder."""
    release_worker = Event()
    speaker_pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(stages, "ThreadPoolExecutor", Mock(return_value=speaker_pool))
    monkeypatch.setattr(
        stages, "encode_reference_latents", Mock(side_effect=ValueError("bad prompt"))
    )
    scheduler = stages.create_preprocessing_executor("checkpoint")
    reference = {"data": base64.b64encode(b"audio").decode(), "text": "prompt"}
    request = OmniRequest(inputs={"text": "speech", "references": [reference]})
    speaker_pool.submit(release_worker.wait, 10)
    try:
        with pytest.raises(ValueError, match="bad prompt"):
            scheduler.fn(StagePayload("rejected", request, None))
    finally:
        release_worker.set()
        scheduler.stop()
    assert not speaker_encodes


@pytest.mark.parametrize("cache_entries", [0, 16])
@pytest.mark.parametrize("device", [None, "cpu"])
def test_preprocessing_cache_bypasses_unseeded_prompts_and_urls(
    monkeypatch: pytest.MonkeyPatch,
    speaker_encodes: list[int],
    cache_entries: int,
    device: str | None,
) -> None:
    """Unseeded/remote references must encode afresh; zero entries must bypass both caches."""
    prompt_encodes: list[int | None] = []

    def encode(
        vae: None,
        waveform: torch.Tensor,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        seed = generator.initial_seed() if generator else None
        prompt_encodes.append(seed)
        return torch.full((2, LATENT_DIM), float(seed or 0))

    monkeypatch.setattr(stages, "encode_reference_latents", encode)
    scheduler = stages.create_preprocessing_executor(
        "checkpoint",
        max_concurrency=1,
        reference_cache_entries=cache_entries,
        reference_cache_bytes=1024,
        max_reference_seconds=120,
        device=device,
    )
    reference = {"data": base64.b64encode(b"audio").decode(), "text": "prompt"}
    seeds = [42, 42, 43, None, None, 42, 42]
    try:
        for index, seed in enumerate(seeds):
            audio = (
                reference
                if index < 5
                else {
                    "audio_path": "https://example.invalid/audio.wav",
                    "text": "prompt",
                }
            )
            payload = StagePayload(
                request_id=str(index),
                request=OmniRequest(
                    inputs={"text": "speech", "references": [audio]},
                    params={"seed": seed},
                ),
                data=None,
            )
            result = scheduler.fn(payload)
            assert torch.equal(
                result.data["prompt"]["prompt_latents"],
                torch.full((2, LATENT_DIM), float(seed or 0)),
            )
    finally:
        scheduler.stop()
    assert prompt_encodes == ([42, 43, None, None, 42, 42] if cache_entries else seeds)
    assert len(speaker_encodes) == (3 if cache_entries else 7)


def test_legacy_explicit_stage_factories_accept_previous_arguments() -> None:
    """Saved explicit stage configurations must remain callable after an upgrade."""

    inspect.signature(stages.create_preprocessing_executor).bind(
        model_path="checkpoint"
    )
    inspect.signature(stages.create_tts_engine_executor).bind(
        model_path="checkpoint", max_seq_len=4096, enable_acoustic_graph=True
    )
    inspect.signature(stages.create_vocoder_executor).bind(model_path="checkpoint")
    assert stages.create_vocoder_executor is create_vocoder_executor
