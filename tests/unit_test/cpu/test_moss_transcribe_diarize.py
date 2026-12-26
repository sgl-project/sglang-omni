# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from sglang.srt import platforms as srt_platforms
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_default_distributed_backend,
    init_distributed_environment,
    initialize_model_parallel,
    model_parallel_is_initialized,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.whisper.configuration_whisper import WhisperConfig

from sglang_omni.models.moss_transcribe_diarize import config as moss_config
from sglang_omni.models.moss_transcribe_diarize import engine_builder
from sglang_omni.models.moss_transcribe_diarize.config import (
    CPU_MAX_RUNNING_REQUESTS,
    MossTranscribeDiarizePipelineConfig,
)
from sglang_omni.models.moss_transcribe_diarize.encoder_service import (
    BatchedAudioEncoderService,
)
from sglang_omni.models.moss_transcribe_diarize.engine_builder import (
    MossTranscribeDiarizeEngineBuilder,
)
from sglang_omni.models.moss_transcribe_diarize.hf_config import (
    MossTranscribeDiarizeConfig,
)
from sglang_omni.models.moss_transcribe_diarize.request_builders import (
    audio_feature_lengths_from_waveform,
)
from sglang_omni.models.moss_transcribe_diarize.sglang_model import (
    MossTranscribeDiarizeForConditionalGeneration,
)
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from sglang_omni.utils.port_claim import claim_tcp_port

CONTEXT_LENGTH = 131072  # the checkpoint's text_config.max_position_embeddings
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 30 * SAMPLE_RATE
MEL_BINS = 80
WINDOW_FRAMES = 3000

needs_cpu_platform = pytest.mark.skipif(
    not srt_platforms.current_platform.is_cpu(),
    reason="SGLang picks its CPU layer kernels from its own platform at import time",
)


def make_builder() -> MossTranscribeDiarizeEngineBuilder:
    builder = MossTranscribeDiarizeEngineBuilder(
        max_running_requests=CPU_MAX_RUNNING_REQUESTS,
        max_new_tokens=None,
        context_length=None,
        mem_fraction_static=0.8,
        mm_embedding_cache_size_bytes=0,
        encoder_cache_size_bytes=0,
        enable_torch_compile=True,
        torch_compile_max_bs=4,
        enable_async_decode=None,
        enable_plain_fallback=False,
        async_decode_min_batch_size=1,
        prefill_drain_below_batch_size=None,
        prefill_coalesce_requests=4,
        prefill_coalesce_wait_ms=12.0,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
        prefill_coalesce_after_builds_during_decode=None,
        encoder_chunk_buckets=[1],
        encoder_torch_compile=False,
        encoder_max_batch_size=2,
        request_build_max_workers=8,
        request_build_max_pending=16,
        early_request_builds=None,
        stream_emit_interval_s=0.05,
    )
    builder.context_length = CONTEXT_LENGTH
    builder.tokenizer = SimpleNamespace(eos_token_id=0)
    return builder


def test_cpu_asr_stage_defaults_to_the_cpu_request_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CPU KV pool holds a full context per running request, so the accelerator request cap would leave it sized from host RAM; written stages keep their own value and accelerators keep theirs."""
    monkeypatch.setattr(
        moss_config, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    config = MossTranscribeDiarizePipelineConfig(model_path="unused")
    written = config.model_dump()
    asr_stage = next(stage for stage in written["stages"] if stage["name"] == "asr")
    asr_stage["engine"]["max_running_requests"] = 12

    rebuilt = MossTranscribeDiarizePipelineConfig(**written)

    assert (
        config.stage_named("asr").engine.max_running_requests
        == CPU_MAX_RUNNING_REQUESTS
    )
    assert rebuilt.stage_named("asr").engine.max_running_requests == 12

    monkeypatch.setattr(
        moss_config, "current_platform", SimpleNamespace(is_cpu=lambda: False)
    )
    accelerator = MossTranscribeDiarizePipelineConfig(model_path="unused")
    assert (
        accelerator.stage_named("asr").engine.max_running_requests
        != CPU_MAX_RUNNING_REQUESTS
    )


@pytest.mark.parametrize("is_cpu", [True, False])
def test_cpu_engine_caps_the_kv_pool_and_decodes_synchronously(
    monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    """A CPU engine sized its KV pool from 80% of host RAM, about 375 GB on a 1 TB host, and its first decode step raised because async decode stages tokens in pinned host memory."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: is_cpu)
    builder = make_builder()
    overrides: dict[str, object] = {"max_running_requests": CPU_MAX_RUNNING_REQUESTS}

    builder.adjust_overrides(overrides)
    scheduler_kwargs = builder.extra_scheduler_kwargs()

    if is_cpu:
        assert overrides["max_total_tokens"] == (
            CPU_MAX_RUNNING_REQUESTS * CONTEXT_LENGTH
        )
        assert scheduler_kwargs["enable_async_decode"] is False
    else:
        assert "max_total_tokens" not in overrides
        assert scheduler_kwargs["enable_async_decode"] is True


@pytest.mark.parametrize(
    ("overrides", "kv_cache_bytes", "expected_max_total_tokens"),
    [
        ({"max_running_requests": 8}, None, 8 * CONTEXT_LENGTH),
        ({"max_running_requests": 4, "max_total_tokens": 65536}, None, 65536),
        ({"max_running_requests": 4}, 2 * 1024**3, None),
    ],
)
def test_cpu_kv_pool_cap_yields_to_operator_settings(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    kv_cache_bytes: int | None,
    expected_max_total_tokens: int | None,
) -> None:
    """A raised request cap gets a proportionally larger pool, and an operator's token or byte budget is left for SGLang to apply."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: True)
    builder = make_builder()

    if kv_cache_bytes is None:
        builder.adjust_overrides(overrides)
    else:
        with stage_kv_cache_budget("asr", kv_cache_bytes):
            builder.adjust_overrides(overrides)
            consume_stage_kv_cache_bytes()

    assert overrides.get("max_total_tokens") == expected_max_total_tokens


def test_encoder_service_encodes_on_cpu() -> None:
    """Building the encoder service for a CPU model raised TypeError, because the CPU device module has no device-bound stream, so no CPU stage could start."""
    parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    embedding = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    model = SimpleNamespace(
        whisper_encoder=SimpleNamespace(parameters=lambda: iter([parameter])),
        vq_adaptor=SimpleNamespace(parameters=lambda: iter([parameter])),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=3)),
        get_audio_feature_uncached=lambda items, forward_batch: embedding,
    )
    item = MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=torch.zeros(1, MEL_BINS, WINDOW_FRAMES),
        model_specific_data={
            "audio_feature_lengths": torch.tensor([2]),
            "audio_fingerprint": "cpu-clip",
        },
    )

    service = BatchedAudioEncoderService(model)
    service.encode_item(item)

    assert service.stream is None
    assert torch.equal(item.precomputed_embeddings, embedding)
    assert item.precomputed_embeddings.device.type == "cpu"
    assert item.feature is None


@pytest.fixture(scope="module")
def cpu_audio_model() -> Iterator[MossTranscribeDiarizeForConditionalGeneration]:
    """A seeded MOSS-TD model at test width on CPU; its SGLang parallel layers need a TP=1 group."""
    audio_config = WhisperConfig(
        num_mel_bins=MEL_BINS,
        d_model=32,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=64,
        max_source_positions=1500,
    )
    text_config = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=256,
        layer_types=["full_attention"],
    )
    published = get_context().override_server_args()
    published.install()
    owns_world = not torch.distributed.is_initialized()
    owns_model_parallel = False
    try:
        with get_parallel().override(tp_rank=0, attn_tp_rank=0, pp_rank=0):
            if owns_world:
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method=f"tcp://127.0.0.1:{claim_tcp_port()}",
                    backend=get_default_distributed_backend("cpu"),
                )
            else:
                pass
            owns_model_parallel = not model_parallel_is_initialized()
            if owns_model_parallel:
                initialize_model_parallel()
            else:
                pass
            torch.manual_seed(0)
            model = MossTranscribeDiarizeForConditionalGeneration(
                MossTranscribeDiarizeConfig(
                    text_config=text_config, audio_config=audio_config
                )
            )
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.normal_(0.0, 0.05)
            yield model.to(torch.bfloat16).eval()
    finally:
        if owns_model_parallel:
            destroy_model_parallel()
        else:
            pass
        if owns_world:
            destroy_distributed_environment()
        else:
            pass
        published.restore()


@needs_cpu_platform
def test_a_quantized_model_leaves_an_ignored_audio_encoder_unquantized(
    cpu_audio_model: MossTranscribeDiarizeForConditionalGeneration,
) -> None:
    """An ignore entry names the encoder as the checkpoint does, and must keep each of its layers out of FP8."""
    model = MossTranscribeDiarizeForConditionalGeneration(
        cpu_audio_model.config,
        Fp8Config(ignored_layers=["model.whisper_encoder", "model.language_model"]),
    )

    for layer in model.whisper_encoder.layers:
        for linear in (layer.self_attn.qkv_proj, layer.fc1, layer.fc2):
            assert isinstance(linear.quant_method, UnquantizedLinearMethod)


@needs_cpu_platform
def test_cpu_audio_path_emits_one_adapted_row_per_audio_token(
    cpu_audio_model: MossTranscribeDiarizeForConditionalGeneration,
) -> None:
    """Whisper, the 4x time merge and the VQAdaptor run eagerly on CPU for a recording whose second window is partial and a short clip in one batch, giving each audio its own finite rows in order."""
    processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(n_samples=WINDOW_SAMPLES, hop_length=160),
        audio_merge_size=4,
    )
    generator = torch.Generator().manual_seed(0)
    items = []
    for num_samples in (WINDOW_SAMPLES + 2 * SAMPLE_RATE + 7, 3 * SAMPLE_RATE):
        token_lengths = audio_feature_lengths_from_waveform(processor, num_samples)
        items.append(
            MultimodalDataItem(
                modality=Modality.AUDIO,
                feature=torch.randn(
                    token_lengths.numel(),
                    MEL_BINS,
                    WINDOW_FRAMES,
                    generator=generator,
                ),
                model_specific_data={
                    "audio_feature_lengths": token_lengths,
                    "audio_chunk_mapping": torch.zeros_like(token_lengths),
                },
            )
        )
    token_counts = [int(item.audio_feature_lengths.sum()) for item in items]

    with torch.no_grad():
        batched = cpu_audio_model.get_audio_feature_uncached(items, None)
        separate = [
            cpu_audio_model.get_audio_feature_uncached([item], None) for item in items
        ]

    assert batched.shape == (
        sum(token_counts),
        cpu_audio_model.config.text_config.hidden_size,
    )
    assert batched.device.type == "cpu"
    assert batched.dtype == torch.bfloat16
    assert torch.isfinite(batched).all()
    for rows, alone in zip(torch.split(batched, token_counts), separate):
        assert torch.equal(rows, alone)
