# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import torch
from huggingface_hub.errors import RepositoryNotFoundError
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

from sglang_omni import platforms
from sglang_omni.models.moss_transcribe_diarize import (
    engine_builder,
    sglang_model,
    stages,
)
from sglang_omni.models.moss_transcribe_diarize.config import (
    MossTranscribeDiarizePipelineConfig,
)
from sglang_omni.models.moss_transcribe_diarize.engine_builder import (
    MossTranscribeDiarizeEngineBuilder,
)
from sglang_omni.models.moss_transcribe_diarize.stages import (
    create_sglang_moss_transcribe_diarize_executor,
    missing_additional_chat_templates_compat,
)
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.preprocessing.audio import decode_audio_bytes
from sglang_omni.scheduling import bootstrap, engine_factory, sglang_backend
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    CudaGraphConfig,
    build_generation_batch_overrides,
)
from sglang_omni.serve.server_warmup import TranscriptionWarmupRequest
from sglang_omni.speculative.dflash_draft import (
    DRAFT_ARCHITECTURE,
    SELECTOR_DRAFT_ARCHITECTURE,
    ReducedVocabularyDFlashWorker,
)
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name


@pytest.fixture(autouse=True)
def isolate_platform_attention_defaults_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        platforms.current_platform, "get_attention_defaults", lambda gpu_id: {}
    )


def make_moss_engine_builder(
    *,
    enable_async_decode: bool | None = True,
    prefill_coalesce_after_builds_during_decode: bool | None = True,
    early_request_builds: bool | None = True,
    prefill_drain_below_batch_size: int | None = None,
) -> MossTranscribeDiarizeEngineBuilder:
    return MossTranscribeDiarizeEngineBuilder(
        max_running_requests=16,
        max_new_tokens=None,
        context_length=None,
        mem_fraction_static=0.8,
        mm_embedding_cache_size_bytes=0,
        encoder_cache_size_bytes=0,
        enable_torch_compile=False,
        torch_compile_max_bs=4,
        enable_async_decode=enable_async_decode,
        enable_plain_fallback=False,
        async_decode_min_batch_size=2,
        prefill_drain_below_batch_size=prefill_drain_below_batch_size,
        prefill_coalesce_requests=0,
        prefill_coalesce_wait_ms=0.0,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
        prefill_coalesce_after_builds_during_decode=prefill_coalesce_after_builds_during_decode,
        encoder_chunk_buckets=[1],
        encoder_torch_compile=False,
        encoder_max_batch_size=2,
        request_build_max_workers=8,
        request_build_max_pending=16,
        early_request_builds=early_request_builds,
        stream_emit_interval_s=0.05,
    )


@pytest.mark.parametrize(
    ("is_cuda", "expected_backend"), [(True, "full"), (False, "breakable")]
)
def test_moss_transcribe_diarize_prefill_backend_policy(
    monkeypatch: pytest.MonkeyPatch, is_cuda: bool, expected_backend: str
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: is_cuda)
    builder = make_moss_engine_builder()

    assert type(builder).supports_breakable_prefill_cuda_graph is True
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["enable_torch_compile"] is False
    assert defaults["torch_compile_max_bs"] == 4
    resolved = build_generation_batch_overrides(server_args_overrides=None, **defaults)
    assert resolved["cuda_graph_backend_prefill"] == expected_backend
    opted_out = build_generation_batch_overrides(
        server_args_overrides={"disable_prefill_cuda_graph": True}, **defaults
    )
    assert opted_out["cuda_graph_backend_prefill"] == "disabled"
    prefill_buckets = resolved["cuda_graph_bs_prefill"]
    assert prefill_buckets[:3] == [1, 2, 4]
    assert all(
        left < right for left, right in zip(prefill_buckets, prefill_buckets[1:])
    )
    assert (
        prefill_buckets[-1]
        == resolved["cuda_graph_max_bs_prefill"]
        == defaults["max_prefill_tokens"]
        == defaults["chunked_prefill_size"]
        == 4096
    )


def test_moss_transcribe_diarize_applies_platform_attention_defaults_on_consumer_rdna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MOSS-Transcribe-Diarize delegates consumer RDNA attention defaults to the shared platform hook while preserving explicit overrides and CPU stages."""
    monkeypatch.setattr(platforms, "current_platform", ROCMOmniPlatform())
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1100")
    builder = make_moss_engine_builder()
    builder.gpu_id = 1

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={
            "attention_backend": "aiter",
            "enable_lean_attention": True,
        },
    )

    assert overrides["attention_backend"] == "triton"
    assert overrides["enable_lean_attention"] is False
    assert explicit_overrides["attention_backend"] == "aiter"
    assert explicit_overrides["enable_lean_attention"] is True
    assert queried_gpu_ids == [1, 1]

    builder.device = "cpu"
    cpu_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    assert cpu_overrides.get("attention_backend") is None
    assert cpu_overrides.get("enable_lean_attention") is None
    assert queried_gpu_ids == [1, 1]


def test_moss_transcribe_diarize_compile_cap_survives_batch_overrides() -> None:
    """torch_compile_max_bs must bind to the named builder parameter. If it
    ever lands in **stage_defaults instead, the merge silently replaces the
    stage cap with max_running_requests."""
    builder = make_moss_engine_builder()

    overrides = build_generation_batch_overrides(
        server_args_overrides=None,
        **builder.generation_defaults(dtype="bfloat16"),
    )

    assert overrides["torch_compile_max_bs"] == 4
    assert overrides["max_running_requests"] == 16

    operator = build_generation_batch_overrides(
        server_args_overrides={"torch_compile_max_bs": 8},
        **builder.generation_defaults(dtype="bfloat16"),
    )
    assert operator["torch_compile_max_bs"] == 8


@pytest.mark.parametrize(
    ("worker_override", "expected_workers"),
    [
        (None, 8),
        (4, 4),
    ],
)
def test_moss_transcribe_diarize_omp_default_tracks_request_workers(
    monkeypatch: pytest.MonkeyPatch,
    worker_override: int | None,
    expected_workers: int,
) -> None:
    from sglang_omni.models.moss_transcribe_diarize import config as config_module

    calls: list[tuple[int, int]] = []

    def bounded_threads(*, worker_count: int, max_threads: int) -> int:
        calls.append((worker_count, max_threads))
        return 3

    monkeypatch.setattr(
        config_module,
        "bounded_intraop_threads",
        bounded_threads,
    )

    config = config_module.MossTranscribeDiarizePipelineConfig(model_path="dummy")
    if worker_override is not None:
        from sglang_omni.config.manager import ConfigManager

        config = ConfigManager(config).merge_config(
            [("asr.factory.request_build_max_workers", str(worker_override))]
        )

    assert config.resolved_env_defaults()["OMP_NUM_THREADS"] == "3"
    assert calls[-1] == (expected_workers, 8)


def test_moss_transcribe_diarize_preserves_explicit_omp_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.moss_transcribe_diarize import config as config_module

    monkeypatch.setattr(
        config_module,
        "bounded_intraop_threads",
        lambda **_kwargs: 999,
    )

    config = config_module.MossTranscribeDiarizePipelineConfig(
        model_path="dummy",
        env_defaults={"OMP_NUM_THREADS": "3"},
    )

    # The written entry wins over whatever the derivation would produce.
    assert config.resolved_env_defaults()["OMP_NUM_THREADS"] == "3"


def test_per_stream_queue_default_is_npu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang_omni.models.moss_transcribe_diarize import config as config_module

    config = config_module.MossTranscribeDiarizePipelineConfig(model_path="dummy")

    monkeypatch.setattr(config_module.current_platform, "is_npu", lambda: True)
    assert config.resolved_env_defaults()["PER_STREAM_QUEUE"] == "1"

    overridden = config_module.MossTranscribeDiarizePipelineConfig(
        model_path="dummy", env_defaults={"PER_STREAM_QUEUE": "0"}
    )
    assert overridden.resolved_env_defaults()["PER_STREAM_QUEUE"] == "0"

    monkeypatch.setattr(config_module.current_platform, "is_npu", lambda: False)
    assert "PER_STREAM_QUEUE" not in config.resolved_env_defaults()


def test_graph_fill_fast_path_default_is_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.moss_transcribe_diarize import config as config_module

    config = config_module.MossTranscribeDiarizePipelineConfig(model_path="dummy")
    monkeypatch.setattr(config_module.current_platform, "is_npu", lambda: False)

    monkeypatch.setattr(config_module.current_platform, "is_cuda", lambda: True)
    assert config.resolved_env_defaults()["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] == "1"

    overridden = config_module.MossTranscribeDiarizePipelineConfig(
        model_path="dummy", env_defaults={"SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH": "0"}
    )
    assert (
        overridden.resolved_env_defaults()["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"]
        == "0"
    )

    monkeypatch.setattr(config_module.current_platform, "is_cuda", lambda: False)
    assert "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH" not in config.resolved_env_defaults()


def test_compile_encoder_sets_runner_and_warms_each_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sglang_omni.models.moss_transcribe_diarize.sglang_model import (
        MossTranscribeDiarizeForConditionalGeneration as Model,
    )

    monkeypatch.setattr(
        "sglang_omni.models.moss_transcribe_diarize.sglang_model.set_torch_compile_config",
        lambda: None,
    )
    warmups: list[tuple[int, ...]] = []
    runner = lambda feats, pos, forward_batch: warmups.append(tuple(feats.shape))
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: runner)

    encoder = torch.nn.Linear(4, 4)
    model = SimpleNamespace(
        whisper_encoder=encoder,
        compiled_encoder=None,
        compiled_chunk_buckets=frozenset(),
        config=SimpleNamespace(audio_config=SimpleNamespace(num_mel_bins=4)),
    )

    Model.compile_encoder(model, [2, 1, 1], input_feature_len=6)

    assert model.compiled_encoder is runner
    assert model.compiled_chunk_buckets == frozenset({1, 2})
    assert model.compiled_input_feature_len == 6
    assert len(warmups) == 6
    assert {shape[0] for shape in warmups} == {1, 2}
    assert all(shape[1:] == (4, 6) for shape in warmups)


def test_compile_encoder_drops_bucket_whose_warmup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sglang_omni.models.moss_transcribe_diarize.sglang_model import (
        MossTranscribeDiarizeForConditionalGeneration as Model,
    )

    monkeypatch.setattr(
        "sglang_omni.models.moss_transcribe_diarize.sglang_model.set_torch_compile_config",
        lambda: None,
    )

    def runner(feats, pos, forward_batch):
        if feats.shape[0] == 2:
            raise RuntimeError("simulated OOM during warmup")

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: runner)

    model = SimpleNamespace(
        whisper_encoder=torch.nn.Linear(4, 4),
        compiled_encoder=None,
        compiled_chunk_buckets=frozenset(),
        compiled_input_feature_len=0,
        config=SimpleNamespace(audio_config=SimpleNamespace(num_mel_bins=4)),
    )

    Model.compile_encoder(model, [1, 2], input_feature_len=6)

    assert model.compiled_chunk_buckets == frozenset({1})


def test_init_encoder_graphs_uses_platform_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sglang_omni.models.moss_transcribe_diarize import sglang_model

    backend = object()
    get_graph_backend = Mock(return_value=backend)
    graph_runner = Mock()

    monkeypatch.setattr(
        sglang_model.current_platform,
        "get_device_graph_backend",
        get_graph_backend,
    )
    monkeypatch.setattr(sglang_model, "WhisperEncoderCudaGraphRunner", graph_runner)

    encoder = torch.nn.Linear(4, 4)
    model = SimpleNamespace(
        whisper_encoder=encoder,
        encoder_graph_runner=None,
        encoder_is_unquantized=False,
        config=SimpleNamespace(audio_config=SimpleNamespace(num_mel_bins=80)),
    )

    sglang_model.MossTranscribeDiarizeForConditionalGeneration.init_encoder_graphs(
        model, [2, 1], input_feature_len=3000
    )

    get_graph_backend.assert_called_once_with(next(encoder.parameters()).device)
    assert graph_runner.call_args.kwargs["graph_backend"] is backend
    graph_runner.return_value.capture.assert_called_once_with([2, 1])
    assert model.encoder_graph_runner is graph_runner.return_value


def stub_factory_env(monkeypatch: pytest.MonkeyPatch, *, want_cuda_graph: bool):
    from types import SimpleNamespace

    from transformers import AutoProcessor

    from sglang_omni import platforms
    from sglang_omni.models.moss_transcribe_diarize import (
        engine_builder,
        request_builders,
    )
    from sglang_omni.scheduling import (
        bootstrap,
        engine_factory,
        omni_scheduler,
        sglang_backend,
    )

    calls = {
        "init_cuda_graphs": 0,
        "compile_encoder": [],
        "init_encoder_graphs": [],
        "encoder_services": [],
        "scheduler_kwargs": [],
    }
    model = SimpleNamespace(
        compile_encoder=lambda buckets, feat_len: calls["compile_encoder"].append(
            (list(buckets), feat_len)
        ),
        init_encoder_graphs=lambda buckets, feat_len: calls[
            "init_encoder_graphs"
        ].append((list(buckets), feat_len)),
        init_encoder_cache=lambda n: None,
    )

    def bump_init_cuda_graphs() -> None:
        calls["init_cuda_graphs"] += 1

    model_runner = SimpleNamespace(model=model, init_cuda_graphs=bump_init_cuda_graphs)
    model_worker = SimpleNamespace(
        gpu_id=0,
        model_runner=model_runner,
        enable_prefill_input_embeds=False,
        speculative_worker=None,
    )
    infra = (want_cuda_graph, (model_worker, None, None, None, None))

    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    # These tests exercise the CUDA eager factory path. Keep the NPU-only
    # startup validation out of it so the suite behaves the same on any host.
    monkeypatch.setattr(
        platforms.current_platform, "is_npu", lambda: False, raising=False
    )
    monkeypatch.setattr(
        platforms.current_platform, "is_cpu", lambda: False, raising=False
    )

    processor = SimpleNamespace(
        tokenizer=object(),
        feature_extractor=SimpleNamespace(nb_max_frames=3000),
    )

    monkeypatch.setattr(
        AutoProcessor,
        "from_pretrained",
        lambda *a, **k: processor,
    )
    monkeypatch.setattr(stages, "default_max_new_tokens", lambda path: 100)
    monkeypatch.setattr(stages, "default_context_length", lambda path: 4096)
    monkeypatch.setattr(
        engine_factory, "build_generation_batch_overrides", lambda **k: {}
    )
    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        lambda *a, **k: SimpleNamespace(
            context_length=4096,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend="disabled")
            ),
        ),
    )
    monkeypatch.setattr(
        engine_factory, "validate_generation_batch_policy", lambda **k: None
    )
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        lambda *a, **k: infra,
    )
    monkeypatch.setattr(engine_builder, "init_mm_embedding_cache", lambda n: None)

    def make_encoder_service(model, *, max_batch_size):
        calls["encoder_services"].append((model, max_batch_size))
        return object()

    monkeypatch.setattr(
        engine_builder, "BatchedAudioEncoderService", make_encoder_service
    )
    monkeypatch.setattr(
        request_builders,
        "make_moss_transcribe_diarize_scheduler_adapters",
        lambda **k: (object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        lambda **k: object(),
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", lambda **k: object())
    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        lambda **k: calls["scheduler_kwargs"].append(k) or SimpleNamespace(),
    )
    return calls


def test_factory_compiles_encoder_and_skips_cuda_graph_when_flag_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = stub_factory_env(monkeypatch, want_cuda_graph=True)

    create_sglang_moss_transcribe_diarize_executor(
        "OpenMOSS-Team/MOSS-Transcribe-Diarize", encoder_torch_compile=True
    )

    assert len(calls["compile_encoder"]) == 1
    assert calls["init_encoder_graphs"] == []
    assert calls["init_cuda_graphs"] == 1
    assert len(calls["encoder_services"]) == 1
    assert calls["encoder_services"][0][1] == 2
    scheduler_kwargs = calls["scheduler_kwargs"][0]
    assert scheduler_kwargs["enable_async_decode"] is True
    assert scheduler_kwargs["async_decode_min_batch_size"] == 1
    assert scheduler_kwargs["prefill_drain_below_batch_size"] is None
    assert scheduler_kwargs["prefill_coalesce_requests"] == 4
    assert scheduler_kwargs["prefill_coalesce_wait_ms"] == 12.0
    assert scheduler_kwargs["prefill_coalesce_when_idle"] is True
    assert scheduler_kwargs["prefill_coalesce_requires_pending_builds"] is True
    assert scheduler_kwargs["prefill_coalesce_after_builds_during_decode"] is True
    assert scheduler_kwargs["early_request_builds"] is False


def test_factory_context_length_override_uses_final_server_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sglang_omni.models.moss_transcribe_diarize import request_builders
    from sglang_omni.scheduling import engine_factory, sglang_backend
    from sglang_omni.scheduling.generation_batch_policy import (
        build_generation_batch_overrides,
    )

    stub_factory_env(monkeypatch, want_cuda_graph=False)
    # The shared stub swallows server_args_overrides, but this regression
    # needs the real merge so a context_length key retained in overrides
    # would collide with the explicit keyword and raise TypeError.
    monkeypatch.setattr(
        engine_factory,
        "build_generation_batch_overrides",
        build_generation_batch_overrides,
    )

    server_args_kwargs: dict[str, object] = {}
    adapter_kwargs: dict[str, object] = {}
    final_context_length = 8193

    def capture_server_args(model_path, **kwargs):
        del model_path
        server_args_kwargs.update(kwargs)
        return SimpleNamespace(
            context_length=final_context_length,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend="disabled")
            ),
        )

    def capture_adapters(**kwargs):
        adapter_kwargs.update(kwargs)
        return (object(), object())

    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", capture_server_args)
    monkeypatch.setattr(
        request_builders,
        "make_moss_transcribe_diarize_scheduler_adapters",
        capture_adapters,
    )

    create_sglang_moss_transcribe_diarize_executor(
        "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        server_args_overrides={"context_length": 8192},
    )

    assert server_args_kwargs["context_length"] == 8192
    assert adapter_kwargs["context_length"] == final_context_length


SELECTOR_DRAFT_FIELDS = {
    "speculators_model_type": "dflash2",
    "draft_vocab_size": 151936,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
}


def write_speculators_config(
    directory: Path, draft_fields: dict[str, str | int] | None = None
) -> None:
    (directory / "config.json").write_text(
        json.dumps(
            {
                "speculators_model_type": "dflash",
                "sample_from_anchor": False,
                "sliding_window_non_causal": False,
                "dtype": "bfloat16",
                "draft_vocab_size": 48000,
                "aux_hidden_state_layer_ids": [2, 14, 25],
                "mask_token_id": 151705,
                "block_size": 8,
                "transformer_layer_config": {"hidden_size": 1024},
                **(draft_fields or {}),
            }
        )
    )


@pytest.mark.parametrize(
    ("draft_fields", "draft_architecture", "worker_class"),
    [
        pytest.param(
            None, DRAFT_ARCHITECTURE, ReducedVocabularyDFlashWorker, id="dflash"
        ),
        pytest.param(
            SELECTOR_DRAFT_FIELDS,
            SELECTOR_DRAFT_ARCHITECTURE,
            DFlashWorkerV2,
            id="dflash2",
        ),
    ],
)
@pytest.mark.parametrize(
    ("platform", "enable_plain_fallback"),
    [("cuda", False), ("cuda", True), ("xpu", False)],
)
def test_factory_overlaps_a_draft_unless_plain_fallback_is_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform: str,
    enable_plain_fallback: bool,
    draft_fields: dict[str, str | int] | None,
    draft_architecture: str,
    worker_class: type[DFlashWorkerV2],
) -> None:
    """Unset, async decode under a draft means speculative overlap, on unless plain fallback needs the synchronous verify loop.

    SGLang cannot read the speculators config, so the worker class and the flat copy must both reach the build, and the copy must not outlive it.
    """
    calls = stub_factory_env(monkeypatch, want_cuda_graph=False)
    monkeypatch.setattr(
        engine_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        engine_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    monkeypatch.setattr(
        engine_factory,
        "build_generation_batch_overrides",
        build_generation_batch_overrides,
    )
    server_args_kwargs: dict[str, object] = {}
    infrastructure_kwargs: dict[str, object] = {}
    draft_configs: list[dict[str, object]] = []
    server_args = SimpleNamespace(
        context_length=4096,
        cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(backend="disabled")),
    )
    original_infrastructure = bootstrap.create_sglang_infrastructure_defer_cuda_graph

    def capture_server_args(model_path, **kwargs):
        del model_path
        server_args_kwargs.update(kwargs)
        draft_dir = Path(str(kwargs["speculative_draft_model_path"]))
        draft_configs.append(json.loads((draft_dir / "config.json").read_text()))
        return server_args

    def capture_infrastructure(*args, **kwargs):
        infrastructure_kwargs.update(kwargs)
        return original_infrastructure(*args, **kwargs)

    def capture_adapters(**kwargs):
        del kwargs
        return (object(), object())

    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", capture_server_args)
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        capture_infrastructure,
    )
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_scheduler_adapters",
        capture_adapters,
    )
    write_speculators_config(tmp_path, draft_fields)

    create_sglang_moss_transcribe_diarize_executor(
        "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        enable_plain_fallback=enable_plain_fallback,
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            "speculative_draft_model_revision": "pinned",
            "enable_torch_compile": True,
        },
    )

    assert draft_configs[0]["architectures"] == [draft_architecture]
    assert not Path(str(server_args_kwargs["speculative_draft_model_path"])).exists()
    assert server_args_kwargs["speculative_draft_model_revision"] is None
    assert infrastructure_kwargs["supports_speculative_decoding"] is True
    assert infrastructure_kwargs["speculative_worker_class"] is worker_class
    assert server_args_kwargs["enable_torch_compile"] is False
    assert infrastructure_kwargs["enable_async_decode"] is not enable_plain_fallback
    assert server_args_kwargs["disable_overlap_schedule"] is enable_plain_fallback
    scheduler_kwargs = calls["scheduler_kwargs"][0]
    assert scheduler_kwargs["enable_async_decode"] is not enable_plain_fallback
    assert scheduler_kwargs["prefill_drain_below_batch_size"] == (
        None if enable_plain_fallback else sys.maxsize
    )
    assert scheduler_kwargs["async_prefill"] is False
    assert scheduler_kwargs["model_runner"].speculative_ignores_request_seed is False
    assert (
        scheduler_kwargs["model_runner"].speculative_repetition_penalty_owner
        == "verify_logits"
    )


def test_a_failed_build_leaves_no_draft_copy_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every failed start would otherwise leave another copy in the temp directory."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    write_speculators_config(tmp_path)
    draft_paths: list[Path] = []

    def fail_after_materializing(
        builder: MossTranscribeDiarizeEngineBuilder,
        model_path: str,
        *,
        server_args_overrides: dict[str, object],
        **build_options: object,
    ) -> None:
        del model_path, build_options
        builder.adjust_overrides(server_args_overrides)
        draft_paths.append(
            Path(str(server_args_overrides["speculative_draft_model_path"]))
        )
        assert draft_paths[0].is_dir()
        raise RuntimeError("engine failed")

    monkeypatch.setattr(
        MossTranscribeDiarizeEngineBuilder, "build", fail_after_materializing
    )

    with pytest.raises(RuntimeError, match="engine failed"):
        create_sglang_moss_transcribe_diarize_executor(
            "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            server_args_overrides={
                "speculative_algorithm": "DFLASH",
                "speculative_draft_model_path": str(tmp_path),
            },
        )

    assert not draft_paths[0].exists()


@pytest.mark.parametrize(
    ("overrides", "is_cuda", "message"),
    [
        ({"speculative_algorithm": "EAGLE3"}, True, "supports DFLASH"),
        ({"speculative_algorithm": "DFLASH"}, True, "needs speculative_draft"),
        (
            {"speculative_draft_model_path": "draft"},
            True,
            "needs a speculative_algorithm",
        ),
        (
            {
                "speculative_algorithm": "DFLASH",
                "speculative_draft_model_path": "draft",
            },
            False,
            "needs a CUDA GPU",
        ),
    ],
)
def test_unservable_speculative_settings_are_refused_before_the_engine_starts(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    is_cuda: bool,
    message: str,
) -> None:
    """Each of these otherwise fails deep in startup or silently serves no draft."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(engine_builder.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)

    with pytest.raises(ValueError, match=message):
        make_moss_engine_builder().adjust_overrides(dict(overrides))


@pytest.mark.parametrize("with_draft", [False, True])
def test_torch_compile_is_turned_off_only_under_the_draft(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_draft: bool
) -> None:
    """Compile made the draft about four times slower at concurrency 1, while it still speeds up decode without a draft."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    write_speculators_config(tmp_path)
    overrides: dict[str, object] = {"enable_torch_compile": True}
    if with_draft:
        overrides["speculative_algorithm"] = "DFLASH"
        overrides["speculative_draft_model_path"] = str(tmp_path)
    else:
        pass
    builder = make_moss_engine_builder()

    builder.adjust_overrides(overrides)

    assert overrides["enable_torch_compile"] is not with_draft
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


def test_torch_compile_is_off_on_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile cannot trace the fused NPU QKV path, so it aborts decode graphs."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    overrides: dict[str, object] = {"enable_torch_compile": True}

    make_moss_engine_builder().adjust_overrides(overrides)

    assert overrides["enable_torch_compile"] is False


@pytest.mark.parametrize(
    (
        "is_npu",
        "decode_graph",
        "max_bs",
        "per_stream_queue",
        "task_queue_enable",
        "launch_blocking",
        "is_valid",
    ),
    [
        (True, True, 16, "1", None, None, True),
        (True, True, 16, None, None, None, False),
        (True, True, 16, "0", None, None, False),
        (True, True, 16, "1", "2", None, False),
        (True, True, 16, "1", None, "1", False),
        (True, True, 1, "1", None, None, True),
        (True, True, 1, None, None, None, False),
        (True, False, 16, None, None, None, True),
        (False, True, 16, None, None, None, True),
    ],
)
def test_decode_graph_requires_per_stream_queue(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    decode_graph: bool,
    max_bs: int,
    per_stream_queue: str | None,
    task_queue_enable: str | None,
    launch_blocking: str | None,
    is_valid: bool,
) -> None:
    """A shared Host queue lets an update overlap a replay and hangs the scheduler."""
    from sglang.srt.arg_groups import model_override_base

    for name, value in (
        ("PER_STREAM_QUEUE", per_stream_queue),
        ("TASK_QUEUE_ENABLE", task_queue_enable),
        ("ASCEND_LAUNCH_BLOCKING", launch_blocking),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(model_override_base, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        engine_builder.AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: None,
    )
    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(
                backend=(
                    CudaGraphBackend.FULL if decode_graph else CudaGraphBackend.DISABLED
                ),
                max_bs=max_bs,
            )
        ),
    )
    builder = make_moss_engine_builder()

    if is_valid:
        builder.validate_before_infrastructure(server_args)
    else:
        with pytest.raises(ValueError, match="PER_STREAM_QUEUE"):
            builder.validate_before_infrastructure(server_args)


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, True),
        (None, True, True),
        (False, True, False),
        (False, False, False),
    ],
)
def test_speculative_overlap_is_on_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """Async decode is on by default, with or without a draft; under a draft it means speculative overlap, and an explicit false turns it off."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        Mock(),
    )
    write_speculators_config(tmp_path)
    builder = make_moss_engine_builder(enable_async_decode=requested)
    builder.full_prefill_enabled = True
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    scheduler_kwargs = builder.extra_scheduler_kwargs()
    assert scheduler_kwargs["enable_async_decode"] is expected
    # note (wilsonzheng0327): SGLang builds the draft worker for one loop or the other, so the infrastructure must hear the same choice as the scheduler.
    if with_draft:
        assert builder.infra_kwargs()["enable_async_decode"] is expected
        assert overrides["disable_overlap_schedule"] is not expected
        assert scheduler_kwargs["async_prefill"] is False
        builder.draft_checkpoint.cleanup()
    else:
        assert builder.infra_kwargs() == {}
        assert scheduler_kwargs["async_prefill"] is expected


@pytest.mark.parametrize(
    (
        "enable_async_decode",
        "prefill_drain_below_batch_size",
        "with_draft",
        "expected_prefill_drain_below_batch_size",
    ),
    [
        (None, None, True, sys.maxsize),
        (None, 4, True, 4),
        (None, 0, True, 0),
        (False, None, True, None),
        (None, None, False, None),
    ],
)
def test_overlap_drains_every_prefill_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    enable_async_decode: bool | None,
    prefill_drain_below_batch_size: int | None,
    with_draft: bool,
    expected_prefill_drain_below_batch_size: int | None,
) -> None:
    """Under speculative overlap an unset drain drains every prefill; an explicit value, the synchronous loop and a server without a draft keep the given value."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        Mock(),
    )
    write_speculators_config(tmp_path)
    builder = make_moss_engine_builder(
        enable_async_decode=enable_async_decode,
        prefill_drain_below_batch_size=prefill_drain_below_batch_size,
    )
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    assert (
        builder.extra_scheduler_kwargs()["prefill_drain_below_batch_size"]
        == expected_prefill_drain_below_batch_size
    )
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, True),
        (None, True, False),
        (True, True, True),
        (False, False, False),
    ],
)
def test_prefill_hold_during_decode_defaults_off_with_a_draft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a prefill is held during decode only without a draft; an explicit setting reaches the scheduler unchanged."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        Mock(),
    )
    write_speculators_config(tmp_path)
    builder = make_moss_engine_builder(
        prefill_coalesce_after_builds_during_decode=requested
    )
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    assert (
        builder.extra_scheduler_kwargs()["prefill_coalesce_after_builds_during_decode"]
        is expected
    )
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


def test_builder_runner_opts_into_speculative_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scheduler refuses speculative overlap unless the runner the builder hands it opts in."""
    monkeypatch.setattr(
        engine_builder.MossTranscribeDiarizeModelRunner,
        "__init__",
        lambda self, *args: None,
    )

    runner = make_moss_engine_builder().make_model_runner(Mock(), Mock())

    assert isinstance(runner, engine_builder.MossTranscribeDiarizeModelRunner)
    assert runner.supports_speculative_async_decode is True


def test_dflash_worker_reaches_the_decoder_through_the_outer_model() -> None:
    """The worker addresses the outer model; its decoder owns the head and the capture."""
    captured_layer_ids: list[list[int]] = []
    decoder_head = object()
    model = object.__new__(sglang_model.MossTranscribeDiarizeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = SimpleNamespace(
        lm_head=decoder_head,
        set_dflash_layers_to_capture=captured_layer_ids.append,
    )

    model.set_dflash_layers_to_capture([1, 13, 24])

    assert model.lm_head is decoder_head
    assert captured_layer_ids == [[1, 13, 24]]


def repo_not_found(url: str) -> RepositoryNotFoundError:
    response = httpx.Response(404, request=httpx.Request("GET", url))
    return RepositoryNotFoundError(f"missing: {url}", response=response)


def test_processor_compat_ignores_missing_additional_chat_templates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers.processing_utils as processing_utils
    import transformers.utils.hub as hub_utils

    def missing_templates(*args: object, **_kwargs: object) -> list[str]:
        raise repo_not_found(
            "https://huggingface.co/api/models/repo/tree/main/"
            "additional_chat_templates"
        )

    monkeypatch.setattr(processing_utils, "list_repo_templates", missing_templates)
    monkeypatch.setattr(hub_utils, "list_repo_templates", missing_templates)

    with missing_additional_chat_templates_compat():
        assert (
            processing_utils.list_repo_templates("repo", local_files_only=False) == []
        )
        assert hub_utils.list_repo_templates("repo", local_files_only=False) == []


def test_processor_compat_preserves_non_template_repo_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers.processing_utils as processing_utils

    def missing_repo(*args: object, **_kwargs: object) -> list[str]:
        raise repo_not_found("https://huggingface.co/api/models/missing-repo")

    monkeypatch.setattr(processing_utils, "list_repo_templates", missing_repo)

    with missing_additional_chat_templates_compat():
        with pytest.raises(RepositoryNotFoundError, match="missing-repo"):
            processing_utils.list_repo_templates("missing-repo", local_files_only=False)


def test_server_warmup_request_is_a_second_of_audio_to_transcribe() -> None:
    config = MossTranscribeDiarizePipelineConfig(model_path="dummy")
    request = import_string(config.server_warmup_request_factory)(config)

    audio, sample_rate = decode_audio_bytes(request.wav_bytes)

    assert isinstance(request, TranscriptionWarmupRequest)
    assert (len(audio), sample_rate, request.max_new_tokens) == (16000, 16000, 8)


def test_pipeline_config_leaves_prefill_hold_during_decode_to_the_builder() -> None:
    """The shipped config must leave the hold during decode unset, so a drafted server does not hold prefills during decode."""
    config = MossTranscribeDiarizePipelineConfig(model_path="dummy")

    assert config.stages[0].factory.prefill_coalesce_after_builds_during_decode is None


def test_factory_preserves_trimmed_fbank_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured opt-out must reach the request builder instead of enabling the fast path."""
    stub_factory_env(monkeypatch, want_cuda_graph=False)
    adapters = Mock(return_value=(Mock(), Mock()))
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_scheduler_adapters",
        adapters,
    )
    create_sglang_moss_transcribe_diarize_executor(
        "OpenMOSS-Team/MOSS-Transcribe-Diarize", enable_trimmed_fbank=False
    )
    assert adapters.call_args.kwargs["enable_trimmed_fbank"] is False


@pytest.mark.parametrize("explicit_cap", [None, 7])
@pytest.mark.parametrize("graph_config_kind", ["dict", "native"])
def test_partial_graph_override_preserves_prefill_capacity(
    monkeypatch: pytest.MonkeyPatch,
    explicit_cap: int | None,
    graph_config_kind: str,
) -> None:
    """Decode-only graph overrides must not lower the full-prefill request cap."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    builder = make_moss_engine_builder()
    graph_config = {"decode": {"max_bs": 4}}
    if explicit_cap is not None:
        graph_config["prefill"] = {"full_prefill_max_req": explicit_cap}
    else:
        pass
    overrides = build_generation_batch_overrides(
        server_args_overrides={
            "cuda_graph_config": (
                CudaGraphConfig.from_dict(graph_config)
                if graph_config_kind == "native"
                else graph_config
            )
        },
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    assert overrides["cuda_graph_config"]["prefill"]["full_prefill_max_req"] == (
        16 if explicit_cap is None else explicit_cap
    )
    assert overrides["cuda_graph_config"]["decode"] == graph_config["decode"]


@pytest.mark.parametrize("graph_config", [None, {"prefill": None}])
def test_empty_graph_override_preserves_prefill_capacity(
    monkeypatch: pytest.MonkeyPatch, graph_config: dict | None
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    builder = make_moss_engine_builder()
    overrides = build_generation_batch_overrides(
        server_args_overrides={"cuda_graph_config": graph_config},
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    assert overrides["cuda_graph_config"]["prefill"]["full_prefill_max_req"] == 16


@pytest.mark.parametrize(
    ("backend", "graphs_enabled", "is_cuda", "async_decode", "expected_async"),
    [
        ("full", True, True, True, True),
        ("breakable", True, True, True, False),
        ("disabled", True, True, True, False),
        ("full", False, True, True, False),
        ("full", True, False, True, False),
        ("full", True, True, False, False),
    ],
)
def test_prefill_scheduling_uses_resolved_graph_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    graphs_enabled: bool,
    is_cuda: bool,
    async_decode: bool,
    expected_async: bool,
) -> None:
    """An attention-backend fallback must preserve the existing scheduler policy."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(engine_builder, "init_mm_embedding_cache", Mock())
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        Mock(),
    )
    builder = make_moss_engine_builder()
    builder.enable_async_decode = async_decode
    builder.processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(nb_max_frames=3000)
    )
    server_args = SimpleNamespace(
        cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(backend=backend))
    )
    builder.setup_model_resources(
        Mock(), server_args, generation_cuda_graph_enabled=graphs_enabled
    )

    scheduler_kwargs = builder.extra_scheduler_kwargs()
    assert scheduler_kwargs["async_prefill"] is expected_async
    if expected_async:
        assert scheduler_kwargs["request_build_admission_wait_s"] == 0.0
    else:
        assert "request_build_admission_wait_s" not in scheduler_kwargs


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_encoder_is_restricted_to_verified_dtype(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """FP16 must retain the original encoder's per-layer overflow clamp."""
    encoder = torch.nn.Linear(1, 1, dtype=dtype)
    encoder.layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(num_heads=1, total_num_heads=1, head_dim=64)
        )
    ]
    packed_encoder = Mock()
    packed = Mock(return_value=packed_encoder)
    runner = Mock()
    monkeypatch.setattr(sglang_model.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        sglang_model.current_platform, "get_device_graph_backend", lambda device: Mock()
    )
    monkeypatch.setattr(sglang_model, "PackedWhisperEncoder", packed)
    monkeypatch.setattr(sglang_model, "WhisperEncoderCudaGraphRunner", runner)
    model = SimpleNamespace(
        whisper_encoder=encoder,
        encoder_is_unquantized=True,
        config=SimpleNamespace(audio_config=SimpleNamespace(num_mel_bins=80)),
    )
    sglang_model.MossTranscribeDiarizeForConditionalGeneration.init_encoder_graphs(
        model, [1], 3000
    )
    assert runner.call_args.args[0] is (
        packed_encoder if dtype == torch.bfloat16 else encoder
    )
    assert packed.call_count == int(dtype == torch.bfloat16)


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, False),
        (None, True, True),
        (False, True, False),
        (True, False, True),
    ],
)
def test_early_request_builds_default_on_only_with_a_draft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a build starts on arrival only under the draft; an explicit setting reaches the scheduler unchanged."""
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        engine_builder.request_builders,
        "make_moss_transcribe_diarize_stream_output_builder",
        Mock(),
    )
    write_speculators_config(tmp_path)
    builder = make_moss_engine_builder(early_request_builds=requested)
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    assert builder.extra_scheduler_kwargs()["early_request_builds"] is expected
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.parametrize(
    ("is_rocm", "device", "gfx95_supported", "hip_version", "expected_backend"),
    [
        (True, "cuda:0", True, (7, 2, 0), "triton"),
        (True, "cpu", True, (7, 2, 0), None),
        (False, "cuda:0", True, (7, 2, 0), None),
        (True, "cuda:0", False, (7, 2, 0), None),
        (True, "cuda:0", True, (7, 1, 0), None),
        (True, "cuda:0", True, (7, 3, 0), None),
    ],
)
def test_moss_td_defaults_prefill_to_triton_only_on_rocm_72_gfx95(
    monkeypatch: pytest.MonkeyPatch,
    is_rocm: bool,
    device: str,
    gfx95_supported: bool,
    hip_version: tuple[int, int, int],
    expected_backend: str | None,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_rocm", lambda: is_rocm)
    monkeypatch.setattr(
        engine_builder,
        "is_gfx95_supported",
        (
            (lambda: pytest.fail("CPU stage must not probe gfx95 support"))
            if device == "cpu"
            else (lambda: gfx95_supported)
        ),
    )
    monkeypatch.setattr(engine_builder, "get_hip_version", lambda: hip_version)
    builder = make_moss_engine_builder()
    builder.device = device

    defaults = builder.generation_defaults(dtype="bfloat16")

    if expected_backend is None:
        assert "prefill_attention_backend" not in defaults
    else:
        assert defaults["prefill_attention_backend"] == expected_backend


def test_moss_td_explicit_prefill_backend_overrides_rocm_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(engine_builder, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(engine_builder, "get_hip_version", lambda: (7, 2, 0))
    builder = make_moss_engine_builder()

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={"prefill_attention_backend": "aiter"},
    )

    assert overrides["prefill_attention_backend"] == "aiter"


@pytest.mark.parametrize(
    ("extra_overrides", "device", "expected_compile"),
    [
        ({}, "cuda:0", False),
        ({"attention_backend": "auto"}, "cuda:0", False),
        ({"attention_backend": "aiter"}, "cuda:0", False),
        ({"prefill_attention_backend": "triton"}, "cuda:0", False),
        ({"attention_backend": "triton"}, "cuda:0", True),
        (
            {"attention_backend": "triton", "decode_attention_backend": None},
            "cuda:0",
            True,
        ),
        ({"decode_attention_backend": "triton"}, "cuda:0", True),
        ({}, "cpu", True),
    ],
)
def test_moss_td_disables_torch_compile_only_for_aiter_decode_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
    extra_overrides: dict[str, object],
    device: str,
    expected_compile: bool,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: False)
    monkeypatch.setattr(engine_builder.current_platform, "is_rocm", lambda: True)
    builder = make_moss_engine_builder()
    builder.device = device
    overrides: dict[str, object] = {"enable_torch_compile": True, **extra_overrides}

    builder.adjust_overrides(overrides)

    assert overrides["enable_torch_compile"] is expected_compile
