# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ARK-ASR-3B adapter (CPU-only, no checkpoint download)."""

import inspect
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import numpy as np
import pytest
import torch
import torch.nn as nn
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from sglang.srt.multimodal.modality import Modality
from transformers import WhisperConfig, WhisperFeatureExtractor

import sglang_omni.models.arkasr.engine_builder as arkasr_builder
import sglang_omni.platforms as platforms
import sglang_omni.scheduling.bootstrap as bootstrap
import sglang_omni.scheduling.omni_scheduler as omni_scheduler
import sglang_omni.scheduling.sglang_backend as sglang_backend
from sglang_omni.client.audio import encode_wav
from sglang_omni.models.arkasr import request_builders
from sglang_omni.models.arkasr.audio_lengths import (
    arkasr_audio_token_lengths,
    arkasr_num_audio_tokens,
)
from sglang_omni.models.arkasr.audio_tower import ArkAudioMLPAdapter
from sglang_omni.models.arkasr.config import ArkasrPipelineConfig
from sglang_omni.models.arkasr.configuration_arkasr import ArkasrConfig
from sglang_omni.models.arkasr.request_builders import build_suppressed_token_ids
from sglang_omni.models.arkasr.sglang_model import ArkasrForConditionalGeneration
from sglang_omni.models.arkasr.stages import create_sglang_arkasr_executor
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.speculative.dflash_draft import ReducedVocabularyDFlashWorker
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name
from tests.unit_test.fixtures.pipeline_fakes import make_stage_payload


def tiny_config():
    """Small ARK config for CPU shape tests (no checkpoint)."""
    whisper = WhisperConfig(
        d_model=32,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        num_mel_bins=8,
        max_source_positions=64,
    )
    return ArkasrConfig(
        whisper_config=whisper,
        merge_factor=4,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        vocab_size=256,
        audio_token_id=151663,
    )


def sglang_prefill_ladder(max_bs: int) -> list[int]:
    return generate_prefill_cuda_graph_batch_sizes(max_bs)


def test_arkasr_config_registered():
    config = ArkasrPipelineConfig(model_path="AutoArk-AI/ARK-ASR-3B")
    assert config.entry_stage == "asr"
    assert config.stages[0].name == "asr"
    assert config.stages[0].terminal
    assert config.stages[0].factory.encoder_max_batch_size == 8
    assert config.stages[0].factory.enable_encoder_cuda_graph is True
    assert config.stages[0].factory.prefill_coalesce_requests == 16
    assert config.stages[0].factory.prefill_coalesce_when_idle is True
    assert config.stages[0].factory.prefill_coalesce_requires_pending_builds is True
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("ArkasrForConditionalGeneration")
        is ArkasrPipelineConfig
    )
    assert ArkasrPipelineConfig.mem_fraction_role_to_stage() == {"asr": "asr"}
    assert ArkasrPipelineConfig.generation_sglang_role_to_stage() == {
        "generation": "asr"
    }


@pytest.mark.parametrize(
    ("is_npu", "configured_env_defaults", "expected_env_defaults"),
    [
        (True, {}, {"PER_STREAM_QUEUE": "1"}),
        (False, {}, {}),
        (True, {"PER_STREAM_QUEUE": "0"}, {"PER_STREAM_QUEUE": "0"}),
    ],
)
def test_per_stream_queue_env_defaults(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    configured_env_defaults: dict[str, str],
    expected_env_defaults: dict[str, str],
) -> None:
    monkeypatch.setattr(arkasr_builder.current_platform, "is_npu", lambda: is_npu)
    config = ArkasrPipelineConfig(
        model_path="test", env_defaults=configured_env_defaults
    )

    assert config.resolved_env_defaults() == expected_env_defaults
    assert config.env_defaults == configured_env_defaults


@pytest.mark.parametrize(
    (
        "is_npu",
        "enable_pre_lm_encoder",
        "enable_encoder_cuda_graph",
        "enable_decode_graph",
        "enable_prefill_graph",
        "disable_cuda_graph",
        "per_stream_queue",
        "task_queue_enable",
        "launch_blocking",
        "is_valid",
    ),
    [
        (True, True, True, True, False, False, "1", "1", "0", True),
        (True, True, False, True, False, False, None, None, None, False),
        (True, True, True, True, False, False, "0", "1", "0", False),
        (True, True, True, True, False, False, "1", "0", "0", False),
        (True, True, True, True, False, False, "1", "1", "1", False),
        (True, True, False, False, False, True, None, None, None, True),
        (False, True, True, True, False, False, None, None, None, True),
        (True, False, True, True, False, False, None, None, None, True),
        (True, True, False, False, True, False, "1", "0", None, False),
        (True, True, False, True, False, True, "1", "0", None, False),
    ],
)
def test_npu_graph_startup_requires_per_stream_queues(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    enable_pre_lm_encoder: bool,
    enable_encoder_cuda_graph: bool,
    enable_decode_graph: bool,
    enable_prefill_graph: bool,
    disable_cuda_graph: bool,
    per_stream_queue: str | None,
    task_queue_enable: str | None,
    launch_blocking: str | None,
    is_valid: bool,
) -> None:
    for name, value in (
        ("PER_STREAM_QUEUE", per_stream_queue),
        ("TASK_QUEUE_ENABLE", task_queue_enable),
        ("ASCEND_LAUNCH_BLOCKING", launch_blocking),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(arkasr_builder.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(
        arkasr_builder.AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: None,
    )
    builder = object.__new__(arkasr_builder.ArkasrEngineBuilder)
    builder.enable_pre_lm_encoder = enable_pre_lm_encoder
    builder.enable_encoder_cuda_graph = enable_encoder_cuda_graph
    server_args = SimpleNamespace(
        disable_cuda_graph=disable_cuda_graph,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(
                backend=(
                    CudaGraphBackend.FULL
                    if enable_decode_graph
                    else CudaGraphBackend.DISABLED
                ),
                bs=[1],
            ),
            prefill=SimpleNamespace(
                backend=(
                    CudaGraphBackend.BREAKABLE
                    if enable_prefill_graph
                    else CudaGraphBackend.DISABLED
                ),
            ),
        ),
    )
    expectation = (
        nullcontext()
        if is_valid
        else pytest.raises(ValueError, match="PER_STREAM_QUEUE")
    )

    with expectation:
        builder.validate_before_infrastructure(server_args)


def test_arkasr_pre_lm_group_matches_one_encoder_microbatch_by_default():
    """pre_lm_max_batch_size decides how many requests reach one
    get_audio_feature call; encoder_max_batch_size bounds how that call is
    executed. Equal defaults mean one drained group is one encoder microbatch,
    so the pre-LM service cannot silently widen a single encoder forward."""
    signature = inspect.signature(create_sglang_arkasr_executor)

    assert (
        signature.parameters["pre_lm_max_batch_size"].default
        == signature.parameters["encoder_max_batch_size"].default
    )


def test_arkasr_rejects_invalid_pre_lm_batch_size():
    with pytest.raises(ValueError, match="pre_lm_max_batch_size"):
        arkasr_builder.ArkasrEngineBuilder(
            max_running_requests=32,
            encoder_max_batch_size=8,
            max_new_tokens=256,
            enable_async_decode=True,
            async_decode_min_batch_size=2,
            mem_fraction_static=None,
            mm_embedding_cache_size_bytes=0,
            enable_torch_compile=False,
            mm_attention_backend=None,
            request_build_max_workers=8,
            request_build_max_pending=32,
            prefill_coalesce_requests=16,
            prefill_coalesce_wait_ms=32.0,
            prefill_coalesce_when_idle=True,
            prefill_coalesce_requires_pending_builds=True,
            pre_lm_max_batch_size=0,
        )


def test_arkasr_rejects_invalid_pre_lm_pending_limit():
    with pytest.raises(ValueError, match="pre_lm_max_pending"):
        arkasr_builder.ArkasrEngineBuilder(
            max_running_requests=32,
            encoder_max_batch_size=8,
            max_new_tokens=256,
            enable_async_decode=True,
            async_decode_min_batch_size=2,
            mem_fraction_static=None,
            mm_embedding_cache_size_bytes=0,
            enable_torch_compile=False,
            mm_attention_backend=None,
            request_build_max_workers=2,
            request_build_max_pending=16,
            prefill_coalesce_requests=16,
            prefill_coalesce_wait_ms=32.0,
            prefill_coalesce_when_idle=True,
            prefill_coalesce_requires_pending_builds=True,
            pre_lm_max_pending=0,
        )


DFLASH_OVERRIDES = {
    "speculative_algorithm": "DFLASH",
    "speculative_draft_model_path": "draft",
}


class MarkerTokenizer:
    eos_token_id = 0
    all_special_ids = [0, 1]

    def get_added_vocab(self) -> dict[str, int]:
        return {"<|audio|>": 3, "<tool_call>": 6, "hello": 7}


def stub_arkasr_engine_build(
    monkeypatch: pytest.MonkeyPatch,
    *,
    want_cuda_graph: bool,
    encoder_service: object,
    resolved_chunked_prefill_size: int | None = None,
) -> SimpleNamespace:
    """Stub every out-of-process dependency of ArkasrEngineBuilder.build().

    Returns the recorders the tests assert on. The worker stub stays minimal:
    helper internals are already covered in
    tests/unit_test/serve/test_sglang_bootstrap.py.
    """
    graph_init_workers: list[object] = []
    adapter_kwargs: dict[str, object] = {}
    encoder_service_kwargs: dict[str, object] = {}
    stream_builder_calls: list[dict[str, object]] = []
    stream_output_builder = object()
    build_kwargs: dict[str, object] = {}

    encoder_batch_sizes: list[int] = []
    model_worker = SimpleNamespace(
        gpu_id=0,
        device="cpu",
        model_runner=SimpleNamespace(
            model=SimpleNamespace(set_encoder_max_batch_size=encoder_batch_sizes.append)
        ),
    )
    infra = (want_cuda_graph, (model_worker, None, None, None, None))

    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )

    monkeypatch.setattr(
        arkasr_builder,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda *a, **k: MarkerTokenizer()),
    )
    monkeypatch.setattr(
        arkasr_builder,
        "WhisperFeatureExtractor",
        SimpleNamespace(
            # note (jiannan-17): 2000 differs from the 3000 fallback, so the
            # context_length assertion below fails if the builder stops
            # reading nb_max_frames from the extractor.
            from_pretrained=lambda *a, **k: SimpleNamespace(nb_max_frames=2000)
        ),
    )
    monkeypatch.setattr(
        arkasr_builder,
        "AutoConfig",
        SimpleNamespace(
            # note (jiannan-17): sentinels differ from the builder fallbacks
            # (4 / 151663) so the assertions below prove the values were read
            # from the checkpoint config.
            from_pretrained=lambda *a, **k: SimpleNamespace(
                merge_factor=7, audio_token_id=4242
            )
        ),
    )
    monkeypatch.setattr(arkasr_builder, "init_mm_embedding_cache", lambda n: None)
    monkeypatch.setattr(
        arkasr_builder, "build_cache_namespace", lambda *a, **k: "testns"
    )
    monkeypatch.setattr(
        arkasr_builder,
        "ArkasrPreLMEncoderService",
        lambda *a, **k: (encoder_service_kwargs.update(k) or encoder_service),
    )
    monkeypatch.setattr(
        request_builders,
        "make_arkasr_scheduler_adapters",
        lambda **k: (adapter_kwargs.update(k) or object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_arkasr_stream_output_builder",
        lambda **k: stream_builder_calls.append(k) or stream_output_builder,
    )

    def fake_server_args_builder(model_path, context_length, **overrides):
        build_kwargs.update(overrides)
        flat = dict(overrides)
        if (
            resolved_chunked_prefill_size is not None
            and flat.get("chunked_prefill_size") is None
        ):
            flat["chunked_prefill_size"] = resolved_chunked_prefill_size
        for name, default in (
            ("attn_cp_size", 1),
            ("dcp_size", 1),
            ("lora_paths", None),
            ("enable_lora", None),
            ("moe_a2a_backend", "none"),
        ):
            flat.setdefault(name, default)
        server_args = SimpleNamespace(context_length=context_length, **flat)
        prefill_backend = (
            overrides.get("cuda_graph_backend_prefill", "disabled")
            if resolved_chunked_prefill_size is not None
            else "disabled"
        )
        prefill_bs = overrides.get("cuda_graph_bs_prefill")
        prefill_max_bs = overrides.get("cuda_graph_max_bs_prefill")
        if resolved_chunked_prefill_size is not None:
            if prefill_max_bs is None:
                prefill_max_bs = server_args.chunked_prefill_size
            if prefill_bs is None:
                prefill_bs = sglang_prefill_ladder(prefill_max_bs)
        decode_backend = overrides.get("cuda_graph_backend_decode")
        if decode_backend is None:
            if overrides.get("disable_cuda_graph") or overrides.get(
                "disable_decode_cuda_graph"
            ):
                decode_backend = "disabled"
            else:
                decode_backend = "full"
        else:
            pass
        server_args.cuda_graph_config = SimpleNamespace(
            decode=SimpleNamespace(
                # note: the resolved production config always carries a decode backend.
                backend=decode_backend,
                max_bs=overrides["cuda_graph_max_bs"],
                bs=overrides["cuda_graph_bs"],
            ),
            prefill=SimpleNamespace(
                backend=prefill_backend,
                bs=prefill_bs,
                max_bs=prefill_max_bs,
            ),
        )
        server_args._cuda_graph_config_locked = (
            {  # noqa: leading-underscore  # upstream name
                ("prefill", field)
                for field, key in (
                    ("backend", "cuda_graph_backend_prefill"),
                    ("bs", "cuda_graph_bs_prefill"),
                    ("max_bs", "cuda_graph_max_bs_prefill"),
                )
                if key in overrides
            }
        )
        return server_args

    monkeypatch.setattr(
        sglang_backend, "build_sglang_server_args", fake_server_args_builder
    )
    infra_kwargs_seen: dict[str, object] = {}

    def fake_defer_infra(server_args, gpu_id, **kwargs):
        infra_kwargs_seen.update(kwargs)
        return infra

    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        fake_defer_infra,
    )
    monkeypatch.setattr(
        bootstrap,
        "init_sglang_cuda_graphs",
        lambda worker: graph_init_workers.append(worker),
    )
    monkeypatch.setattr(
        arkasr_builder,
        "ArkasrModelRunner",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", lambda **k: object())
    monkeypatch.setattr(omni_scheduler, "OmniScheduler", SimpleNamespace)
    return SimpleNamespace(
        graph_init_workers=graph_init_workers,
        adapter_kwargs=adapter_kwargs,
        encoder_service_kwargs=encoder_service_kwargs,
        stream_builder_calls=stream_builder_calls,
        stream_output_builder=stream_output_builder,
        infra_kwargs_seen=infra_kwargs_seen,
        encoder_batch_sizes=encoder_batch_sizes,
        model_worker=model_worker,
        build_kwargs=build_kwargs,
    )


def test_arkasr_pinned_checkpoint_reaches_model_loaders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pinned repository specs previously reached Transformers as invalid repo IDs."""
    stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    requested_revisions: list[tuple[str, str | None]] = []
    loaded_checkpoints: list[str] = []
    original_setup = arkasr_builder.ArkasrEngineBuilder.pre_infra_setup

    def download_checkpoint(repo_id: str, revision: str | None = None) -> str:
        requested_revisions.append((repo_id, revision))
        return str(tmp_path)

    def record_checkpoint(
        builder: arkasr_builder.ArkasrEngineBuilder, checkpoint_dir: str
    ) -> None:
        loaded_checkpoints.append(checkpoint_dir)
        original_setup(builder, checkpoint_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download_checkpoint)
    monkeypatch.setattr(
        arkasr_builder.ArkasrEngineBuilder, "pre_infra_setup", record_checkpoint
    )
    create_sglang_arkasr_executor("AutoArk-AI/ARK-ASR-3B@pinned-revision")

    assert requested_revisions == [("AutoArk-AI/ARK-ASR-3B", "pinned-revision")]
    assert loaded_checkpoints == [str(tmp_path)]


def write_ark_dflash_checkpoint(directory: Path) -> None:
    (directory / "config.json").write_text(
        json.dumps(
            {
                "speculators_model_type": "dflash",
                "sliding_window_non_causal": False,
                "dtype": "bfloat16",
                "draft_vocab_size": 48000,
                "aux_hidden_state_layer_ids": [2, 18, 33],
                "mask_token_id": 151662,
                "block_size": 8,
                "transformer_layer_config": {"hidden_size": 2048},
            }
        )
    )


@pytest.mark.parametrize(
    (
        "draft_tokens",
        "dflash_block_size",
        "context_length",
        "fail_build",
        "expected_context_length",
    ),
    [
        (None, None, None, False, 1280),
        (4, None, None, False, 1272),
        (8, 4, None, False, 1272),
        (4, None, 2048, False, 2048),
        (None, None, None, True, 1280),
    ],
)
@pytest.mark.parametrize("platform", ["cuda", "xpu"])
def test_arkasr_dflash_build(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    draft_tokens: int | None,
    dflash_block_size: int | None,
    context_length: int | None,
    fail_build: bool,
    expected_context_length: int,
    platform: str,
) -> None:
    """The draft must reach synchronous verification with enough KV space and no leaked config, on CUDA and on Intel XPU."""
    stub = stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(
        platforms.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: platform == "xpu")
    write_ark_dflash_checkpoint(tmp_path)
    overrides = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        "speculative_draft_model_revision": "pinned",
        "speculative_num_draft_tokens": draft_tokens,
        "speculative_dflash_block_size": dflash_block_size,
    }
    if context_length is not None:
        overrides["context_length"] = context_length
    draft_directories: list[Path] = []
    original_server_args_builder = sglang_backend.build_sglang_server_args

    def capture_server_args(
        model_path: str, context_length: int, **overrides: object
    ) -> SimpleNamespace:
        draft_directory = Path(str(overrides["speculative_draft_model_path"]))
        draft_directories.append(draft_directory)
        config = json.loads((draft_directory / "config.json").read_text())
        assert config["dflash_config"]["target_layer_ids"] == [1, 17, 32]
        assert overrides["speculative_draft_model_revision"] is None
        assert overrides["disable_overlap_schedule"] is True
        assert overrides["enable_torch_compile"] is False
        assert context_length == expected_context_length
        if fail_build:
            raise RuntimeError("engine failed")
        return original_server_args_builder(model_path, context_length, **overrides)

    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", capture_server_args)
    if fail_build:
        with pytest.raises(RuntimeError, match="engine failed"):
            create_sglang_arkasr_executor("target", server_args_overrides=overrides)
    else:
        scheduler = create_sglang_arkasr_executor(
            "target", server_args_overrides=overrides
        )
        assert scheduler.enable_async_decode is False
        assert stub.infra_kwargs_seen["enable_async_decode"] is False
        assert stub.infra_kwargs_seen["supports_speculative_decoding"] is True
        assert (
            stub.infra_kwargs_seen["speculative_worker_class"]
            is ReducedVocabularyDFlashWorker
        )
    assert len(draft_directories) == 1
    assert not draft_directories[0].exists()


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
            "needs a CUDA GPU or Intel XPU",
        ),
    ],
)
def test_arkasr_rejects_unsupported_speculative_settings(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    is_cuda: bool,
    message: str,
) -> None:
    stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: False)
    with pytest.raises(ValueError, match=message):
        create_sglang_arkasr_executor("target", server_args_overrides=overrides)


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, True),
        (None, True, False),
        (True, True, True),
        (False, True, False),
        (False, False, False),
    ],
)
def test_arkasr_speculative_overlap_is_an_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """Ordinary decode defaults to async; under a draft async decode means speculative overlap, so it runs only when the operator asks for it."""
    stub = stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    write_ark_dflash_checkpoint(tmp_path)
    overrides = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    scheduler = create_sglang_arkasr_executor(
        "target", enable_async_decode=requested, server_args_overrides=overrides
    )

    assert scheduler.enable_async_decode is expected
    # note (wilsonzheng0327): SGLang builds the draft worker for one loop or the other, so the infrastructure must hear the same choice as the scheduler.
    if with_draft:
        assert stub.infra_kwargs_seen["enable_async_decode"] is expected
        assert stub.build_kwargs["disable_overlap_schedule"] is not expected
    else:
        assert "enable_async_decode" not in stub.infra_kwargs_seen


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, False),
        (None, True, True),
        (False, True, False),
        (True, False, True),
    ],
)
def test_arkasr_early_request_builds_default_on_only_with_the_draft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a build starts on arrival only under the draft; an explicit setting reaches the scheduler unchanged."""
    stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    write_ark_dflash_checkpoint(tmp_path)
    overrides = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    scheduler = create_sglang_arkasr_executor(
        "target", early_request_builds=requested, server_args_overrides=overrides
    )

    assert scheduler.early_request_builds is expected


@pytest.mark.parametrize(
    (
        "with_draft",
        "enable_async_decode",
        "requested_wait_ms",
        "requested_workers",
        "decodes_draft_synchronously",
        "expected_wait_ms",
        "expected_workers",
        "expected_coalesce_requests",
    ),
    [
        (False, None, None, None, False, 32.0, 2, 16),
        (True, None, None, None, False, 32.0, 4, 0),
        (True, True, None, None, False, 32.0, 2, 16),
        (True, True, None, None, True, 32.0, 4, 0),
        (False, None, 24.0, 3, False, 24.0, 3, 16),
        (True, None, 24.0, 2, False, 24.0, 2, 16),
    ],
)
def test_arkasr_admission_defaults_reach_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_draft: bool,
    enable_async_decode: bool | None,
    requested_wait_ms: float | None,
    requested_workers: int | None,
    decodes_draft_synchronously: bool,
    expected_wait_ms: float,
    expected_workers: int,
    expected_coalesce_requests: int,
) -> None:
    """Resolve admission defaults after selecting the draft and the platform's decode mode; preserve explicit settings and ordinary decode defaults."""
    stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        platforms.current_platform,
        "decodes_draft_synchronously",
        lambda: decodes_draft_synchronously,
    )
    write_ark_dflash_checkpoint(tmp_path)
    overrides = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )
    config = ArkasrPipelineConfig(model_path="target")
    factory = config.stages[0].factory
    if requested_wait_ms is not None:
        factory.prefill_coalesce_wait_ms = requested_wait_ms
    else:
        pass
    if requested_workers is not None:
        factory.request_build_max_workers = requested_workers
    else:
        pass
    factory.enable_async_decode = enable_async_decode
    factory.enable_encoder_cuda_graph = False

    scheduler = create_sglang_arkasr_executor(
        config.model_path,
        **factory.model_dump(exclude_none=True),
        server_args_overrides=overrides,
    )

    assert scheduler.prefill_coalesce_wait_ms == expected_wait_ms
    assert scheduler.request_build_max_workers == expected_workers
    assert scheduler.prefill_coalesce_requests == expected_coalesce_requests


def arkasr_engine_builder() -> arkasr_builder.ArkasrEngineBuilder:
    builder = arkasr_builder.ArkasrEngineBuilder(
        max_running_requests=32,
        encoder_max_batch_size=8,
        max_new_tokens=256,
        enable_async_decode=None,
        async_decode_min_batch_size=1,
        mem_fraction_static=None,
        mm_embedding_cache_size_bytes=0,
        enable_torch_compile=False,
        mm_attention_backend=None,
        request_build_max_workers=2,
        request_build_max_pending=16,
        prefill_coalesce_requests=16,
        prefill_coalesce_wait_ms=32.0,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
    )
    builder.tokenizer = MarkerTokenizer()
    return builder


def test_arkasr_runner_masks_the_markers_on_decode_and_verify_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft's verify that skipped the mask would let a marker into the transcript."""
    monkeypatch.setattr(
        arkasr_builder.ModelRunner, "__init__", lambda self, *args: None
    )
    runner = arkasr_engine_builder().make_model_runner(
        SimpleNamespace(device="cpu"), object()
    )
    assert runner.supports_speculative_async_decode is True
    assert runner.speculative_verify_takes_logits_hooks is True

    logits = torch.arange(32.0).view(4, 8)
    expected = logits.clone()
    expected[:, [1, 3, 6]] = -torch.inf
    decode = SimpleNamespace(next_token_logits=logits.clone())
    verify = SimpleNamespace(next_token_logits=logits.clone())
    runner.process_sampling_logits(decode, [object()] * 4)
    runner.apply_speculative_verify_logits(verify, object(), [object()] * 2, 2)

    assert torch.equal(decode.next_token_logits, expected)
    assert torch.equal(verify.next_token_logits, expected)


def test_arkasr_dflash_worker_reaches_the_decoder() -> None:
    model = ArkasrForConditionalGeneration.__new__(ArkasrForConditionalGeneration)
    nn.Module.__init__(model)
    embedding = nn.Embedding(8, 4)
    head = nn.Linear(4, 8, bias=False)
    model.language_model = Qwen2ForCausalLM.__new__(Qwen2ForCausalLM)
    nn.Module.__init__(model.language_model)
    model.language_model.lm_head = head
    model.language_model.model = SimpleNamespace(embed_tokens=embedding)
    model.language_model.pp_group = SimpleNamespace(is_last_rank=True)
    model.set_dflash_layers_to_capture([1, 17, 32])
    assert model.get_input_embeddings() is embedding
    assert model.lm_head is head
    assert model.language_model.capture_aux_hidden_states is True
    assert model.language_model.model.layers_to_capture == [2, 18, 33]


def test_arkasr_prefill_graph_uses_resolved_auto_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
        resolved_chunked_prefill_size=2048,
    )

    scheduler = create_sglang_arkasr_executor(
        "AutoArk-AI/ARK-ASR-3B",
        server_args_overrides={"chunked_prefill_size": None},
    )

    prefill = scheduler.server_args.cuda_graph_config.prefill
    assert stub.build_kwargs["chunked_prefill_size"] is None
    assert "cuda_graph_bs_prefill" not in stub.build_kwargs
    assert "cuda_graph_max_bs_prefill" not in stub.build_kwargs
    assert list(prefill.bs) == sglang_prefill_ladder(2048)
    assert prefill.max_bs == 2048
    assert (
        "prefill",
        "bs",
    ) not in scheduler.server_args._cuda_graph_config_locked  # noqa: leading-underscore  # upstream name
    assert stub.infra_kwargs_seen["enable_prefill_input_embeds"] is True


@pytest.mark.parametrize("want_cuda_graph", [True, False])
def test_arkasr_factory_triggers_deferred_cuda_graph_capture(
    monkeypatch: pytest.MonkeyPatch, want_cuda_graph: bool
) -> None:
    """The factory defers capture, then calls bootstrap.init_sglang_cuda_graphs
    exactly when the deferred-capture probe asked for graphs."""
    stub = stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=want_cuda_graph,
        encoder_service=SimpleNamespace(close=lambda: None),
    )

    scheduler = create_sglang_arkasr_executor(
        "AutoArk-AI/ARK-ASR-3B",
        mm_attention_backend="triton_attn",
        enable_async_decode=False,
        async_decode_min_batch_size=4,
        prefill_coalesce_requests=8,
        prefill_coalesce_wait_ms=24.0,
        stream_emit_interval_s=0.125,
    )

    assert stub.graph_init_workers == ([stub.model_worker] if want_cuda_graph else [])
    # note (jiannan-17): the scheduler fake records its kwargs, proving the
    # builder forwards the stage knobs instead of dropping them.
    assert scheduler.request_build_max_workers == 2
    assert scheduler.request_build_max_pending == 16
    assert scheduler.enable_async_decode is False
    assert scheduler.async_decode_min_batch_size == 4
    assert scheduler.prefill_coalesce_requests == 8
    assert scheduler.prefill_coalesce_wait_ms == 24.0
    assert scheduler.prefill_coalesce_when_idle is True
    assert scheduler.prefill_coalesce_requires_pending_builds is True
    assert stub.stream_builder_calls == [
        {
            "tokenizer": stub.adapter_kwargs["tokenizer"],
            "min_emit_interval_s": 0.125,
        }
    ]
    assert scheduler.stream_output_builder is stub.stream_output_builder
    assert stub.adapter_kwargs["merge_factor"] == 7
    assert stub.adapter_kwargs["audio_token_id"] == 4242
    assert stub.adapter_kwargs["max_new_tokens"] == 256
    # note (jiannan-17): context_length and model_arch_override moved from
    # stages.py into the builder. Keep both pinned so a missing value fails
    # here instead of at serve time.
    assert scheduler.server_args.context_length == 2000 // 2 + 256 + 8
    assert (
        stub.infra_kwargs_seen["model_arch_override"]
        == "ArkasrForConditionalGeneration"
    )
    assert stub.encoder_batch_sizes == [8]
    assert stub.encoder_service_kwargs["max_queue_size"] == 32


def test_arkasr_pre_lm_encoder_reaches_request_builder_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The encoder service is handed to the request builder (so encoding runs
    before LM admission) and its close() is registered as the scheduler's
    shutdown callback (so the worker thread cannot outlive the stage)."""
    encoder_service = SimpleNamespace(close=lambda: None)
    stub = stub_arkasr_engine_build(
        monkeypatch, want_cuda_graph=False, encoder_service=encoder_service
    )

    scheduler = create_sglang_arkasr_executor("AutoArk-AI/ARK-ASR-3B")

    assert stub.adapter_kwargs["audio_encoder_service"] is encoder_service
    assert scheduler.shutdown_callback == encoder_service.close
    assert scheduler.stream_output_builder is stub.stream_output_builder
    assert stub.stream_builder_calls == [
        {
            "tokenizer": stub.adapter_kwargs["tokenizer"],
            "min_emit_interval_s": 0.05,
        }
    ]
    # Note (Akazaakane): The model-internal bound still applies behind the
    # pre-LM service because the two batch limits are independent.
    assert stub.encoder_batch_sizes == [8]


def test_arkasr_pre_lm_encoder_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the service off, the request builder falls back to encoding inside
    the LM forward and no shutdown callback is registered."""
    stub = stub_arkasr_engine_build(
        monkeypatch,
        want_cuda_graph=False,
        encoder_service=SimpleNamespace(close=lambda: None),
    )

    scheduler = create_sglang_arkasr_executor(
        "AutoArk-AI/ARK-ASR-3B", enable_pre_lm_encoder=False
    )

    assert stub.adapter_kwargs["audio_encoder_service"] is None
    assert not hasattr(scheduler, "shutdown_callback")
    assert stub.encoder_batch_sizes == [8]


def test_arkasr_audio_token_count():
    # matches checkpoint processor: (mel+1)//2 // merge_factor(4)
    assert arkasr_num_audio_tokens(400) == 50  # (401//2)=200 -> 50
    assert arkasr_num_audio_tokens(3000) == 375  # (3001//2)=1500 -> 375
    assert arkasr_num_audio_tokens(1) == 1  # floor at 1
    # list form
    assert arkasr_audio_token_lengths([400, 8]) == [50, 1]


def test_arkasr_import_does_not_register_auto_config():
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    assert (
        "arkasr" not in CONFIG_MAPPING._extra_content
    )  # noqa: leading-underscore  # upstream name


def tiny_ark_audio_mm_model() -> ArkasrForConditionalGeneration:
    """Encoder-only ARK model used to test get_audio_feature without an LLM."""
    model = ArkasrForConditionalGeneration.__new__(ArkasrForConditionalGeneration)
    nn.Module.__init__(model)
    model.audio_encoder = ArkAudioMLPAdapter(tiny_config()).eval()
    model.encoder_max_batch_size = model.DEFAULT_ENCODER_MAX_BATCH_SIZE
    model.encoder_cuda_graph_runner = None
    return model


def ark_audio_item(
    feature: torch.Tensor, valid_frames: int, *, hash_id: int
) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.AUDIO,
        hash=hash_id,
        feature=feature,
        model_specific_data={
            "feature_attention_mask": torch.cat(
                [
                    torch.ones((1, valid_frames), dtype=torch.long),
                    torch.zeros(
                        (1, feature.shape[-1] - valid_frames), dtype=torch.long
                    ),
                ],
                dim=1,
            )
        },
    )


def test_ark_get_audio_feature_batched_matches_serial_and_uses_one_encoder_call():
    torch.manual_seed(2)
    model = tiny_ark_audio_mm_model()
    lengths = [9, 18, 25]
    items = [
        ark_audio_item(torch.randn(1, 8, length), length, hash_id=index + 1)
        for index, length in enumerate(lengths)
    ]
    calls = []

    def record_call(_module, args, kwargs):
        calls.append((args[0].shape, kwargs.get("attention_mask")))

    handle = model.audio_encoder.register_forward_pre_hook(
        record_call, with_kwargs=True
    )
    try:
        with torch.no_grad():
            batched = model.get_audio_feature(items)
    finally:
        handle.remove()
    with torch.no_grad():
        serial = torch.cat([model.get_audio_feature([item]) for item in items], dim=0)

    assert len(calls) == 1
    assert calls[0][0] == (len(items), 8, max(lengths))
    assert calls[0][1] is not None
    assert calls[0][1].shape == (len(items), max(lengths))
    assert batched.shape == (
        sum(arkasr_num_audio_tokens(length) for length in lengths),
        48,
    )
    assert torch.allclose(batched, serial, atol=1e-5, rtol=1e-5)


def test_ark_get_audio_feature_does_not_build_an_autograd_graph():
    model = tiny_ark_audio_mm_model()
    item = ark_audio_item(torch.randn(1, 8, 18), 18, hash_id=99)

    output = model.get_audio_feature([item])

    assert output.grad_fn is None
    assert not output.requires_grad


def test_ark_get_audio_feature_splits_large_batches_in_order():
    torch.manual_seed(4)
    model = tiny_ark_audio_mm_model()
    model.set_encoder_max_batch_size(2)
    lengths = [9, 18, 25, 12, 20]
    items = [
        ark_audio_item(torch.randn(1, 8, length), length, hash_id=200 + index)
        for index, length in enumerate(lengths)
    ]
    calls = []

    def record_call(_module, args, kwargs):
        calls.append((args[0].shape, kwargs.get("attention_mask")))

    handle = model.audio_encoder.register_forward_pre_hook(
        record_call, with_kwargs=True
    )
    try:
        with torch.no_grad():
            batched = model.get_audio_feature(items)
            serial = torch.cat(
                [model.get_audio_feature([item]) for item in items], dim=0
            )
    finally:
        handle.remove()

    assert [shape[0][0] for shape in calls[:3]] == [2, 2, 1]
    assert torch.allclose(batched, serial, atol=1e-5, rtol=1e-5)


def test_ark_get_audio_feature_masks_pre_padded_garbage():
    torch.manual_seed(3)
    model = tiny_ark_audio_mm_model()
    lengths = [9, 25]
    t_max = max(lengths)
    items = []
    for index, length in enumerate(lengths):
        feature = torch.zeros(1, 8, t_max)
        feature[:, :, :length] = torch.randn(1, 8, length)
        if length < t_max:
            feature[:, :, length:] = 50.0
        items.append(ark_audio_item(feature, length, hash_id=100 + index))

    with torch.no_grad():
        batched = model.get_audio_feature(items)
        serial = torch.cat([model.get_audio_feature([item]) for item in items], dim=0)

    assert batched.shape == serial.shape
    assert torch.allclose(batched, serial, atol=1e-5, rtol=1e-5)


def test_ark_suppressed_token_ids():
    """The generation-suppression set must cover every <...> added/special
    token except EOS (mirrors the checkpoint's bad_words_ids), so markers like
    <|audio|> / <tool_call> cannot leak into transcripts."""

    class FakeTok:
        eos_token_id = 100
        all_special_ids = [100, 101, 102]

        def get_added_vocab(self):
            return {
                "<|im_start|>": 101,
                "<|audio|>": 103,
                "<tool_call>": 104,
                "hello": 105,  # normal token: must NOT be suppressed
                "</tool_call>": 106,
            }

    ids = build_suppressed_token_ids(FakeTok())
    assert 100 not in ids  # EOS kept
    assert 101 in ids and 102 in ids  # special ids
    assert 103 in ids and 104 in ids and 106 in ids  # <...> added tokens
    assert 105 not in ids  # normal token untouched
    assert ids == sorted(ids)  # deterministic order


def test_ark_adapters_keep_sampling_seed_and_spec_tokens_details() -> None:
    """ARK-ASR discarded the seed before the target sampled its first token."""

    class FakeTokenizer:
        eos_token_id = 100
        vocab_size = 200
        all_special_ids = [100]

        def get_added_vocab(self) -> dict[str, int]:
            return {"<|audio|>": 2}

        def __call__(self, text: str, *, add_special_tokens: bool) -> SimpleNamespace:
            return SimpleNamespace(input_ids=[2] * text.count("<|audio|>"))

        def decode(self, token_ids: list[int], **options: bool) -> str:
            return " ".join(str(token) for token in token_ids)

    audio = encode_wav(np.zeros(1600, np.float32), sample_rate=16000)
    build, result_adapter = request_builders.make_arkasr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=8,
        feature_extractor=WhisperFeatureExtractor(),
        audio_token_id=2,
    )
    data = build(
        make_stage_payload(
            inputs={"audio_bytes": audio}, params={"temperature": 0.8, "seed": 0}
        )
    )
    assert data.req.sampling_params.sampling_seed == 0
    alias_data = build(
        make_stage_payload(
            inputs={"audio_bytes": audio},
            params={"temperature": 0.8, "sampling_seed": 17},
        )
    )
    assert alias_data.req.sampling_params.sampling_seed == 17
    assert data.req.sampling_params.logit_bias == {"2": -100.0}

    data.output_ids = [7, 2, 8]
    data.spec_tokens_details = {
        "spec_accept_rate": 0.5,
        "spec_accept_length": 2.0,
        "spec_num_correct_drafts": 1,
        "spec_num_proposed_drafts": 2,
        "spec_verify_ct": 1,
        "spec_correct_drafts_histogram": [0, 1],
    }

    result = result_adapter(data)

    assert result.data["text"] == "7 8"
    assert result.data["spec_tokens_details"] == data.spec_tokens_details


def test_ark_encoder_layer_fp16_clamp():
    """The encoder layer must clamp the final residual under fp16 so large
    activations stay finite (mirrors the checkpoint's modeling_audio.py). This
    guards the exposed dtype="float16" path; the bf16 path must be a no-op.
    """
    from sglang_omni.models.arkasr.audio_tower import WhisperSpecialEncoderLayer

    cfg = tiny_config().whisper_config
    cfg._attn_implementation = "sdpa"  # noqa: leading-underscore  # production name

    # fp16: drive fc2 output large enough to exceed fp16 max (~65504) so an
    # unclamped residual would overflow to +/-inf. Clamp must keep it finite.
    torch.manual_seed(0)
    layer = WhisperSpecialEncoderLayer(cfg).eval().half()
    with torch.no_grad():
        layer.fc2.weight.fill_(50.0)
        layer.fc2.bias.fill_(65000.0)
        x = torch.full((1, 6, cfg.d_model), 300.0, dtype=torch.float16)
        out_fp16 = layer(x)[0]
    assert out_fp16.dtype == torch.float16
    assert torch.isfinite(out_fp16).all()  # clamp prevented inf/NaN
    # clamp keeps values strictly under the fp16 ceiling (target is max-1000;
    # fp16 rounding lands a few ulps above the exact target, still < max).
    fp16_max = torch.finfo(torch.float16).max
    assert out_fp16.abs().max().item() < fp16_max
    clamp_value = fp16_max - 1000

    # bf16: same weights do not overflow (fp32-range exponent) and the clamp
    # branch never fires, so the bf16 path is unchanged.
    torch.manual_seed(0)
    layer_bf16 = WhisperSpecialEncoderLayer(cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        layer_bf16.fc2.weight.fill_(50.0)
        layer_bf16.fc2.bias.fill_(65000.0)
        xb = torch.full((1, 6, cfg.d_model), 300.0, dtype=torch.bfloat16)
        out_bf16 = layer_bf16(xb)[0]
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    # bf16 values exceed the fp16 clamp ceiling -> proves no clamp was applied.
    assert out_bf16.abs().max().item() > clamp_value


def test_arkasr_applies_platform_attention_defaults_on_consumer_rdna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ArkASR delegates consumer RDNA attention defaults to the shared platform hook while preserving explicit overrides and CPU stages."""
    monkeypatch.setattr(platforms, "current_platform", ROCMOmniPlatform())
    monkeypatch.setattr(
        arkasr_builder, "get_visible_gpu_sm_version", lambda gpu_id: None
    )
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1201")
    builder = arkasr_builder.ArkasrEngineBuilder(
        max_running_requests=32,
        encoder_max_batch_size=8,
        max_new_tokens=256,
        enable_async_decode=True,
        async_decode_min_batch_size=2,
        mem_fraction_static=None,
        mm_embedding_cache_size_bytes=0,
        enable_torch_compile=False,
        mm_attention_backend=None,
        request_build_max_workers=8,
        request_build_max_pending=32,
        prefill_coalesce_requests=16,
        prefill_coalesce_wait_ms=32.0,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
    )
    builder.gpu_id = 1

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={
            "attention_backend": "aiter",
            "mm_attention_backend": "aiter_attn",
            "enable_lean_attention": True,
        },
    )

    assert overrides["attention_backend"] == "triton"
    assert overrides["mm_attention_backend"] == "triton_attn"
    assert overrides["enable_lean_attention"] is False
    assert explicit_overrides["attention_backend"] == "aiter"
    assert explicit_overrides["mm_attention_backend"] == "aiter_attn"
    assert explicit_overrides["enable_lean_attention"] is True
    assert queried_gpu_ids == [1, 1]

    builder.device = "cpu"
    cpu_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    assert cpu_overrides.get("attention_backend") is None
    assert cpu_overrides.get("mm_attention_backend") is None
    assert cpu_overrides.get("enable_lean_attention") is None
    assert queried_gpu_ids == [1, 1]
