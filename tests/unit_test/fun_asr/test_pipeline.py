# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import huggingface_hub
import pytest
import torch
from sglang.srt.mem_cache import allocation_sizing
from sglang.srt.speculative import dflash_utils

import sglang_omni.models.fun_asr.engine_builder as fun_asr_builder
import sglang_omni.models.fun_asr.sglang_model as fun_asr_model
import sglang_omni.models.fun_asr.stages as fun_asr_stages
import sglang_omni.platforms as platforms
import sglang_omni.scheduling.bootstrap as bootstrap
import sglang_omni.scheduling.engine_factory as engine_factory
import sglang_omni.scheduling.omni_scheduler as omni_scheduler
import sglang_omni.scheduling.sglang_backend as sglang_backend
from sglang_omni.models.fun_asr import request_builders
from sglang_omni.models.fun_asr.config import FunASRPipelineConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.speculative.dflash_draft import (
    DRAFT_ARCHITECTURE,
    ReducedVocabularyDFlashWorker,
)


def test_fun_asr_config_uses_batched_stage_with_64_running_requests() -> None:
    config = FunASRPipelineConfig(model_path="FunAudioLLM/Fun-ASR-Nano-2512-hf")

    assert config.entry_stage == "asr"
    assert [stage.name for stage in config.stages] == ["asr"]
    assert config.terminal_stages == ["asr"]
    assert config.gpu_placement == {"asr": 0}
    assert config.stages[0].factory_path.endswith("create_sglang_fun_asr_executor")
    # Constructor defaults live on the factory signature (pinned below); the
    # config declares no overrides of its own.
    assert config.stages[0].factory.model_dump(exclude_none=True) == {}
    assert not config.stages[0].factory.model_extra
    assert type(config).stage_config_cls("asr").engine_stage
    assert config.stage_factory_kwargs("asr") == {"enable_encoder_cuda_graph": True}
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("FunAsrNanoForConditionalGeneration")
        is FunASRPipelineConfig
    )


@pytest.mark.parametrize(
    ("batch_size", "wait_ms", "match"),
    [
        (0, 4, "pre_lm_max_batch_size"),
        (8, -1, "pre_lm_max_batch_wait_ms"),
    ],
)
def test_fun_asr_stage_rejects_invalid_pre_lm_batch_knobs(
    batch_size: int, wait_ms: int, match: str
) -> None:
    # Validation runs before any model/tokenizer load.
    with pytest.raises(ValueError, match=match):
        fun_asr_stages.create_sglang_fun_asr_executor(
            "dummy",
            pre_lm_max_batch_size=batch_size,
            pre_lm_max_batch_wait_ms=wait_ms,
        )


def test_fun_asr_threads_generation_batch_and_request_build_policy(
    monkeypatch,
) -> None:
    from sglang_omni.scheduling.generation_batch_policy import (
        build_default_prefill_cuda_graph_bs,
    )

    build_kwargs: dict[str, object] = {}
    infra_kwargs: list[dict[str, object]] = []
    validations: list[dict[str, object]] = []
    stream_builder_calls: list[dict[str, object]] = []
    stream_output_builder = object()

    # Exercise the existing CUDA policy regardless of the host platform.
    monkeypatch.setattr(
        "sglang_omni.utils.device.resolve_device_spec", lambda *args: "cuda:0"
    )

    def tokenizer(text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[0] * len(text))

    adapter_kwargs: dict[str, object] = {}

    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )

    monkeypatch.setattr(
        fun_asr_builder.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        fun_asr_builder.FunAsrNanoFeatureExtractor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(nb_max_frames=500),
    )
    monkeypatch.setattr(
        fun_asr_builder,
        "get_visible_gpu_sm_version",
        lambda gpu_id: None,
    )
    monkeypatch.setattr(fun_asr_builder, "init_mm_embedding_cache", lambda size: None)
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_scheduler_adapters",
        lambda **kwargs: (adapter_kwargs.update(kwargs) or object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_stream_output_builder",
        lambda **kwargs: stream_builder_calls.append(kwargs) or stream_output_builder,
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        SimpleNamespace,
    )
    encoder_services = []

    class EncoderService:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    monkeypatch.setattr(
        fun_asr_builder,
        "build_cache_namespace",
        lambda *args, **kwargs: "test-namespace",
    )

    def make_encoder_service(*args, **kwargs):
        service = EncoderService()
        encoder_services.append(service)
        return service

    monkeypatch.setattr(
        fun_asr_builder,
        "FunASRPreLMEncoderService",
        make_encoder_service,
    )

    def fake_server_args_builder(model_path, context_length, **overrides):
        expected_audio_tokens = 63  # ceil(500 / 8)
        assert (
            context_length
            == expected_audio_tokens
            + 200
            + request_builders.fun_asr_prompt_overhead_tokens(tokenizer)
        )
        build_kwargs.clear()
        build_kwargs.update(overrides)
        prefill_bs = overrides.get("cuda_graph_bs_prefill")
        server_args = SimpleNamespace(**overrides)
        server_args.mm_attention_backend = None
        server_args.cuda_graph_config = SimpleNamespace(
            prefill=SimpleNamespace(
                backend=overrides.get("cuda_graph_backend_prefill", "disabled"),
                bs=prefill_bs,
                max_bs=overrides.get("cuda_graph_max_bs_prefill"),
            )
        )
        return server_args

    model_worker = SimpleNamespace(
        gpu_id=0,
        model_runner=SimpleNamespace(model=object()),
    )
    infrastructure = (
        model_worker,
        object(),
        object(),
        object(),
        object(),
    )

    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_server_args_builder,
    )
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        lambda *args, **kwargs: (
            infra_kwargs.append(dict(kwargs)) or False,
            infrastructure,
        ),
    )
    monkeypatch.setattr(
        engine_factory,
        "validate_generation_batch_policy",
        lambda **kwargs: validations.append(kwargs),
    )

    scheduler = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", total_gpu_memory_fraction=0.85
    )
    assert infra_kwargs[-1]["total_gpu_memory_fraction"] == 0.85

    assert build_kwargs["cuda_graph_max_bs"] == 64
    assert build_kwargs["cuda_graph_bs"] == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
    ]
    assert build_kwargs["cuda_graph_backend_prefill"] == "breakable"
    assert build_kwargs["cuda_graph_bs_prefill"] == build_default_prefill_cuda_graph_bs(
        256
    )
    assert infra_kwargs[-1]["enable_prefill_input_embeds"] is True
    # note (luojiaxuan): Fun-ASR does not declare the full prefill backend, so
    # the builder must hand the validator the breakable-only set.
    assert validations == [
        {
            "model_name": "Fun-ASR",
            "server_args": scheduler.server_args,
            "allowed_prefill_backends": ("breakable",),
        }
    ]
    assert adapter_kwargs["audio_encoder_service"] is encoder_services[0]
    assert scheduler.request_build_max_workers == 8
    assert scheduler.request_build_max_pending == 32
    assert stream_builder_calls == [
        {"tokenizer": tokenizer, "min_emit_interval_s": 0.05}
    ]
    assert scheduler.stream_output_builder is stream_output_builder
    assert scheduler.enable_async_decode is True
    assert scheduler.async_decode_min_batch_size == 1
    assert scheduler.prefill_coalesce_requests == 16
    assert scheduler.prefill_coalesce_wait_ms == 24.0
    assert scheduler.prefill_coalesce_when_idle is True
    assert scheduler.prefill_coalesce_requires_pending_builds is True
    assert scheduler.prefill_coalesce_after_builds_during_decode is True
    scheduler.shutdown_callback()
    assert encoder_services[0].close_calls == 1

    scheduler_without_service = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", enable_pre_lm_encoder=False
    )
    assert scheduler_without_service.shutdown_callback is None

    scheduler_graph_disabled = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", server_args_overrides={"disable_cuda_graph": True}
    )
    assert build_kwargs["cuda_graph_backend_prefill"] == "disabled"
    assert "cuda_graph_bs_prefill" not in build_kwargs
    assert "enable_prefill_input_embeds" not in infra_kwargs[-1]
    scheduler_graph_disabled.shutdown_callback()

    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("factory failed")),
    )

    with pytest.raises(RuntimeError, match="factory failed"):
        fun_asr_stages.create_sglang_fun_asr_executor("dummy")

    assert encoder_services[2].close_calls == 1


def apple_builder(monkeypatch):
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_mps", lambda: True)
    captured = []
    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder,
        "build",
        lambda self, *args, **kwargs: captured.append(self),
    )
    fun_asr_stages.create_sglang_fun_asr_executor("dummy")
    builder = captured[0]
    builder.device = "mps"
    builder.context_length = 300
    return builder


def test_apple_profile_skips_cuda_resources_and_uses_greedy_requests(monkeypatch):
    builder = apple_builder(monkeypatch)
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["max_running_requests"] == 1
    assert defaults["disable_cuda_graph"]
    assert defaults["disable_radix_cache"]
    assert defaults["chunked_prefill_size"] == -1
    overrides = {"enable_torch_compile": True}
    builder.adjust_overrides(overrides)
    assert overrides["enable_torch_compile"] is False
    builder.enable_encoder_cuda_graph = True
    builder.enable_encoder_torch_compile = True
    # Dummy models cannot compile or run an encoder; the Apple path should not try.
    builder.setup_model_resources(
        object(), object(), generation_cuda_graph_enabled=False
    )
    builder.setup_runtime_resources(object(), object())
    assert builder.audio_encoder_service is None
    options = builder.extra_scheduler_kwargs()
    assert options["enable_async_decode"] is False
    assert options["prefill_coalesce_requests"] == 0
    assert options["request_build_max_workers"] == 1
    monkeypatch.setattr(
        request_builders, "make_fun_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    assert builder.make_adapters(object())["greedy_only"]


@pytest.mark.parametrize(
    "override,match",
    [
        ({"max_running_requests": 2}, "max_running_requests=1"),
        ({"disable_radix_cache": False}, "disabled radix cache"),
        ({"chunked_prefill_size": 128}, "chunked prefill"),
        ({"quantization": "fp8"}, "unquantized"),
    ],
)
def test_apple_rejects_unsupported_runtime_options(monkeypatch, override, match):
    builder = apple_builder(monkeypatch)
    args = {
        **builder.generation_defaults(dtype="bfloat16"),
        "quantization": None,
        **override,
    }
    with pytest.raises(ValueError, match=match):
        builder.validate_before_infrastructure(SimpleNamespace(**args))


def capture_builder(monkeypatch, **stage_kwargs) -> fun_asr_builder.FunASREngineBuilder:
    captured = []
    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder,
        "build",
        lambda self, *args, **kwargs: captured.append(self),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    fun_asr_stages.create_sglang_fun_asr_executor("dummy", **stage_kwargs)
    return captured[0]


def write_speculators_config(directory: Path, **draft_overrides: str | int) -> None:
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
                **draft_overrides,
            }
        )
    )


@pytest.mark.parametrize("pd_role", [None, "prefill"])
def test_fun_asr_resolves_pinned_checkpoints_for_each_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pd_role: Literal["prefill", "decode"] | None,
) -> None:
    snapshot = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    builder = capture_builder(monkeypatch, pd_role=pd_role)
    assert builder.resolve_checkpoint("org/model") == "org/model"
    assert builder.resolve_checkpoint("org/model@" + "a" * 40) == str(tmp_path)
    snapshot.assert_called_once_with("org/model", revision="a" * 40)


@pytest.mark.parametrize(
    ("draft_kind", "error"),
    [
        ("selector", "without a candidate selector"),
        ("window", "shared draft request table"),
    ],
)
def test_fun_asr_pd_rejects_incompatible_drafts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, draft_kind: str, error: str
) -> None:
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    overrides: dict[str, object] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
    }
    if draft_kind == "selector":
        write_speculators_config(
            tmp_path,
            speculators_model_type="dflash2",
            conv_kernel_size=3,
            conv_group_size=1,
            selector_rank=16,
            selector_top_k=32,
        )
    else:
        write_speculators_config(tmp_path)
        overrides["speculative_draft_window_size"] = 32
    builder = capture_builder(monkeypatch, pd_role="prefill")

    try:
        with pytest.raises(ValueError, match=error):
            builder.adjust_overrides(overrides)
    finally:
        if builder.draft_checkpoint is not None:
            builder.draft_checkpoint.cleanup()
        else:
            pass


@pytest.mark.parametrize("pd_role", [None, "prefill"])
@pytest.mark.parametrize("sampling_available", [False, True])
def test_fun_asr_dflash_uses_verifier_capability_and_pd_schedule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pd_role: Literal["prefill", "decode"] | None,
    sampling_available: bool,
) -> None:
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dflash_utils, "is_dflash_sampling_verify_available", lambda: sampling_available
    )
    monkeypatch.setattr(
        request_builders, "make_fun_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch, pd_role=pd_role)
    overrides: dict[str, object] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        "disable_overlap_schedule": False,
        "enable_mixed_chunk": True,
    }

    try:
        builder.adjust_overrides(overrides)
        assert builder.make_adapters(object())["greedy_only"] is not sampling_available
        assert overrides["disable_overlap_schedule"] is (pd_role is not None)
        assert overrides["enable_mixed_chunk"] is (pd_role is None)
        assert builder.speculative_worker_class is ReducedVocabularyDFlashWorker
    finally:
        if builder.draft_checkpoint is not None:
            builder.draft_checkpoint.cleanup()
        else:
            pass


def test_a_full_length_request_fits_the_engine_context_under_a_draft(
    monkeypatch, tmp_path: Path
) -> None:
    """A 30 s clip at the full budget was refused under a draft, while requests keep the
    limit they have without one."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.context_length = 286
    overrides: dict[str, object] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        "speculative_draft_model_revision": "pinned",
    }

    builder.adjust_overrides(overrides)

    draft_dir = Path(str(overrides["speculative_draft_model_path"]))
    draft_config = json.loads((draft_dir / "config.json").read_text())
    assert draft_config["architectures"] == [DRAFT_ARCHITECTURE]
    assert overrides["speculative_draft_model_revision"] is None
    monkeypatch.setattr(omni_scheduler, "get_alloc_reserve_per_decode", lambda: 16)
    # The scheduler sets max_req_len to one token below the model context.
    scheduler = SimpleNamespace(
        draft_worker=object(),
        enable_plain_fallback=False,
        max_req_len=builder.context_length - 1,
    )
    full_length_request = SimpleNamespace(
        origin_input_ids=[0] * 86, sampling_params=SimpleNamespace(max_new_tokens=200)
    )
    assert (
        omni_scheduler.OmniScheduler.request_kv_capacity_error(
            scheduler, full_length_request
        )
        is None
    )
    assert builder.infra_kwargs() == {
        "supports_speculative_decoding": True,
        "speculative_worker_class": ReducedVocabularyDFlashWorker,
    }
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is False
    monkeypatch.setattr(
        request_builders, "make_fun_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    assert builder.make_adapters(object())["context_length"] == 286
    builder.draft_checkpoint.cleanup()


def test_the_context_reserve_must_match_the_scheduler(
    monkeypatch, tmp_path: Path
) -> None:
    """The reserve is sized before the server args resolve; a mismatch with what the
    scheduler later reserves would refuse full-length requests at runtime instead."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.adjust_overrides(
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
    )
    builder.draft_checkpoint.cleanup()

    monkeypatch.setattr(fun_asr_builder, "get_alloc_reserve_per_decode", lambda: 16)
    builder.validate_after_model_setup(object(), object())
    monkeypatch.setattr(fun_asr_builder, "get_alloc_reserve_per_decode", lambda: 24)
    with pytest.raises(RuntimeError, match="16-token speculative reserve"):
        builder.validate_after_model_setup(object(), object())


@pytest.mark.parametrize(
    ("width_overrides", "draft_width"),
    [
        ({}, 8),
        ({"speculative_num_draft_tokens": 4}, 4),
        ({"speculative_dflash_block_size": 4}, 4),
        ({"speculative_dflash_block_size": 4, "speculative_num_draft_tokens": 4}, 4),
    ],
)
def test_the_context_reserve_follows_the_served_draft_width(
    monkeypatch,
    tmp_path: Path,
    width_overrides: dict[str, int],
    draft_width: int,
) -> None:
    """A width below the block-8 draft's refused to start the server: the context was
    padded for 8 tokens while SGLang reserves for the width it serves."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.context_length = 286
    builder.adjust_overrides(
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            **width_overrides,
        }
    )
    builder.draft_checkpoint.cleanup()
    # note (wilsonzheng0327): the speculative settings SGLang resolves for this width, read by its real reserve function.
    spec = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=draft_width,
    )
    monkeypatch.setattr(allocation_sizing, "get_spec", lambda: spec)
    monkeypatch.setattr(
        allocation_sizing, "max_speculative_num_draft_tokens", lambda: draft_width
    )
    monkeypatch.setattr(
        allocation_sizing, "get_schedule", lambda: SimpleNamespace(page_size=1)
    )
    monkeypatch.setattr(
        allocation_sizing, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1)
    )

    builder.validate_after_model_setup(object(), object())

    assert builder.context_length == 286 + 2 * draft_width + 1


@pytest.mark.parametrize("with_draft", [False, True])
def test_torch_compile_is_turned_off_only_under_the_draft(
    monkeypatch, tmp_path: Path, with_draft: bool
) -> None:
    """On SGLang 0.5.23 compile made the draft half as fast as no draft at concurrency 1, while without a draft it still speeds up concurrency 1."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    overrides: dict[str, object] = {"enable_torch_compile": True}
    if with_draft:
        overrides["speculative_algorithm"] = "DFLASH"
        overrides["speculative_draft_model_path"] = str(tmp_path)
    else:
        pass
    builder = capture_builder(monkeypatch)

    builder.adjust_overrides(overrides)

    assert overrides["enable_torch_compile"] is not with_draft
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


def test_without_a_draft_the_context_and_async_decode_are_unchanged(
    monkeypatch,
) -> None:
    builder = capture_builder(monkeypatch)
    builder.context_length = 286

    builder.adjust_overrides({})
    builder.validate_after_model_setup(object(), object())

    assert builder.context_length == 286
    assert builder.infra_kwargs() == {}
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is True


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
    monkeypatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a build starts on arrival only under the draft; an explicit setting reaches the scheduler unchanged."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch, early_request_builds=requested)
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
    ("requested", "with_draft", "expected"),
    [
        (None, False, True),
        (None, True, False),
        (True, True, True),
        (False, False, False),
    ],
)
def test_prefill_hold_during_decode_defaults_off_with_a_draft(
    monkeypatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a prefill is held during decode only without a draft; an explicit setting reaches the scheduler unchanged."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: True)
    write_speculators_config(tmp_path)
    builder = capture_builder(
        monkeypatch, prefill_coalesce_after_builds_during_decode=requested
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


@pytest.mark.parametrize("platform", ["cuda", "xpu"])
@pytest.mark.parametrize("fails", [False, True])
def test_the_stage_releases_the_draft_copy_after_the_build(
    monkeypatch, tmp_path: Path, fails: bool, platform: str
) -> None:
    """Every start, and every failed start, would otherwise leave a copy in the temp
    directory."""
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    write_speculators_config(tmp_path)
    draft_paths: list[Path] = []

    def build_after_materializing(
        builder, model_path, *, server_args_overrides, **build_options
    ):
        del model_path, build_options
        overrides = dict(server_args_overrides)
        builder.adjust_overrides(overrides)
        draft_paths.append(Path(str(overrides["speculative_draft_model_path"])))
        assert draft_paths[0].is_dir()
        if fails:
            raise RuntimeError("engine failed")
        else:
            return "scheduler"

    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder, "build", build_after_materializing
    )
    overrides = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
    }

    if fails:
        with pytest.raises(RuntimeError, match="engine failed"):
            fun_asr_stages.create_sglang_fun_asr_executor(
                "dummy", server_args_overrides=overrides
            )
    else:
        assert (
            fun_asr_stages.create_sglang_fun_asr_executor(
                "dummy", server_args_overrides=overrides
            )
            == "scheduler"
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
    monkeypatch,
    overrides: dict[str, object],
    is_cuda: bool,
    message: str,
) -> None:
    """Each of these otherwise fails deep in startup or silently serves no draft."""
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_xpu", lambda: False)
    builder = capture_builder(monkeypatch)

    with pytest.raises(ValueError, match=message):
        builder.adjust_overrides(dict(overrides))


def test_dflash_worker_reaches_the_decoder_through_the_outer_model() -> None:
    """The worker addresses the outer model; its decoder owns the embedding, the head
    and the capture."""
    captured_layer_ids: list[list[int]] = []
    decoder_embedding = object()
    decoder_head = object()
    model = object.__new__(fun_asr_model.FunAsrNanoForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = SimpleNamespace(
        get_input_embeddings=lambda: decoder_embedding,
        lm_head=decoder_head,
        set_dflash_layers_to_capture=captured_layer_ids.append,
    )

    model.set_dflash_layers_to_capture([1, 13, 24])

    assert model.get_input_embeddings() is decoder_embedding
    assert model.lm_head is decoder_head
    assert captured_layer_ids == [[1, 13, 24]]


@pytest.mark.parametrize("platform", ["cpu", "cuda", "xpu"])
def test_verify_applies_repetition_penalty_where_the_draft_runs(
    monkeypatch, platform: str
) -> None:
    """Realtime requests set repetition_penalty once a session carries a transcript prefix, so the draft must not refuse it on CUDA or XPU."""
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    builder = capture_builder(monkeypatch)

    model_runner = builder.make_model_runner(
        SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=object())),
        SimpleNamespace(),
    )

    assert model_runner.speculative_repetition_penalty_owner == (
        "verify_logits" if platform in ("cuda", "xpu") else None
    )
