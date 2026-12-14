# SPDX-License-Identifier: Apache-2.0
"""Checkpoint overlays, acoustic tail setup, and scheduler integration."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NoReturn
from unittest.mock import Mock

import pytest
import torch

import sglang_omni.models.dots_tts.engine_builder as engine_builder
import sglang_omni.models.dots_tts.stages as stages
from sglang_omni.models.dots_tts.engine_builder import (
    DotsSchedulerExtras,
    DotsTTSEngineBuilder,
)
from sglang_omni.models.dots_tts.hf_config import resolve_dots_tts_checkpoint_paths
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.models.dots_tts.stages import (
    create_sglang_latent_engine_executor,
    create_vocoder_executor,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.step_scheduler import ShutdownCallback
from tests.unit_test.fixtures.dots_tts_checkpoint import write_dots_checkpoint


def test_dots_engine_uses_shared_tts_builder() -> None:
    builder = DotsTTSEngineBuilder(optimize=True)

    assert isinstance(builder, TtsEngineBuilder)
    assert builder.optimize is True
    assert builder.generation_defaults(dtype="bfloat16")["max_running_requests"] == 16


@pytest.mark.parametrize(
    ("is_cuda", "deployment", "expected_backend", "expected_cap"),
    [
        (True, {"disable_cuda_graph": False}, CudaGraphBackend.BREAKABLE, 2048),
        (
            True,
            {"disable_cuda_graph": False, "cuda_graph_max_bs_prefill": 384},
            CudaGraphBackend.BREAKABLE,
            384,
        ),
        (
            True,
            {
                "disable_cuda_graph": False,
                "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
            },
            CudaGraphBackend.DISABLED,
            None,
        ),
        (True, {"disable_cuda_graph": True}, CudaGraphBackend.DISABLED, None),
        (False, {"disable_cuda_graph": False}, CudaGraphBackend.DISABLED, None),
    ],
)
def test_breakable_prefill_defaults_on_cuda_and_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    deployment: dict[str, bool | int | str],
    expected_backend: str,
    expected_cap: int | None,
) -> None:
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda),
    )
    builder = DotsTTSEngineBuilder()

    overrides = build_generation_batch_overrides(
        server_args_overrides=deployment,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)

    assert builder.supports_breakable_prefill_cuda_graph
    assert overrides["chunked_prefill_size"] == 0
    assert overrides["disable_radix_cache"]
    assert bool(overrides.get("enable_return_hidden_states")) is (
        not bool(deployment["disable_cuda_graph"])
    )
    assert overrides["cuda_graph_backend_prefill"] == expected_backend
    if expected_cap is not None:
        assert max(overrides["cuda_graph_bs_prefill"]) == expected_cap
    else:
        pass


def test_dots_engine_accepts_continuous_batching() -> None:
    DotsTTSEngineBuilder().adjust_overrides({"tp_size": 1, "max_running_requests": 16})


@pytest.mark.parametrize(
    ("is_npu", "optimize", "max_running_requests", "should_compile"),
    [
        (False, True, 1, True),
        (True, True, 1, False),
        (False, True, 16, False),
        (False, False, 1, False),
    ],
)
def test_single_request_compile_policy_matches_platform(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    optimize: bool,
    max_running_requests: int,
    should_compile: bool,
) -> None:
    configured: list[bool] = []
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_npu=lambda: is_npu),
    )
    monkeypatch.setattr(
        engine_builder,
        "resolved_view",
        lambda server_args: SimpleNamespace(max_running_requests=max_running_requests),
    )
    monkeypatch.setattr(
        engine_builder,
        "configure_optimized_kernels",
        lambda: configured.append(True),
    )

    DotsTTSEngineBuilder(optimize=optimize).customize_server_args(None)

    assert bool(configured) is should_compile


def test_repeated_builds_install_one_recurrent_compile_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_forward = Mock()
    dit = SimpleNamespace(
        FirstPatchStep=torch.nn.Identity,
        KvPrefillStep=torch.nn.Linear,
        compile_module_forward=compile_forward,
    )
    inference_utils = SimpleNamespace(_COMPILE_OPTIONS={})
    monkeypatch.setattr(engine_builder, "import_dots_tts", Mock())
    monkeypatch.setattr(
        engine_builder, "import_module", Mock(side_effect=[dit, inference_utils])
    )
    monkeypatch.setattr(engine_builder, "set_torch_compile_config", Mock())
    monkeypatch.setenv("DOTS_TTS_DELAYED_DIT_BACKEND", "sdpa")
    engine_builder.configure_optimized_kernels.cache_clear()
    try:
        engine_builder.configure_optimized_kernels()
        wrapper = dit.compile_module_forward
        engine_builder.configure_optimized_kernels()
        assert dit.compile_module_forward is wrapper
        first_patch = torch.nn.Identity()
        assert wrapper(first_patch) is first_patch
        recurrent = torch.nn.ReLU()
        wrapper(recurrent)
        compile_forward.assert_called_once_with(recurrent)
    finally:
        engine_builder.configure_optimized_kernels.cache_clear()


def test_accelerator_only_factories_reject_a_cpu_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sglang_omni.platforms.current_platform", CPUOmniPlatform())
    for factory in (create_sglang_latent_engine_executor, create_vocoder_executor):
        for device in (None, "cpu"):
            with pytest.raises(RuntimeError, match="requires an accelerator"):
                factory("stub", device=device)


@pytest.mark.parametrize(
    ("device_type", "precision", "expected_dtype", "error"),
    [
        ("npu", "float32", torch.float32, None),
        ("npu", "float16", torch.float16, None),
        ("cuda", "float32", None, None),
        ("cuda", "float16", None, "requires an NPU vocoder worker"),
        ("npu", "float64", None, "Unsupported NPU decoder precision"),
    ],
)
def test_vocoder_decoder_precision_validation(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    precision: str,
    expected_dtype: torch.dtype | None,
    error: str | None,
) -> None:
    monkeypatch.setattr(
        stages,
        "resolve_concrete_device",
        lambda device, gpu_id: SimpleNamespace(type=device_type),
    )

    class CodecReached(Exception):
        pass

    def load_codec(
        model_path: str, *, device: str, decoder_dtype: torch.dtype | None
    ) -> NoReturn:
        assert model_path == "stub"
        assert decoder_dtype == expected_dtype
        raise CodecReached

    monkeypatch.setattr(stages, "load_dots_audio_codec", load_codec)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            create_vocoder_executor("stub", npu_decoder_precision=precision)
    else:
        with pytest.raises(CodecReached):
            create_vocoder_executor("stub", npu_decoder_precision=precision)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"tp_size": 2, "max_running_requests": 16}, "does not implement TP"),
        (
            {
                "tp_size": 1,
                "max_running_requests": 16,
                "enable_torch_compile": True,
            },
            "backbone compile is disabled",
        ),
    ],
)
def test_dots_engine_rejects_unsupported_generation_modes(
    overrides: dict[str, int | bool], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DotsTTSEngineBuilder().adjust_overrides(overrides)


def test_split_checkpoint_serves_base_dir_with_core_vocabulary(tmp_path: Path) -> None:
    write_dots_checkpoint(tmp_path, split=True, base_vocab_size=4, core_vocab_size=5)
    builder = DotsTTSEngineBuilder(enable_streaming_session=True)

    assert builder.resolve_checkpoint(str(tmp_path)) == str(
        (tmp_path / "dots_base").resolve()
    )
    overrides: dict[str, str | int | bool] = {
        "tp_size": 1,
        "json_model_override_args": json.dumps(
            {"llm_config": {"rope_theta": 2.0}, "patch_size": 4}
        ),
    }
    builder.adjust_overrides(overrides)

    assert json.loads(overrides["json_model_override_args"]) == {
        "llm_config": {"rope_theta": 2.0, "vocab_size": 5},
        "patch_size": 4,
        "allow_short_embed_padding": True,
    }
    assert overrides["enable_streaming_session"] is True
    assert overrides["enable_return_hidden_states"] is True


def test_before_memory_pool_loads_core_weights_and_builds_session_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Core weights and the batched tail must exist before SGLang sizes the KV pool."""
    write_dots_checkpoint(tmp_path, split=True, base_vocab_size=4, core_vocab_size=5)
    tail = Mock(backend="eager")
    flow = SimpleNamespace(init_batched_tail=Mock(), batched_tail=tail)
    loaded_names: list[str] = []

    def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        assert model.allow_short_embed_padding
        loaded_names.extend(name for name, tensor in weights)

    model = SimpleNamespace(flow=flow, eval=Mock(), load_weights=load_weights)
    monkeypatch.setattr(
        engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=1),
    )
    builder = DotsTTSEngineBuilder(
        num_steps=4,
        max_audio_patches=64,
        dit_patch_capacity=32,
        enable_streaming_session=True,
        checkpoint_paths=resolve_dots_tts_checkpoint_paths(tmp_path),
    )
    assert builder.resolve_checkpoint("unused") == str(tmp_path / "dots_base")

    builder.before_memory_pool(
        model_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
        checkpoint_dir=str(tmp_path),
        device="cpu",
        gpu_id=0,
        server_args=None,
    )

    assert sorted(loaded_names) == [
        "eos_proj.0.weight",
        "llm.model.embed_tokens.weight",
    ]
    assert flow.optimize is False
    flow.init_batched_tail.assert_called_once_with(
        num_slots=1,
        nfe=4,
        max_audio_patches=64,
        optimize=True,
        dit_patch_capacity=32,
    )
    assert not model.allow_short_embed_padding
    callbacks: dict[str, ShutdownCallback] = builder.extra_scheduler_callbacks()
    callbacks["shutdown_callback"]()
    tail.log_graph_counters.assert_called_once_with()


def test_failed_overlay_restores_strict_embedding_loading(tmp_path: Path) -> None:
    write_dots_checkpoint(tmp_path, split=False, base_vocab_size=4, core_vocab_size=5)
    builder = DotsTTSEngineBuilder(
        checkpoint_paths=resolve_dots_tts_checkpoint_paths(tmp_path)
    )

    def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        assert model.allow_short_embed_padding
        raise ValueError("invalid overlay")

    model = SimpleNamespace(load_weights=load_weights)
    with pytest.raises(ValueError, match="invalid overlay"):
        builder.before_memory_pool(
            model_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
            checkpoint_dir=str(tmp_path),
            device="cpu",
            gpu_id=0,
            server_args=None,
        )
    assert not model.allow_short_embed_padding


@pytest.mark.parametrize(
    ("enable_streaming_session", "max_running_requests"),
    [(False, 1), (False, 4), (True, 4)],
)
def test_only_streaming_sessions_prepare_acoustic_tail_before_kv_pool_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    enable_streaming_session: bool,
    max_running_requests: int,
) -> None:
    """Standalone acoustic pools must not consume the backbone's KV budget."""
    builder = DotsTTSEngineBuilder(
        optimize=False,
        max_running_requests=max_running_requests,
        enable_streaming_session=enable_streaming_session,
    )
    model = SimpleNamespace(flow=Mock(), eval=Mock())
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    monkeypatch.setattr(
        engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=max_running_requests),
    )
    monkeypatch.setattr(
        engine_builder,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(disable_cuda_graph=True)),
    )
    builder.before_memory_pool(
        model_worker=worker,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        gpu_id=0,
        server_args=None,
    )
    assert builder.is_acoustic_tail_prepared is enable_streaming_session
    assert model.flow.init_batched_tail.called is enable_streaming_session

    builder.setup_model(
        model_worker=worker,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        gpu_id=0,
        server_args=None,
    )
    assert builder.is_acoustic_tail_prepared is True
    model.eval.assert_called_once_with()
    if max_running_requests == 1 and not enable_streaming_session:
        assert builder.acoustic_tail is None
        model.flow.init_batched_tail.assert_not_called()
    else:
        assert builder.acoustic_tail is model.flow.batched_tail
        model.flow.init_batched_tail.assert_called_once()


def test_session_adapter_factory_replaces_standalone_adapters() -> None:
    adapter = Mock(spec=ARSessionAdapter)
    calls: list[tuple[DotsTTSSGLangModel, DotsTTSModelRunner]] = []

    def factory(
        model: DotsTTSSGLangModel, model_runner: DotsTTSModelRunner
    ) -> ARSessionAdapter:
        calls.append((model, model_runner))
        return adapter

    builder = DotsTTSEngineBuilder(session_adapter_factory=factory)
    model = Mock(spec=DotsTTSSGLangModel)
    builder.model_runner = Mock(spec=DotsTTSModelRunner)

    assert builder.make_adapters(model) == (None, None)
    assert calls == [(model, builder.model_runner)]
    extras: DotsSchedulerExtras = builder.extra_scheduler_kwargs()
    assert extras == {
        "session_adapter": adapter,
        "request_build_max_workers": 1,
        "enable_async_decode": False,
    }
    assert (
        DotsTTSEngineBuilder().extra_scheduler_kwargs()["stream_output_builder"]
        is engine_builder.build_stream_output
    )
    abort = builder.make_abort_callback()
    abort("cancelled")
    builder.model_runner.reset_request.assert_called_once_with("cancelled")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dit_patch_capacity": 0}, "dit_patch_capacity"),
        ({"dit_patch_capacity": 4}, "requires a streaming session"),
    ],
)
def test_dots_engine_rejects_invalid_session_limits(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DotsTTSEngineBuilder(**kwargs)


@pytest.mark.parametrize(
    "mode, slots, num_steps, expected_steps",
    [
        ("meanflow", 4, None, 4),
        ("flow_matching", 1, 10, 10),
        ("flow_matching", 4, 10, 10),
    ],
)
def test_setup_model_configures_acoustic_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: Literal["meanflow", "flow_matching"],
    slots: int,
    num_steps: int | None,
    expected_steps: int,
) -> None:
    builder = DotsTTSEngineBuilder(
        max_running_requests=slots, num_steps=num_steps, max_audio_patches=64
    )
    model = SimpleNamespace(flow=Mock(mode=mode), eval=Mock())
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    monkeypatch.setattr(
        engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=slots),
    )
    monkeypatch.setattr(
        engine_builder,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(disable_cuda_graph=True)),
    )
    builder.setup_model(
        model_worker=worker,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        gpu_id=0,
        server_args=None,
    )
    model.eval.assert_called_once_with()
    assert model.flow.optimize is (slots == 1)
    if slots == 1:
        assert builder.acoustic_tail is None
        model.flow.init_batched_tail.assert_not_called()
    else:
        model.flow.init_batched_tail.assert_called_once_with(
            num_slots=slots,
            nfe=expected_steps,
            max_audio_patches=64,
            optimize=True,
            dit_patch_capacity=None,
        )
        builder.extra_scheduler_callbacks()["shutdown_callback"]()
        model.flow.batched_tail.log_graph_counters.assert_called_once_with()


def test_flow_matching_requires_explicit_num_steps(tmp_path: Path) -> None:
    """A bare SOAR checkpoint must not inherit MeanFlow's four solver steps."""
    model = SimpleNamespace(flow=SimpleNamespace(mode="flow_matching"))
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    with pytest.raises(ValueError, match="num_steps.*dots_tts_soar.yaml"):
        DotsTTSEngineBuilder().setup_model(
            model_worker=worker,
            checkpoint_dir=str(tmp_path),
            device="cpu",
            gpu_id=0,
            server_args=None,
        )
