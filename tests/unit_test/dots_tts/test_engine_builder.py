# SPDX-License-Identifier: Apache-2.0
"""Acoustic tail setup and scheduler integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NoReturn
from unittest.mock import Mock, patch

import pytest
import torch

import sglang_omni.models.dots_tts.engine_builder as engine_builder
import sglang_omni.models.dots_tts.stages as stages
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.dots_tts.config import DotsTTSPipelineConfig
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from sglang_omni.models.dots_tts.request_builders import apply_latent_result
from sglang_omni.models.dots_tts.stages import (
    create_sglang_latent_engine_executor,
    create_vocoder_executor,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)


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


@pytest.mark.parametrize(
    ("optimize", "device_type", "is_cuda", "expected"),
    [
        (True, "cuda", True, True),
        pytest.param(True, "cuda", False, False, id="rocm"),
        (False, "cuda", True, False),
        (True, "cpu", False, False),
        (True, "npu", False, False),
        (True, None, False, False),
    ],
)
def test_extra_scheduler_kwargs_enables_async_decode_only_for_batched_cuda(
    monkeypatch: pytest.MonkeyPatch,
    optimize: bool,
    device_type: str | None,
    is_cuda: bool,
    expected: bool,
) -> None:
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda),
    )
    builder = DotsTTSEngineBuilder(optimize=optimize)
    builder.acoustic_tail = (
        SimpleNamespace(device=SimpleNamespace(type=device_type))
        if device_type
        else None
    )

    extras = builder.extra_scheduler_kwargs()

    assert extras["enable_async_decode"] is expected
    if expected:
        assert extras["async_decode_min_batch_size"] == 1
    else:
        assert "async_decode_min_batch_size" not in extras


def test_latent_factory_disables_async_decode_without_disabling_optimizations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = DotsTTSPipelineConfig(model_path="stub")
    stage = config.stage_named("latent_engine")
    stage.factory.enable_async_decode = False
    platform = CUDAOmniPlatform()
    monkeypatch.setattr("sglang_omni.platforms.current_platform", platform)
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    with patch.object(DotsTTSEngineBuilder, "build", autospec=True) as build:
        create_sglang_latent_engine_executor(
            **resolve_stage_factory_args(stage, config)
        )
    builder = build.call_args.args[0]
    builder.acoustic_tail = SimpleNamespace(device=torch.device("cuda:0"))

    extras = builder.extra_scheduler_kwargs()
    _, finish = builder.make_adapters(Mock(spec=torch.nn.Module))

    assert builder.optimize
    assert extras["enable_async_decode"] is False
    assert "async_decode_min_batch_size" not in extras
    assert finish is apply_latent_result


def test_explicit_async_decode_requires_a_batched_cuda_tail() -> None:
    builder = DotsTTSEngineBuilder(enable_async_decode=True, max_running_requests=1)

    with pytest.raises(ValueError, match="requires a batched CUDA tail"):
        builder.extra_scheduler_kwargs()


def test_streaming_session_keeps_async_decode_disabled_and_rejects_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = CUDAOmniPlatform()
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    session_builder = DotsTTSEngineBuilder(
        optimize=True,
        enable_streaming_session=True,
    )
    session_builder.acoustic_tail = SimpleNamespace(device=torch.device("cuda:0"))
    session_builder.session_adapter = SimpleNamespace()
    forced_builder = DotsTTSEngineBuilder(
        optimize=True,
        enable_streaming_session=True,
        enable_async_decode=True,
    )
    forced_builder.acoustic_tail = SimpleNamespace(device=torch.device("cuda:0"))

    extras = session_builder.extra_scheduler_kwargs()

    assert session_builder.enable_async_decode is False
    assert extras["enable_async_decode"] is False
    assert extras["session_adapter"] is session_builder.session_adapter
    assert "async_decode_min_batch_size" not in extras
    with pytest.raises(ValueError, match="streaming sessions"):
        _ = forced_builder.enable_async_decode
