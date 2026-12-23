# SPDX-License-Identifier: Apache-2.0
"""Acoustic tail setup and scheduler integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NoReturn
from unittest.mock import Mock

import pytest
import torch

import sglang_omni.models.dots_tts.engine_builder as engine_builder
import sglang_omni.models.dots_tts.stages as stages
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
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
        SimpleNamespace(is_cuda=lambda: is_cuda, is_cpu=lambda: False),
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
    ("is_npu", "is_cpu", "optimize", "max_running_requests", "should_compile"),
    [
        (False, False, True, 1, True),
        (True, False, True, 1, False),
        (False, True, True, 1, False),
        (False, False, True, 16, False),
        (False, False, False, 1, False),
    ],
)
def test_single_request_compile_policy_matches_platform(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    is_cpu: bool,
    optimize: bool,
    max_running_requests: int,
    should_compile: bool,
) -> None:
    configured: list[bool] = []
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_npu=lambda: is_npu, is_cpu=lambda: is_cpu),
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


def test_stage_factories_accept_a_cpu_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sglang_omni.platforms.current_platform", CPUOmniPlatform())

    class ReachedBuild(Exception):
        pass

    def fake_build(
        self: DotsTTSEngineBuilder,
        model_path: str,
        *,
        device: str | None = None,
        gpu_id: int | None = None,
        dtype: str = "bfloat16",
        server_args_overrides: object = None,
    ) -> NoReturn:
        del self, model_path, device, gpu_id, dtype, server_args_overrides
        raise ReachedBuild

    def fake_load_codec(
        model_path: str, *, device: str, decoder_dtype: torch.dtype | None = None
    ) -> NoReturn:
        del model_path, decoder_dtype
        assert device == "cpu"
        raise ReachedBuild

    monkeypatch.setattr(DotsTTSEngineBuilder, "build", fake_build)
    monkeypatch.setattr(stages, "load_dots_audio_codec", fake_load_codec)

    for factory in (create_sglang_latent_engine_executor, create_vocoder_executor):
        for device in (None, "cpu"):
            with pytest.raises(ReachedBuild):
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
