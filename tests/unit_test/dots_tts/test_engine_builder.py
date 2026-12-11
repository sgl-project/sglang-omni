# SPDX-License-Identifier: Apache-2.0
"""Acoustic tail setup and scheduler integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock

import pytest
import torch

import sglang_omni.models.dots_tts.engine_builder as engine_builder
import sglang_omni.models.dots_tts.stages as stages
from sglang_omni.config import EngineStageConfig
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from sglang_omni.models.dots_tts.stages import (
    create_sglang_latent_engine_executor,
    create_vocoder_executor,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder


def test_dots_engine_uses_shared_tts_builder() -> None:
    builder = DotsTTSEngineBuilder(optimize=True)

    assert isinstance(builder, TtsEngineBuilder)
    assert builder.optimize is True
    assert builder.generation_defaults(dtype="bfloat16")["max_running_requests"] == 16


def test_latent_engine_factory_forwards_dit_patch_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = EngineStageConfig.model_validate(
        {
            "name": "latent_engine",
            "factory_path": "sglang_omni.models.dots_tts.stages.create_sglang_latent_engine_executor",
            "factory": {"dit_patch_capacity": 32},
        }
    )
    builder = Mock()
    monkeypatch.setattr(engine_builder, "DotsTTSEngineBuilder", builder)
    monkeypatch.setattr(
        stages, "resolve_concrete_device", lambda device, gpu_id: torch.device("cuda")
    )
    create_sglang_latent_engine_executor("stub", **resolve_stage_typed_kwargs(stage))
    assert builder.call_args.kwargs["dit_patch_capacity"] == 32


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


@pytest.mark.parametrize("slots", [1, 4])
def test_acoustic_tail_prepared_after_kv_pool_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slots: int
) -> None:
    """Standalone acoustic pools must not consume the backbone's KV budget."""
    builder = DotsTTSEngineBuilder(
        max_running_requests=slots,
        num_steps=10,
        max_audio_patches=64,
        dit_patch_capacity=32,
        max_total_tokens=512,
    )
    assert builder.generation_defaults(dtype="bfloat16")["max_total_tokens"] == 512
    model = SimpleNamespace(flow=Mock(), eval=Mock())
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
    builder.before_memory_pool(
        model_worker=worker,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        gpu_id=0,
        server_args=None,
    )
    model.eval.assert_not_called()
    model.flow.init_batched_tail.assert_not_called()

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
            nfe=10,
            max_audio_patches=64,
            optimize=True,
            dit_patch_capacity=32,
        )
        builder.extra_scheduler_callbacks()["shutdown_callback"]()
        model.flow.batched_tail.log_graph_counters.assert_called_once_with()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dit_patch_capacity": 0}, "dit_patch_capacity"),
        ({"max_total_tokens": 0}, "max_total_tokens"),
    ],
)
def test_dots_engine_rejects_non_positive_batching_limits(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DotsTTSEngineBuilder(**kwargs)
