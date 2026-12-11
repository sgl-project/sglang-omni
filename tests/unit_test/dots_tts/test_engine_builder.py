# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import sglang_omni.models.dots_tts.engine_builder as engine_builder
import sglang_omni.models.dots_tts.stages as stages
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
        "sglang.srt.arg_groups.model_override_base.resolved_view",
        lambda _server_args: SimpleNamespace(max_running_requests=max_running_requests),
    )
    monkeypatch.setattr(
        "sglang_omni.models.dots_tts.stages.configure_optimized_kernels",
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
        lambda *_args: SimpleNamespace(type=device_type),
    )

    class CodecReached(Exception):
        pass

    def load_codec(model_path: str, *, device: str, decoder_dtype: torch.dtype | None):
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
    overrides: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DotsTTSEngineBuilder().adjust_overrides(overrides)


def write_split_checkpoint(root) -> None:
    base_dir = root / "dots_base"
    base_dir.mkdir()
    (base_dir / "llm_config.json").write_text(
        json.dumps({"model_type": "qwen2", "vocab_size": 4}), encoding="utf-8"
    )
    save_file(
        {
            "llm.model.embed_tokens.weight": torch.zeros(5, 2),
            "eos_proj.0.weight": torch.zeros(2, 2),
        },
        str(root / "dots_core.safetensors"),
    )


def test_split_checkpoint_serves_base_dir_with_core_vocabulary(tmp_path) -> None:
    write_split_checkpoint(tmp_path)
    builder = DotsTTSEngineBuilder(enable_streaming_session=True)

    assert builder.resolve_checkpoint(str(tmp_path)) == str(
        (tmp_path / "dots_base").resolve()
    )
    overrides: dict[str, object] = {
        "tp_size": 1,
        "json_model_override_args": json.dumps(
            {"llm_config": {"rope_theta": 2.0}, "patch_size": 4}
        ),
    }
    builder.adjust_overrides(overrides)

    assert json.loads(overrides["json_model_override_args"]) == {
        "llm_config": {"rope_theta": 2.0, "vocab_size": 5},
        "patch_size": 4,
    }
    assert overrides["enable_streaming_session"] is True
    assert overrides["enable_return_hidden_states"] is True
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["enable_streaming_session"] is True
    assert defaults["enable_return_hidden_states"] is True


def test_before_memory_pool_loads_core_weights_and_builds_session_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Core weights and the batched tail must exist before SGLang sizes the KV pool."""
    write_split_checkpoint(tmp_path)
    loaded_names: list[str] = []
    tail_kwargs: list[dict[str, object]] = []
    tail = SimpleNamespace(backend="eager")

    def init_batched_tail(**kwargs: object) -> None:
        tail_kwargs.append(kwargs)
        flow.batched_tail = tail

    flow = SimpleNamespace(
        optimize=None, batched_tail=None, init_batched_tail=init_batched_tail
    )
    model = SimpleNamespace(
        flow=flow,
        eval=lambda: None,
        load_weights=lambda weights: loaded_names.extend(name for name, _ in weights),
    )
    monkeypatch.setattr(
        engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=1),
    )
    builder = DotsTTSEngineBuilder(
        num_steps=4,
        max_audio_patches=64,
        guidance_scale=1.5,
        dit_patch_capacity=32,
        enable_streaming_session=True,
    )
    builder.resolve_checkpoint(str(tmp_path))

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
    assert tail_kwargs == [
        {
            "num_slots": 1,
            "nfe": 4,
            "max_audio_patches": 64,
            "optimize": True,
            "guidance_scale": 1.5,
            "dit_patch_capacity": 32,
        }
    ]
    assert builder.acoustic_tail is tail


def test_session_adapter_factory_replaces_standalone_adapters() -> None:
    adapter = object()
    calls: list[tuple[object, object]] = []

    def factory(model, model_runner):
        calls.append((model, model_runner))
        return adapter

    builder = DotsTTSEngineBuilder(session_adapter_factory=factory)
    model = SimpleNamespace()
    builder.model_runner = SimpleNamespace()

    assert builder.make_adapters(model) == (None, None)
    assert calls == [(model, builder.model_runner)]
    assert builder.extra_scheduler_kwargs() == {
        "session_adapter": adapter,
        "request_build_max_workers": 1,
        "enable_async_decode": False,
    }
    assert "stream_output_builder" in DotsTTSEngineBuilder().extra_scheduler_kwargs()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dit_patch_capacity": 0}, "dit_patch_capacity"),
        ({"max_total_tokens": 0}, "max_total_tokens"),
    ],
)
def test_dots_engine_rejects_non_positive_session_limits(
    kwargs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DotsTTSEngineBuilder(**kwargs)
