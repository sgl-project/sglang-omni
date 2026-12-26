# SPDX-License-Identifier: Apache-2.0
"""ROCm platform adaptation tests for FishAudio S2-Pro."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni import platforms
from sglang_omni.models.fishaudio_s2_pro import engine_builder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic import (
    audio_decoder,
)
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name


@pytest.mark.parametrize(
    ("arch_name", "expected_backend"),
    [
        ("gfx942:sramecc+:xnack-", "aiter"),
        ("gfx950:sramecc+:xnack-", "aiter"),
        ("gfx1100", "triton"),
        ("gfx1201", "triton"),
    ],
)
def test_rocm_fast_ar_backend_follows_rocm_platform_defaults(
    monkeypatch: pytest.MonkeyPatch,
    arch_name: str,
    expected_backend: str,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", ROCMOmniPlatform())
    fake_gcn_arch_name(monkeypatch, arch_name)

    assert (
        engine_builder.resolve_fast_ar_attention_backend(gpu_id=0) == expected_backend
    )


def test_rocm_engine_builder_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rocm_platform = ROCMOmniPlatform()
    monkeypatch.setattr(platforms, "current_platform", rocm_platform)
    monkeypatch.setattr(engine_builder, "current_platform", rocm_platform)
    fake_gcn_arch_name(monkeypatch, "gfx950:sramecc+:xnack-")

    builder = engine_builder.FishS2ProEngineBuilder(max_new_tokens=256, ras_window=16)
    builder.gpu_id = 0

    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["max_running_requests"] == 64
    assert defaults["disable_cuda_graph"] is False
    assert defaults["mem_fraction_static"] == 0.85
    assert defaults["chunked_prefill_size"] == 8192
    assert defaults["dtype"] == "bfloat16"
    assert defaults["enable_torch_compile"] is False
    assert "attention_backend" not in defaults
    assert "enable_lean_attention" not in defaults

    overrides: dict[str, object] = {}
    builder.adjust_overrides(overrides)
    assert overrides["attention_backend"] == "aiter"

    explicit: dict[str, object] = {"attention_backend": "triton"}
    builder.adjust_overrides(explicit)
    assert explicit["attention_backend"] == "triton"


def test_rocm_rdna_generation_defaults_disable_lean_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rocm_platform = ROCMOmniPlatform()
    monkeypatch.setattr(platforms, "current_platform", rocm_platform)
    monkeypatch.setattr(engine_builder, "current_platform", rocm_platform)
    fake_gcn_arch_name(monkeypatch, "gfx1100")

    builder = engine_builder.FishS2ProEngineBuilder(max_new_tokens=256, ras_window=16)
    builder.gpu_id = 0

    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["attention_backend"] == "triton"
    assert defaults["enable_lean_attention"] is False


def test_rocm_flash_attn_kvcache_dispatches_to_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdpa_calls = []
    cuda_calls = []

    def fake_sdpa(**kwargs):
        sdpa_calls.append(kwargs)
        return kwargs["q"]

    def fake_cuda(**kwargs):
        cuda_calls.append(kwargs)
        return kwargs["q"]

    monkeypatch.setattr(audio_decoder, "sdpa_kvcache_attention", fake_sdpa)
    monkeypatch.setattr(audio_decoder, "cuda_kvcache_attention", fake_cuda)
    monkeypatch.setattr(torch.version, "hip", "7.2.26015")

    q = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
    k_cache = object()
    v_cache = object()
    k = object()
    v = object()
    init_fn = audio_decoder.flash_attn_kvcache_op._init_fn  # noqa: leading-underscore

    out = init_fn(
        q,
        k_cache,
        v_cache,
        k=k,
        v=v,
        cache_seqlens=None,
        causal=True,
        num_splits=0,
        cache_position=4,
    )
    assert out is q
    assert len(cuda_calls) == 0
    assert sdpa_calls == [
        {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "k": k,
            "v": v,
            "cache_position": 4,
        }
    ]


def test_cuda_flash_attn_kvcache_stays_on_cuda_path_when_hip_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdpa_calls = []
    cuda_calls = []

    def fake_sdpa(**kwargs):
        sdpa_calls.append(kwargs)
        return kwargs["q"]

    def fake_cuda(**kwargs):
        cuda_calls.append(kwargs)
        return kwargs["q"]

    monkeypatch.setattr(audio_decoder, "sdpa_kvcache_attention", fake_sdpa)
    monkeypatch.setattr(audio_decoder, "cuda_kvcache_attention", fake_cuda)
    monkeypatch.setattr(torch.version, "hip", None)

    q = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
    k_cache = object()
    v_cache = object()
    k = object()
    v = object()
    cache_seqlens = SimpleNamespace()
    cache_seqlens.contiguous = lambda: cache_seqlens
    init_fn = audio_decoder.flash_attn_kvcache_op._init_fn  # noqa: leading-underscore

    out = init_fn(
        q,
        k_cache,
        v_cache,
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        causal=True,
        num_splits=0,
        cache_position=4,
    )
    assert out is q
    assert len(sdpa_calls) == 0
    assert len(cuda_calls) == 1
