# SPDX-License-Identifier: Apache-2.0
"""Intel XPU policy tests for FishAudio S2-Pro."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.fishaudio_s2_pro import engine_builder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder import (
    flash_attn_kvcache_op,
)
from sglang_omni.platforms.xpu import XPUOmniPlatform


def test_s2pro_xpu_engine_defaults_skip_cuda_backend_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", XPUOmniPlatform())
    monkeypatch.setattr(
        engine_builder,
        "get_visible_gpu_sm_version",
        lambda _gpu_id: pytest.fail("XPU must not query CUDA compute capability"),
    )
    builder = engine_builder.FishS2ProEngineBuilder(max_new_tokens=16, ras_window=4)
    builder.gpu_id = 0

    defaults = builder.generation_defaults(dtype="bfloat16")
    overrides: dict[str, object] = {}
    builder.adjust_overrides(overrides)

    assert defaults["disable_cuda_graph"] is True
    assert defaults["enable_torch_compile"] is False
    assert "attention_backend" not in overrides


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
@torch.inference_mode()
def test_fish_fast_ar_xpu_kvcache_dispatch() -> None:
    generator = torch.Generator().manual_seed(42)
    q, k, v = [
        torch.randn(2, 2, heads, 64, dtype=torch.bfloat16, generator=generator)
        for heads in (8, 2, 2)
    ]
    k_cache = torch.zeros(2, 3, 2, 64, dtype=torch.bfloat16, device="xpu")
    v_cache = torch.zeros_like(k_cache)
    for position in range(2):
        end = position + 1
        output = flash_attn_kvcache_op(
            q=q[:, position:end].xpu(),
            k_cache=k_cache,
            v_cache=v_cache,
            k=k[:, position:end].xpu(),
            v=v[:, position:end].xpu(),
            causal=True,
            cache_position=position,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q[:, position:end].float().transpose(1, 2),
            k[:, :end].float().transpose(1, 2),
            v[:, :end].float().transpose(1, 2),
            enable_gqa=True,
        ).transpose(1, 2)
        assert output.device.type == "xpu"
        assert output.dtype == q.dtype
        torch.testing.assert_close(
            output.float().cpu(), expected, rtol=0.016, atol=0.005
        )
        torch.testing.assert_close(k_cache[:, :end].cpu(), k[:, :end], atol=0, rtol=0)
        torch.testing.assert_close(v_cache[:, :end].cpu(), v[:, :end], atol=0, rtol=0)
