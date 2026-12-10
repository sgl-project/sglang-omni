# SPDX-License-Identifier: Apache-2.0
"""Intel XPU policy tests for MOSS-TTS Local."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from sglang_omni import platforms
from sglang_omni.models.moss_tts.attention import (
    MossAudioTokenizerAttention,
    StreamingExecutionContext,
)
from sglang_omni.models.moss_tts.vocoder import autocast_if_supported
from sglang_omni.models.moss_tts_local import engine_builder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.utils.device import resolve_concrete_device


def mock_xpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)


def test_moss_tts_local_codec_device_follows_xpu_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_xpu_platform(monkeypatch)

    assert resolve_concrete_device(None, 2) == torch.device("xpu:2")
    assert resolve_concrete_device("cpu", 2) == torch.device("cpu")


def test_moss_tts_local_xpu_defaults_use_platform_device_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeXPU:
        @staticmethod
        def device_count() -> int:
            return 2

    mock_xpu_platform(monkeypatch)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device_type: (
            FakeXPU
            if device_type == "xpu"
            else pytest.fail(f"unexpected device type: {device_type}")
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: pytest.fail("XPU policy must not query torch.cuda"),
    )
    builder = engine_builder.MossTtsLocalEngineBuilder(
        enable_async_decode=False,
        async_decode_min_batch_size=2,
        total_gpu_memory_fraction=None,
        codec_mem_reserve=0.0,
    )

    defaults = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )

    assert defaults["disable_cuda_graph"] is True
    assert defaults["cuda_graph_backend_prefill"] == CudaGraphBackend.DISABLED
    assert defaults["sampling_backend"] == "pytorch"
    assert defaults["mem_fraction_static"] == pytest.approx(0.6)


def test_xpu_codec_autocast_uses_codec_compute_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, torch.dtype]] = []

    @contextmanager
    def fake_autocast(*, device_type: str, dtype: torch.dtype):
        calls.append((device_type, dtype))
        yield

    monkeypatch.setattr(torch, "autocast", fake_autocast)

    with autocast_if_supported(torch.device("xpu"), torch.bfloat16):
        pass

    assert calls == [("xpu", torch.bfloat16)]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
@torch.inference_mode()
def test_xpu_streaming_codec_updates_bfloat16_cache_under_autocast() -> None:
    attention = MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(32, 96, device="xpu"),
        out_proj=torch.nn.Linear(32, 32, device="xpu"),
        embed_dim=32,
        num_heads=2,
        causal=True,
        context=4,
        rope=None,
        attention_backend="sdpa",
    ).eval()
    features = torch.ones((1, 2, 32), device="xpu", dtype=torch.float32)
    context = StreamingExecutionContext(
        state_slot_ids=torch.tensor([1], device="xpu"),
        valid_rows=torch.tensor([True], device="xpu"),
    )

    with attention.streaming(2), torch.autocast("xpu", dtype=torch.bfloat16):
        output = attention(features, execution_context=context)
        assert output.shape == features.shape
        assert attention.streaming_state.cached_keys.dtype is torch.bfloat16
        assert attention.streaming_state.offset.tolist() == [0, 2]
