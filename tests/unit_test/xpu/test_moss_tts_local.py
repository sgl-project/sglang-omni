# SPDX-License-Identifier: Apache-2.0
"""Intel XPU policy tests for MOSS-TTS Local."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from sglang_omni import platforms
from sglang_omni.models.moss_tts.attention import (
    MossAudioTokenizerAttention,
    codec_sdpa,
    run_query_chunked_sdpa,
)
from sglang_omni.models.moss_tts.vocoder import autocast_if_supported
from sglang_omni.models.moss_tts_local import engine_builder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint
from tests.unit_test.fixtures.moss_tts_codec import tiny_repository_vocoder


def mock_xpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)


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


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({}, id="cookbook-defaults"),
        {"disable_cuda_graph": False},
        {"disable_cuda_graph": False, "cuda_graph_backend_decode": "disabled"},
        {
            "disable_cuda_graph": False,
            "cuda_graph_backend_decode": "disabled",
            "cuda_graph_backend_prefill": "disabled",
        },
        {"cuda_graph_backend_prefill": "full"},
        {"cuda_graph_config": {"prefill": {"backend": "full"}}},
        {"cuda_graph_backend_decode": "full"},
        {"cuda_graph_config": {"decode": {"backend": "full"}}},
    ],
)
def test_xpu_validates_frame_graph_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override: dict
) -> None:
    mock_xpu_platform(monkeypatch)
    monkeypatch.setattr(
        "sglang.srt.utils.device.get_xpu_memory_capacity", lambda: 24 * 1024
    )
    builder = engine_builder.MossTtsLocalEngineBuilder(
        enable_async_decode=False,
        async_decode_min_batch_size=2,
        total_gpu_memory_fraction=0.6,
        codec_mem_reserve=0.0,
    )
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides=override,
    )
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="xpu",
        **overrides,
    )
    if not override:
        builder.validate_before_infrastructure(server_args)
    else:
        with pytest.raises(ValueError, match="requires eager execution"):
            builder.validate_before_infrastructure(server_args)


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
def test_xpu_streaming_codec_updates_bfloat16_cache_under_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_repository_vocoder(head_dim=64).to("xpu")
    model.compute_dtype = torch.bfloat16
    attention = next(
        m for m in model.decoder.modules() if isinstance(m, MossAudioTokenizerAttention)
    )

    def check_autocast(module, inputs):
        assert torch.is_autocast_enabled("xpu")
        assert torch.get_autocast_dtype("xpu") == torch.bfloat16

    model.initialize_decoder_state_pool(2)
    hook = model.decoder.register_forward_pre_hook(check_autocast)
    try:
        model.decode_streaming_tensors(
            torch.zeros(1, 1, 2, dtype=torch.long, device="xpu"),
            torch.tensor([2], device="xpu"),
            torch.tensor([1], device="xpu"),
            torch.tensor([True], device="xpu"),
        )
        assert attention.streaming_state.cached_keys.dtype is torch.bfloat16
        assert attention.streaming_state.cached_values.dtype is torch.bfloat16
        assert attention.streaming_state.offset.tolist() == [0, 2]

        # note (jianan): A 16-query continuation with cached keys must take
        # the FP32 fallback even on drivers where flash SDPA returns finite values.
        def unexpected_sdpa(*args, **kwargs):
            pytest.fail("Cached BF16 attention bypassed the FP32 fallback")

        monkeypatch.setattr(
            torch.nn.functional, "scaled_dot_product_attention", unexpected_sdpa
        )
        audio, _ = model.decode_streaming_tensors(
            torch.zeros(1, 1, 16, dtype=torch.long, device="xpu"),
            torch.tensor([16], device="xpu"),
            torch.tensor([1], device="xpu"),
            torch.tensor([True], device="xpu"),
        )
        assert torch.isfinite(audio).all()
        assert attention.streaming_state.offset.tolist() == [0, 18]
    finally:
        hook.remove()
        model.close_decoder_state_pool()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
@torch.inference_mode()
def test_xpu_codec_sdpa_partial_chunk_is_finite() -> None:
    # Note (jianan): 33 code frames produce 528 queries, leaving a 16-query tail.
    shape = (1, 12, 528, 64)
    generator = torch.Generator(device="xpu").manual_seed(42)
    q, k, v = [
        torch.randn(shape, device="xpu", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    output = run_query_chunked_sdpa(
        q,
        k,
        v,
        input_lengths=torch.tensor([528], device="xpu"),
        causal=True,
        context=400,
    )
    assert torch.isfinite(output).all()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
@torch.inference_mode()
def test_xpu_codec_sdpa_matches_masked_reference() -> None:
    generator = torch.Generator().manual_seed(42)
    q, k, v = [
        torch.randn(1, 2, length, 64, dtype=torch.bfloat16, generator=generator)
        for length in (16, 415, 415)
    ]
    mask = torch.ones(1, 1, 16, 415, dtype=torch.bool)
    mask[..., 0, :] = False
    mask[..., -8:] = False
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=mask
    )
    with torch.autocast("xpu", dtype=torch.bfloat16):
        actual = codec_sdpa(q.xpu(), k.xpu(), v.xpu(), attn_mask=mask.xpu())
    assert actual.dtype == torch.bfloat16
    assert actual[..., 0, :].count_nonzero() == 0
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.01, atol=1e-4)
