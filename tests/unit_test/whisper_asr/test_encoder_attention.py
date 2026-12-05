from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import WhisperConfig

from sglang_omni.models.whisper_asr import sglang_model
from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperEncoderAttention,
    compute_whisper_encoder_attention,
    whisper_encoder_attention,
)


@pytest.mark.parametrize("backend", [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION])
def test_encoder_attention_fallback_has_a_stable_compiler_layout(
    backend: SDPBackend,
) -> None:
    """The math SDPA backend must match the custom operator's fake output strides."""
    torch.manual_seed(13)
    projected = torch.randn(2, 7, 24)
    query, key, value = (
        states.reshape(2, 7, 2, 4) for states in projected.chunk(3, dim=-1)
    )
    with sdpa_kernel(backend):
        actual = whisper_encoder_attention(query, key, value, "auto")
        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(actual, expected)
        assert actual.is_contiguous()
        results = torch.library.opcheck(
            whisper_encoder_attention,
            (query, key, value, "auto"),
            test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
    assert set(results.values()) == {"SUCCESS"}


def test_encoder_projection_preserves_attention_math_without_fa4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing CUDA-only dependency must preserve the original encoder computation."""
    torch.manual_seed(19)
    monkeypatch.setattr(sglang_model, "flash_attn_func", None)
    monkeypatch.setenv("SGLANG_OMNI_WHISPER_ENCODER_ATTENTION_BACKEND", "fa4")
    config = WhisperConfig(
        d_model=8, encoder_attention_heads=2, encoder_attention_backend="sdpa"
    )
    attention = WhisperEncoderAttention(config)
    hidden_states = torch.randn(2, 7, 8)
    query, key, value = (
        states.reshape(2, 7, 2, 4).transpose(1, 2)
        for states in attention.qkv_proj(hidden_states).chunk(3, dim=-1)
    )
    expected = attention.out_proj(
        F.scaled_dot_product_attention(query, key, value)
        .transpose(1, 2)
        .reshape(2, 7, 8)
    )
    with torch.no_grad():
        actual = attention(hidden_states)
    torch.testing.assert_close(actual, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fa4_encoder_attention_matches_sdpa_on_cuda(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Both supported dtypes preserve attention math and allow an SDPA opt-out."""
    if sglang_model.flash_attn_func is None:
        pytest.skip("FA4 is unavailable")
    elif torch.version.hip is not None:
        pytest.skip("The FA4 path is CUDA-only")
    elif torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("The FA4 path requires Hopper or newer")
    else:
        torch.manual_seed(23)
        projected = torch.randn(2, 31, 384, device="cuda", dtype=dtype)
        query, key, value = (
            states.reshape(2, 31, 2, 64) for states in projected.chunk(3, dim=-1)
        )
        with torch.no_grad():
            actual = whisper_encoder_attention(query, key, value, "fa4")
            expected = F.scaled_dot_product_attention(
                query.float().transpose(1, 2),
                key.float().transpose(1, 2),
                value.float().transpose(1, 2),
            ).transpose(1, 2)
        assert actual.shape == expected.shape
        assert actual.dtype == dtype
        tolerance = 2e-3 if dtype == torch.float16 else 2e-2
        torch.testing.assert_close(
            actual.float(), expected, rtol=tolerance, atol=tolerance
        )
        monkeypatch.setattr(sglang_model, "flash_attn_func", pytest.fail)
        with torch.no_grad():
            fallback = whisper_encoder_attention(query, key, value, "sdpa")
        torch.testing.assert_close(
            fallback.float(), expected, rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize(
    "backend,error", [("unknown", ValueError), ("fa4", RuntimeError)]
)
def test_encoder_attention_rejects_invalid_or_unavailable_backend(
    backend: str, error: type[Exception]
) -> None:
    """Explicit backend requests cannot silently select a different implementation."""
    states = torch.randn(1, 3, 2, 64)
    with pytest.raises(error):
        whisper_encoder_attention(states, states, states, backend)


def test_encoder_backend_is_owned_by_each_model() -> None:
    """One model's forced FA4 setting must not change another model's SDPA path."""
    hidden_states = torch.randn(1, 3, 128)
    sdpa = WhisperEncoderAttention(
        WhisperConfig(
            d_model=128, encoder_attention_heads=2, encoder_attention_backend="sdpa"
        )
    )
    fa4 = WhisperEncoderAttention(
        WhisperConfig(
            d_model=128, encoder_attention_heads=2, encoder_attention_backend="fa4"
        )
    )
    with torch.no_grad():
        expected = sdpa(hidden_states)
        with pytest.raises(RuntimeError, match="FA4 requires"):
            fa4(hidden_states)
        torch.testing.assert_close(sdpa(hidden_states), expected)


@pytest.mark.parametrize("hip_version", ["7.2.53211"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_encoder_attention_skips_cuda_fa4_without_probing_capability(
    monkeypatch: pytest.MonkeyPatch,
    hip_version: str,
    dtype: torch.dtype,
) -> None:
    """On HIP builds, auto must take SDPA and explicit fa4 must fail without probing CUDA capability or calling FA4."""
    monkeypatch.setattr(sglang_model.torch.version, "hip", hip_version)
    monkeypatch.setattr(
        sglang_model.torch.cuda,
        "get_device_capability",
        pytest.fail,
    )
    monkeypatch.setattr(sglang_model, "flash_attn_func", pytest.fail)
    with FakeTensorMode(), torch.no_grad():
        # note (Prum0107): single-head layout keeps transposed SDPA output contiguous
        # on PyTorch builds without CUDA support while exercising the full HIP guard.
        query = torch.empty(1, 7, 1, 64, device="cuda", dtype=dtype)
        key = torch.empty(1, 7, 1, 64, device="cuda", dtype=dtype)
        value = torch.empty(1, 7, 1, 64, device="cuda", dtype=dtype)
        actual = compute_whisper_encoder_attention(query, key, value, "auto")
        assert actual.shape == (1, 7, 1, 64)
        assert actual.dtype == dtype
        assert actual.device.type == "cuda"
        assert actual.is_contiguous()
        with pytest.raises(RuntimeError, match="FA4 requires"):
            compute_whisper_encoder_attention(query, key, value, "fa4")


@pytest.mark.parametrize("capability", [(9, 0), (10, 0)])
def test_cuda_encoder_attention_routes_to_fa4_when_hip_is_none(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    """Non-HIP CUDA Hopper/Blackwell inputs still dispatch to flash_attn_func for auto and fa4 while honoring sdpa."""
    calls: list[bool] = []

    def fake_flash_attn(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        calls.append(causal)
        return torch.empty_like(query)

    monkeypatch.setattr(sglang_model.torch.version, "hip", None)
    monkeypatch.setattr(
        sglang_model.torch.cuda,
        "get_device_capability",
        lambda device=None: capability,
    )
    monkeypatch.setattr(sglang_model, "flash_attn_func", fake_flash_attn)
    with FakeTensorMode(), torch.no_grad():
        query = torch.empty(1, 7, 1, 64, device="cuda", dtype=torch.float16)
        key = torch.empty(1, 7, 1, 64, device="cuda", dtype=torch.float16)
        value = torch.empty(1, 7, 1, 64, device="cuda", dtype=torch.float16)
        auto_output = compute_whisper_encoder_attention(query, key, value, "auto")
        fa4_output = compute_whisper_encoder_attention(query, key, value, "fa4")
        sdpa_output = compute_whisper_encoder_attention(query, key, value, "sdpa")

    assert calls == [False, False]
    assert auto_output.shape == fa4_output.shape == sdpa_output.shape == (1, 7, 1, 64)
