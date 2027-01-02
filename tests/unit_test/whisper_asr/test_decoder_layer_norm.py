from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import WhisperConfig

from sglang_omni.models.whisper_asr import sglang_model as whisper_sglang_model
from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperDecoder,
    WhisperDecoderLayerNorm,
    WhisperEncoder,
)


def make_config() -> WhisperConfig:
    return WhisperConfig(
        d_model=8,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        vocab_size=32,
        max_source_positions=8,
        max_target_positions=8,
    )


def test_flashinfer_layer_norm_is_decoder_only() -> None:
    config = make_config()
    encoder = WhisperEncoder(config)
    decoder = WhisperDecoder(config)
    decoder_layer = decoder.layers[0]

    assert type(encoder.layers[0].self_attn_layer_norm) is torch.nn.LayerNorm
    assert type(encoder.layers[0].final_layer_norm) is torch.nn.LayerNorm
    assert type(encoder.layer_norm) is torch.nn.LayerNorm
    assert isinstance(decoder_layer.self_attn_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder_layer.encoder_attn_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder_layer.final_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder.layer_norm, WhisperDecoderLayerNorm)


def test_decoder_layer_norm_cpu_fallback_matches_pytorch() -> None:
    layer_norm = WhisperDecoderLayerNorm(8)
    hidden_states = torch.randn(3, 8)

    actual = layer_norm(hidden_states)
    expected = F.layer_norm(
        hidden_states,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="FlashInfer LayerNorm path is CUDA-only",
)
def test_decoder_layer_norm_traces_native_layer_norm_on_cuda_when_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiling WhisperDecoderLayerNorm on CUDA float16 inputs traces without graph-breaking on FlashInfer."""
    torch.manual_seed(0)
    monkeypatch.delenv("FLASHINFER_USE_CUDA_NORM", raising=False)
    layer_norm = WhisperDecoderLayerNorm(8, device="cuda", dtype=torch.float16)
    hidden_states = torch.randn(3, 8, device="cuda", dtype=torch.float16)
    expected = F.layer_norm(
        hidden_states,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )

    calls = 0

    def recording_flashinfer_norm(
        input_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return F.layer_norm(input_states, (weight.shape[0],), weight, bias, epsilon)

    monkeypatch.setattr(
        whisper_sglang_model, "flashinfer_layer_norm", recording_flashinfer_norm
    )
    eager_actual = layer_norm(hidden_states)
    assert calls == 1
    torch.testing.assert_close(eager_actual, expected)

    monkeypatch.setattr(whisper_sglang_model, "flashinfer_layer_norm", pytest.fail)
    compiled_actual = torch.compile(layer_norm, fullgraph=True)(hidden_states)
    torch.testing.assert_close(compiled_actual, expected, rtol=1e-3, atol=1e-3)


def test_decoder_layer_norm_skips_flashinfer_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROCm float16 tensors report is_cuda=True and must not enter CUDA-only FlashInfer LayerNorm."""
    monkeypatch.setattr(whisper_sglang_model.torch.version, "hip", "7.2.53211")
    monkeypatch.delenv("FLASHINFER_USE_CUDA_NORM", raising=False)
    monkeypatch.setattr(whisper_sglang_model, "flashinfer_layer_norm", pytest.fail)

    with FakeTensorMode(), torch.no_grad():
        layer_norm = WhisperDecoderLayerNorm(8, device="cuda", dtype=torch.float16)
        hidden_states = torch.empty(3, 8, device="cuda", dtype=torch.float16)
        output = layer_norm(hidden_states)

    assert output.shape == (3, 8)
    assert output.dtype == torch.float16
    assert output.device.type == "cuda"


def test_decoder_layer_norm_uses_flashinfer_on_cuda_when_hip_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-HIP CUDA float16 inputs still route to FlashInfer LayerNorm when available."""
    calls: list[float] = []

    def fake_flashinfer_layer_norm(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        assert weight.shape == bias.shape == (hidden_states.shape[-1],)
        calls.append(eps)
        return torch.empty_like(hidden_states)

    monkeypatch.setattr(whisper_sglang_model.torch.version, "hip", None)
    monkeypatch.delenv("FLASHINFER_USE_CUDA_NORM", raising=False)
    monkeypatch.setattr(
        whisper_sglang_model, "flashinfer_layer_norm", fake_flashinfer_layer_norm
    )

    with FakeTensorMode(), torch.no_grad():
        layer_norm = WhisperDecoderLayerNorm(8, device="cuda", dtype=torch.float16)
        hidden_states = torch.empty(3, 8, device="cuda", dtype=torch.float16)
        output = layer_norm(hidden_states)

    assert calls == [layer_norm.eps]
    assert output.shape == (3, 8)
    assert output.dtype == torch.float16
