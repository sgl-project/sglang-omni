from __future__ import annotations

import torch
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import (
    WhisperEncoder as ReferenceWhisperEncoder,
)

from sglang_omni.models.whisper_asr.sglang_model import WhisperEncoder


def tiny_config() -> WhisperConfig:
    return WhisperConfig(
        d_model=16,
        encoder_layers=3,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        num_mel_bins=8,
        max_source_positions=12,
        encoder_attention_backend="sdpa",
    )


def load_reference_weights(
    encoder: WhisperEncoder, reference: ReferenceWhisperEncoder
) -> None:
    """Copy the Transformers encoder into ours, fusing Q/K/V the way the checkpoint loader does."""
    ours = encoder.state_dict()
    with torch.no_grad():
        for name, tensor in reference.state_dict().items():
            if ".self_attn." in name and name.rsplit(".", 2)[-2] in (
                "q_proj",
                "k_proj",
                "v_proj",
            ):
                continue
            else:
                ours[name].copy_(tensor)
        width = encoder.config.d_model
        for index, layer in enumerate(reference.layers):
            fused = encoder.layers[index].self_attn.qkv_proj
            attention = layer.self_attn
            fused.weight.copy_(
                torch.cat(
                    [
                        attention.q_proj.weight,
                        attention.k_proj.weight,
                        attention.v_proj.weight,
                    ]
                )
            )
            fused.bias.zero_()
            fused.bias[:width].copy_(attention.q_proj.bias)
            fused.bias[2 * width :].copy_(attention.v_proj.bias)


def test_encoder_layers_see_contiguous_hidden_states() -> None:
    """The conv output is permuted to [B, T, C] once, not carried as a strided view through every layer."""
    encoder = WhisperEncoder(tiny_config()).eval()
    layouts = []
    for target in [*encoder.layers, encoder.layer_norm]:
        target.register_forward_pre_hook(
            lambda module, args: layouts.append(args[0].is_contiguous())
        )
    with torch.no_grad():
        encoder(torch.randn(2, 8, 24))
    assert layouts == [True] * (len(encoder.layers) + 1)


def test_encoder_matches_transformers_reference() -> None:
    """The layout change keeps the encoder output equal to the Transformers implementation."""
    torch.manual_seed(7)
    config = tiny_config()
    reference = ReferenceWhisperEncoder(config).eval()
    encoder = WhisperEncoder(config).eval()
    load_reference_weights(encoder, reference)
    features = torch.randn(2, 8, 24)
    with torch.no_grad():
        expected = reference(features).last_hidden_state
        actual = encoder(features)
    torch.testing.assert_close(actual, expected)
