# SPDX-License-Identifier: Apache-2.0
"""Tiny ELLSA 2 generator and motion tokenizers on any device, with random codebooks."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, Qwen2Config

from sglang_omni.models.ellsa2.generator import Ellsa2Generator
from sglang_omni.models.ellsa2.loading import BACKBONE_PREFIX
from sglang_omni.models.ellsa2.motion import Tokenizers
from sglang_omni.models.ellsa2.rvq import RVQVAE, FlameTokenizer

UPPER_FEATURES = 78
HAND_FEATURES = 180
EXPRESSION_FEATURES = 100
MOUTH_RANK = 8
GESTURE_QUANTIZERS = 6
NONMOUTH_QUANTIZERS = 4
MOUTH_QUANTIZERS = 2
GESTURE_CONTEXT_FRAMES = 300
EXPRESSION_CONTEXT_FRAMES = 240


def tiny_backbone_config() -> Qwen2Config:
    return Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=512,
    )


def tiny_encoder_config(attn_implementation: str = "sdpa") -> LlamaConfig:
    return LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=1,
        max_position_embeddings=512,
        hidden_act="gelu",
        attn_implementation=attn_implementation,
    )


def tiny_generator() -> Ellsa2Generator:
    torch.manual_seed(0)
    generator = Ellsa2Generator(tiny_backbone_config(), tiny_encoder_config())
    generator.restore_rope_precision()
    return generator.eval()


def write_tiny_generator(directory: Path) -> None:
    generator = tiny_generator()
    tiny_backbone_config().save_pretrained(directory)
    save_file(
        {
            (
                BACKBONE_PREFIX + name.removeprefix("backbone.")
                if name.startswith("backbone.")
                else name
            ): tensor
            for name, tensor in generator.state_dict().items()
        },
        directory / "model.safetensors",
    )


def random_codebooks(model: torch.nn.Module) -> None:
    for name, buffer in model.named_buffers():
        if name.endswith("codebook"):
            buffer.normal_()
        else:
            pass


def tiny_tokenizers() -> Tokenizers:
    torch.manual_seed(0)
    flame = FlameTokenizer(
        torch.linalg.qr(torch.randn(EXPRESSION_FEATURES, MOUTH_RANK))[0],
        torch.zeros(EXPRESSION_FEATURES, 1),
        NONMOUTH_QUANTIZERS,
        MOUTH_QUANTIZERS,
        EXPRESSION_CONTEXT_FRAMES,
    )
    tokenizers = Tokenizers(
        upper=RVQVAE(UPPER_FEATURES, GESTURE_QUANTIZERS, GESTURE_CONTEXT_FRAMES),
        hands=RVQVAE(HAND_FEATURES, GESTURE_QUANTIZERS, GESTURE_CONTEXT_FRAMES),
        flame=flame,
    )
    for model in (tokenizers.upper, tokenizers.hands, tokenizers.flame):
        random_codebooks(model.eval())
    return tokenizers
