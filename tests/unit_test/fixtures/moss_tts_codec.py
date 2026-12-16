# SPDX-License-Identifier: Apache-2.0
"""Small MOSS codec for streaming tests."""

from __future__ import annotations

import torch

from sglang_omni.models.moss_tts.audio_tokenizer import MossAudioTokenizerVocoder


def tiny_repository_vocoder(
    *,
    positional_embedding: str = "rope",
    context_duration: float = 4.0,
    head_dim: int = 2,
) -> MossAudioTokenizerVocoder:
    config = {
        "sampling_rate": 8,
        "downsample_rate": 1,
        "number_channels": 1,
        "enable_channel_interleave": False,
        "quantizer_kwargs": {
            "input_dim": 4,
            "rvq_dim": 4,
            "output_dim": 4,
            "num_quantizers": 1,
            "codebook_size": 8,
            "codebook_dim": 4,
            "quantizer_type": "rlfq",
        },
        "decoder_kwargs": [
            {
                "module_type": "Transformer",
                "input_dimension": 4,
                "output_dimension": 4,
                "d_model": 2 * head_dim,
                "num_heads": 2,
                "num_layers": 1,
                "dim_feedforward": 8,
                "causal": True,
                "positional_embedding": positional_embedding,
                "max_period": 10_000,
                "positional_scale": 1.0,
                "norm": "layer_norm",
                "gating": "none",
                "context_duration": context_duration,
            }
        ],
    }
    torch.manual_seed(7)
    model = MossAudioTokenizerVocoder(
        config,
        parameter_device="cpu",
        decoder_dtype=torch.float32,
        compute_dtype=torch.float32,
        attention_backend="sdpa",
    )
    model.eval()
    return model
