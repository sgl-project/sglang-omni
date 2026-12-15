# SPDX-License-Identifier: Apache-2.0
"""Shared tiny-package builders for CPU-only Index-Omni unit tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

MINIMAL_TEXT_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5_text",
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "vocab_size": 32,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
    "layer_types": ["full_attention"],
    "full_attention_interval": 1,
    "attn_output_gate": True,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 4,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_value_head_dim": 4,
    "mlp_only_layers": [],
}
MINIMAL_VISION_CONFIG: dict[str, object] = {
    "model_type": "qwen3_5_vision",
    "depth": 1,
    "hidden_size": 8,
    "hidden_act": "gelu_pytorch_tanh",
    "intermediate_size": 16,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 2,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 8,
    "num_position_embeddings": 4,
    "initializer_range": 0.02,
    "deepstack_visual_indexes": [],
}
MINIMAL_AUDIO_CONFIG: dict[str, object] = {
    "model_type": "qwen3_omni_moe_audio_encoder",
    "activation_dropout": 0,
    "activation_function": "gelu",
    "attention_dropout": 0,
    "conv_chunksize": 16,
    "d_model": 16,
    "downsample_hidden_size": 8,
    "dropout": 0,
    "encoder_attention_heads": 2,
    "encoder_ffn_dim": 32,
    "encoder_layers": 1,
    "max_source_positions": 128,
    "n_window": 50,
    "n_window_infer": 800,
    "num_mel_bins": 8,
    "output_dim": 8,
    "scale_embedding": False,
}
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def write_json_file(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_tensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {name: tensor.contiguous() for name, tensor in tensors.items()}
    save_file(contiguous, str(path))


def write_tokenizer_placeholders(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        path = root / name
        if name.endswith(".json"):
            path.write_text("{}\n", encoding="utf-8")
        else:
            path.write_text("", encoding="utf-8")


def build_omni_package(
    root: Path,
    *,
    text_config: dict[str, object] | None = None,
    vision_config: dict[str, object] | None = None,
    audio_config: dict[str, object] | None = None,
    model_tensors: dict[str, torch.Tensor] | None = None,
    audio_tensors: dict[str, torch.Tensor] | None = None,
    root_config: dict[str, object] | None = None,
    language_config: dict[str, object] | None = None,
    split_shards: bool = False,
) -> Path:
    text = dict(text_config if text_config is not None else MINIMAL_TEXT_CONFIG)
    vision = dict(vision_config if vision_config is not None else MINIMAL_VISION_CONFIG)
    audio = dict(audio_config if audio_config is not None else MINIMAL_AUDIO_CONFIG)
    if root_config is None:
        root_config = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "image_token_id": 10,
            "video_token_id": 11,
            "vision_start_token_id": 12,
            "vision_end_token_id": 13,
            "tie_word_embeddings": False,
            "text_config": text,
            "vision_config": vision,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "ignore": ["lm_head"],
            },
        }
    else:
        pass
    write_json_file(root / "config.json", root_config)
    if language_config is not None:
        write_json_file(root / "language" / "config.json", language_config)
    else:
        pass
    write_json_file(
        root / "audio" / "native-omni-config.json",
        {"thinker_config": {"audio_config": audio}},
    )
    write_tokenizer_placeholders(root)
    if model_tensors is None:
        model_tensors = {
            "model.language_model.embed_tokens.weight": torch.zeros(4, 4),
            "lm_head.weight": torch.zeros(4, 4),
            "model.visual.patch_embed.proj.weight": torch.zeros(4, 4),
            "model.visual.blocks.0.attn.qkv.weight": torch.zeros(8, 4),
        }
    else:
        pass
    if audio_tensors is None:
        audio_tensors = {
            "audio_model.conv2d1.weight": torch.zeros(4, 4),
            "connector.proj.weight": torch.zeros(4, 4),
        }
    else:
        pass
    if split_shards:
        names = sorted(model_tensors)
        half = max(1, len(names) // 2)
        save_tensors(
            root / "model-00001-of-00002.safetensors",
            {name: model_tensors[name] for name in names[:half]},
        )
        second = {name: model_tensors[name] for name in names[half:]}
        if second:
            save_tensors(root / "model-00002-of-00002.safetensors", second)
        else:
            pass
    else:
        save_tensors(root / "model.safetensors", model_tensors)
    save_tensors(root / "audio" / "audio.safetensors", audio_tensors)
    return root


@pytest.fixture
def make_omni_package():
    return build_omni_package
