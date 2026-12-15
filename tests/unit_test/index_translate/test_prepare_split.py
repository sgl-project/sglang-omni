# SPDX-License-Identifier: Apache-2.0
"""Checkpoint view generation tests with tiny dummy safetensors."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.index_translate.checkpoint_omni import (
    prepare_split_views,
    read_json_object,
)
from sglang_omni.models.index_translate.constants import (
    OMNI_DENSE_THINKER_ARCH,
    OMNI_MOE_THINKER_ARCH,
)
from sglang_omni.models.index_translate.omni.audio_input_rows import (
    AUDIO_INPUT_ROWS_FILENAME,
    AUDIO_INPUT_ROWS_METADATA_FILENAME,
    AUDIO_INPUT_ROWS_TENSOR_NAME,
)


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_dense_layout_generates_filtered_component_views(tmp_path, make_omni_package):
    package = make_omni_package(tmp_path / "Index-Translate-omni-2B-FP8")
    views = prepare_split_views(package)

    assert views.root == package / "sglang_split_view"
    assert views.thinker_architecture == OMNI_DENSE_THINKER_ARCH
    assert views.layout == "flat_root"

    preprocessing = read_json_object(views.preprocessing / "config.json")
    assert preprocessing["model_type"] == "qwen3_5"
    assert preprocessing["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert preprocessing["image_token_id"] == 10
    assert preprocessing["video_token_id"] == 11
    assert preprocessing["vision_start_token_id"] == 12
    assert preprocessing["vision_config"]["model_type"] == "qwen3_5_vision"
    assert "quantization_config" not in preprocessing

    language = read_json_object(views.language / "config.json")
    assert language["architectures"] == [OMNI_DENSE_THINKER_ARCH]
    assert language["model_type"] == "qwen3_5_text"
    assert language["quantization_config"]["quant_method"] == "compressed-tensors"

    language_index = read_json_object(views.language / "model.safetensors.index.json")
    assert set(language_index["weight_map"]) == {
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
    }
    assert set(language_index["weight_map"].values()) == {"model.safetensors"}
    assert (views.language / "model.safetensors").is_symlink()

    vision = read_json_object(views.vision / "config.json")
    assert vision["model_type"] == "qwen3_5_vision"
    vision_index = read_json_object(views.vision / "model.safetensors.index.json")
    assert set(vision_index["weight_map"]) == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.patch_embed.proj.weight",
    }

    audio = read_json_object(views.audio / "config.json")
    assert audio["model_type"] == "qwen3_omni_moe_audio_encoder"
    audio_index = read_json_object(views.audio / "model.safetensors.index.json")
    assert set(audio_index["weight_map"]) == {
        "audio_model.conv2d1.weight",
        "connector.proj.weight",
    }
    assert set(audio_index["weight_map"].values()) == {"audio.safetensors"}
    assert (views.audio / "audio.safetensors").is_symlink()

    assert (views.preprocessing / "tokenizer.json").is_symlink()
    assert (views.language / "tokenizer.json").is_symlink()
    assert (views.preprocessing / "preprocessor_config.json").is_symlink()
    assert not (views.language / AUDIO_INPUT_ROWS_METADATA_FILENAME).exists()

    manifest = read_json_object(views.manifest)
    assert manifest["layout"] == "flat_root"
    assert manifest["thinker_architecture"] == OMNI_DENSE_THINKER_ARCH
    assert manifest["weights"]["language"]["tensors"] == 2
    assert manifest["weights"]["vision"]["tensors"] == 2
    assert manifest["weights"]["audio"]["tensors"] == 2

    again = prepare_split_views(package)
    assert again == views
    assert (
        read_json_object(again.language / "model.safetensors.index.json")
        == language_index
    )


def test_audio_input_rows_metadata_links_official_asset(
    tmp_path,
    make_omni_package,
    monkeypatch,
) -> None:
    package = make_omni_package(tmp_path / "Index-Translate-omni-2B-FP8")
    source_rows = package / "audio" / AUDIO_INPUT_ROWS_FILENAME
    save_file(
        {AUDIO_INPUT_ROWS_TENSOR_NAME: torch.zeros(3, 8, dtype=torch.bfloat16)},
        str(source_rows),
    )
    vocabulary = {
        "<|audio_start|>": 248070,
        "<|audio_end|>": 248071,
        "<|audio_pad|>": 248076,
    }

    class StubTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return cls()

        def get_vocab(self):
            return dict(vocabulary)

    monkeypatch.setattr(
        "sglang_omni.models.index_translate.checkpoint_omni.AutoTokenizer",
        StubTokenizer,
    )
    views = prepare_split_views(package)
    metadata_path = views.language / AUDIO_INPUT_ROWS_METADATA_FILENAME
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["token_ids"] == [248070, 248071, 248076]
    rows_path = views.language / AUDIO_INPUT_ROWS_FILENAME
    assert rows_path.is_symlink()
    assert rows_path.resolve() == source_rows.resolve()


def test_audio_input_rows_metadata_skips_different_shape(
    tmp_path,
    make_omni_package,
) -> None:
    package = make_omni_package(tmp_path / "Index-Translate-omni-2B-FP8")
    save_file(
        {AUDIO_INPUT_ROWS_TENSOR_NAME: torch.zeros(3, 4, dtype=torch.bfloat16)},
        str(package / "audio" / AUDIO_INPUT_ROWS_FILENAME),
    )
    views = prepare_split_views(package)
    assert not (views.language / AUDIO_INPUT_ROWS_METADATA_FILENAME).exists()
    assert not (views.language / AUDIO_INPUT_ROWS_FILENAME).exists()


def test_flat_moe_layout_with_two_model_shards(tmp_path, make_omni_package):
    text_config = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 8,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
    }
    vision_config = {
        "model_type": "qwen3_5_moe_vision",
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
    }
    model_tensors = {
        "lm_head.weight": torch.zeros(4, 4),
        "model.language_model.embed_tokens.weight": torch.zeros(4, 4),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.zeros(4, 4),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.zeros(4, 4),
        "model.visual.patch_embed.proj.weight": torch.zeros(4, 4),
        "model.visual.blocks.0.attn.qkv.weight": torch.zeros(8, 4),
    }
    root_config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 10,
        "video_token_id": 11,
        "vision_start_token_id": 12,
        "vision_end_token_id": 13,
        "tie_word_embeddings": False,
        "text_config": text_config,
        "vision_config": vision_config,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "ignore": [
                "lm_head",
                "model.language_model.layers.0.mlp.experts",
                "model.visual.blocks.0.attn.qkv",
            ],
        },
    }
    package = make_omni_package(
        tmp_path / "Index-Translate-omni-35B-FP8",
        text_config=text_config,
        vision_config=vision_config,
        model_tensors=model_tensors,
        root_config=root_config,
        language_config=text_config,
        split_shards=True,
    )
    views = prepare_split_views(package)

    assert views.thinker_architecture == OMNI_MOE_THINKER_ARCH
    assert views.layout == "flat_root"
    preprocessing = read_json_object(views.preprocessing / "config.json")
    assert preprocessing["model_type"] == "qwen3_5_moe"
    assert preprocessing["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    assert preprocessing["vision_config"]["model_type"] == "qwen3_5_moe_vision"

    language = read_json_object(views.language / "config.json")
    assert language["architectures"] == [OMNI_MOE_THINKER_ARCH]
    assert language["model_type"] == "qwen3_5_moe_text"
    assert language["num_experts"] == 4
    assert language["quantization_config"]["ignore"] == [
        "lm_head",
        "model.layers.0.mlp.experts",
        "model.visual.blocks.0.attn.qkv",
    ]
    language_index = read_json_object(views.language / "model.safetensors.index.json")
    assert set(language_index["weight_map"]) == {
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.1.mlp.experts.gate_up_proj",
    }
    assert set(language_index["weight_map"].values()) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert (views.language / "model-00001-of-00002.safetensors").is_symlink()
    assert (views.language / "model-00002-of-00002.safetensors").is_symlink()

    vision_index = read_json_object(views.vision / "model.safetensors.index.json")
    assert set(vision_index["weight_map"]) == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.patch_embed.proj.weight",
    }


def test_35b_assets_vl_config_supplies_vision_and_token_ids(
    tmp_path, make_omni_package
):
    text_config = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 8,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
    }
    thinker_vision = {
        "model_type": "qwen3_omni_moe_vision_encoder",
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
        "deepstack_visual_indexes": [8, 16, 24],
    }
    root_config = {
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "image_token_id": 20,
            "video_token_id": 21,
            "vision_start_token_id": 22,
            "vision_end_token_id": 23,
            "vision_config": thinker_vision,
            "audio_config": {"model_type": "qwen3_omni_moe_audio_encoder"},
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "ignore": ["lm_head"],
        },
    }
    package = make_omni_package(
        tmp_path / "Index-Translate-omni-35B-FP8",
        text_config=text_config,
        vision_config=thinker_vision,
        root_config=root_config,
        language_config=text_config,
        split_shards=True,
    )
    asset_config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 30,
        "video_token_id": 31,
        "vision_start_token_id": 32,
        "vision_end_token_id": 33,
        "text_config": text_config,
        "vision_config": {
            **thinker_vision,
            "model_type": "qwen3_5_moe_vision",
            "deepstack_visual_indexes": [],
        },
    }
    write_json(
        package / "assets" / "35B" / "image_processor" / "config.json",
        asset_config,
    )
    views = prepare_split_views(package)

    assert views.thinker_architecture == OMNI_MOE_THINKER_ARCH
    preprocessing = read_json_object(views.preprocessing / "config.json")
    assert preprocessing["model_type"] == "qwen3_5_moe"
    assert preprocessing["image_token_id"] == 30
    assert preprocessing["vision_config"]["model_type"] == "qwen3_5_moe_vision"
    assert "quantization_config" not in preprocessing

    language = read_json_object(views.language / "config.json")
    assert language["architectures"] == [OMNI_MOE_THINKER_ARCH]
    assert language["quantization_config"]["quant_method"] == "compressed-tensors"


def test_35b_missing_assets_uses_thinker_vision_config(tmp_path, make_omni_package):
    text_config = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 8,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
    }
    thinker_vision = {
        "model_type": "qwen3_omni_moe_vision_encoder",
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
        "deepstack_visual_indexes": [8, 16, 24],
    }
    root_config = {
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "image_token_id": 20,
            "video_token_id": 21,
            "vision_start_token_id": 22,
            "vision_end_token_id": 23,
            "vision_config": thinker_vision,
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "ignore": ["lm_head"],
        },
    }
    package = make_omni_package(
        tmp_path / "Index-Translate-omni-35B-FP8",
        text_config=text_config,
        vision_config=thinker_vision,
        root_config=root_config,
        language_config=text_config,
        split_shards=True,
    )
    views = prepare_split_views(package)
    preprocessing = read_json_object(views.preprocessing / "config.json")
    assert preprocessing["model_type"] == "qwen3_5_moe"
    assert preprocessing["image_token_id"] == 20
    vision = read_json_object(views.vision / "config.json")
    assert vision["model_type"] == "qwen3_5_moe_vision"
    assert "deepstack_visual_indexes" not in vision
