# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MiniCPM-o vision weight keys in old and final checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from sglang_omni.models.minicpm_o.components.canvas_vision import CanvasPatchMerger
from sglang_omni.models.minicpm_o.components.image_encoder import (
    drop_dead_vit_merger_weights,
    load_window_merger_weights,
    remap_resampler_weights,
    split_vit_merger_weights,
    vision_config_object,
    vision_insert_layer_id,
)
from sglang_omni.models.minicpm_o.hf_config import MiniCPMOConfig

# The 16 vpm.vit_merger keys in the final checkpoint, without the module prefix.
FINAL_MERGER_KEYS = (
    "layer_norm1.bias",
    "layer_norm1.weight",
    "linear_1.bias",
    "linear_1.weight",
    "linear_2.bias",
    "linear_2.weight",
    "pre_norm.bias",
    "pre_norm.weight",
    "self_attn.k_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.out_proj.bias",
    "self_attn.out_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.v_proj.weight",
)
# The old checkpoint's top-level vit_merger adds these unused module keys.
DEAD_MERGER_KEYS = (
    "layer_norm2.bias",
    "layer_norm2.weight",
    "mlp.fc1.bias",
    "mlp.fc1.weight",
    "mlp.fc2.bias",
    "mlp.fc2.weight",
)
FINAL_RESAMPLER_KEYS = (
    "mlp.0.linear_1.bias",
    "mlp.0.linear_1.weight",
    "mlp.0.linear_2.bias",
    "mlp.0.linear_2.weight",
    "mlp.0.pre_norm.bias",
    "mlp.0.pre_norm.weight",
)


def test_split_vit_merger_weights_keeps_tower_and_extracts_inline_merger() -> None:
    weights = {
        "embeddings.patch_embedding.weight": torch.zeros(1),
        "encoder.layers.0.self_attn.q_proj.weight": torch.zeros(2),
        "vit_merger.self_attn.q_proj.weight": torch.zeros(3),
    }
    tower_weights, merger_weights = split_vit_merger_weights(weights)
    assert set(tower_weights) == {
        "embeddings.patch_embedding.weight",
        "encoder.layers.0.self_attn.q_proj.weight",
    }
    assert set(merger_weights) == {"self_attn.q_proj.weight"}


def test_dead_vit_merger_keys_are_dropped_from_the_old_layout() -> None:
    old_weights = {
        name: torch.zeros(1) for name in (*FINAL_MERGER_KEYS, *DEAD_MERGER_KEYS)
    }
    kept = drop_dead_vit_merger_weights(old_weights)
    assert set(kept) == set(FINAL_MERGER_KEYS)


def test_final_vit_merger_keys_pass_through_unchanged() -> None:
    final_weights = {name: torch.zeros(1) for name in FINAL_MERGER_KEYS}
    assert set(drop_dead_vit_merger_weights(final_weights)) == set(FINAL_MERGER_KEYS)


def test_old_resampler_keys_are_renamed_to_the_final_linear_names() -> None:
    old_weights = {
        "mlp.0.pre_norm.bias": torch.zeros(1),
        "mlp.0.pre_norm.weight": torch.zeros(1),
        "mlp.0.mlp.0.bias": torch.zeros(1),
        "mlp.0.mlp.0.weight": torch.zeros(1),
        "mlp.0.mlp.2.bias": torch.zeros(1),
        "mlp.0.mlp.2.weight": torch.zeros(1),
    }
    assert set(remap_resampler_weights(old_weights)) == set(FINAL_RESAMPLER_KEYS)


def test_window_merger_weights_prefer_the_inline_vpm_copy(monkeypatch) -> None:
    import sglang_omni.models.minicpm_o.components.image_encoder as image_encoder

    inline_weights = {
        "self_attn.q_proj.weight": torch.zeros(1),
        "mlp.fc1.weight": torch.zeros(1),
    }

    def unexpected_load(*args, **kwargs):
        raise AssertionError("should not load top-level vit_merger weights")

    monkeypatch.setattr(image_encoder, "load_weights_by_prefix", unexpected_load)
    weights = load_window_merger_weights("checkpoint", inline_weights)
    assert set(weights) == {"self_attn.q_proj.weight"}


def test_window_merger_weights_fall_back_to_old_top_level_keys(monkeypatch) -> None:
    import sglang_omni.models.minicpm_o.components.image_encoder as image_encoder

    old_weights = {
        name: torch.zeros(1) for name in (*FINAL_MERGER_KEYS, *DEAD_MERGER_KEYS)
    }
    calls: list[tuple[str, tuple[str, ...]]] = []

    def load_by_prefix(model_dir, *, prefix):
        calls.append((model_dir, prefix))
        return old_weights

    monkeypatch.setattr(image_encoder, "load_weights_by_prefix", load_by_prefix)
    weights = load_window_merger_weights("checkpoint", {})
    assert calls == [("checkpoint", ("vit_merger.",))]
    assert set(weights) == set(FINAL_MERGER_KEYS)


def test_final_resampler_keys_pass_through_unchanged() -> None:
    final_weights = {name: torch.zeros(1) for name in FINAL_RESAMPLER_KEYS}
    assert set(remap_resampler_weights(final_weights)) == set(FINAL_RESAMPLER_KEYS)


def resampler_state_dict(
    merger: CanvasPatchMerger, *, legacy: bool
) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, tensor in merger.state_dict().items():
        if legacy:
            name = name.replace(".linear_1.", ".mlp.0.").replace(
                ".linear_2.", ".mlp.2."
            )
        else:
            pass
        state[name] = tensor.clone()
    return state


def test_canvas_patch_merger_strictly_loads_old_and_final_key_layouts() -> None:
    torch.manual_seed(0)
    reference = CanvasPatchMerger(hidden_size=4, llm_embed_dim=6)
    rows = [(torch.randn(3, 16), torch.randn(3))]
    with torch.no_grad():
        expected = reference(rows)
    for legacy in (False, True):
        state_dict = resampler_state_dict(reference, legacy=legacy)
        loaded = CanvasPatchMerger(hidden_size=4, llm_embed_dim=6)
        loaded.load_state_dict(remap_resampler_weights(state_dict), strict=True)
        with torch.no_grad():
            assert torch.equal(loaded(rows), expected)


def test_final_vision_config_reads_window_kernel_and_insert_layer() -> None:
    config = MiniCPMOConfig.from_dict(
        {
            "version": "5.0",
            "attention_bias": False,
            "text_model_type": "qwen3_5_moe_text",
            "insert_layer_id": 6,
            "vision_config": {
                "model_type": "minicpmv4_7_vision",
                "hidden_size": 1152,
                "insert_layer_id": 6,
                "window_kernel_size": [2, 2],
            },
        }
    )
    vision_config = vision_config_object(config)
    assert vision_config.model_type == "minicpmv4_7_vision"
    assert vision_config.window_kernel_size == [2, 2]
    assert vision_insert_layer_id(config) == 6


def test_old_vision_config_uses_the_top_level_insert_layer_id() -> None:
    config = MiniCPMOConfig.from_dict(
        {
            "version": "4.6",
            "insert_layer_id": 6,
            "vision_model_type": "uhd_mlp_insert_window_attention_ViTmlp_4_4",
            "vision_config": {
                "model_type": "siglip_vision_model",
                "hidden_size": 1152,
            },
        }
    )
    assert vision_insert_layer_id(config) == 6


def test_vision_insert_layer_id_prefers_top_level_then_vision_config() -> None:
    both = MiniCPMOConfig.from_dict(
        {"insert_layer_id": 6, "vision_config": {"insert_layer_id": 4}}
    )
    assert vision_insert_layer_id(both) == 6
    nested_only = MiniCPMOConfig.from_dict({"vision_config": {"insert_layer_id": 4}})
    assert vision_insert_layer_id(nested_only) == 4


def test_final_config_file_loads_through_from_pretrained(tmp_path: Path) -> None:
    config_data = {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "version": "5.0",
        "attention_bias": False,
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "insert_layer_id": 6,
        "downsample_mode": "16x",
        "vision_config": {
            "model_type": "minicpmv4_7_vision",
            "hidden_size": 1152,
            "insert_layer_id": 6,
            "window_kernel_size": [2, 2],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config_data), encoding="utf-8")
    config = MiniCPMOConfig.from_pretrained(str(tmp_path), local_files_only=True)
    assert config.version == "5.0"
    assert vision_insert_layer_id(config) == 6
    assert vision_config_object(config).window_kernel_size == [2, 2]
