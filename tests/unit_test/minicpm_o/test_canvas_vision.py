# SPDX-License-Identifier: Apache-2.0
"""Accelerator test for the MiniCPM-o 5.5 vision tower insertion."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.accelerator]


def build_config():
    from transformers import PretrainedConfig

    from sglang_omni.models.minicpm_o.components.image_encoder import init_sglang_tp

    init_sglang_tp()
    return PretrainedConfig.from_dict(
        {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 4,
            "layer_norm_eps": 1e-6,
            "attention_dropout": 0.0,
            "image_size": 224,
            "patch_size": 14,
            "num_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        }
    )


def small_weights(module: torch.nn.Module) -> None:
    """Give an unloaded module weights small enough to keep bfloat16 attention finite."""
    for parameter in module.parameters():
        parameter.data.normal_(0, 0.02)


def test_tower_merges_patches_after_the_inserted_layer() -> None:
    pytest.importorskip("sglang")
    from sglang.srt.models.idefics2 import Idefics2VisionTransformer

    from sglang_omni.models.minicpm_o.components.canvas_vision import (
        WindowMergeBlock,
        run_tower_with_insert,
    )
    from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
        image_patch_offsets,
    )

    config = build_config()
    tower = Idefics2VisionTransformer(config).to("cuda:0", dtype=torch.bfloat16)
    block = WindowMergeBlock(config).to("cuda:0", dtype=torch.bfloat16)
    small_weights(tower)
    small_weights(block)
    tgt_sizes = torch.tensor([[8, 8], [8, 16]], device="cuda:0")
    offsets = image_patch_offsets(tgt_sizes)
    packed = torch.randn(
        1, int(offsets[-1]), config.hidden_size, device="cuda:0", dtype=torch.bfloat16
    )

    merged = run_tower_with_insert(
        tower.encoder.layers, packed, tgt_sizes, offsets, block, insert_layer_id=1
    )

    # Both images halve in each direction: 8x8 and 8x16 become 4x4 and 4x8.
    assert tuple(merged.shape) == (1, 16 + 32, config.hidden_size)
    assert bool(torch.isfinite(merged).all())


def test_tower_without_a_block_keeps_every_patch() -> None:
    pytest.importorskip("sglang")
    from sglang.srt.models.idefics2 import Idefics2VisionTransformer

    from sglang_omni.models.minicpm_o.components.canvas_vision import (
        run_tower_with_insert,
    )
    from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
        image_patch_offsets,
    )

    config = build_config()
    tower = Idefics2VisionTransformer(config).to("cuda:0", dtype=torch.bfloat16)
    tgt_sizes = torch.tensor([[8, 8], [8, 16]], device="cuda:0")
    offsets = image_patch_offsets(tgt_sizes)
    packed = torch.randn(
        1, int(offsets[-1]), config.hidden_size, device="cuda:0", dtype=torch.bfloat16
    )

    out = run_tower_with_insert(tower.encoder.layers, packed, tgt_sizes, offsets, None)

    assert tuple(out.shape) == (1, 64 + 128, config.hidden_size)
