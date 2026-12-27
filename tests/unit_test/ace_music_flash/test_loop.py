# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5LinearDecoderLayer

from sglang_omni.models.ace_music_flash.loop import (
    expand_layer_types,
    logical_layer_layout,
)
from sglang_omni.models.ace_music_flash.sglang_model import AceMusicFlashTextForCausalLM


def test_depth_two_loop_reuses_the_eight_core_layers() -> None:
    layer_types = ["linear_attention", "full_attention"] * 12

    layout = logical_layer_layout(2)
    expanded = expand_layer_types(layer_types, 2)

    assert len(layout) == 32
    assert layout[:16] == tuple(range(16))
    assert layout[16:24] == tuple(range(8, 16))
    assert layout[24:] == tuple(range(16, 24))
    assert expanded[16:24] == layer_types[8:16]


def test_loop_layout_rejects_unsupported_depth() -> None:
    with pytest.raises(ValueError, match="Unsupported ACE loop depth"):
        logical_layer_layout(4)


def test_repeated_layers_share_forward_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def make_backbone(
        model: AceMusicFlashTextForCausalLM,
        config: SimpleNamespace,
        quant_config: None,
        prefix: str,
    ) -> None:
        torch.nn.Module.__init__(model)
        model.embed_tokens = torch.nn.Embedding(1, config.hidden_size)
        model.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(32))
        for layer_index in (8, 16):
            layer = Qwen3_5LinearDecoderLayer.__new__(Qwen3_5LinearDecoderLayer)
            torch.nn.Module.__init__(layer)
            layer.linear_attn = torch.nn.Module()
            conv = torch.nn.Conv1d(3, 3, 4, groups=3, bias=False)
            layer.linear_attn.conv1d = conv
            layer.linear_attn.attn = RadixLinearAttention(
                layer_index, 1, 1, 1, 1, 1, 1, conv_weights=conv.weight.view(3, 4)
            )
            layer.input_layernorm = GemmaRMSNorm(config.hidden_size)
            model.layers[layer_index] = layer

    monkeypatch.setattr(Qwen3_5ForCausalLM, "__init__", make_backbone)
    monkeypatch.setattr(
        "sglang_omni.models.ace_music_flash.sglang_model.get_model",
        lambda: SimpleNamespace(model_path=tmp_path, context_length=2),
    )
    loop_path = tmp_path / "loop"
    loop_path.mkdir()
    (loop_path / "config.json").write_text(
        json.dumps({"layout": [8, 8, 8], "depth": 2}), encoding="utf-8"
    )
    save_file(
        {
            "projection.weight": torch.eye(4),
            "log_a": torch.zeros(4),
            "dt_bias": torch.zeros(4),
        },
        loop_path / "weights.safetensors",
    )
    model = AceMusicFlashTextForCausalLM(SimpleNamespace(hidden_size=4))
    canonical, repeated = model.layers[8], model.layers[16]
    assert canonical is not repeated
    assert canonical.linear_attn.attn.layer_id != repeated.linear_attn.attn.layer_id
    assert canonical.linear_attn.conv1d.weight is repeated.linear_attn.conv1d.weight
    convolution = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with torch.no_grad():
        canonical.linear_attn.conv1d.weight.copy_(convolution.unsqueeze(1))
        norm_weight = canonical.input_layernorm.weight
        norm_weight.weight_loader(norm_weight, torch.full_like(norm_weight, 0.5))

    assert repeated.linear_attn.attn.layer_id == 16
    torch.testing.assert_close(repeated.linear_attn.attn.conv_weights, convolution)
    torch.testing.assert_close(
        repeated.input_layernorm.gemma_weight, torch.full_like(norm_weight, 1.5)
    )
