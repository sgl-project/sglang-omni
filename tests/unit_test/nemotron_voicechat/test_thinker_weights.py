# SPDX-License-Identifier: Apache-2.0
"""The thinker's checkpoint stream with BF16 and with INT8 weights."""

import pytest
import torch

from sglang_omni.models.nemotron_voicechat.thinker import (
    FUNCTION_HEAD_KEY,
    NemotronVoiceChatForCausalLM,
    quantize_weight_int8,
)

LAYER = "stt_model.llm.layers.3.mixer."
QUANTIZED = (
    "in_proj",
    "out_proj",
    "up_proj",
    "down_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


def stream(quantizes_int8: bool) -> tuple[list[str], dict[str, torch.Tensor]]:
    model = object.__new__(NemotronVoiceChatForCausalLM)
    torch.nn.Module.__init__(model)
    model.quantizes_int8 = quantizes_int8
    function_head = torch.nn.Parameter(torch.zeros(2, 3))
    checkpoint = [
        *((f"{LAYER}{name}.weight", make_weight()) for name in QUANTIZED),
        (f"{LAYER}in_proj.bias", torch.ones(4)),
        (f"{LAYER}conv1d.weight", torch.ones(4, 1, 4)),
        (f"{LAYER}norm.weight", torch.ones(4)),
        ("stt_model.embed_tokens.weight", torch.ones(2, 3)),
        ("stt_model.lm_head.weight", torch.ones(2, 3)),
        (FUNCTION_HEAD_KEY, torch.ones(2, 3)),
        ("tts_model.unused.weight", torch.ones(1)),
    ]
    streamed = list(
        model.backbone_weights_stream(
            {"function_head.weight": function_head}, iter(checkpoint)
        )
    )
    assert torch.equal(function_head.data, torch.ones(2, 3))
    return [name for name, _ in streamed], dict(streamed)


def make_weight() -> torch.Tensor:
    return torch.randn(
        4, 64, generator=torch.Generator().manual_seed(0), dtype=torch.float32
    ).bfloat16()


def test_int8_rows_restore_the_weight_within_half_a_step() -> None:
    weight = make_weight()
    weight[1] *= 100
    weight[2] = 0
    rows, scale = quantize_weight_int8(weight)
    assert rows.dtype == torch.int8 and scale.shape == (4, 1)
    assert rows[[0, 1, 3]].abs().amax(dim=1).tolist() == [127, 127, 127]
    assert not rows[2].any() and (scale > 0).all()
    assert ((rows * scale - weight.float()).abs() <= scale * 0.501).all()


def test_only_linear_weights_become_int8_and_carry_a_scale() -> None:
    names, tensors = stream(quantizes_int8=True)
    int8_names = [name for name in names if tensors[name].dtype == torch.int8]
    assert int8_names == [
        f"backbone.layers.3.mixer.{name}.weight" for name in QUANTIZED
    ]
    assert [name for name in names if name.endswith("_scale")] == [
        f"{name}_scale" for name in int8_names
    ]


@pytest.mark.parametrize("name", QUANTIZED)
def test_bf16_stream_passes_the_checkpoint_weight_on(name: str) -> None:
    names, tensors = stream(quantizes_int8=False)
    assert not [name for name in names if name.endswith("_scale")]
    assert torch.equal(tensors[f"backbone.layers.3.mixer.{name}.weight"], make_weight())
