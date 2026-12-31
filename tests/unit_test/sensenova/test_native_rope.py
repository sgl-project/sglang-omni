# SPDX-License-Identifier: Apache-2.0
"""Check the rotary tables consumed by each decoder layer."""

from contextlib import ExitStack
from unittest.mock import patch

import pytest

pytest.importorskip("sglang")

import torch

from sglang_omni.vendor.sensenova_u1 import modeling_qwen3
from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    torch_fused_op_backend,
)


@pytest.mark.parametrize("generation", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
@torch.inference_mode()
def test_rotary_tables_per_forward(generation: bool, batch_size: int) -> None:
    with torch_fused_op_backend(), ExitStack() as stack:
        decoder = tiny_sensenova_model(num_hidden_layers=3).language_model.model
        hidden = torch.randn(batch_size, 5, 32)
        positions = torch.arange(5) * torch.tensor([[1], [2], [3]])
        if batch_size == 2:
            positions = torch.stack((positions, positions.flip(-1)))
        else:
            pass

        builds = []
        for layer in decoder.layers:
            attention = layer.self_attn
            for rotary in (attention.rotary_emb, attention.rotary_emb_hw):
                stack.enter_context(
                    rotary.register_forward_hook(
                        lambda module, args, output: builds.append(module)
                    )
                )

        first = decoder.layers[0].self_attn
        for indexes in (positions, positions.square()):
            temporal, height, width = indexes.reshape(batch_size, 3, -1).unbind(1)
            expected = [
                first.rotary_emb(hidden, temporal),
                first.rotary_emb_hw(hidden, height),
                first.rotary_emb_hw(hidden, width),
            ]
            builds.clear()
            with patch.object(
                modeling_qwen3,
                "apply_rotary_pos_emb",
                wraps=modeling_qwen3.apply_rotary_pos_emb,
            ) as apply:
                decoder(
                    inputs_embeds=hidden,
                    indexes=indexes,
                    image_gen_indicators=torch.full((batch_size, 5), generation),
                    attention_mask={"full_attention": None},
                    use_cache=False,
                )
            assert len(builds) == 3
            actual = [call.args[2:4] for call in apply.call_args_list]
            torch.testing.assert_close(
                actual, expected * len(decoder.layers), rtol=0, atol=0
            )
