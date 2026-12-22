# SPDX-License-Identifier: Apache-2.0
"""Expert weights stored in NVFP4 load as the bf16 weights they stand for."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.zonos3.nvfp4 import (
    E2M1_MAGNITUDES,
    GROUP_SIZE,
    dequantize_nvfp4,
    plain_expert_weights,
)

EXPERTS = 18
ROWS = 3
COLUMNS = 2 * GROUP_SIZE
MATRIX_NAME = "layers.1.feed_forward.experts.gate_up_proj"


def stored_matrix() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random codes with their packed bytes, block scales and expert scales."""
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(
        0, 16, (EXPERTS, ROWS, COLUMNS), generator=generator, dtype=torch.uint8
    )
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    block_scale = (
        torch.rand(EXPERTS, ROWS, COLUMNS // GROUP_SIZE, generator=generator) + 0.5
    ).to(torch.float8_e4m3fn)
    global_scale = torch.rand(EXPERTS, generator=generator) * 0.01 + 0.001
    return codes, packed, block_scale, global_scale


def test_dequantize_nvfp4_matches_each_element() -> None:
    codes, packed, block_scale, global_scale = stored_matrix()
    weight = dequantize_nvfp4(packed, block_scale, global_scale, torch.device("cpu"))
    assert weight.shape == (EXPERTS, ROWS, COLUMNS)
    assert weight.dtype == torch.bfloat16
    expected = torch.empty(EXPERTS, ROWS, COLUMNS)
    for expert in range(EXPERTS):
        for row in range(ROWS):
            for column in range(COLUMNS):
                code = int(codes[expert, row, column])
                sign = -1.0 if code & 8 else 1.0
                scale = float(
                    block_scale[expert, row, column // GROUP_SIZE].float()
                ) * float(global_scale[expert])
                expected[expert, row, column] = sign * E2M1_MAGNITUDES[code & 7] * scale
    torch.testing.assert_close(weight.float(), expected.to(torch.bfloat16).float())


def test_plain_expert_weights_joins_a_stored_matrix() -> None:
    codes, packed, block_scale, global_scale = stored_matrix()
    norm = torch.ones(4)
    names = [
        name
        for name, tensor in plain_expert_weights(
            [
                (f"{MATRIX_NAME}_global_scale", global_scale),
                ("layers.1.ffn_norm.weight", norm),
                (f"{MATRIX_NAME}_block_scale", block_scale),
                (f"{MATRIX_NAME}_packed", packed),
            ],
            torch.device("cpu"),
        )
    ]
    assert names == ["layers.1.ffn_norm.weight", MATRIX_NAME]


def test_plain_expert_weights_refuses_a_partial_matrix() -> None:
    codes, packed, block_scale, global_scale = stored_matrix()
    with pytest.raises(ValueError, match="missing NVFP4 tensors"):
        list(
            plain_expert_weights(
                [(f"{MATRIX_NAME}_packed", packed)], torch.device("cpu")
            )
        )
