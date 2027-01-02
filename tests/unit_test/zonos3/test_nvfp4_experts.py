# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

from sglang_omni.models.zonos3.hf_export import training_weights
from sglang_omni.models.zonos3.nvfp4 import (
    BLOCK_SCALE_SUFFIX,
    GLOBAL_SCALE_SUFFIX,
    PACKED_SUFFIX,
)

EXPERTS, ROWS, COLUMNS = 2, 4, 32


def packed_matrix(name: str) -> dict[str, torch.Tensor]:
    return {
        name
        + PACKED_SUFFIX: torch.randint(
            0, 256, (EXPERTS, ROWS, COLUMNS // 2), dtype=torch.uint8
        ),
        name
        + BLOCK_SCALE_SUFFIX: torch.rand(EXPERTS, ROWS, COLUMNS // 16).to(
            torch.float8_e4m3fn
        ),
        name + GLOBAL_SCALE_SUFFIX: torch.rand(EXPERTS),
    }


@pytest.mark.parametrize(
    "stored_name",
    [
        "layers.3.feed_forward.experts.gate_up_proj",
        "model.layers.3.mlp.experts.gate_up_proj",
    ],
)
def test_packed_experts_keep_their_stored_tensors(stored_name: str) -> None:
    stored = packed_matrix(stored_name)
    kept = dict(
        training_weights(stored.items(), torch.device("cpu"), keep_packed_experts=True)
    )
    training_name = "layers.3.feed_forward.experts.gate_up_proj"
    assert set(kept) == {
        training_name + suffix
        for suffix in (PACKED_SUFFIX, BLOCK_SCALE_SUFFIX, GLOBAL_SCALE_SUFFIX)
    }
    for stored_tensor, kept_tensor in zip(stored.values(), kept.values()):
        assert kept_tensor is stored_tensor

    expanded = dict(training_weights(stored.items(), torch.device("cpu")))
    assert set(expanded) == {training_name}
    assert expanded[training_name].shape == (EXPERTS, ROWS, COLUMNS)
    assert expanded[training_name].dtype == torch.bfloat16
