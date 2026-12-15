# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the SGLang 1.0.0 quantized shared-expert-gate shim."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.index_translate.omni.components.thinker import (
    IndexOmniThinkerMixin,
    dequantize_unquantized_fp8_weights,
)


class CapturingThinkerBase:
    """Minimal loader base for exercising the mixin without a model."""

    def __init__(self, parameters: dict[str, torch.Tensor]) -> None:
        self.parameters = parameters
        self.loaded_weights: list[tuple[str, torch.Tensor]] = []

    def named_parameters(self):
        return self.parameters.items()

    def load_weights(self, weights):
        self.loaded_weights = list(weights)
        return set()


class FakeThinker(IndexOmniThinkerMixin, CapturingThinkerBase):
    """Fake thinker that routes load_weights through the real mixin."""


def test_dequantizes_fp8_shared_expert_gate_weight():
    name = "model.layers.0.mlp.shared_expert_gate.weight"
    scale_name = "model.layers.0.mlp.shared_expert_gate.weight_scale"
    weight = torch.tensor(
        [[1.0, -2.0, 0.5, 0.25]],
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5]], dtype=torch.bfloat16)
    target = torch.empty((1, 4), dtype=torch.bfloat16)
    parameters = {name: target}

    output = dequantize_unquantized_fp8_weights(
        [(name, weight), (scale_name, scale)],
        parameters,
    )

    expected = (weight.to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)
    assert len(output) == 1
    assert output[0][0] == name
    assert torch.equal(output[0][1], expected)
    target.copy_(output[0][1])
    assert torch.equal(target, expected)


def test_dequantizes_arbitrary_direct_fp8_weight_per_channel():
    name = "model.layers.7.mlp.auxiliary_gate.weight"
    scale_name = "model.layers.7.mlp.auxiliary_gate.weight_scale"
    weight = torch.tensor(
        [[1.0, -2.0, 0.5, 0.25], [0.5, 1.0, -0.25, 2.0]],
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [0.25]], dtype=torch.bfloat16)
    parameters = {name: torch.empty((2, 4), dtype=torch.bfloat16)}

    output = dequantize_unquantized_fp8_weights(
        [(name, weight), (scale_name, scale)],
        parameters,
    )

    expected = (weight.to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)
    assert len(output) == 1
    assert torch.equal(output[0][1], expected)


def test_bf16_shared_expert_gate_without_scale_passes_through():
    name = "model.layers.0.mlp.shared_expert_gate.weight"
    weight = torch.tensor([[1.0, -2.0, 0.5, 0.25]], dtype=torch.bfloat16)
    parameters = {name: torch.empty((1, 4), dtype=torch.bfloat16)}

    output = dequantize_unquantized_fp8_weights([(name, weight)], parameters)

    assert len(output) == 1
    assert output[0][1] is weight


def test_missing_scale_for_unquantized_fp8_target_raises():
    name = "model.layers.0.mlp.shared_expert_gate.weight"
    weight = torch.tensor(
        [[1.0, -2.0, 0.5, 0.25]],
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    parameters = {name: torch.empty((1, 4), dtype=torch.bfloat16)}

    with pytest.raises(ValueError, match="weight_scale"):
        dequantize_unquantized_fp8_weights([(name, weight)], parameters)


def test_extra_scale_without_weight_passes_through():
    name = "model.layers.9.mlp.shared_expert_gate.weight_scale"
    scale = torch.tensor([[0.5]], dtype=torch.bfloat16)
    parameters = {
        "model.layers.9.mlp.shared_expert_gate.weight": torch.empty(
            (1, 4),
            dtype=torch.bfloat16,
        )
    }

    output = dequantize_unquantized_fp8_weights([(name, scale)], parameters)

    assert len(output) == 1
    assert output[0][0] == name
    assert output[0][1] is scale


def test_quantized_model_target_keeps_weight_and_scale():
    name = "model.layers.0.self_attn.o_proj.weight"
    scale_name = "model.layers.0.self_attn.o_proj.weight_scale"
    weight = torch.ones((4, 4), dtype=torch.float32).to(torch.float8_e4m3fn)
    scale = torch.ones((4, 1), dtype=torch.bfloat16)
    parameters = {
        name: torch.empty((4, 4), dtype=torch.bfloat16),
        scale_name: torch.ones((4, 1), dtype=torch.float32),
    }

    output = dequantize_unquantized_fp8_weights(
        [(name, weight), (scale_name, scale)],
        parameters,
    )

    assert len(output) == 2
    assert output[0][1] is weight
    assert output[1][1] is scale


def test_thinker_mixin_normalizes_and_dequantizes_shared_expert_gate():
    normalized_name = "model.layers.0.mlp.shared_expert_gate.weight"
    input_name = "model.language_model.layers.0.mlp.shared_expert_gate.weight"
    weight = torch.tensor(
        [[1.0, -2.0, 0.5, 0.25]],
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5]], dtype=torch.bfloat16)
    parameters = {
        normalized_name: torch.empty((1, 4), dtype=torch.bfloat16),
    }
    thinker = FakeThinker(parameters)

    thinker.load_weights([(input_name, weight), (input_name + "_scale", scale)])

    expected = (weight.to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)
    assert len(thinker.loaded_weights) == 1
    assert thinker.loaded_weights[0][0] == normalized_name
    assert torch.equal(thinker.loaded_weights[0][1], expected)


def test_thinker_mixin_keeps_bf16_shared_expert_gate_without_scale():
    normalized_name = "model.layers.0.mlp.shared_expert_gate.weight"
    input_name = "model.language_model.layers.0.mlp.shared_expert_gate.weight"
    weight = torch.tensor([[1.0, -2.0, 0.5, 0.25]], dtype=torch.bfloat16)
    thinker = FakeThinker({normalized_name: torch.empty((1, 4), dtype=torch.bfloat16)})

    thinker.load_weights([(input_name, weight)])

    assert len(thinker.loaded_weights) == 1
    assert thinker.loaded_weights[0][0] == normalized_name
    assert thinker.loaded_weights[0][1] is weight
