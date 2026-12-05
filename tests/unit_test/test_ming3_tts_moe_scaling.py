# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.modules.ming_audio import moe_scale


class StubExperts(nn.Module):
    def __init__(self, return_tuple: bool = False) -> None:
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, hidden_states, topk_output):
        if self.return_tuple:
            return hidden_states, "aux"
        else:
            return hidden_states


class StubMoE(nn.Module):
    def __init__(
        self,
        routed_scaling_factor: float = 2.5,
        a2a_moe: bool = False,
        return_tuple: bool = False,
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = routed_scaling_factor
        self.topk = SimpleNamespace(
            topk_config=SimpleNamespace(
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=False,
            )
        )
        # sglang starts with the model-layer factor enabled; the fix turns it off
        # once the expert output carries the factor.
        self._apply_routed_scaling_factor_on_output = True  # noqa: leading-underscore
        self._enable_a2a_moe = a2a_moe  # noqa: leading-underscore
        self.experts = StubExperts(return_tuple)


def apply_scaling(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    factor: float = 2.5,
    a2a_moe: bool = False,
    return_tuple: bool = False,
) -> StubMoE:
    monkeypatch.setattr(moe_scale.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(moe_scale, "BailingMoE", StubMoE)
    model = nn.Sequential(StubMoE(factor, a2a_moe, return_tuple))
    moe_scale.enable_ascend_moe_routing_scale(model)
    return model[0]


def run_experts(moe: StubMoE, value: float = 3.0) -> torch.Tensor:
    hidden = torch.full((2, 4), value, dtype=torch.bfloat16)
    return moe.experts(hidden, None)


def test_npu_scales_expert_output_once(monkeypatch: pytest.MonkeyPatch) -> None:
    moe = apply_scaling(monkeypatch, is_npu=True)

    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is False
    assert moe.topk.topk_config.routed_scaling_factor == 1.0
    assert moe.routed_scaling_factor == 1.0
    repeats = moe._apply_routed_scaling_factor_on_output  # noqa: leading-underscore
    assert repeats is False
    out = run_experts(moe)
    assert out.dtype is torch.bfloat16
    assert torch.allclose(out, torch.full_like(out, 7.5))


def test_unit_scale_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    moe = apply_scaling(monkeypatch, is_npu=True, factor=1.0)

    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is False
    repeats = moe._apply_routed_scaling_factor_on_output  # noqa: leading-underscore
    assert repeats is True
    out = run_experts(moe)
    assert torch.allclose(out, torch.full_like(out, 3.0))


def test_non_npu_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    moe = apply_scaling(monkeypatch, is_npu=False)

    assert moe.routed_scaling_factor == 2.5
    repeats = moe._apply_routed_scaling_factor_on_output  # noqa: leading-underscore
    assert repeats is True
    out = run_experts(moe)
    assert torch.allclose(out, torch.full_like(out, 3.0))


def test_a2a_moe_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    # A2A already scales in the model layer, so the helper must not add the factor.
    moe = apply_scaling(monkeypatch, is_npu=True, a2a_moe=True)

    assert moe.routed_scaling_factor == 2.5
    repeats = moe._apply_routed_scaling_factor_on_output  # noqa: leading-underscore
    assert repeats is True
    out = run_experts(moe)
    assert torch.allclose(out, torch.full_like(out, 3.0))


def test_tuple_output_scales_only_the_expert_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe = apply_scaling(monkeypatch, is_npu=True, return_tuple=True)

    out, aux = run_experts(moe)
    assert out.dtype is torch.bfloat16
    assert torch.allclose(out, torch.full_like(out, 7.5))
    assert aux == "aux"
