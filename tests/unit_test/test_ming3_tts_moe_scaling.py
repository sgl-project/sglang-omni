# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
from torch import nn

from sglang_omni.modules.ming_audio import moe_scale


class StubMoE(nn.Module):
    def __init__(
        self,
        routed_scaling_factor: float = 2.5,
        a2a_moe: bool = False,
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = routed_scaling_factor
        self.topk = SimpleNamespace(
            topk_config=SimpleNamespace(
                routed_scaling_factor=1.0,
                apply_routed_scaling_factor_on_output=False,
            )
        )
        self._enable_a2a_moe = a2a_moe  # noqa: leading-underscore


def apply_scaling(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    factor: float = 2.5,
    a2a_moe: bool = False,
) -> StubMoE:
    monkeypatch.setattr(moe_scale.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(moe_scale, "BailingMoE", StubMoE)
    model = nn.Sequential(StubMoE(factor, a2a_moe))
    moe_scale.enable_ascend_moe_routing_scale(model)
    return model[0]


def test_npu_folds_the_factor_into_the_topk_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe = apply_scaling(monkeypatch, is_npu=True)

    assert moe.topk.topk_config.routed_scaling_factor == 2.5
    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is True


def test_unit_scale_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    moe = apply_scaling(monkeypatch, is_npu=True, factor=1.0)

    assert moe.topk.topk_config.routed_scaling_factor == 1.0
    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is False


def test_non_npu_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    moe = apply_scaling(monkeypatch, is_npu=False)

    assert moe.topk.topk_config.routed_scaling_factor == 1.0
    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is False


def test_a2a_moe_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    # A2A already scales in the model layer, so the helper must not fold the factor.
    moe = apply_scaling(monkeypatch, is_npu=True, a2a_moe=True)

    assert moe.topk.topk_config.routed_scaling_factor == 1.0
    assert moe.topk.topk_config.apply_routed_scaling_factor_on_output is False
