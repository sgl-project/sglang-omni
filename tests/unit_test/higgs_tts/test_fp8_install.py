# SPDX-License-Identifier: Apache-2.0
import sys
import types
import weakref

import pytest
import torch
import torch.nn as nn

from sglang_omni.models.higgs_tts import model as higgs_model
from sglang_omni.models.higgs_tts.model import HiggsTTSModel
from sglang_omni.utils.ipc_weights import ENV_WEIGHT_SHARE


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder_linear = nn.Linear(2, 2, bias=False)

    def load_weights(self, weights) -> None:
        list(weights)


def loaded_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_fp8_enabled: bool = True,
    capability: tuple[int, int] = (12, 0),
    converted_linears: int = 1,
) -> HiggsTTSModel:
    """A model with one linear that loads an empty checkpoint on a fake card."""

    def install_fp8_linears(backbone: Backbone, *, is_lm_head_used: bool) -> int:
        bf16_weight = weakref.ref(backbone.decoder_linear.weight)
        del backbone.decoder_linear.weight
        assert bf16_weight() is None, "load_weights keeps the bf16 weight alive"
        return converted_linears

    kernels = types.ModuleType("sglang_omni.kernels.fp8_linear")
    kernels.install_fp8_linears = install_fp8_linears
    monkeypatch.setitem(sys.modules, "sglang_omni.kernels.fp8_linear", kernels)
    monkeypatch.setattr(
        higgs_model, "current_platform", types.SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)

    model = HiggsTTSModel.__new__(HiggsTTSModel)
    nn.Module.__init__(model)
    model.backbone = Backbone()
    model.tie_modality = True
    model.is_fp8_enabled = is_fp8_enabled
    model.is_fp8_installed = False
    model.load_weights([])
    return model


def test_fp8_weights_refuse_an_online_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bf16 parameters are gone after the conversion, so an update would raise a KeyError."""
    monkeypatch.delenv(ENV_WEIGHT_SHARE, raising=False)
    model = loaded_model(monkeypatch)
    assert model.is_fp8_installed
    assert "FP8" in model.weight_update_blocked_reason


@pytest.mark.parametrize("role", ["leader", "follower"])
def test_weight_sharing_replicas_stay_bf16(
    monkeypatch: pytest.MonkeyPatch, tmp_path, role: str
) -> None:
    """A follower never loads a checkpoint, so an FP8 leader would not match it."""
    monkeypatch.setenv(ENV_WEIGHT_SHARE, f"{role}:{tmp_path}")
    model = loaded_model(monkeypatch)
    assert not model.is_fp8_installed
    assert model.weight_update_blocked_reason is None


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 1)])
def test_other_gpus_stay_bf16(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    """SM121 shares the major version 12, but the kernels are measured only on SM120."""
    monkeypatch.delenv(ENV_WEIGHT_SHARE, raising=False)
    model = loaded_model(monkeypatch, capability=capability)
    assert not model.is_fp8_installed


def test_a_model_with_no_converted_linear_accepts_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP16 and offloaded weights skip every linear, so the original weights are still there."""
    monkeypatch.delenv(ENV_WEIGHT_SHARE, raising=False)
    model = loaded_model(monkeypatch, converted_linears=0)
    assert model.weight_update_blocked_reason is None


def test_the_off_switch_keeps_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_WEIGHT_SHARE, raising=False)
    model = loaded_model(monkeypatch, is_fp8_enabled=False)
    assert not model.is_fp8_installed
