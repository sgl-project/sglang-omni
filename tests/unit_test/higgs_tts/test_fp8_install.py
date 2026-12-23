# SPDX-License-Identifier: Apache-2.0
import sys
import types

import pytest
import torch
import torch.nn as nn

from sglang_omni.models.higgs_tts import model as higgs_model
from sglang_omni.models.higgs_tts.model import HiggsTTSModel
from sglang_omni.utils.ipc_weights import ENV_WEIGHT_SHARE


class Backbone(nn.Module):
    def load_weights(self, weights) -> None:
        list(weights)


def loaded_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_quantized: bool = False,
    capability: tuple[int, int] = (12, 0),
) -> HiggsTTSModel:
    """A model with no layers that loads an empty checkpoint on a fake card."""
    kernels = types.ModuleType("sglang_omni.kernels.fp8_linear")
    kernels.install_fp8_linears = lambda backbone, *, is_lm_head_used: 1
    monkeypatch.setitem(sys.modules, "sglang_omni.kernels.fp8_linear", kernels)
    monkeypatch.setattr(
        higgs_model, "current_platform", types.SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)

    model = HiggsTTSModel.__new__(HiggsTTSModel)
    nn.Module.__init__(model)
    model.backbone = Backbone()
    model.tie_modality = True
    model.is_quantized = is_quantized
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


def test_a_quantized_model_keeps_its_own_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_WEIGHT_SHARE, raising=False)
    model = loaded_model(monkeypatch, is_quantized=True)
    assert not model.is_fp8_installed
