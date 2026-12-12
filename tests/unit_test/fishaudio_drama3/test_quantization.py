# SPDX-License-Identifier: Apache-2.0
"""bsgemm-moe and drama3-int4: which layers each quantizes, and only their exact formats."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.gptq.gptq import (
    GPTQMarlinLinearMethod,
    GPTQMarlinMoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

from sglang_omni.models.fishaudio_drama3 import moe_configs
from sglang_omni.models.fishaudio_drama3.quantization import (
    EXPERT_WEIGHT_BLOCK_SIZE,
    ExpertDenseInt4Config,
    ExpertFp8Config,
)

CHECKPOINT_QUANTIZATION = {
    "quant_method": "bsgemm-moe",
    "weight_block_size": [128, 128],
    "activation_scheme": "dynamic",
}
INT4_CHECKPOINT_QUANTIZATION = {
    "quant_method": "drama3-int4",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
    "experts": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True},
    "dense": {
        "quant_method": "gptq_marlin",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "targets": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
        ],
    },
}
INT4_DENSE_PREFIXES = (
    "model.layers.3.self_attn.qkv_proj",
    "model.layers.3.self_attn.o_proj",
    "model.layers.0.linear_attn.in_proj_qkvz",
    "model.layers.0.linear_attn.out_proj",
)
BF16_DENSE_PREFIXES = (
    "model.layers.0.linear_attn.in_proj_ba",
    "model.layers.0.mlp.gate",
    "model.layers.0.mlp.shared_expert_gate",
    "model.layers.0.mlp.shared_expert.gate_up_proj",
    "model.layers.0.mlp.shared_expert.down_proj",
)


class ExpertLayer(FusedMoE):
    """FusedMoE for isinstance dispatch; its own __init__ needs an SGLang runtime."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


class ProjectionLayer(LinearBase):
    """LinearBase for isinstance dispatch, without building weights."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


def test_only_experts_get_block_fp8() -> None:
    config = ExpertFp8Config.from_config(CHECKPOINT_QUANTIZATION)

    expert_method = config.get_quant_method(ExpertLayer(), "model.layers.0.mlp.experts")
    projection_method = config.get_quant_method(
        ProjectionLayer(), "model.layers.0.mlp.shared_expert.gate_up_proj"
    )
    other_method = config.get_quant_method(torch.nn.Module(), "model.embed_tokens")

    assert isinstance(expert_method, Fp8MoEMethod)
    assert expert_method.block_quant is True
    assert expert_method.weight_block_size == [128, 128]
    assert expert_method.quant_config.activation_scheme == "dynamic"
    assert expert_method.quant_config.is_checkpoint_fp8_serialized is True
    assert isinstance(projection_method, UnquantizedLinearMethod)
    assert other_method is None
    assert config.get_name() == "bsgemm-moe"
    assert config.get_supported_act_dtypes() == [torch.bfloat16, torch.half]
    assert ExpertFp8Config.get_min_capability() == 80
    assert ExpertFp8Config.get_config_filenames() == []
    assert config.get_scaled_act_names() == []


@pytest.mark.parametrize(
    ("config_field_name", "config_field_value"),
    [
        ("quant_method", "fp8"),
        ("activation_scheme", "static"),
        ("weight_block_size", None),
        ("weight_block_size", [64, 128]),
    ],
)
def test_other_formats_are_rejected(
    config_field_name: str, config_field_value: str | list[int] | None
) -> None:
    quantization = dict(CHECKPOINT_QUANTIZATION)
    quantization[config_field_name] = config_field_value

    with pytest.raises(ValueError, match=config_field_name):
        ExpertFp8Config.from_config(quantization)


def test_int4_quantizes_experts_and_the_listed_dense_linears() -> None:
    config = ExpertDenseInt4Config.from_config(INT4_CHECKPOINT_QUANTIZATION)

    expert_method = config.get_quant_method(ExpertLayer(), "model.layers.0.mlp.experts")
    other_method = config.get_quant_method(torch.nn.Module(), "model.embed_tokens")

    assert isinstance(expert_method, GPTQMarlinMoEMethod)
    assert expert_method.quant_config.weight_bits == 4
    assert expert_method.quant_config.group_size == 128
    assert expert_method.quant_config.is_sym is True
    assert expert_method.quant_config.desc_act is False
    for prefix in INT4_DENSE_PREFIXES:
        method = config.get_quant_method(ProjectionLayer(), prefix)
        assert isinstance(method, GPTQMarlinLinearMethod), prefix
        assert method.quant_config.weight_bits == 4, prefix
        assert method.quant_config.group_size == 128, prefix
    for prefix in BF16_DENSE_PREFIXES:
        method = config.get_quant_method(ProjectionLayer(), prefix)
        assert isinstance(method, UnquantizedLinearMethod), prefix
    assert other_method is None
    assert config.get_name() == "drama3-int4"
    assert config.get_supported_act_dtypes() == [torch.bfloat16, torch.half]
    assert ExpertDenseInt4Config.get_min_capability() == 80
    assert ExpertDenseInt4Config.get_config_filenames() == []
    assert config.get_scaled_act_names() == []


def test_int4_without_dense_targets_keeps_every_linear_unquantized() -> None:
    quantization = copy.deepcopy(INT4_CHECKPOINT_QUANTIZATION)
    quantization["dense"]["targets"] = []
    config = ExpertDenseInt4Config.from_config(quantization)

    for prefix in INT4_DENSE_PREFIXES + BF16_DENSE_PREFIXES:
        method = config.get_quant_method(ProjectionLayer(), prefix)
        assert isinstance(method, UnquantizedLinearMethod), prefix


@pytest.mark.parametrize(
    ("section_name", "field_name", "field_value", "message"),
    [
        (None, "quant_method", "gptq", "quant_method"),
        (None, "experts", None, "experts"),
        ("experts", "quant_method", "awq", "experts"),
        (None, "dense", None, "dense"),
        ("dense", "quant_method", "gptq", "dense"),
        ("dense", "targets", "self_attn.q_proj", "dense.targets"),
        ("dense", "targets", ["self_attn.q_proj"], "whole fused"),
        ("dense", "targets", ["mlp.shared_expert.gate_proj"], "whole fused"),
    ],
)
def test_int4_other_formats_are_rejected(
    section_name: str | None,
    field_name: str,
    field_value: str | list[str] | None,
    message: str,
) -> None:
    quantization = copy.deepcopy(INT4_CHECKPOINT_QUANTIZATION)
    if section_name is None:
        quantization[field_name] = field_value
    else:
        quantization[section_name][field_name] = field_value

    with pytest.raises(ValueError, match=message):
        ExpertDenseInt4Config.from_config(quantization)


def test_sglangs_moe_kernel_lookup_serves_the_tuned_tile_for_the_fp8_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sglang's kernel config lookup for the block-FP8 expert weights returns the tuned
    tile; a lookup that bypassed the installed one would silently keep the default."""
    monkeypatch.setattr(
        fused_moe_triton_config, "get_moe_configs", moe_configs.SGLANG_GET_MOE_CONFIGS
    )
    monkeypatch.setattr(
        fused_moe_triton_config, "get_device_name", lambda: moe_configs.DEVICE_NAME
    )
    monkeypatch.setattr(moe_configs.triton, "__version__", moe_configs.TRITON_VERSION)
    monkeypatch.setattr(
        fused_moe_triton_config,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        ),
    )
    moe_configs.install_tuned_moe_configs()
    expert_count, intermediate_size = moe_configs.EXPERT_SHAPE[:2]
    hidden_size = 1024
    token_count = 64

    config = fused_moe_triton_config.try_get_optimal_moe_config(
        (expert_count, 2 * intermediate_size, hidden_size),
        (expert_count, hidden_size, intermediate_size),
        10,
        fused_moe_triton_config.get_config_dtype_str(torch.bfloat16, use_fp8_w8a8=True),
        token_count,
        block_shape=EXPERT_WEIGHT_BLOCK_SIZE,
    )

    assert config == moe_configs.TUNED_CONFIGS[token_count]


@pytest.fixture
def rtx_4090_lookup(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Isolate the process-wide lookup from the host GPU and local config files."""
    fallback = Mock(return_value=None)
    monkeypatch.setattr(moe_configs, "SGLANG_GET_MOE_CONFIGS", fallback)
    monkeypatch.setattr(fused_moe_triton_config, "get_moe_configs", fallback)
    monkeypatch.setattr(
        fused_moe_triton_config, "get_device_name", lambda: "NVIDIA GeForce RTX 4090"
    )
    monkeypatch.setattr(moe_configs.triton, "__version__", "3.8.0")
    monkeypatch.delenv("SGLANG_MOE_CONFIG_DIR", raising=False)
    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    monkeypatch.setattr(fused_moe_triton_config, "get_exec", lambda: execution)
    return fallback


@pytest.mark.usefixtures("rtx_4090_lookup")
@pytest.mark.parametrize("token_count", [1, 16, 17, 512])
def test_rtx_4090_tp2_projection_tiles(token_count: int) -> None:
    """The two projections must share a row tile and stop tuning above 16 tokens."""
    moe_configs.install_tuned_moe_configs()
    up, (down, _) = fused_moe_triton_config.try_get_optimal_moe_config(
        (256, 512, 2048),
        (256, 2048, 256),
        8,
        "fp8_w8a8",
        token_count,
        block_shape=EXPERT_WEIGHT_BLOCK_SIZE,
        return_down_config=True,
    )
    if token_count <= 16:
        assert down is not None
        assert up["BLOCK_SIZE_M"] == down["BLOCK_SIZE_M"] == 16
        assert up["BLOCK_SIZE_K"] == down["BLOCK_SIZE_K"] == 128
        assert (up["num_stages"], down["num_stages"]) == (4, 2)
    else:
        default_tile = fused_moe_triton_config.get_default_config(
            token_count, 256, 256, 2048, 8, "fp8_w8a8", False, EXPERT_WEIGHT_BLOCK_SIZE
        )
        assert up == default_tile
        assert down is None or down == default_tile


@pytest.mark.parametrize(
    "case", ["tp1", "per_channel", "deterministic", "custom_directory", "triton"]
)
def test_rtx_4090_keeps_unsupported_lookups(
    monkeypatch: pytest.MonkeyPatch, rtx_4090_lookup: Mock, case: str
) -> None:
    """The TP2 tiles must not supersede a user profile or another execution mode."""
    if case == "custom_directory":
        monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", "custom")
    elif case == "triton":
        monkeypatch.setattr(moe_configs.triton, "__version__", "3.7.0")
    elif case == "deterministic":
        fused_moe_triton_config.get_exec().deterministic.enable_deterministic_inference = (
            True
        )
    else:
        pass
    moe_configs.install_tuned_moe_configs()
    intermediate_size = 512 if case == "tp1" else 256
    for down_projection in (False, True):
        result = fused_moe_triton_config.get_moe_configs(
            256,
            intermediate_size,
            "fp8_w8a8",
            128,
            128,
            per_channel_quant=case == "per_channel",
            down_moe=down_projection,
        )
        assert result is rtx_4090_lookup.return_value
