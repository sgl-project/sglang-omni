# SPDX-License-Identifier: Apache-2.0
"""bsgemm-moe and drama3-int4: which layers each quantizes, and only their exact formats."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.gptq.gptq import (
    GPTQLinearMethod,
    GPTQMarlinLinearMethod,
    GPTQMoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

from sglang_omni.models.fishaudio_drama3 import moe_configs, quantization
from sglang_omni.models.fishaudio_drama3.quantization import (
    EXPERT_WEIGHT_BLOCK_SIZE,
    ExpertDenseInt4Config,
    ExpertFp8Config,
    ExpertMarlinMoEMethod,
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


def test_int4_quantizes_experts_and_the_listed_dense_linears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(quantization.current_platform, "is_npu", lambda: False)
    config = ExpertDenseInt4Config.from_config(INT4_CHECKPOINT_QUANTIZATION)

    expert_method = config.get_quant_method(ExpertLayer(), "model.layers.0.mlp.experts")
    other_method = config.get_quant_method(torch.nn.Module(), "model.embed_tokens")

    assert isinstance(expert_method, ExpertMarlinMoEMethod)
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


def test_ascend_int4_initializes_implicit_expert_zero_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ascend must receive GPTQ v1 symmetric zeros even when the checkpoint omits them."""
    monkeypatch.setattr(quantization.current_platform, "is_npu", lambda: True)
    config = ExpertDenseInt4Config.from_config(INT4_CHECKPOINT_QUANTIZATION)
    expert_layer = ExpertLayer()
    expert_layer.w13_qzeros = torch.zeros((2, 3), dtype=torch.int32)
    expert_layer.w2_qzeros = torch.zeros((2, 4), dtype=torch.int32)

    def check_loaded_zero_points(method: GPTQMoEMethod, layer: ExpertLayer) -> None:
        assert method.quant_config.weight_bits == 4
        for zero_points in (layer.w13_qzeros, layer.w2_qzeros):
            for shift_bits in range(0, 32, 4):
                assert torch.all(((zero_points >> shift_bits) & 0xF) + 1 == 8)

    monkeypatch.setattr(
        GPTQMoEMethod, "process_weights_after_loading", check_loaded_zero_points
    )
    expert_method = config.get_quant_method(expert_layer, "model.layers.0.mlp.experts")
    assert isinstance(expert_method, GPTQMoEMethod)
    expert_method.process_weights_after_loading(expert_layer)
    projection_method = config.get_quant_method(
        ProjectionLayer(), INT4_DENSE_PREFIXES[0]
    )
    assert isinstance(projection_method, GPTQLinearMethod)
    assert isinstance(
        config.get_quant_method(ProjectionLayer(), BF16_DENSE_PREFIXES[0]),
        UnquantizedLinearMethod,
    )


@pytest.mark.accelerator
def test_ascend_dense_preserves_checkpoint_zero_points() -> None:
    """The explicit midpoint in the Drama 3 dense checkpoint needs no increment."""
    if not quantization.current_platform.is_npu():
        pytest.skip("Requires the Ascend GPTQ kernel")
    else:
        pass
    config = ExpertDenseInt4Config.from_config(INT4_CHECKPOINT_QUANTIZATION)
    layer = ProjectionLayer()
    method = config.get_quant_method(layer, INT4_DENSE_PREFIXES[0])
    assert isinstance(method, GPTQLinearMethod)
    device = quantization.current_platform.get_device(0)
    packed_weights = int.from_bytes(bytes([0x99]) * 4, "little", signed=True)
    packed_zero_points = int.from_bytes(bytes([0x88]) * 4, "little", signed=True)
    layer.qweight = torch.nn.Parameter(
        torch.full((32, 128), packed_weights, dtype=torch.int32, device=device),
        requires_grad=False,
    )
    layer.qzeros = torch.nn.Parameter(
        torch.full((2, 16), packed_zero_points, dtype=torch.int32, device=device),
        requires_grad=False,
    )
    layer.scales = torch.nn.Parameter(
        torch.full((2, 128), 0.25, dtype=torch.bfloat16, device=device),
        requires_grad=False,
    )
    method.process_weights_after_loading(layer)
    inputs = torch.ones((2, 256), dtype=torch.bfloat16, device=device)
    # 0x99 nibbles are code 9, 0x88 is zero point 8, and each row has 256 inputs:
    # (9 - 8) * 0.25 * 256 = 64 per output row.
    torch.testing.assert_close(
        method.apply(layer, inputs).cpu(),
        torch.full((2, 128), 64.0, dtype=torch.bfloat16),
    )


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
