# SPDX-License-Identifier: Apache-2.0
"""Test Haru stage device gates, memory defaults, and checkpoint resolution."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig

from sglang_omni.models.haru.engine import (
    NVFP4_GROUP_SIZE,
    XPU_MEM_FRACTION_STATIC,
    HaruEngineBuilder,
)

NVFP4_EXPERTS_QUANTIZATION_CONFIG = {
    "quant_method": "modelopt",
    "quant_algo": "NVFP4",
    "group_size": NVFP4_GROUP_SIZE,
    "kv_cache_quant_algo": None,
    "quantized_modules": ["lm.layers.*.mlp.experts.*.{gate,up,down}_proj"],
}


def builder() -> HaruEngineBuilder:
    return HaruEngineBuilder(max_sessions=1, codec_backend="auto")


def write_haru_checkpoint(
    checkpoint_directory: Path,
    extra_fields: Mapping[str, object] | None = None,
) -> Path:
    haru_config: dict[str, object] = {
        "model_type": "haru",
        "dtype": "bfloat16",
        "lm": {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 2},
        **(extra_fields or {}),
    }
    (checkpoint_directory / "config.json").write_text(json.dumps(haru_config))
    (checkpoint_directory / "model.safetensors").write_bytes(b"")
    (checkpoint_directory / "tokenizer.json").write_text("{}")
    return checkpoint_directory


def resolve_backbone_config(checkpoint_directory: Path) -> dict[str, object]:
    shim_directory = Path(builder().resolve_checkpoint(str(checkpoint_directory)))
    try:
        return json.loads((shim_directory / "config.json").read_text())
    finally:
        shutil.rmtree(shim_directory, ignore_errors=True)


def validate_device(device: str) -> None:
    config = SimpleNamespace(
        device=device,
        pp_size=1,
        ep_size=1,
        tp_size=1,
        enable_streaming_session=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8,
    )
    with patch("sglang_omni.models.haru.engine.resolved_view", return_value=config):
        builder().validate_before_infrastructure(SimpleNamespace())


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_cuda_and_xpu_are_admitted(device: str) -> None:
    validate_device(device)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_other_devices_are_refused(device: str) -> None:
    with pytest.raises(ValueError, match="CUDA or XPU"):
        validate_device(device)


@pytest.mark.parametrize(
    ("is_xpu", "fraction"),
    [(True, XPU_MEM_FRACTION_STATIC), (False, None)],
)
def test_static_fraction_is_pinned_only_on_xpu(
    is_xpu: bool, fraction: float | None
) -> None:
    with patch("sglang_omni.models.haru.engine.current_platform") as platform:
        platform.is_xpu.return_value = is_xpu
        defaults = builder().generation_defaults(dtype="bfloat16")

    assert defaults["mem_fraction_static"] == fraction


def test_resolve_checkpoint_translates_nvfp4_experts_for_modelopt_mixed(
    tmp_path: Path,
) -> None:
    checkpoint_directory = write_haru_checkpoint(
        tmp_path, {"quantization_config": NVFP4_EXPERTS_QUANTIZATION_CONFIG}
    )
    translated_config = resolve_backbone_config(checkpoint_directory)[
        "quantization_config"
    ]
    expected_recipe = {"quant_algo": "NVFP4", "group_size": NVFP4_GROUP_SIZE}
    assert translated_config == {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            "lm.layers.0.mlp.experts.0.gate_proj": expected_recipe,
            "lm.layers.1.mlp.experts.0.gate_proj": expected_recipe,
        },
    }

    mixed_precision_config = ModelOptMixedPrecisionConfig.from_config(translated_config)
    assert (
        mixed_precision_config.resolve_quant_algo("lm.layers.0.mlp.experts") == "NVFP4"
    )
    assert (
        mixed_precision_config.resolve_quant_algo("lm.layers.1.mlp.experts") == "NVFP4"
    )
    for unquantized_prefix in (
        "lm.layers.0.mlp.gate",
        "lm.layers.0.mlp.shared_expert.gate_proj",
        "lm.layers.0.linear_attn.in_proj_qkvz",
        "lm.layers.0.self_attn.qkv_proj",
        "lm_head",
    ):
        assert mixed_precision_config.resolve_quant_algo(unquantized_prefix) is None


@pytest.mark.parametrize(
    "quantization_config",
    [
        pytest.param(None, id="bf16-unquantized"),
        pytest.param(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "quantized_layers": {
                    "lm.layers.0.mlp.experts.0.gate_proj": {
                        "quant_algo": "NVFP4",
                        "group_size": NVFP4_GROUP_SIZE,
                    }
                },
            },
            id="standard-modelopt-mixed",
        ),
    ],
)
def test_resolve_checkpoint_preserves_unquantized_and_standard_quantization(
    tmp_path: Path,
    quantization_config: dict[str, object] | None,
) -> None:
    extra_fields = (
        None
        if quantization_config is None
        else {"quantization_config": quantization_config}
    )
    backbone_config = resolve_backbone_config(
        write_haru_checkpoint(tmp_path, extra_fields)
    )
    assert backbone_config.get("quantization_config") == quantization_config
    assert ("quantization_config" in backbone_config) is (
        quantization_config is not None
    )


@pytest.mark.parametrize(
    ("override", "match"),
    [
        pytest.param(
            {"quantized_modules": ["lm.layers.*.self_attn.q_proj"]},
            "Unsupported Haru quantization config",
            id="non-expert-module",
        ),
        pytest.param(
            {"quant_algo": "FP8"},
            "Unsupported Haru quantization config",
            id="non-nvfp4-algorithm",
        ),
        pytest.param(
            {"kv_cache_quant_algo": "NVFP4"},
            "Unsupported Haru KV cache quantization",
            id="kv-cache-quantization",
        ),
    ],
)
def test_resolve_checkpoint_rejects_unsupported_quantization(
    tmp_path: Path,
    override: Mapping[str, object],
    match: str,
) -> None:
    checkpoint_directory = write_haru_checkpoint(
        tmp_path,
        {"quantization_config": {**NVFP4_EXPERTS_QUANTIZATION_CONFIG, **override}},
    )
    with pytest.raises(ValueError, match=match):
        builder().resolve_checkpoint(str(checkpoint_directory))
