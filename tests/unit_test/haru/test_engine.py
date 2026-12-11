# SPDX-License-Identifier: Apache-2.0
"""Test Haru stage device gates, memory defaults, and checkpoint resolution."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.model_loader.weight_utils import get_quant_config
from sglang.srt.models.qwen3_5 import Qwen3_5MoeForCausalLM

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


def validate_runtime(
    device: str,
    *,
    has_nvfp4_experts: bool = False,
    moe_runner_backend: str = "auto",
    capability: tuple[int, int] | None = None,
) -> None:
    config = SimpleNamespace(
        device=device,
        pp_size=1,
        ep_size=1,
        tp_size=1,
        enable_streaming_session=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8,
        moe_runner_backend=moe_runner_backend,
    )
    engine_builder = builder()
    engine_builder.has_nvfp4_experts = has_nvfp4_experts
    with (
        patch("sglang_omni.models.haru.engine.resolved_view", return_value=config),
        patch(
            "sglang_omni.models.haru.engine.torch.cuda.get_device_capability",
            return_value=capability,
        ) as get_capability,
    ):
        if capability is None:
            get_capability.side_effect = AssertionError(
                "CUDA capability should not be queried"
            )
        else:
            pass
        engine_builder.validate_before_infrastructure(SimpleNamespace())


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_cuda_and_xpu_are_admitted(device: str) -> None:
    validate_runtime(device)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_other_devices_are_refused(device: str) -> None:
    with pytest.raises(ValueError, match="CUDA or XPU"):
        validate_runtime(device)


@pytest.mark.parametrize(
    ("moe_runner_backend", "capability"),
    [
        pytest.param("auto", (8, 0), id="ampere-auto"),
        pytest.param("auto", (9, 0), id="hopper-auto"),
        pytest.param("marlin", (10, 0), id="blackwell-sm100-explicit-marlin"),
        pytest.param(
            "flashinfer_cutlass",
            (12, 0),
            id="blackwell-sm120-explicit-flashinfer-cutlass",
        ),
    ],
)
def test_nvfp4_hardware_and_backend_gate_allows_supported_configurations(
    moe_runner_backend: str,
    capability: tuple[int, int] | None,
) -> None:
    validate_runtime(
        "cuda",
        has_nvfp4_experts=True,
        moe_runner_backend=moe_runner_backend,
        capability=capability,
    )


@pytest.mark.parametrize(
    ("device", "moe_runner_backend", "capability", "match"),
    [
        pytest.param("xpu", "auto", None, "require NVIDIA CUDA", id="xpu-auto"),
        pytest.param("xpu", "marlin", None, "require NVIDIA CUDA", id="xpu-marlin"),
        pytest.param("cuda", "auto", (7, 5), "sm_80 or higher", id="pre-ampere-auto"),
        pytest.param(
            "cuda", "marlin", (7, 5), "sm_80 or higher", id="pre-ampere-marlin"
        ),
        pytest.param(
            "cuda",
            "auto",
            (10, 0),
            "--haru.engine.moe_runner_backend marlin",
            id="blackwell-sm100-auto",
        ),
        pytest.param(
            "cuda",
            "auto",
            (12, 0),
            "--haru.engine.moe_runner_backend marlin",
            id="blackwell-sm120-auto",
        ),
    ],
)
def test_nvfp4_hardware_and_backend_gate_rejects_unsupported_configurations(
    device: str,
    moe_runner_backend: str,
    capability: tuple[int, int] | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match) as exc_info:
        validate_runtime(
            device,
            has_nvfp4_experts=True,
            moe_runner_backend=moe_runner_backend,
            capability=capability,
        )
    assert "flashinfer_cutlass" not in str(exc_info.value)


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


@pytest.mark.parametrize(
    "quantization_config",
    [
        pytest.param(NVFP4_EXPERTS_QUANTIZATION_CONFIG, id="explicit-group-size"),
        pytest.param(
            {
                key: value
                for key, value in NVFP4_EXPERTS_QUANTIZATION_CONFIG.items()
                if key != "group_size"
            },
            id="default-group-size",
        ),
        pytest.param(
            {**NVFP4_EXPERTS_QUANTIZATION_CONFIG, "group_size": None},
            id="null-group-size",
        ),
    ],
)
def test_resolve_checkpoint_routes_nvfp4_experts_through_sglang_model_config(
    tmp_path: Path,
    quantization_config: dict[str, object],
) -> None:
    checkpoint_directory = write_haru_checkpoint(
        tmp_path, {"quantization_config": quantization_config}
    )
    engine_builder = builder()
    shim_directory = Path(engine_builder.resolve_checkpoint(str(checkpoint_directory)))
    try:
        assert engine_builder.has_nvfp4_experts is True
        model_config = ModelConfig(
            str(shim_directory),
            trust_remote_code=False,
            dtype="bfloat16",
        )
        assert model_config.quantization == "modelopt_mixed"
        quant_config = get_quant_config(
            model_config,
            LoadConfig(),
            Qwen3_5MoeForCausalLM.packed_modules_mapping,
        )
    finally:
        shutil.rmtree(shim_directory, ignore_errors=True)

    assert isinstance(quant_config, ModelOptMixedPrecisionConfig)
    assert quant_config.nvfp4_config.group_size == NVFP4_GROUP_SIZE
    assert set(quant_config.quantized_layers) == {
        "lm.layers.0.mlp.experts",
        "lm.layers.1.mlp.experts",
    }
    assert quant_config.resolve_quant_algo("lm.layers.0.mlp.experts") == "NVFP4"
    assert quant_config.resolve_quant_algo("lm.layers.1.mlp.experts") == "NVFP4"
    for unquantized_prefix in (
        "lm.layers.0.mlp.gate",
        "lm.layers.0.mlp.shared_expert.gate_proj",
        "lm.layers.0.linear_attn.in_proj_qkvz",
        "lm.layers.0.self_attn.qkv_proj",
        "lm_head",
    ):
        assert quant_config.resolve_quant_algo(unquantized_prefix) is None


@pytest.mark.parametrize(
    ("quantization_config", "expected_has_nvfp4_experts", "expected_quantization"),
    [
        pytest.param(None, False, None, id="bf16-unquantized"),
        pytest.param(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "quantized_layers": {
                    "lm.layers.0.mlp.experts": {
                        "quant_algo": "NVFP4",
                        "group_size": NVFP4_GROUP_SIZE,
                    }
                },
            },
            True,
            "modelopt_mixed",
            id="standard-modelopt-mixed-nvfp4",
        ),
        pytest.param(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "quantized_layers": {
                    "lm.layers.0.mlp.experts": {"quant_algo": "FP8"},
                },
            },
            False,
            "modelopt_mixed",
            id="standard-modelopt-mixed-fp8-experts",
        ),
        pytest.param(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "quantized_layers": {
                    "lm.layers.0.self_attn.q_proj": {"quant_algo": "NVFP4"},
                },
            },
            False,
            "modelopt_mixed",
            id="standard-modelopt-mixed-non-expert-nvfp4",
        ),
        pytest.param(
            {"quant_method": "modelopt", "quant_algo": "FP8"},
            False,
            "modelopt_fp8",
            id="standard-modelopt-fp8",
        ),
        pytest.param(
            {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            True,
            "modelopt_fp4",
            id="standard-modelopt-flat-nvfp4",
        ),
    ],
)
def test_resolve_checkpoint_preserves_unquantized_and_standard_quantization(
    tmp_path: Path,
    quantization_config: dict[str, object] | None,
    expected_has_nvfp4_experts: bool,
    expected_quantization: str | None,
) -> None:
    extra_fields = (
        None
        if quantization_config is None
        else {"quantization_config": quantization_config}
    )
    checkpoint_directory = write_haru_checkpoint(tmp_path, extra_fields)
    engine_builder = builder()
    engine_builder.has_nvfp4_experts = not expected_has_nvfp4_experts
    shim_directory = Path(engine_builder.resolve_checkpoint(str(checkpoint_directory)))
    try:
        backbone_config = json.loads((shim_directory / "config.json").read_text())
        assert backbone_config.get("quantization_config") == quantization_config
        assert ("quantization_config" in backbone_config) is (
            quantization_config is not None
        )
        assert engine_builder.has_nvfp4_experts is expected_has_nvfp4_experts
        model_config = ModelConfig(
            str(shim_directory),
            trust_remote_code=False,
            dtype="bfloat16",
        )
        assert model_config.quantization == expected_quantization
    finally:
        shutil.rmtree(shim_directory, ignore_errors=True)


def test_dense_checkpoint_does_not_enable_nvfp4_expert_gate(tmp_path: Path) -> None:
    checkpoint_directory = write_haru_checkpoint(
        tmp_path,
        {
            "lm": {"model_type": "qwen3_5_text", "num_hidden_layers": 2},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        },
    )
    engine_builder = builder()
    shim_directory = Path(engine_builder.resolve_checkpoint(str(checkpoint_directory)))
    try:
        assert engine_builder.has_nvfp4_experts is False
    finally:
        shutil.rmtree(shim_directory, ignore_errors=True)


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
