# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SM120 ModelOpt NVFP4 MoE backend policy.

Workaround for sgl-project/sglang#48108: pins marlin on SM120 when MoE experts
use ModelOpt W4A4 NVFP4 and moe_runner_backend is left at auto.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.arg_groups.overrides import resolution_result

import sglang_omni.platforms.cuda as cuda_platform
from sglang_omni.platforms.cuda import CUDAOmniPlatform


def server_args(*, moe_runner_backend: str = "auto", quantization: str | None = None):
    return SimpleNamespace(
        moe_runner_backend=moe_runner_backend,
        quantization=quantization,
        fp8_gemm_runner_backend="auto",
        fp4_gemm_runner_backend="auto",
        moe_a2a_backend="none",
        speculative_moe_runner_backend=None,
        disable_custom_all_reduce=None,
    )


def moe_model_config(
    *,
    experts_per_tok: int = 8,
    quantization_config: dict[str, object] | None = None,
):
    if quantization_config is None:
        quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    else:
        pass
    return SimpleNamespace(
        hf_config=SimpleNamespace(quantization_config=quantization_config),
        hf_text_config=SimpleNamespace(num_experts_per_tok=experts_per_tok),
        quantization=None,
    )


@pytest.fixture
def sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_platform, "is_sm120_device", lambda: True)
    monkeypatch.setattr(cuda_platform, "is_sm100_device", lambda: False)


@pytest.fixture
def not_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_platform, "is_sm120_device", lambda: False)


@pytest.mark.parametrize("quantization", ["modelopt", "modelopt_fp4", "modelopt_mixed"])
def test_sm120_pins_marlin_for_every_modelopt_fp4_spelling(
    sm120: None, quantization: str
) -> None:
    server = server_args(quantization=quantization)
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, moe_model_config(), "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "marlin"


def test_modelopt_mixed_with_fp8_experts_keeps_auto(sm120: None) -> None:
    model_config = moe_model_config(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.self_attn.q_proj": {"quant_algo": "NVFP4"},
                "model.layers.0.mlp.experts": {"quant_algo": "FP8"},
            },
        }
    )
    server = server_args(quantization="modelopt_mixed")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, model_config, "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "auto"


def test_modelopt_mixed_with_nvfp4_experts_pins_marlin(sm120: None) -> None:
    model_config = moe_model_config(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
                "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
            },
        }
    )
    server = server_args(quantization="modelopt_mixed")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, model_config, "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "marlin"


def test_modelopt_fp8_keeps_auto(sm120: None) -> None:
    model_config = moe_model_config(
        quantization_config={"quant_method": "modelopt", "quant_algo": "FP8"}
    )
    server = server_args(quantization="modelopt")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, model_config, "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "auto"


def test_explicit_backend_is_left_alone(sm120: None) -> None:
    """An operator who named a backend keeps it."""
    server = server_args(
        moe_runner_backend="flashinfer_cutlass", quantization="modelopt_fp4"
    )
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, moe_model_config(), "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "flashinfer_cutlass"


def test_non_sm120_keeps_auto(not_sm120: None) -> None:
    server = server_args(quantization="modelopt_fp4")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, moe_model_config(), "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "auto"


def test_non_moe_model_keeps_auto(sm120: None) -> None:
    """The rule exists because of MoE; a dense FP4 model must not be touched."""
    model_config = moe_model_config()
    model_config.hf_text_config = SimpleNamespace()
    server = server_args(quantization="modelopt_fp4")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, model_config, "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "auto"


def test_non_modelopt_quantization_keeps_auto(sm120: None) -> None:
    server = server_args(quantization="fp8")
    CUDAOmniPlatform().apply_model_worker_backend_policy(
        server, moe_model_config(), "HaruForConditionalGeneration"
    )
    assert resolution_result(server, "moe_runner_backend") == "auto"
