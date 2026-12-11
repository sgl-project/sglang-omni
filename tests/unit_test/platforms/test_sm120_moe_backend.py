# SPDX-License-Identifier: Apache-2.0
"""The SM120 ModelOpt FP4 MoE backend policy.

On SM120 the `auto` MoE backend resolves to `flashinfer_trtllm`, whose NVFP4
`apply` reads `layer.g1_scale_c` -- a parameter `create_weights` never
registers outside `srt/rocm_muse_spark`. Every ModelOpt FP4 MoE model dies with
`AttributeError` after the weights load, so the policy pins `marlin`, which
reaches the same kernels through `get_marlin_quant_info` and never touches it.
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


def moe_model_config(*, experts_per_tok: int = 8):
    return SimpleNamespace(
        hf_config=SimpleNamespace(
            quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"}
        ),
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
