# SPDX-License-Identifier: Apache-2.0
"""Checks for the Nemotron Transcribe Ascend MoE configuration."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.hardware_backend.npu.moe.activation import NPUGeluAndMul
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import TopKConfig, biased_grouped_topk_impl
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.offloader import OffloaderV1
from sglang.srt.layers.quantization.unquant import NPUUnquantMoEMethod
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_h import NemotronHMoE
from torch import nn

from sglang_omni.models.nemotron_transcribe import ascend_moe

CPU_DEVICE = torch.device("cpu")


def make_moe_layer(
    partition_width: int,
    *,
    activation: NPUGeluAndMul | ascend_moe.NonGatedSquaredReLU,
    scaling_enabled: bool,
    device: torch.device = CPU_DEVICE,
) -> NemotronHMoE:
    layer = NemotronHMoE.__new__(NemotronHMoE)
    nn.Module.__init__(layer)
    layer.routed_scaling_factor = 2.5
    layer.gate = nn.Linear(4, 4, bias=False, device=device)
    layer.gate.e_score_correction_bias = nn.Parameter(torch.zeros(4, device=device))
    backend = MoeRunnerBackend.ASCEND
    layer.experts = SimpleNamespace(
        runner_backend=backend,
        params_dtype=torch.bfloat16,
        quant_config=None,
        dispatcher=StandardDispatcher.__new__(StandardDispatcher),
        runner=SimpleNamespace(
            fused_func=None,
            runner_core=SimpleNamespace(
                runner_backend=backend,
                config=MoeRunnerConfig(
                    activation="relu2",
                    is_gated=False,
                    intermediate_size_per_partition=partition_width,
                ),
                activation=activation,
            ),
        ),
        w13_kernel=NPUUnquantMoEMethod.__new__(NPUUnquantMoEMethod),
        w2_kernel=NPUUnquantMoEMethod.__new__(NPUUnquantMoEMethod),
    )
    layer.topk = SimpleNamespace(
        topk_config=TopKConfig(
            top_k=2,
            num_expert_group=1,
            topk_group=1,
            use_grouped_topk=True,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=layer.gate.e_score_correction_bias,
            runner_backend=backend,
            routed_scaling_factor=layer.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=scaling_enabled,
        )
    )
    return layer


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_ascend_moe_keeps_rank_local_width_and_scales_routes_once(
    monkeypatch: pytest.MonkeyPatch, tensor_parallel_size: int
) -> None:
    monkeypatch.setattr(ascend_moe, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    expert_values = torch.tensor([[-3, 2, -1, 4, 1, -2, 3, 0]], dtype=torch.bfloat16)
    expected_values = torch.tensor([[0, 4, 0, 16, 1, 0, 9, 0]], dtype=torch.bfloat16)
    for partition_values, expected_partition in zip(
        expert_values.chunk(tensor_parallel_size, dim=-1),
        expected_values.chunk(tensor_parallel_size, dim=-1),
        strict=True,
    ):
        activation = NPUGeluAndMul()
        layer = make_moe_layer(
            partition_values.shape[-1], activation=activation, scaling_enabled=False
        )
        twin = make_moe_layer(
            partition_values.shape[-1], activation=activation, scaling_enabled=False
        )
        language_model = nn.Sequential(layer)

        ascend_moe.configure_ascend_moe(language_model, device=CPU_DEVICE)
        ascend_moe.configure_ascend_moe(language_model, device=CPU_DEVICE)

        squared_relu = layer.experts.runner.runner_core.activation
        activated_partition, scale = (
            squared_relu._apply_activation(  # noqa: leading-underscore (Ascend runner interface)
                partition_values
            )
        )
        torch.testing.assert_close(activated_partition, expected_partition)
        assert scale is None
        assert twin.experts.runner.runner_core.activation is activation
        assert not twin.topk.topk_config.apply_routed_scaling_factor_on_output

        topk_config = layer.topk.topk_config
        route_weights, _ = biased_grouped_topk_impl(
            hidden_states=partition_values,
            gating_output=torch.tensor([[0.0, 1.0, 2.0, 3.0]]),
            correction_bias=topk_config.correction_bias,
            topk=topk_config.top_k,
            renormalize=topk_config.renormalize,
            num_expert_group=topk_config.num_expert_group,
            topk_group=topk_config.topk_group,
            routed_scaling_factor=topk_config.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=(
                topk_config.apply_routed_scaling_factor_on_output
            ),
        )
        torch.testing.assert_close(route_weights.sum(), torch.tensor(2.5))


def test_ascend_moe_preserves_existing_activation_and_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ascend_moe, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    activation = ascend_moe.NonGatedSquaredReLU()
    layer = make_moe_layer(4, activation=activation, scaling_enabled=True)
    ascend_moe.configure_ascend_moe(nn.Sequential(layer), device=CPU_DEVICE)
    assert layer.experts.runner.runner_core.activation is activation
    assert layer.topk.topk_config.apply_routed_scaling_factor_on_output
    assert layer.topk.topk_config.routed_scaling_factor == 2.5


@pytest.mark.parametrize("unsupported_path", ["a2a", "triton", "quantized", "gated"])
def test_ascend_moe_leaves_other_expert_paths_alone(
    monkeypatch: pytest.MonkeyPatch, unsupported_path: str
) -> None:
    a2a_backend = MoeA2ABackend.NONE
    activation = NPUGeluAndMul()
    layer = make_moe_layer(4, activation=activation, scaling_enabled=False)
    if unsupported_path == "a2a":
        a2a_backend = MoeA2ABackend.ASCEND_OPS
    elif unsupported_path == "triton":
        layer.experts.runner_backend = MoeRunnerBackend.TRITON
    elif unsupported_path == "quantized":
        layer.experts.quant_config = SimpleNamespace()
    else:
        layer.experts.runner.runner_core.config.is_gated = True
    monkeypatch.setattr(ascend_moe, "get_moe_a2a_backend", lambda: a2a_backend)

    ascend_moe.configure_ascend_moe(nn.Sequential(layer), device=CPU_DEVICE)

    assert layer.experts.runner.runner_core.activation is activation
    assert not layer.topk.topk_config.apply_routed_scaling_factor_on_output


@pytest.mark.accelerator
@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required"
)
def test_offloaded_routing_bias_retains_registered_parameter_and_device_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ascend_moe, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    device = torch.device(f"npu:{torch.npu.current_device()}")
    layer = make_moe_layer(
        4, activation=NPUGeluAndMul(), scaling_enabled=False, device=device
    )
    correction_bias = layer.gate.e_score_correction_bias
    correction_bias.weight_loader = default_weight_loader

    def observe_forward_bias() -> tuple[torch.Tensor, torch.Tensor]:
        return (
            layer.gate.e_score_correction_bias,
            layer.topk.topk_config.correction_bias,
        )

    layer.forward = observe_forward_bias
    OffloaderV1(cpu_offload_max_bytes=1024).maybe_offload_to_cpu(layer)
    assert correction_bias.device == CPU_DEVICE
    gate_bias, topk_bias = layer()
    assert gate_bias.device == device
    assert topk_bias.device == CPU_DEVICE

    language_model = nn.Sequential(layer)
    ascend_moe.configure_ascend_moe(language_model, device=device)
    ascend_moe.configure_ascend_moe(language_model, device=device)

    assert (
        dict(layer.named_parameters())["gate.e_score_correction_bias"]
        is correction_bias
    )
    assert layer.topk.topk_config.correction_bias is correction_bias
    assert layer.gate.weight.device == CPU_DEVICE
    assert correction_bias.device == device
    assert correction_bias.weight_loader is default_weight_loader

    updated_bias = torch.tensor([1.0, -2.0, 3.0, -4.0])
    correction_bias.weight_loader(correction_bias, updated_bias)
    gate_bias, topk_bias = layer()
    assert gate_bias.data_ptr() == topk_bias.data_ptr() == correction_bias.data_ptr()
    torch.testing.assert_close(topk_bias.cpu(), updated_bias)
