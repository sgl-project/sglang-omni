# SPDX-License-Identifier: Apache-2.0
"""Model-local adjustments for the Nemotron Transcribe Ascend MoE runner."""

import torch
from sglang.srt.hardware_backend.npu.moe.activation import BaseActivation, NPUGeluAndMul
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_a2a_backend
from sglang.srt.layers.quantization.unquant import NPUUnquantMoEMethod
from sglang.srt.models.nemotron_h import NemotronHForCausalLM, NemotronHMoE


class NonGatedSquaredReLU(BaseActivation):
    def _apply_activation(  # noqa: leading-underscore (Ascend runner interface)
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        return hidden_states.relu().square(), None


def configure_ascend_moe(
    language_model: NemotronHForCausalLM, *, device: torch.device
) -> None:
    """Configure local BF16 Ascend experts before their first forward pass."""
    if not get_moe_a2a_backend().is_none():
        return
    else:
        pass

    for layer in language_model.modules():
        if not isinstance(layer, NemotronHMoE):
            continue
        else:
            pass

        experts = layer.experts
        if (
            experts.runner_backend != MoeRunnerBackend.ASCEND
            or experts.params_dtype != torch.bfloat16
            or experts.quant_config is not None
            or not isinstance(experts.dispatcher, StandardDispatcher)
        ):
            continue
        else:
            pass

        runner = experts.runner
        runner_core = runner.runner_core
        runner_config = runner_core.config
        if (
            runner.fused_func is not None
            or runner_core.runner_backend != MoeRunnerBackend.ASCEND
            or runner_config.activation != "relu2"
            or runner_config.is_gated
            or runner_config.use_tp_all_gather_activation
            or type(experts.w13_kernel) is not NPUUnquantMoEMethod
            or type(experts.w2_kernel) is not NPUUnquantMoEMethod
        ):
            continue
        else:
            pass

        topk_config = layer.topk.topk_config
        assert topk_config.runner_backend == MoeRunnerBackend.ASCEND
        assert topk_config.scoring_func == "sigmoid"
        assert topk_config.correction_bias is not None
        assert topk_config.num_shared_topk_slots == 0
        assert topk_config.routed_scaling_factor == layer.routed_scaling_factor

        correction_bias = layer.gate.e_score_correction_bias
        if correction_bias.device.type == "cpu" and correction_bias.device != device:
            # note (Codex): CPU offload stages registered parameters but misses the TopK alias.
            correction_bias.data = correction_bias.detach().to(device)
            topk_config.correction_bias = correction_bias
        else:
            pass

        # note (Codex): The legacy gated fallback halves the rank-local expert width.
        if type(runner_core.activation) is NPUGeluAndMul:
            runner_core.activation = NonGatedSquaredReLU()
        else:
            pass

        # note (Codex): Ascend standard combine consumes the scaled sigmoid routing weights.
        topk_config.apply_routed_scaling_factor_on_output = True
