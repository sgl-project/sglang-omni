# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H expert routing and execution on Intel CPU."""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import biased_grouped_topk_impl
from sglang.srt.models.nemotron_h import NemotronHForCausalLM, NemotronHMoE
from sglang.srt.utils import use_intel_amx_backend


def keep_expert_weights_dense(layer: FusedMoE) -> None:
    """Replace the post-load AMX packing, whose expert kernel has no squared ReLU."""


def route_and_run_experts(
    moe: NemotronHMoE, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return routed expert outputs scaled by the routing factor, and the shared expert output."""
    if use_intel_amx_backend(moe.gate):
        router_logits = torch.ops.sgl_kernel.weight_packed_linear(
            hidden_states.contiguous(), moe.gate.weight, None, True
        ).float()
    else:
        router_logits = F.linear(hidden_states.float(), moe.gate.weight.float())
    if moe.shared_experts is not None:
        shared_output = moe.shared_experts(hidden_states)
    else:
        shared_output = None
    routing = moe.topk.topk_config
    expert_weights, expert_ids = biased_grouped_topk_impl(
        hidden_states,
        router_logits,
        routing.correction_bias,
        routing.top_k,
        routing.renormalize,
        routing.num_expert_group,
        routing.topk_group,
        routed_scaling_factor=moe.routed_scaling_factor,
        apply_routed_scaling_factor_on_output=True,
    )
    experts_per_token = expert_ids.shape[1]
    expert_ids = expert_ids.flatten()
    expert_weights = expert_weights.flatten()
    slot_counts = torch.bincount(expert_ids, minlength=moe.experts.num_experts)
    routed_output = torch.zeros(hidden_states.shape, dtype=torch.float32)
    for expert, slots in zip(
        slot_counts.nonzero().flatten().tolist(),
        expert_ids.argsort().split(slot_counts[slot_counts > 0].tolist()),
        strict=True,
    ):
        tokens = slots // experts_per_token
        activations = F.relu(
            F.linear(hidden_states[tokens], moe.experts.w13_weight[expert])
        ).square()
        expert_output = F.linear(activations, moe.experts.w2_weight[expert])
        routed_output.index_add_(
            0, tokens, expert_output.float() * expert_weights[slots, None]
        )
    return routed_output.to(hidden_states.dtype), shared_output


def use_cpu_experts(language_model: NemotronHForCausalLM) -> None:
    """Route every expert layer through route_and_run_experts and keep its weights dense."""
    for module in language_model.modules():
        if isinstance(module, NemotronHMoE):
            assert module.experts.moe_runner_config.activation == "relu2"
            assert not module.use_latent_moe
            module.experts.quant_method.process_weights_after_loading = (
                keep_expert_weights_dense
            )
            module._forward_core_normal = (
                MethodType(  # noqa: leading-underscore - SGLang method name
                    route_and_run_experts, module
                )
            )
        else:
            pass


__all__ = ["route_and_run_experts", "use_cpu_experts"]
