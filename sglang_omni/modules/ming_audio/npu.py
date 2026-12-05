# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU adjustments shared by the Ming audio models.

SGLang's Ascend fused MoE runners do not apply ``routed_scaling_factor``, and
the model layer applies it only on the A2A path, so a non-A2A NPU path drops the
factor and the MoE output stays too small.
"""

from __future__ import annotations

import logging

from sglang.srt.models.bailing_moe_v3 import BailingMoE
from torch import nn

from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)


def enable_ascend_moe_routing_scale(model: nn.Module) -> None:
    """Apply routed_scaling_factor after the expert output on Ascend.

    Folding the factor into the routing weights is exact in theory, but the
    Ascend fused top-k kernel keeps the weights in bf16, so rounding the 2.5
    factor at every layer accumulates and drifts away from the GPU reference
    (WER 2.54% vs 1.37%). Scaling the expert output in fp32 instead matches
    GPU (WER 1.39% on the 92-utterance set).
    A2A paths keep the upstream behaviour and are left untouched.
    """
    if not current_platform.is_npu():
        return

    scaled = 0
    for moe in model.modules():
        if not isinstance(moe, BailingMoE):
            continue
        if moe._enable_a2a_moe:  # noqa: leading-underscore
            continue
        factor = moe.routed_scaling_factor
        if factor in (None, 1.0):
            continue

        topk_config = getattr(moe.topk, "topk_config", None)
        if topk_config is not None:
            # Keep the factor out of the bf16 top-k weights.
            topk_config.routed_scaling_factor = 1.0
            if hasattr(topk_config, "apply_routed_scaling_factor_on_output"):
                topk_config.apply_routed_scaling_factor_on_output = False
        moe.routed_scaling_factor = 1.0
        if hasattr(moe, "_apply_routed_scaling_factor_on_output"):
            moe._apply_routed_scaling_factor_on_output = False

        orig_forward = moe.experts.forward

        def forward(
            hidden_states,
            topk_output,
            *args,
            _orig=orig_forward,
            _factor=float(factor),
            **kwargs,
        ):
            out = _orig(hidden_states, topk_output, *args, **kwargs)
            if isinstance(out, tuple):
                first = out[0]
                return ((first.float() * _factor).to(first.dtype),) + tuple(out[1:])
            return (out.float() * _factor).to(out.dtype)

        moe.experts.forward = forward
        scaled += 1
    logger.info("Ascend MoE routing scale applied (fp32 epilogue) to %d layers", scaled)
