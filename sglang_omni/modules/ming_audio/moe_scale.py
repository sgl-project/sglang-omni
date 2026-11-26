# SPDX-License-Identifier: Apache-2.0
"""Ascend MoE routing scale shared by the Ming audio models.

SGLang's Ascend fused MoE runners do not apply ``routed_scaling_factor``, and
sglang's BailingMoE applies it only on A2A paths, so a non-A2A NPU path drops
the factor and the MoE output stays too small.
"""

from __future__ import annotations

import logging

from sglang.srt.models.bailing_moe_v3 import BailingMoE
from torch import nn

from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)


def enable_ascend_moe_routing_scale(model: nn.Module) -> None:
    """Apply routed_scaling_factor to the expert output on Ascend.

    Folding the factor into the bf16 top-k weights drifts away from the GPU
    reference (WER 2.54% vs 1.37%), so scale the expert output in fp32 instead
    (WER 1.39%).
    """
    if not current_platform.is_npu():
        return
    else:
        pass

    scaled = 0
    for moe in model.modules():
        if not isinstance(moe, BailingMoE):
            continue
        else:
            pass
        if moe._enable_a2a_moe:  # noqa: leading-underscore
            continue
        else:
            pass
        factor = moe.routed_scaling_factor
        if factor in (None, 1.0):
            continue
        else:
            pass

        # Keep the factor out of the bf16 top-k weights and the model epilogue.
        moe.topk.topk_config.routed_scaling_factor = 1.0
        moe.topk.topk_config.apply_routed_scaling_factor_on_output = False
        moe.routed_scaling_factor = 1.0
        moe._apply_routed_scaling_factor_on_output = False  # noqa: leading-underscore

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
            else:
                return (out.float() * _factor).to(out.dtype)

        moe.experts.forward = forward
        scaled += 1
    logger.info("Ascend MoE routing scale applied (fp32 epilogue) to %d layers", scaled)
