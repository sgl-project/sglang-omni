# SPDX-License-Identifier: Apache-2.0
"""Ascend MoE routing scale shared by the Ming audio models.

SGLang's Ascend fused MoE runners do not apply routed_scaling_factor to the
expert output, and BailingMoE applies it only on A2A paths, so a non-A2A NPU
path drops the factor. The Ascend top-k op can fold it into the routed weights,
but SGLang leaves apply_routed_scaling_factor_on_output off on Ascend.
"""

from __future__ import annotations

import logging

from sglang.srt.models.bailing_moe_v3 import BailingMoE
from torch import nn

from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)


def enable_ascend_moe_routing_scale(model: nn.Module) -> None:
    """Turn on the Ascend top-k routing scale on every non-A2A BailingMoE layer."""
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

        topk_config = moe.topk.topk_config
        topk_config.routed_scaling_factor = factor
        topk_config.apply_routed_scaling_factor_on_output = True
        scaled += 1
    logger.info(
        "Ascend MoE routing scale folded into top-k weights for %d layers", scaled
    )
