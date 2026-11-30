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
    """Fold routed_scaling_factor into the routing weights on Ascend.

    Scaling the top-k weights is numerically equivalent (the factor distributes
    over the weighted expert sum) and only touches this model instance. A2A
    paths keep the upstream behaviour: the model layer already applies the
    factor there, so folding it into top-k as well would scale twice.
    """
    if not current_platform.is_npu():
        return

    scaled = 0
    for moe in model.modules():
        if not isinstance(moe, BailingMoE):
            continue
        if moe._enable_a2a_moe:  # noqa: leading-underscore
            continue
        if moe.routed_scaling_factor in (None, 1.0):
            continue
        moe.topk.topk_config.apply_routed_scaling_factor_on_output = True
        # Top-k already carries the factor; the epilogue must not repeat it.
        moe._apply_routed_scaling_factor_on_output = False  # noqa: leading-underscore
        scaled += 1
    logger.info("Ascend MoE routing scale applied to %d layers", scaled)
