# SPDX-License-Identifier: Apache-2.0
"""AMX-packed linear layers for the MiniMax Music 3 DIT on CPU."""

from __future__ import annotations

import torch
from sglang.srt.layers.amx_utils import (
    amx_process_weight_after_loading,
    dim_is_supported,
)
from sglang.srt.utils import cpu_has_amx_support
from torch import Tensor, nn


class AMXPackedLinear(nn.Module):
    """Multiply in bf16 through SGLang's AMX kernel and return the input dtype."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.packed_weight = nn.Parameter(
            amx_process_weight_after_loading(linear.weight.detach().to(torch.bfloat16)),
            requires_grad=False,
        )
        if linear.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(linear.bias.detach().float(), requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        projected = torch.ops.sgl_kernel.weight_packed_linear(
            rows, self.packed_weight, self.bias, True
        )
        return projected.reshape(*x.shape[:-1], -1).to(x.dtype)


def pack_linear_layers(module: nn.Module) -> int:
    """Replace the linear layers AMX can run under module and return how many."""
    packed_layers = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if (
                isinstance(child, nn.Linear)
                and child.weight.device.type == "cpu"
                and cpu_has_amx_support()
                and dim_is_supported(child.weight)
            ):
                setattr(parent, name, AMXPackedLinear(child))
                packed_layers += 1
            else:
                pass
    return packed_layers


__all__ = ["AMXPackedLinear", "pack_linear_layers"]
