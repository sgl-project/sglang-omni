# SPDX-License-Identifier: Apache-2.0
"""Native generation plugin that keeps the Cosmos3 layers native recasts after loading out of AMX packing."""

from __future__ import annotations

from typing import Protocol

import torch
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    Cosmos3OmniTransformer,
)
from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry, HookType

WEIGHT_PROCESSING_TARGET = "sglang.multimodal_gen.runtime.utils.quantization_utils.process_model_weights_after_loading"


class WeightProcessing(Protocol):
    def __call__(
        self,
        model: torch.nn.Module,
        process_device: torch.device | None = None,
        *,
        quantized_only: bool = False,
    ) -> int: ...


def process_weights_keeping_recast_layers_dense(
    process_weights: WeightProcessing,
    model: torch.nn.Module,
    process_device: torch.device | None = None,
    *,
    quantized_only: bool = False,
) -> int:
    """Native packs these layers and then casts them to another dtype, which corrupts a packed weight and leaves a bias the packed kernel refuses."""
    if not isinstance(model, Cosmos3OmniTransformer):
        return process_weights(model, process_device, quantized_only=quantized_only)
    else:
        pass
    dense_parameters = [
        (layer, layer.weight, layer.bias)
        for recast_module in (model.time_embedder, model.proj_in, model.proj_out)
        for layer in recast_module.modules()
        if isinstance(layer, LinearBase)
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
    ]
    processed_layers = process_weights(
        model, process_device, quantized_only=quantized_only
    )
    for layer, weight, bias in dense_parameters:
        layer.weight = weight
        layer.bias = bias
        layer.use_intel_amx_backend = False
    return processed_layers


def register() -> None:
    """Entry point callback that native plugin discovery runs in the worker."""
    HookRegistry.register(
        WEIGHT_PROCESSING_TARGET,
        process_weights_keeping_recast_layers_dense,
        HookType.AROUND,
    )
