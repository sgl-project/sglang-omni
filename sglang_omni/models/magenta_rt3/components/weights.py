# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""Where each language-model tensor of the original mrt3_base checkpoint lands in the torch model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from sglang_omni.models.magenta_rt3.architecture import MagentaRT3Config

CHECKPOINT_PREFIX = "params/depthformer/"
WeightLayout = Literal["copy", "dense", "attention_input", "attention_output"]


@dataclass(frozen=True, kw_only=True)
class WeightTarget:
    """Where one checkpoint tensor lands: rows of one parameter, after a layout change."""

    parameter_name: str
    layout: WeightLayout
    rows: tuple[int, int] | None = None


def arrange_checkpoint_tensor(
    tensor: torch.Tensor, layout: WeightLayout
) -> torch.Tensor:
    """Kernels are stored [input, ...output]; attention kernels as [model, heads, head_dimension]."""
    if layout == "dense":
        return tensor.T
    elif layout == "attention_input":
        return tensor.reshape(tensor.shape[0], -1).T
    elif layout == "attention_output":
        return tensor.reshape(tensor.shape[0], -1)
    else:
        return tensor


def checkpoint_weight_targets(config: MagentaRT3Config) -> dict[str, WeightTarget]:
    """Every language-model tensor of the checkpoint, keyed by its checkpoint name."""
    targets: dict[str, WeightTarget] = {}
    attention_width = config.num_heads * config.head_dimension
    depth_attention_width = config.depth_num_heads * config.depth_head_dimension

    def add(
        name: str,
        parameter_name: str,
        layout: WeightLayout = "copy",
        rows: tuple[int, int] | None = None,
    ) -> None:
        targets[CHECKPOINT_PREFIX + name] = WeightTarget(
            parameter_name=parameter_name, layout=layout, rows=rows
        )

    def add_layer(source: str, target: str, width: int, layer_index: int) -> None:
        for block in ("self_attention", "ffn"):
            add(f"{source}/{block}/pre_norm/scale", f"{target}.{block}_pre_norm")
            add(f"{source}/{block}/post_norm/scale", f"{target}.{block}_post_norm")
        for index, projection in enumerate(("query", "key", "value")):
            add(
                f"{source}/self_attention/attention/{projection}_projection/kernel",
                f"{target}.query_key_value_weight",
                "attention_input",
                (index * width, (index + 1) * width),
            )
        add(
            f"{source}/self_attention/output_projection/kernel",
            f"{target}.self_attention_output_weight",
            "attention_output",
        )
        add(f"{source}/ffn/ffn_layer1/kernel", f"{target}.ffn_input_weight", "dense")
        add(f"{source}/ffn/ffn_layer1/bias", f"{target}.ffn_input_bias")
        add(f"{source}/ffn/ffn_layer2/kernel", f"{target}.ffn_output_weight", "dense")
        add(f"{source}/ffn/ffn_layer2/bias", f"{target}.ffn_output_bias")
        if target.startswith("depth_layers"):
            pass
        else:
            add(
                f"{source}/self_attention/attention/sink_scalars",
                f"{target}.self_attention_sink_scalars",
            )
        if target.startswith("temporal_layers"):
            cross = f"{source}/cross_attention"
            add(f"{cross}/pre_norm/scale", f"{target}.cross_attention_pre_norm")
            add(f"{cross}/post_norm/scale", f"{target}.cross_attention_post_norm")
            add(
                f"{cross}/attention/query_projection/kernel",
                f"{target}.cross_attention_query_weight",
                "attention_input",
            )
            add(
                f"{cross}/attention/sink_scalars",
                f"{target}.cross_attention_sink_scalars",
            )
            add(
                f"{cross}/output_projection/kernel",
                f"{target}.cross_attention_output_weight",
                "attention_output",
            )
            for index, projection in enumerate(("key", "value")):
                first_row = (2 * layer_index + index) * width
                add(
                    f"{cross}/attention/{projection}_projection/kernel",
                    "temporal_cross_key_value_weight",
                    "attention_input",
                    (first_row, first_row + width),
                )
        else:
            pass

    style_embedder = "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder"
    add(f"{style_embedder}/mulan_dequantizer/embedding", "style_embedding")
    add(
        f"{style_embedder}/depth_input_adapter/kernel",
        "style_projection_weight",
        "dense",
    )
    add(
        "encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding",
        "regular_embedding",
    )
    add("encoder/body/encoder_ln/scale", "encoder_norm_scale")
    add("encoder/body/encoder_ln/bias", "encoder_norm_bias")
    add("decoder/decoder_embedding/embedding/embedding", "output_embedding")
    add("decoder/depth_body/depth_input_adapter/kernel", "depth_input_weight", "dense")
    add("decoder/depth_body/final_ln/scale", "depth_norm_scale")
    add("decoder/depth_body/final_ln/bias", "depth_norm_bias")
    add("decoder/depth_body/to_logits/kernel", "logits_weight", "dense")
    add("decoder/depth_body/to_logits/bias", "logits_bias")
    for index in range(config.encoder_layers):
        add_layer(
            f"encoder/body/transformer/x_layers_{index}",
            f"encoder_layers.{index}",
            attention_width,
            index,
        )
    for index in range(config.temporal_layers):
        add_layer(
            f"decoder/temporal_body/transformer/x_layers_{index}",
            f"temporal_layers.{index}",
            attention_width,
            index,
        )
    for index in range(config.depth_layers):
        add_layer(
            f"decoder/depth_body/transformer/x_layers_{index}",
            f"depth_layers.{index}",
            depth_attention_width,
            index,
        )
    return targets


__all__ = [
    "CHECKPOINT_PREFIX",
    "WeightTarget",
    "arrange_checkpoint_tensor",
    "checkpoint_weight_targets",
]
