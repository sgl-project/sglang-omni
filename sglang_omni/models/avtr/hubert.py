# SPDX-License-Identifier: Apache-2.0
"""The AVTR-1 release's fine-tuned HuBERT-Large, loaded into the transformers HubertModel from the initializers of its ONNX export."""

from __future__ import annotations

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch.nn.utils import parametrize
from transformers import HubertConfig, HubertModel

HIDDEN_SIZE = 1024
NUM_HEADS = 16
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
ONNX_PREFIX = "hubert."
POSITION_CONV_BIAS = "hubert.encoder.pos_conv_embed.conv.bias"


def hubert_config() -> HubertConfig:
    return HubertConfig(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=24,
        num_attention_heads=NUM_HEADS,
        intermediate_size=4096,
        hidden_act="gelu",
        feat_extract_norm="layer",
        feat_extract_activation="gelu",
        conv_bias=True,
        feat_proj_layer_norm=True,
        do_stable_layer_norm=True,
        num_conv_pos_embeddings=128,
        num_conv_pos_embedding_groups=16,
        layer_norm_eps=1e-5,
        apply_spec_augment=False,
        mask_time_prob=0.0,
        mask_feature_prob=0.0,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        feat_proj_dropout=0.0,
        layerdrop=0.0,
    )


def input_statistics(graph: onnx.GraphProto) -> tuple[float, float]:
    """The fixed mean and deviation the export normalizes its audio with, the first two nodes the input goes through."""
    constants = {
        node.output[0]: numpy_helper.to_array(node.attribute[0].t)
        for node in graph.node
        if node.op_type == "Constant"
    }
    (subtract,) = [node for node in graph.node if graph.input[0].name in node.input]
    (divide,) = [node for node in graph.node if subtract.output[0] in node.input]
    if (subtract.op_type, divide.op_type) != ("Sub", "Div"):
        raise ValueError(
            f"the HuBERT export starts with {subtract.op_type} and {divide.op_type}, not the normalization of its audio"
        )
    else:
        return (
            float(constants[subtract.input[1]].item()),
            float(constants[divide.input[1]].item()),
        )


def onnx_state_dict(graph: onnx.GraphProto) -> dict[str, torch.Tensor]:
    """HubertModel weights from the export: named initializers keep their names, a linear weight is the transposed MatMul operand whose sum with a named bias follows it, and a name the export aliased to an equal tensor reads that tensor."""
    initializers = {
        tensor.name: np.array(numpy_helper.to_array(tensor))
        for tensor in graph.initializer
    }
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
        # Note (Junnan Li): the export keeps one copy of equal tensors, such as the biases of feature convolutions 1 to 6, which are those of convolution 0, and names the others through Identity nodes.
        if node.op_type == "Identity" and node.input[0] in initializers:
            initializers[node.output[0]] = initializers[node.input[0]]
        else:
            pass
    state_dict = {
        name.removeprefix(ONNX_PREFIX): torch.from_numpy(value)
        for name, value in initializers.items()
        if name.startswith(ONNX_PREFIX)
    }
    for node in graph.node:
        if (
            node.op_type == "MatMul"
            and node.input[1] in initializers
            and node.input[1].startswith("onnx::")
        ):
            (add,) = [
                consumer
                for consumer in consumers[node.output[0]]
                if consumer.op_type == "Add"
            ]
            (bias,) = [name for name in add.input if name.startswith(ONNX_PREFIX)]
            state_dict[
                bias.removeprefix(ONNX_PREFIX).removesuffix(".bias") + ".weight"
            ] = torch.from_numpy(initializers[node.input[1]].T.copy())
        elif (
            node.op_type == "Conv"
            and len(node.input) > 2
            and node.input[2] == POSITION_CONV_BIAS
        ):
            state_dict["encoder.pos_conv_embed.conv.weight"] = torch.from_numpy(
                initializers[node.input[1]]
            )
        else:
            pass
    return state_dict


class AvtrHubert(torch.nn.Module):
    """50 Hz HuBERT features of raw [-1, 1] 16 kHz audio: [B, T, 1024]."""

    def __init__(self) -> None:
        super().__init__()
        self.hubert = HubertModel(hubert_config())
        self.register_buffer("audio_mean", torch.zeros(()))
        self.register_buffer("audio_deviation", torch.ones(()))
        convolution = self.hubert.encoder.pos_conv_embed.conv
        # Note (Junnan Li): the export folded the weight normalization of the position convolution into one weight.
        if parametrize.is_parametrized(convolution, "weight"):
            parametrize.remove_parametrizations(
                convolution, "weight", leave_parametrized=True
            )
        else:
            pass

    def load_onnx(self, path: str) -> None:
        graph = onnx.load(path).graph
        mean, deviation = input_statistics(graph)
        self.audio_mean.fill_(mean)
        self.audio_deviation.fill_(deviation)
        self.hubert.load_state_dict(onnx_state_dict(graph), strict=True)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.hubert(
            (audio - self.audio_mean) / self.audio_deviation
        ).last_hidden_state


__all__ = ["AvtrHubert"]
