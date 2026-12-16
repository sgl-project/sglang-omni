# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402 - onnx import gate

from sglang_omni.models.avtr.hubert import (  # noqa: E402 - onnx import gate
    input_statistics,
    onnx_state_dict,
)


def test_hubert_weights_come_from_the_named_bias_after_each_matmul_and_an_aliased_conv_bias_reads_its_tensor():
    weight = np.arange(6, dtype=np.float32).reshape(2, 3)
    conv_weight = np.ones((4, 1, 3), dtype=np.float32)
    conv_bias = np.arange(4, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "onnx::MatMul_7"], ["projected"]),
            helper.make_node(
                "Add",
                ["hubert.encoder.layers.3.attention.q_proj.bias", "projected"],
                ["q"],
            ),
            helper.make_node(
                "Identity",
                ["hubert.feature_extractor.conv_layers.0.conv.bias"],
                ["hubert.feature_extractor.conv_layers.1.conv.bias"],
            ),
            helper.make_node(
                "Conv",
                [
                    "audio",
                    "hubert.feature_extractor.conv_layers.1.conv.weight",
                    "hubert.feature_extractor.conv_layers.1.conv.bias",
                ],
                ["features"],
            ),
        ],
        "graph",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, 8]),
        ],
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 3]),
            helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4, 6]),
        ],
        [
            numpy_helper.from_array(weight, "onnx::MatMul_7"),
            numpy_helper.from_array(
                np.zeros(3, dtype=np.float32),
                "hubert.encoder.layers.3.attention.q_proj.bias",
            ),
            numpy_helper.from_array(
                conv_weight, "hubert.feature_extractor.conv_layers.1.conv.weight"
            ),
            numpy_helper.from_array(
                conv_bias, "hubert.feature_extractor.conv_layers.0.conv.bias"
            ),
        ],
    )
    state_dict = onnx_state_dict(graph)
    assert torch.equal(
        state_dict["encoder.layers.3.attention.q_proj.weight"],
        torch.from_numpy(weight.T.copy()),
    )
    assert torch.equal(
        state_dict["feature_extractor.conv_layers.1.conv.bias"],
        torch.from_numpy(conv_bias),
    )
    assert "encoder.layers.3.attention.q_proj.bias" in state_dict


def normalizing_graph(first: str):
    def constant(name: str, value: float):
        return helper.make_node(
            "Constant",
            [],
            [name],
            value=numpy_helper.from_array(np.array([value], dtype=np.float32)),
        )

    return helper.make_graph(
        [
            constant("mean", 0.25),
            constant("deviation", 0.5),
            helper.make_node(first, ["audio", "mean"], ["centered"]),
            helper.make_node("Div", ["centered", "deviation"], ["normalized"]),
        ],
        "graph",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("normalized", TensorProto.FLOAT, [1, 8])],
    )


def test_the_audio_is_normalized_with_the_statistics_the_export_starts_with():
    """Without them HuBERT hears speech at a fifth of the level it was tuned at, and nothing else fails."""
    assert input_statistics(normalizing_graph("Sub")) == (0.25, 0.5)
    with pytest.raises(ValueError, match="starts with Add"):
        input_statistics(normalizing_graph("Add"))
