# SPDX-License-Identifier: Apache-2.0
"""FP16 graph decode keeps the two post-norms and the biased ReLU projection."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.gpt_sovits import engine_builder
from sglang_omni.models.gpt_sovits.hf_config import GPTSoVITSConfig
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel


def prepare_model(
    device: str, dtype: torch.dtype, cuda_graph: bool
) -> GPTSoVITSTextToSemanticModel:
    builder = engine_builder.GPTSoVITSEngineBuilder(
        context_length=1536,
        unsplit_context_length=4096,
        max_sentence_tokens=768,
        max_running_requests=32,
        cuda_graph=cuda_graph,
        async_decode=True,
        compile_sampler=True,
        sampler_cuda_graph=True,
    )
    model = (
        GPTSoVITSTextToSemanticModel(GPTSoVITSConfig(num_hidden_layers=2))
        .to(device, dtype)
        .eval()
    )
    args = SimpleNamespace(disable_cuda_graph=not cuda_graph)
    with patch.object(engine_builder, "resolved_view", return_value=args):
        builder.compile_model(model, args)
    return model


@pytest.mark.parametrize(
    "dtype,cuda_graph",
    [(torch.float32, True), (torch.bfloat16, True), (torch.float16, False)],
)
def test_other_dtypes_and_eager_decode_keep_the_standard_block(
    dtype: torch.dtype,
    cuda_graph: bool,
) -> None:
    with patch.object(engine_builder.current_platform, "is_cuda", return_value=True):
        model = prepare_model("cpu", dtype, cuda_graph)
    assert model.decode_norm is None


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.inference_mode()
def test_captured_decode_matches_eager_for_changing_rows_and_weights() -> None:
    torch.manual_seed(11)
    model = prepare_model("cuda", torch.float16, True)
    assert model.decode_norm is not None
    for layer in model.layers:
        for norm in (layer.attention_norm, layer.feed_forward_norm):
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rows in (4, 1, 32):
            inputs = torch.randn(
                rows, model.config.hidden_size, device="cuda", dtype=torch.float16
            )
            attention = torch.randn_like(inputs)
            for layer in model.layers:
                layer.close_block(inputs, attention, model.decode_norm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = inputs
                for layer in model.layers:
                    output = layer.close_block(output, attention, model.decode_norm)
            for scale in (1.0, 0.125):
                inputs.normal_(std=scale)
                attention.normal_()
                graph.replay()
                expected = inputs
                for layer in model.layers:
                    expected = layer.close_block(expected, attention)
                assert torch.isfinite(output).all()
                assert (
                    F.cosine_similarity(output.float(), expected.float(), dim=-1).min()
                    >= 0.99999
                )
                torch.testing.assert_close(output, expected, atol=0.005, rtol=0.005)
