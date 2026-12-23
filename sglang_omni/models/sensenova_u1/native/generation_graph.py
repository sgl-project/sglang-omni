# SPDX-License-Identifier: Apache-2.0
"""Replay SenseNova denoising steps from breakable CUDA graphs captured at warmup."""
import logging

import torch
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from torch import nn
from transformers.cache_utils import Cache

from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import (
    Qwen3Model,
    attend_generation_cache,
)

logger = logging.getLogger(__name__)


class CapturedDecoder(nn.Module):
    """Run the decoder layers of one denoising step with attention as a graph break."""

    def __init__(self, decoder: Qwen3Model) -> None:
        super().__init__()
        self.layers: nn.ModuleList = decoder.layers[: decoder.config.num_hidden_layers]
        self.past_key_values: Cache | None = None

    def allocate_attention_output(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_index: int,
        softmax_scale: float,
    ) -> torch.Tensor:
        """The graph output factory receives the same arguments as attend."""
        return torch.empty_like(
            query_states.transpose(1, 2), memory_format=torch.contiguous_format
        )

    # note (Wes): replay repeats the captured addresses, so attention runs between graph segments to reach the prefix cache of the current request and guidance branch.
    @eager_on_graph(output_factory=allocate_attention_output)
    def attend(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_index: int,
        softmax_scale: float,
    ) -> torch.Tensor:
        return attend_generation_cache(
            self.past_key_values.layers[layer_index],
            query_states,
            key_states,
            value_states,
            softmax_scale,
        )

    def forward(
        self, hidden_states: torch.Tensor, indexes: torch.LongTensor
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer.forward_gen(
                hidden_states,
                image_gen_indicators=None,
                exist_non_image_gen_tokens=False,
                exist_image_gen_tokens=True,
                indexes=indexes,
                use_cache=True,
                update_cache=False,
                graph_attention=self.attend,
            )
        return hidden_states


class GraphGenerationBlocks(nn.Module):
    """Capture denoising steps during warmup and replay them for later requests."""

    def __init__(self, decoder: Qwen3Model) -> None:
        super().__init__()
        self.captured_decoder: CapturedDecoder = CapturedDecoder(decoder)
        self.graph_runner: BaseBreakableCudaGraphRunner = BaseBreakableCudaGraphRunner(
            self.captured_decoder, decoder.device
        )
        self.should_capture: bool = False

    def release_cuda_graphs(self, reason: str = "weights offloaded") -> None:
        self.graph_runner.reset(disabled_reason=reason)
        logger.warning(
            f"SenseNova CUDA graphs dropped, requests run eagerly until restart: {reason}"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        indexes: torch.LongTensor,
        past_key_values: Cache,
        **unused_arguments: torch.Tensor | bool | None,
    ) -> torch.Tensor:
        inputs = dict(hidden_states=hidden_states, indexes=indexes)
        self.captured_decoder.past_key_values = past_key_values
        try:
            if self.should_capture:
                self.graph_runner.capture(**inputs)
            else:
                pass
            return self.graph_runner(**inputs)
        finally:
            self.captured_decoder.past_key_values = None
