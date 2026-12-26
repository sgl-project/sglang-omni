# SPDX-License-Identifier: Apache-2.0
"""The V5 flow conditioning as one chain of launches over channels-last FP16 states."""

import torch
from torch import nn

from sglang_omni.models.gpt_sovits.cutedsl.convolution import Finish, Tile
from sglang_omni.models.gpt_sovits.cutedsl.generator import Convolution
from sglang_omni.models.gpt_sovits.cutedsl.prior import (
    ContentChain,
    LinearMap,
    Reader,
    linear_map,
    to_fp16,
)
from sglang_omni.models.gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    V5_FEATURE_FRAME_STRIDE,
)
from sglang_omni.models.gpt_sovits.sovits.decoder import WaveNet
from sglang_omni.models.gpt_sovits.sovits.text_encoder import ContentBatch, TextEncoder

POINTWISE_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=16, ahead=8, ring=2)
GATE_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=16, ahead=8, ring=3)
BRIDGE_SLOPE = 0.01


class FeatureChain:
    """Semantic codes and phones to the conditioning features. The sum of the WaveNet's skip outputs is taken after its last projection, whose weights the skips carry."""

    @torch.no_grad()
    def __init__(
        self,
        encoder: TextEncoder,
        codebook: torch.Tensor,
        *,
        bridge: nn.Conv1d,
        pre: nn.Conv1d,
        net: WaveNet,
        post: nn.Conv1d,
        frames: int,
        phones: int,
    ) -> None:
        """codebook is [entries, channels]; frames and phones are the longest rows."""
        self.channels = channels = net.hidden_channels
        self.content = ContentChain(encoder, codebook, frames=frames, phones=phones)
        self.bridge = Reader(
            bridge.weight,
            bridge.bias,
            tile=POINTWISE_TILE,
            norm=encoder.encoder2.norm_layers_2[-1],
            activated=True,
        )
        # note (XXXXRT666): each content frame becomes two feature frames, which the first projection writes side by side.
        self.pre = Convolution(
            pre.weight.repeat(V5_FEATURE_FRAME_STRIDE, 1, 1),
            pre.bias.repeat(V5_FEATURE_FRAME_STRIDE),
            tile=POINTWISE_TILE,
        )
        self.gates = [
            Convolution(
                layer.weight,
                layer.bias,
                tile=GATE_TILE,
                left=layer.padding[0],
                finish=Finish.GATE,
            )
            for layer in net.in_layers
        ]
        last = linear_map(post)
        self.outputs = [
            residual_and_skip(linear_map(layer), last, channels)
            for layer in net.res_skip_layers
        ]
        self.post_bias = to_fp16(last.bias)

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        conditioning: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Codes [rows, frames / 2], phones [rows, phones] and conditioning [rows, layers * 2 * channels] to features [rows, 2 * frames, channels]."""
        states = self.content(codes, phones, fusion_bias, frame_lengths, phone_lengths)
        rows, frames, _ = states.value.shape
        channels, rate = self.channels, V5_FEATURE_FRAME_STRIDE
        new = states.value.new_empty
        bridged = new(rows, frames, channels)
        doubled = new(rows, frames, rate * channels)
        self.bridge(states, bridged, frame_lengths, slope=BRIDGE_SLOPE)
        self.pre([bridged], doubled, frame_lengths)
        # note (XXXXRT666): the residual state and the sum of the skips lie next to each other, so that one launch adds to both.
        both = new(rows, rate * frames, 2 * channels)
        hidden, features = both.split(channels, 2)
        hidden.copy_(doubled.view_as(hidden))
        features.copy_(self.post_bias)
        gated = new(rows, rate * frames, channels)
        for index, (gate, output) in enumerate(
            zip(self.gates, self.outputs, strict=True)
        ):
            voice = conditioning[:, index * 2 * channels :]
            gate([hidden], gated, frame_lengths, rate=rate, extra=voice)
            target = both if index + 1 < len(self.gates) else features
            output([gated], target, frame_lengths, rate=rate, residual=target)
        return features


def residual_and_skip(layer: LinearMap, last: LinearMap, channels: int) -> Convolution:
    """A WaveNet layer's projection with the last projection folded into its skip half. The last layer only has that half."""
    skip_weight = last.weight @ layer.weight[-channels:]
    skip_bias = last.weight @ layer.bias[-channels:]
    return Convolution(
        torch.cat([layer.weight[:-channels], skip_weight]).unsqueeze(-1),
        torch.cat([layer.bias[:-channels], skip_bias]),
        tile=POINTWISE_TILE,
        residual=True,
    )


class FeatureChainGraph:
    """A chain captured for up to rows sentences of frames content frames and phones phones."""

    @torch.no_grad()
    def __init__(
        self,
        chain: FeatureChain,
        rows: int,
        frames: int,
        phones: int,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> None:
        self.chain = chain
        like = chain.content.phone_table
        with torch.cuda.stream(stream):
            codes = frames // SEMANTIC_FRAME_STRIDE
            self.semantic_ids = like.new_zeros((1, rows, codes), dtype=torch.long)
            self.phone_ids = like.new_zeros((rows, phones), dtype=torch.long)
            self.fusion_bias = like.new_zeros(rows, chain.content.channels)
            self.conditioning = like.new_zeros(
                rows, len(chain.gates) * 2 * chain.channels
            )
            self.lengths = like.new_zeros((2, rows), dtype=torch.int32)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"
            ):
                features = chain(
                    self.semantic_ids[0],
                    self.phone_ids,
                    self.fusion_bias,
                    self.conditioning,
                    *self.lengths.unbind(),
                )
                self.features = features.transpose(1, 2)

    def replay(
        self,
        batch: ContentBatch,
        timbre_embedding: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> torch.Tensor:
        rows, phones = batch.phone_ids.shape
        codes = batch.semantic_ids.shape[-1]
        self.semantic_ids[:, :rows, :codes].copy_(batch.semantic_ids)
        self.phone_ids[:rows, :phones].copy_(batch.phone_ids)
        fusion_bias = self.chain.content.fusion_bias(timbre_embedding[:, :, 0])
        self.fusion_bias[:rows].copy_(fusion_bias)
        self.conditioning[:rows].copy_(conditioning[..., 0])
        # note (XXXXRT666): the kernels skip rows of length zero.
        unused = [0] * (self.lengths.shape[1] - rows)
        lengths = torch.tensor(
            [batch.content_lengths + unused, batch.phone_lengths + unused],
            dtype=torch.int32,
            device="cpu",
        )
        self.lengths.copy_(lengths, non_blocking=True)
        self.graph.replay()
        frames = codes * SEMANTIC_FRAME_STRIDE * V5_FEATURE_FRAME_STRIDE
        return self.features[:rows, :, :frames].clone()
