# SPDX-License-Identifier: Apache-2.0
"""The V2 Pro prior and inverse flow as one chain of launches over channels-last FP16 states."""

import math
from dataclasses import dataclass
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
import torch.nn.functional as F
import tvm_ffi
from cutlass import cute
from torch import nn

from sglang_omni.models.gpt_sovits.cutedsl.attention import (
    EMBED_PIECES,
    QUERIES,
    RELATIVE_ROWS,
    THREADS,
    AttentionShape,
    attention_kernel,
    embed_kernel,
    fit_attention,
)
from sglang_omni.models.gpt_sovits.cutedsl.compiler import (
    compile_host,
    current_stream,
    fake_tensor,
    fake_view,
)
from sglang_omni.models.gpt_sovits.cutedsl.convolution import Finish, Tile
from sglang_omni.models.gpt_sovits.cutedsl.generator import Convolution
from sglang_omni.models.gpt_sovits.cutedsl.runtime import block_limits
from sglang_omni.models.gpt_sovits.cutedsl.strips import STRIP_CHANNELS
from sglang_omni.models.gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE
from sglang_omni.models.gpt_sovits.sovits.decoder import (
    ResidualCouplingBlock,
    ResidualCouplingLayer,
)
from sglang_omni.models.gpt_sovits.sovits.text_encoder import (
    ChannelLayerNorm,
    ContentBatch,
    RelativePositionTransformer,
    TextEncoder,
)

QKV_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=12, ahead=12, ring=1)
OUTPUT_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=6, ahead=12, ring=1)
UP_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=6, ahead=12, ring=3)
DOWN_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=2, ahead=12, ring=12)
PRE_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=12, ahead=6, ring=1)
GATE_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=6, ahead=12, ring=5)
SHIFT_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=3, ahead=12, ring=4)
FUSE_TILE = Tile(groups=1, frame_tiles=1, channel_tiles=6, ahead=11, ring=4)


@cute.jit
def attention_host(
    query: cute.Tensor,
    key: cute.Tensor,
    value: cute.Tensor,
    relative_keys: cute.Tensor,
    relative_values: cute.Tensor,
    out: cute.Tensor,
    query_lengths: cute.Tensor,
    key_lengths: cute.Tensor,
    scale: cutlass.Float32,
    stream: cuda.CUstream,
    shape: cutlass.Constexpr,
) -> None:
    attention_kernel(
        query,
        key,
        value,
        relative_keys,
        relative_values,
        out,
        query_lengths,
        key_lengths,
        scale,
        shape,
    ).launch(
        grid=(
            cute.ceil_div(cutlass.Int32(query.shape[1]), QUERIES),
            cutlass.Int32(query.shape[2]) // shape.channels,
            cutlass.Int32(query.shape[0]),
        ),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@cute.jit
def embed_host(
    ids: cute.Tensor,
    table: cute.Tensor,
    out: cute.Tensor,
    repeat: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    pieces = cutlass.Int32(out.shape[1]) * (out.shape[2] // STRIP_CHANNELS)
    embed_kernel(ids, table, out, repeat).launch(
        grid=(cute.ceil_div(pieces, EMBED_PIECES), cutlass.Int32(ids.shape[0]), 1),
        block=(EMBED_PIECES, 1, 1),
        stream=stream,
    )


@cache
def compile_attention(shape: AttentionShape) -> tvm_ffi.Function:
    half, size = cutlass.Float16, cutlass.sym_int64
    memory = fake_view(half, size(), size(), size())
    relative = fake_tensor(half, RELATIVE_ROWS, shape.channels)
    lengths = fake_tensor(cutlass.Int32, size())
    return compile_host(
        attention_host,
        fake_view(half, size(), size(), size()),
        memory,
        memory,
        relative,
        relative,
        fake_view(half, size(), size(), size()),
        lengths,
        lengths,
        cutlass.Float32(1.0),
        constants=(shape,),
    )


@cache
def compile_embedding(channels: int) -> tvm_ffi.Function:
    half, size = cutlass.Float16, cutlass.sym_int64
    return compile_host(
        embed_host,
        fake_view(cutlass.Int64, size(), size(), alignment=8),
        fake_tensor(half, size(), channels),
        fake_tensor(half, size(), size(), channels),
        cutlass.Int32(1),
        constants=(),
    )


def to_fp16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.float16).contiguous()


@dataclass(frozen=True)
class LinearMap:
    """A pointwise projection: its matrix [outputs, inputs] and its bias."""

    weight: torch.Tensor
    bias: torch.Tensor


def linear_map(layer: nn.Conv1d) -> LinearMap:
    return LinearMap(layer.weight[:, :, 0], layer.bias)


class Attention:
    """Attention over whole rows, with learned relative keys and values if there are any."""

    def __init__(
        self, channels: int, keys: int, relative: tuple[torch.Tensor, ...] = ()
    ) -> None:
        self.scale = 1 / math.sqrt(channels)
        self.launch = compile_attention(
            fit_attention(channels, keys, len(relative) > 0, block_limits())
        )
        device = torch.device("cuda", torch.cuda.current_device())
        unused = torch.zeros((RELATIVE_ROWS, channels), device=device)
        self.relative_keys, self.relative_values = (
            to_fp16(F.pad(offsets, (0, 0, 0, RELATIVE_ROWS - offsets.shape[0])))
            for offsets in relative or (unused, unused)
        )

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor,
        query_lengths: torch.Tensor,
        key_lengths: torch.Tensor,
    ) -> None:
        self.launch(
            query,
            key,
            value,
            self.relative_keys,
            self.relative_values,
            out,
            query_lengths,
            key_lengths,
            self.scale,
            current_stream(),
        )


@dataclass(frozen=True)
class Residual:
    """A state whose residual block is not closed yet: the layer norm of value + update, which the kernel that reads it next takes itself. Without an update, the value."""

    value: torch.Tensor
    update: torch.Tensor | None = None


class Reader:
    """A convolution that closes the residual block before it."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        tile: Tile,
        norm: ChannelLayerNorm | None,
        left: int = 0,
        activated: bool = False,
        finish: Finish = Finish.PLAIN,
    ) -> None:
        self.convolution = Convolution(
            weight,
            bias,
            tile=tile,
            left=left,
            activated=activated,
            finish=finish,
            norm=None if norm is None else (norm.gamma, norm.beta),
        )

    def __call__(
        self,
        state: Residual,
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        slope: float = 1.0,
    ) -> None:
        """Write the convolution to out and the closed state to kept."""
        if state.update is None:
            sources = [state.value]
        else:
            sources = [state.update, state.value]
        self.convolution(sources, out, lengths, kept=kept, extra=noise, slope_out=slope)


class EncoderLayer:
    """Relative self-attention and a convolutional feed-forward block, each normalized after its residual."""

    def __init__(
        self, encoder: RelativePositionTransformer, index: int, keys: int
    ) -> None:
        attention, feed_forward = encoder.attn_layers[index], encoder.ffn_layers[index]
        projections = (attention.conv_q, attention.conv_k, attention.conv_v)
        up, down = feed_forward.conv_1, feed_forward.conv_2
        self.wide_channels = up.out_channels
        self.qkv = Reader(
            torch.cat([layer.weight for layer in projections]),
            torch.cat([layer.bias for layer in projections]),
            tile=QKV_TILE,
            norm=encoder.norm_layers_2[index - 1] if index else None,
        )
        self.attention = Attention(
            attention.head_channels,
            keys,
            (attention.emb_rel_k[0], attention.emb_rel_v[0]),
        )
        self.output = Convolution(
            attention.conv_o.weight, attention.conv_o.bias, tile=OUTPUT_TILE
        )
        self.up = Reader(
            up.weight,
            up.bias,
            tile=UP_TILE,
            norm=encoder.norm_layers_1[index],
            left=up.padding[0],
            activated=True,
        )
        self.down = Convolution(
            down.weight, down.bias, tile=DOWN_TILE, left=down.padding[0]
        )

    def __call__(self, state: Residual, lengths: torch.Tensor) -> Residual:
        value = state.value
        rows, frames, channels = value.shape
        if state.update is None:
            closed, kept = value, None
        else:
            closed = kept = torch.empty_like(value)
        qkv = value.new_empty(rows, frames, 3 * channels)
        self.qkv(state, qkv, lengths, kept=kept)
        mixed, attended = torch.empty_like(value), torch.empty_like(value)
        self.attention(*qkv.split(channels, 2), mixed, lengths, lengths)
        self.output([mixed], attended, lengths)
        wide = value.new_empty(rows, frames, self.wide_channels)
        middle, update = torch.empty_like(value), torch.empty_like(value)
        self.up(Residual(closed, attended), wide, lengths, kept=middle, slope=0.0)
        self.down([wide], update, lengths)
        return Residual(middle, update)


class Coupling:
    """One coupling of the inverse flow. The skip outputs of all WaveNet layers and the final projection are one linear map, and channel flips are folded into the weights."""

    def __init__(self, coupling: ResidualCouplingLayer, *, flipped: bool) -> None:
        net = coupling.enc
        self.channels = channels = net.hidden_channels
        pre = coupling.pre
        self.pre = Convolution(
            pre.weight.flip(1) if flipped else pre.weight, pre.bias, tile=PRE_TILE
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
        self.residuals = [
            Convolution(
                layer.weight[:channels],
                layer.bias[:channels],
                tile=OUTPUT_TILE,
                residual=True,
            )
            for layer in net.res_skip_layers[:-1]
        ]
        post = linear_map(coupling.post)
        skips = [linear_map(layer) for layer in net.res_skip_layers]
        shift = torch.cat([post.weight @ skip.weight[-channels:] for skip in skips], 1)
        skip_bias = torch.stack([skip.bias[-channels:] for skip in skips]).sum(0)
        bias = post.bias + post.weight @ skip_bias
        if flipped:
            shift, bias = shift.flip(0), bias.flip(0)
        else:
            pass
        self.shift = Convolution(
            -shift.unsqueeze(-1), -bias, tile=SHIFT_TILE, residual=True
        )

    def __call__(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        conditioning: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        """Shift target in place by a function of source. conditioning is [rows, layers * 2 * channels]."""
        rows, frames, _ = source.shape
        channels = self.channels
        hidden = source.new_empty(rows, frames, channels)
        gated = source.new_empty(rows, frames, channels * len(self.gates))
        self.pre([source], hidden, lengths)
        for index, gate in enumerate(self.gates):
            activations = gated[:, :, index * channels : (index + 1) * channels]
            voice = conditioning[:, index * 2 * channels :]
            gate([hidden], activations, lengths, extra=voice)
            if index < len(self.residuals):
                self.residuals[index]([activations], hidden, lengths, residual=hidden)
            else:
                pass
        self.shift([gated], target, lengths, residual=target)


class ContentChain:
    """Semantic codes and phones to the last states of the text encoder. Consecutive pointwise maps are multiplied together ahead of time."""

    @torch.no_grad()
    def __init__(
        self,
        encoder: TextEncoder,
        codebook: torch.Tensor,
        *,
        frames: int,
        phones: int,
    ) -> None:
        """codebook is [entries, channels]; frames and phones are the longest rows."""
        projection = linear_map(encoder.ssl_proj)
        self.channels = projection.weight.shape[0]
        self.content_table = to_fp16(codebook @ projection.weight.T + projection.bias)
        self.phone_table = to_fp16(encoder.text_embedding.weight)
        self.embed = compile_embedding(self.channels)
        self.content_layers, self.phone_layers, self.output_layers = (
            [
                EncoderLayer(stack, index, keys)
                for index in range(len(stack.attn_layers))
            ]
            for stack, keys in (
                (encoder.encoder_ssl, frames),
                (encoder.encoder_text, phones),
                (encoder.encoder2, frames),
            )
        )
        fusion, attention = encoder.mrte, encoder.mrte.cross_attention
        content, text = linear_map(fusion.c_pre), linear_map(fusion.text_pre)
        query, output = linear_map(attention.conv_q), linear_map(attention.conv_o)
        memory = [linear_map(layer) for layer in (attention.conv_k, attention.conv_v)]
        memory_weight = torch.cat([part.weight for part in memory])
        memory_bias = torch.cat([part.bias for part in memory])
        back = linear_map(fusion.c_post)
        self.width = content.weight.shape[0]
        self.query = Reader(
            (query.weight @ content.weight).unsqueeze(-1),
            query.bias + query.weight @ content.bias,
            tile=QKV_TILE,
            norm=encoder.encoder_ssl.norm_layers_2[-1],
        )
        self.memory = Reader(
            (memory_weight @ text.weight).unsqueeze(-1),
            memory_bias + memory_weight @ text.bias,
            tile=QKV_TILE,
            norm=encoder.encoder_text.norm_layers_2[-1],
        )
        self.cross_attention = Attention(attention.head_channels, phones)
        self.timbre_weight = back.weight
        self.timbre_bias = back.bias + back.weight @ (output.bias + content.bias)
        fused = [back.weight @ output.weight, back.weight @ content.weight]
        self.fuse = Convolution(torch.cat(fused, 1).unsqueeze(-1), None, tile=FUSE_TILE)

    def fusion_bias(self, timbre: torch.Tensor) -> torch.Tensor:
        """The bias [rows, channels] that a reference's timbre [rows, 512] gives the fused projection."""
        return to_fp16(timbre @ self.timbre_weight.T + self.timbre_bias)

    def look_up(
        self, ids: torch.Tensor, table: torch.Tensor, repeat: int
    ) -> torch.Tensor:
        """Entries of ids [rows, count], each over repeat frames."""
        rows, count = ids.shape
        out = table.new_empty(rows, count * repeat, self.channels)
        self.embed(ids, table, out, repeat, current_stream())
        return out

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> Residual:
        """Codes [rows, frames / 2] and phones [rows, phones] to states [rows, frames, channels] before their last norm."""
        contents = Residual(
            self.look_up(codes, self.content_table, SEMANTIC_FRAME_STRIDE)
        )
        texts = Residual(self.look_up(phones, self.phone_table, 1))
        rows, frames, channels = contents.value.shape
        for layer in self.content_layers:
            contents = layer(contents, frame_lengths)
        for layer in self.phone_layers:
            texts = layer(texts, phone_lengths)
        new = self.phone_table.new_empty
        query = new(rows, frames, self.width)
        memory = new(rows, phones.shape[1], 2 * self.width)
        fused = new(rows, frames, self.width + channels)
        attended, content = fused.split((self.width, channels), 2)
        self.query(contents, query, frame_lengths, kept=content)
        self.memory(texts, memory, phone_lengths)
        self.cross_attention(
            query, *memory.split(self.width, 2), attended, frame_lengths, phone_lengths
        )
        hidden = new(rows, frames, channels)
        self.fuse([fused], hidden, frame_lengths, bias=fusion_bias)
        states = Residual(hidden)
        for layer in self.output_layers:
            states = layer(states, frame_lengths)
        return states


class PriorChain:
    """Semantic codes, phones and noise to the generator's latent."""

    @torch.no_grad()
    def __init__(
        self,
        encoder: TextEncoder,
        flow: ResidualCouplingBlock,
        codebook: torch.Tensor,
        *,
        frames: int,
        phones: int,
    ) -> None:
        """codebook is [entries, channels]; frames and phones are the longest rows."""
        self.content = ContentChain(encoder, codebook, frames=frames, phones=phones)
        assert encoder.proj is not None
        self.sample = Reader(
            encoder.proj.weight,
            encoder.proj.bias,
            tile=OUTPUT_TILE,
            norm=encoder.encoder2.norm_layers_2[-1],
            finish=Finish.SAMPLE,
        )
        self.couplings = [
            Coupling(coupling, flipped=index % 2 == 0)
            for index, coupling in enumerate(reversed(flow.flows[::2]))
        ]

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        conditioning: torch.Tensor,
        noise: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Codes [rows, frames / 2], phones [rows, phones], conditioning [rows, couplings, layers * 2 * channels] and scaled noise [rows, frames, channels] to the latent [rows, frames, channels]."""
        states = self.content(codes, phones, fusion_bias, frame_lengths, phone_lengths)
        latent = torch.empty_like(noise)
        self.sample(states, latent, frame_lengths, noise=noise)
        first, second = latent.chunk(2, 2)
        for index, coupling in enumerate(self.couplings):
            source, target = (second, first) if index % 2 == 0 else (first, second)
            coupling(source, target, conditioning[:, index], frame_lengths)
        return latent


class PriorChainGraph:
    """A chain captured for up to rows sentences of frames frames and phones phones."""

    @torch.no_grad()
    def __init__(
        self,
        chain: PriorChain,
        rows: int,
        frames: int,
        phones: int,
        conditioning_shape: torch.Size,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> None:
        """conditioning_shape is [couplings, layers * 2 * channels]."""
        self.chain = chain
        self.capacity = rows, frames, phones
        like = chain.content.phone_table
        with torch.cuda.stream(stream):
            codes = frames // SEMANTIC_FRAME_STRIDE
            self.codes = like.new_zeros((rows, codes), dtype=torch.long)
            self.phones = like.new_zeros((rows, phones), dtype=torch.long)
            self.fusion_bias = like.new_zeros(rows, chain.content.channels)
            self.conditioning = like.new_zeros(rows, *conditioning_shape)
            self.noise = like.new_zeros(rows, frames, chain.content.channels)
            self.lengths = like.new_zeros((2, rows), dtype=torch.int32)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"
            ):
                latent = chain(
                    self.codes,
                    self.phones,
                    self.fusion_bias,
                    self.conditioning,
                    self.noise,
                    *self.lengths.unbind(),
                )
                self.latent = latent.transpose(1, 2)

    def replay(
        self,
        batch: ContentBatch,
        timbre: torch.Tensor,
        flow_bias: torch.Tensor,
        noise: torch.Tensor,
        noise_scale: float,
    ) -> torch.Tensor:
        rows, _, frames = noise.shape
        self.codes[:rows, : batch.semantic_ids.shape[-1]].copy_(batch.semantic_ids[0])
        self.phones[:rows, : batch.phone_ids.shape[-1]].copy_(batch.phone_ids)
        self.fusion_bias[:rows].copy_(self.chain.content.fusion_bias(timbre[:, :, 0]))
        self.conditioning[:rows].copy_(flow_bias[..., 0])
        self.noise[:rows, :frames].copy_((noise * noise_scale).transpose(1, 2))
        # note (XXXXRT666): the kernels skip rows of length zero.
        unused = [0] * (self.capacity[0] - rows)
        lengths = torch.tensor(
            [batch.content_lengths + unused, batch.phone_lengths + unused],
            dtype=torch.int32,
            device="cpu",
        )
        self.lengths.copy_(lengths, non_blocking=True)
        self.graph.replay()
        return self.latent[:rows, :, :frames].clone()
