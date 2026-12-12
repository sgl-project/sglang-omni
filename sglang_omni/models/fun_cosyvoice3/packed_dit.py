# SPDX-License-Identifier: Apache-2.0
"""CosyVoice3 DiT on a packed sequence: the rows of a Flow batch concatenated
along the sequence for every per token module, attention within each row."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import accumulate, pairwise

import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from sglang.kernels.ops.attention.flash_attention import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from sglang.kernels.ops.attention.flash_attention_v4 import (
    is_flash_attention_v4_available,
)
from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
    flash_attn_varlen_func as fa4_flash_attn_varlen_func,
)
from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
    flash_attn_with_kvcache as fa4_flash_attn_with_kvcache,
)
from sglang.srt.utils import is_pin_memory_available
from sglang.srt.utils.custom_op import register_custom_op

from sglang_omni.models.fun_cosyvoice3.causal_conv import FusedConvPositionEmbedding
from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)

# Note (Jiaxin Deng): each positional conv has kernel 31, so it reads the 30
# frames before its input frame.
CONV_CONTEXT_FRAMES = 30
# note (ratish, chenyang): a row's chunks share a key prefix, so FA3 pages are one frame.
FA3_PAGE_SIZE = 1
FA3_DTYPES = (torch.float16, torch.bfloat16)
# note(ratish): the first call benchmark runs at a warmup shape, not a serving one,
# so its pick can change between boots; the heuristic config is the same on every boot.
DIT_INDUCTOR_OPTIONS: dict[str, bool] = {"triton.autotune_pointwise": False}
PACKED_INDUCTOR_OPTIONS: dict[str, bool] = {
    **DIT_INDUCTOR_OPTIONS,
    "emulate_precision_casts": True,
}


@cache
def uses_fa4(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] == 12
        and is_flash_attention_v4_available()
    )


def supports_ragged_attention(device: torch.device) -> bool:
    return device.type == "cuda" and (
        current_platform.supports_paged_fa3(device) or uses_fa4(device)
    )


def ragged_fa3(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    num_splits: int = 0,
) -> torch.Tensor:
    if uses_fa4(q.device):
        attention_kernel = fa4_flash_attn_with_kvcache
        # note (emre): automatic splits make the bits depend on the row's page count.
        num_splits = 1
    else:
        attention_kernel = flash_attn_with_kvcache
    return attention_kernel(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        causal=False,
        num_splits=num_splits,
    )


# note(ratish): the compiled forward calls FA3 through this alias-free op;
# eager calls ragged_fa3 directly and skips the custom op dispatch per block.
packed_fa3 = register_custom_op(
    ragged_fa3, op_name="fun_cosyvoice3_packed_fa3", mutates_args=[], out_shape="q"
)


def whole_row_fa3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    attention_kernel = (
        fa4_flash_attn_varlen_func if uses_fa4(q.device) else flash_attn_varlen_func
    )
    return attention_kernel(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        causal=False,
    )


packed_whole_row_fa3 = register_custom_op(
    whole_row_fa3,
    op_name="fun_cosyvoice3_whole_row_fa3",
    mutates_args=[],
    out_shape="q",
)


@dataclass(frozen=True)
class PackedRows:
    lengths: tuple[int, ...]
    starts_host: torch.Tensor
    starts: torch.Tensor
    row_ids: torch.Tensor
    positions: torch.Tensor
    # note (ratish): the positional convs read the packed frames with CONV_CONTEXT_FRAMES
    # zero frames before every row. Index 0 is the zero frame, 1 + i packed frame i.
    conv_input_index: torch.Tensor
    conv_output_index: torch.Tensor
    width: int

    @property
    def total(self) -> int:
        return sum(self.lengths)


def pack_rows(lengths: Sequence[int], device: torch.device) -> PackedRows:
    lengths = tuple(int(length) for length in lengths)
    pin_memory = is_pin_memory_available(device)
    starts_host = torch.tensor(
        (0, *accumulate(lengths)), dtype=torch.int64, pin_memory=pin_memory
    )
    starts = starts_host.to(device, non_blocking=True)
    total = int(starts_host[-1])
    row_ids = torch.repeat_interleave(
        torch.arange(len(lengths), device=device),
        torch.tensor(lengths, dtype=torch.int64, pin_memory=pin_memory).to(
            device, non_blocking=True
        ),
        output_size=total,
    )
    frames = torch.arange(total, device=device)
    conv_output_index = frames + CONV_CONTEXT_FRAMES * row_ids
    conv_input_index = frames.new_zeros(total + CONV_CONTEXT_FRAMES * len(lengths))
    conv_input_index[conv_output_index + CONV_CONTEXT_FRAMES] = frames + 1
    return PackedRows(
        lengths=lengths,
        starts_host=starts_host.to(torch.int32),
        starts=starts.to(torch.int32),
        row_ids=row_ids,
        positions=frames - starts[row_ids],
        conv_input_index=conv_input_index,
        conv_output_index=conv_output_index,
        width=max(lengths),
    )


def gather_rows(padded: torch.Tensor, rows: PackedRows) -> torch.Tensor:
    """(rows, width, channels) -> (1, total, channels), each row's first
    length frames in row order."""
    width = padded.shape[1]
    flat = padded.reshape(padded.shape[0] * width, padded.shape[2])
    return flat[rows.row_ids * width + rows.positions].unsqueeze(0)


def scatter_rows(packed: torch.Tensor, rows: PackedRows, width: int) -> torch.Tensor:
    """(1, total, channels) -> (rows, width, channels), zero past each row's
    length."""
    row_count, channels = len(rows.lengths), packed.shape[2]
    flat = packed.new_zeros(row_count * width, channels)
    flat[rows.row_ids * width + rows.positions] = packed[0]
    return flat.view(row_count, width, channels)


def chunk_causal_mask(
    length: int, chunk_size: int, device: torch.device
) -> torch.Tensor:
    """(length, length) bool: a frame attends every frame of its chunk and of
    the chunks before it, CosyVoice's subsequent_chunk_mask."""
    position = torch.arange(length, device=device)
    chunk_end = (position // chunk_size + 1) * chunk_size
    return position.unsqueeze(0) < chunk_end.unsqueeze(1)


def chunk_segments(
    lengths: Sequence[int], chunk_size: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """One query segment per (row, chunk), reading that row's frames
    [0, chunk end)."""
    segment_rows: list[int] = []
    segment_ends: list[int] = []
    offsets: list[int] = [0]
    for row, length in enumerate(lengths):
        frame = 0
        while frame < length:
            end = min((frame // chunk_size + 1) * chunk_size, length)
            segment_rows.append(row)
            segment_ends.append(end)
            offsets.append(offsets[-1] + end - frame)
            frame = end
    return tuple(segment_rows), tuple(segment_ends), tuple(offsets)


class RowAttention:
    """Attention within each row of a packed sequence, computed as the padded
    DiT computes it: one SDPA call over the rows scattered to the padded layout,
    under the row's key mask and, for hops, the chunk causal mask, built once
    per Flow call.
    """

    def __init__(self, rows: PackedRows, *, chunk_size: int | None, heads: int) -> None:
        self.rows = rows
        self.heads = heads
        width = rows.width
        device = rows.row_ids.device
        lengths = torch.tensor(
            rows.lengths, pin_memory=is_pin_memory_available(device)
        ).to(device, non_blocking=True)
        keys = torch.arange(width, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        if chunk_size is None:
            mask = keys.unsqueeze(1).expand(-1, width, -1)
        else:
            mask = keys.unsqueeze(1) & chunk_causal_mask(width, chunk_size, device)
        self.mask = mask.unsqueeze(1)

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """query, key, value: (1, total, heads * head_dim). Returns the same
        shape."""
        row_count, width = len(self.rows.lengths), self.rows.width
        padded = scatter_rows(torch.cat((query, key, value), dim=-1), self.rows, width)
        query, key, value = (
            part.view(row_count, width, self.heads, -1).transpose(1, 2)
            for part in padded.chunk(3, dim=-1)
        )
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=self.mask)
        return gather_rows(out.transpose(1, 2).reshape(row_count, width, -1), self.rows)


class RaggedRowAttention:
    """Chunk causal row attention on the packed sequence via FA3 paged KV, no
    pad-to-widest."""

    def __init__(
        self,
        rows: PackedRows,
        *,
        chunk_size: int,
        heads: int,
        head_dim: int,
    ) -> None:
        self.heads = heads
        self.head_dim = head_dim
        device = rows.row_ids.device
        segment_rows, segment_ends, offsets = chunk_segments(rows.lengths, chunk_size)
        row_starts = rows.starts_host.tolist()
        pin_memory = is_pin_memory_available(device)
        self.cache_seqlens = torch.tensor(
            segment_ends, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        self.cu_seqlens_q = torch.tensor(
            offsets, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        self.max_seqlen_q = max(end - start for start, end in pairwise(offsets))
        starts = torch.tensor(
            [row_starts[row] for row in segment_rows],
            dtype=torch.int32,
            pin_memory=pin_memory,
        ).to(device, non_blocking=True)
        # note (ratish): FA3 page ids must land inside the packed keys; pad with page 0.
        page = torch.arange(max(segment_ends), dtype=torch.int32, device=device)
        self.page_table = torch.where(
            page.unsqueeze(0) < self.cache_seqlens.unsqueeze(1),
            starts.unsqueeze(1) + page.unsqueeze(0),
            0,
        )

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """query, key, value: (1, total, heads * head_dim). Returns the same
        shape."""
        page_shape = (-1, FA3_PAGE_SIZE, self.heads, self.head_dim)
        if torch.compiler.is_compiling():
            fa3 = packed_fa3
        else:
            fa3 = ragged_fa3
        out = fa3(
            query[0].reshape(-1, self.heads, self.head_dim),
            key[0].reshape(page_shape),
            value[0].reshape(page_shape),
            self.cache_seqlens,
            self.page_table,
            self.cu_seqlens_q,
            self.max_seqlen_q,
        )
        return out.reshape(1, -1, self.heads * self.head_dim)


class WholeRowAttention:
    """Bidirectional attention within each whole row of the packed sequence via
    FA3 varlen. max_frames bounds the widest row."""

    def __init__(
        self, rows: PackedRows, *, heads: int, head_dim: int, max_frames: int
    ) -> None:
        self.heads = heads
        self.head_dim = head_dim
        self.cu_seqlens = rows.starts
        self.max_frames = max_frames

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """query, key, value: (1, total, heads * head_dim). Returns the same
        shape."""
        if torch.compiler.is_compiling():
            fa3 = packed_whole_row_fa3
        else:
            fa3 = whole_row_fa3
        head_shape = (-1, self.heads, self.head_dim)
        out = fa3(
            query[0].reshape(head_shape),
            key[0].reshape(head_shape),
            value[0].reshape(head_shape),
            self.cu_seqlens,
            self.max_frames,
        )
        return out.reshape(1, -1, self.heads * self.head_dim)


PackedRowAttention = RowAttention | RaggedRowAttention | WholeRowAttention


class PackedDiT:
    """DiT.forward over a packed sequence with the same modules in the same
    order. Attention is ragged on FA3 half-precision CUDA and padded elsewhere.
    """

    block_modulations: tuple[tuple[torch.nn.Parameter, ...], ...]
    final_modulations: tuple[torch.nn.Parameter, ...]

    def __init__(self, dit: torch.nn.Module, *, device: str | torch.device) -> None:
        self.dit = dit
        device = torch.device(device)
        self.is_ragged = supports_ragged_attention(device)
        self.use_fp8_feed_forward = False
        self.fp8_in_weights: list[torch.nn.Parameter] = []
        self.fp8_in_scales: list[float] = []
        self.fp8_out_weights: list[torch.nn.Parameter] = []
        self.fp8_out_scales: list[torch.nn.Parameter] = []
        self.is_compiled = False
        # note (ratish): Parameters, whose shapes Dynamo keeps static under the dynamic
        # prefix compile. to_q, to_k and to_v become row views of them, so the DiT
        # must already hold its serving dtype.
        qkv_weights: list[torch.nn.Parameter] = []
        qkv_biases: list[torch.nn.Parameter] = []
        with torch.no_grad():
            for block in dit.transformer_blocks:
                attention = block.attn
                projections = (attention.to_q, attention.to_k, attention.to_v)
                qkv_weight = torch.nn.Parameter(
                    torch.cat([projection.weight for projection in projections]),
                    requires_grad=False,
                )
                qkv_bias = torch.nn.Parameter(
                    torch.cat([projection.bias for projection in projections]),
                    requires_grad=False,
                )
                for index, projection in enumerate(projections):
                    rows = slice(
                        index * attention.inner_dim, (index + 1) * attention.inner_dim
                    )
                    projection.weight = torch.nn.Parameter(
                        qkv_weight[rows], requires_grad=False
                    )
                    projection.bias = torch.nn.Parameter(
                        qkv_bias[rows], requires_grad=False
                    )
                qkv_weights.append(qkv_weight)
                qkv_biases.append(qkv_bias)
        self.qkv_weights = tuple(qkv_weights)
        self.qkv_biases = tuple(qkv_biases)
        if uses_fa4(device):
            attention_name = "ragged FA4"
        elif self.is_ragged:
            attention_name = "ragged FA3"
        else:
            attention_name = "padded SDPA"
        logger.info(
            "Fun-CosyVoice3 Flow row attention on %s: %s",
            device,
            attention_name,
        )

    @property
    def chunk_size(self) -> int:
        return int(self.dit.static_chunk_size)

    def build_modulations(self, time_span: torch.Tensor, dtype: torch.dtype) -> None:
        """Every block's and the final layer's AdaLN modulation at each Euler step,
        once: they read only the step's time, and every solve takes the same steps."""
        dit = self.dit
        flow_time = torch.zeros(1, device=time_span.device, dtype=dtype)
        block_modulations: list[tuple[torch.nn.Parameter, ...]] = []
        final_modulations: list[torch.nn.Parameter] = []
        for t, _ in euler_step_times(time_span):
            flow_time[:] = t
            time_embedding = dit.time_embed(flow_time)
            # note (ratish): a Parameter per block, as qkv_weights; a stacked table's rows
            # compile to one LayerNorm kernel each, and a plain tensor's width to a symbol.
            block_modulations.append(
                tuple(
                    torch.nn.Parameter(
                        block.attn_norm.linear(block.attn_norm.silu(time_embedding)),
                        requires_grad=False,
                    )
                    for block in dit.transformer_blocks
                )
            )
            final_modulations.append(
                torch.nn.Parameter(
                    dit.norm_out.linear(dit.norm_out.silu(time_embedding)),
                    requires_grad=False,
                )
            )
        self.block_modulations = tuple(block_modulations)
        self.final_modulations = tuple(final_modulations)

    def row_attention(
        self, rows: PackedRows, *, streaming: bool, dtype: torch.dtype
    ) -> PackedRowAttention:
        attention = self.dit.transformer_blocks[0].attn
        heads = attention.heads
        head_dim = attention.inner_dim // heads
        row_attention: RaggedRowAttention | WholeRowAttention
        if not self.is_ragged or dtype not in FA3_DTYPES:
            return RowAttention(
                rows, chunk_size=self.chunk_size if streaming else None, heads=heads
            )
        elif streaming:
            row_attention = RaggedRowAttention(
                rows, chunk_size=self.chunk_size, heads=heads, head_dim=head_dim
            )
            dynamic_dims = [
                (row_attention.page_table, (0, 1)),
                (row_attention.cu_seqlens_q, 0),
                (row_attention.cache_seqlens, 0),
            ]
        else:
            row_attention = WholeRowAttention(
                rows, heads=heads, head_dim=head_dim, max_frames=rows.width
            )
            dynamic_dims = [(row_attention.cu_seqlens, 0)]
        if self.is_compiled:
            # note(ratish): hints, not constraints; they share x's total frames,
            # which the first call specializes, so mark_dynamic would fail.
            for tensor, dims in dynamic_dims + [
                (rows.row_ids, 0),
                (rows.positions, 0),
                (rows.conv_input_index, 0),
                (rows.conv_output_index, 0),
            ]:
                dynamo.maybe_mark_dynamic(tensor, dims)
        else:
            pass
        return row_attention

    def enable_fp8_feed_forward(self) -> None:
        device = next(self.dit.parameters()).device
        # note (emre): CUTLASS is absent on Apple Silicon, where this module also loads.
        from sglang_omni.models.fun_cosyvoice3 import fp8_feed_forward

        self.fp8_feed_forward = fp8_feed_forward.fp8_feed_forward
        self.fp8_min_rows = fp8_feed_forward.FP8_MIN_ROWS
        # note (emre): made once, a host copy in the op blocks until the GPU is idle.
        self.fp8_gelu_scale = torch.nn.Parameter(
            torch.tensor(
                fp8_feed_forward.GELU_SCALE, device=device, dtype=torch.float32
            ),
            requires_grad=False,
        )
        self.fp8_norm_scale = torch.nn.Parameter(
            torch.ones((), device=device, dtype=torch.float32),
            requires_grad=False,
        )
        with torch.no_grad():
            for block in self.dit.transformer_blocks:
                in_weight = block.ff.ff[0][0].weight.float()
                in_scale = in_weight.abs().max() / fp8_feed_forward.FP8_MAX
                self.fp8_in_weights.append(
                    torch.nn.Parameter(
                        (in_weight / in_scale)
                        .to(torch.float8_e4m3fn)
                        .unsqueeze(0)
                        .contiguous(),
                        requires_grad=False,
                    )
                )
                self.fp8_in_scales.append(in_scale.item())
                out_weight = block.ff.ff[2].weight.float()
                out_scale = out_weight.abs().max() / fp8_feed_forward.FP8_MAX
                fp8_weight = (out_weight / out_scale).to(torch.float8_e4m3fn)
                self.fp8_out_weights.append(
                    torch.nn.Parameter(fp8_weight.t().contiguous(), requires_grad=False)
                )
                self.fp8_out_scales.append(
                    torch.nn.Parameter(out_scale, requires_grad=False)
                )
        # note (emre): the kernel compiles on its first call, so it must not be a request.
        block = self.dit.transformer_blocks[0]
        ff_in = block.ff.ff[0][0]
        hidden_size = ff_in.weight.shape[1]
        with torch.no_grad():
            self.fp8_feed_forward(
                torch.zeros(
                    (1, fp8_feed_forward.FP8_MIN_ROWS, hidden_size),
                    device=device,
                    dtype=torch.bfloat16,
                ),
                torch.zeros((1, hidden_size), device=device, dtype=torch.bfloat16),
                torch.zeros((1, hidden_size), device=device, dtype=torch.bfloat16),
                self.fp8_norm_scale,
                self.fp8_in_weights[0],
                ff_in.bias,
                self.fp8_in_scales[0],
                self.fp8_out_weights[0],
                block.ff.ff[2].bias,
                self.fp8_out_scales[0],
                self.fp8_gelu_scale,
            )
        self.use_fp8_feed_forward = True
        logger.info("Fun-CosyVoice3 DiT feed forward runs in FP8")

    def compile(self, dtype: torch.dtype | None) -> bool:
        if not self.is_ragged or dtype not in FA3_DTYPES:
            logger.debug(
                f"Skipping PackedDiT torch.compile (ragged={self.is_ragged}, dtype={dtype})"
            )
            return False
        else:
            pass
        # note(ratish): not dynamic=True, which makes the head count and size symbolic;
        # the reshape into FA3's layout then copies query and key in every block.
        self.forward = torch.compile(
            self.forward,
            backend="inductor",
            fullgraph=True,
            options=dict(PACKED_INDUCTOR_OPTIONS),
        )
        self.is_compiled = True
        logger.info(
            "Compiled the Fun-CosyVoice3 PackedDiT forward "
            f"(fullgraph=True, emulate_precision_casts=True, dtype={dtype})"
        )
        return True

    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
        final_modulation: torch.Tensor,
        rows: PackedRows,
        attention: PackedRowAttention,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """x, mu, cond, spks: (1, total, channels); block_modulations: each block's
        (1, 6 * hidden) at the Euler step, final_modulation: (1, 2 * hidden);
        rope: rope(rows). Returns (1, total, out_channels)."""
        dit = self.dit
        h = dit.input_embed.proj(torch.cat((x, cond, mu, spks), dim=-1))
        h = self.conv_pos_embed(h, rows) + h
        residual = h
        for block_index, block in enumerate(dit.transformer_blocks):
            norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulate_block(
                block.attn_norm.norm, h, block_modulations[block_index]
            )
            h = h + gate_msa.unsqueeze(1) * self.attend(
                block.attn,
                norm,
                rope,
                attention,
                self.qkv_weights[block_index],
                self.qkv_biases[block_index],
            )
            # note (emre): the branch stays in the compiled graph, so small M never pays
            # for the Python op. c1 lost about 1% to that call.
            if self.use_fp8_feed_forward and h.shape[1] >= self.fp8_min_rows:
                ff_out = self.fp8_feed_forward(
                    h.to(torch.bfloat16),
                    scale_mlp,
                    shift_mlp,
                    self.fp8_norm_scale,
                    self.fp8_in_weights[block_index],
                    block.ff.ff[0][0].bias,
                    self.fp8_in_scales[block_index],
                    self.fp8_out_weights[block_index],
                    block.ff.ff[2].bias,
                    self.fp8_out_scales[block_index],
                    self.fp8_gelu_scale,
                )
            else:
                ff_norm = (
                    block.ff_norm(h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
                )
                ff_out = block.ff(ff_norm)
            h = h + gate_mlp.unsqueeze(1) * ff_out
        if dit.long_skip_connection is not None:
            h = dit.long_skip_connection(torch.cat((h, residual), dim=-1))
        else:
            pass
        h = modulate_final(dit.norm_out.norm, h, final_modulation)
        return dit.proj_out(h)

    def conv_pos_embed(self, h: torch.Tensor, rows: PackedRows) -> torch.Tensor:
        # note (ratish): the padded call zero pads conv2's input, not conv1's output,
        # so conv2's gaps are gathered again.
        first_input = torch.cat((h.new_zeros(1, h.shape[2]), h[0]))[
            rows.conv_input_index
        ]
        first_output = self.positional_conv(first_input, 0)
        second_input = torch.cat(
            (
                first_output.new_zeros(1, first_output.shape[1]),
                first_output[rows.conv_output_index],
            )
        )[rows.conv_input_index]
        second_output = self.positional_conv(second_input, 1)
        return second_output[rows.conv_output_index].unsqueeze(0)

    def positional_conv(self, x: torch.Tensor, conv_index: int) -> torch.Tensor:
        """Positional conv conv_index and its Mish over x: (frames, channels), each
        output frame reading the CONV_CONTEXT_FRAMES frames before it."""
        conv_pos_embed = self.dit.input_embed.conv_pos_embed
        if isinstance(conv_pos_embed, FusedConvPositionEmbedding):
            return conv_pos_embed.conv(x.unsqueeze(0), conv_index)[0]
        else:
            conv = (conv_pos_embed.conv1, conv_pos_embed.conv2)[conv_index]
            return conv(x.T.unsqueeze(0))[0].T

    def rope_angles(self, frame_count: int) -> torch.Tensor:
        """RoPE angles of positions [0, frame_count), (1, frame_count, rotary
        dims), in float32."""
        angles, scale = self.dit.rotary_embed.forward_from_seq_len(frame_count)
        assert not isinstance(scale, torch.Tensor), "the DiT's RoPE has no xpos scale"
        return angles

    @staticmethod
    def attend(
        attn: torch.nn.Module,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        attention: PackedRowAttention,
        qkv_weight: torch.Tensor,
        qkv_bias: torch.Tensor,
    ) -> torch.Tensor:
        query, key, value = F.linear(x, qkv_weight, qkv_bias).chunk(3, dim=-1)
        if torch.compiler.is_compiling():
            query = rotated(query, *rope)
            key = rotated(key, *rope)
        else:
            rotate_in_place(query, *rope)
            rotate_in_place(key, *rope)
        out = attention(query, key, value).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](out))


def rotate_in_place(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """x: (1, total, heads * head_dim). Interleaved RoPE in float32 on the
    rotary dims, rounded back into x."""
    # note (ratish): the DiT rotates only the first rotary dims of the
    # flattened heads, so the rest of x is never copied.
    rotary = x[..., : cos.shape[-1]]
    half = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(-2)
    rotary.copy_(rotary * cos + half * sin)


def rotated(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # note(ratish): the same values as rotate_in_place; compiled, its in-place write
    # becomes a full copy of x before FA3, while this where is one kernel.
    rotary_dims, width = cos.shape[-1], x.shape[-1]
    cos = F.pad(cos, (0, width - rotary_dims))
    sin = F.pad(sin, (0, width - rotary_dims))
    half = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    turned = (x * cos + half * sin).to(x.dtype)
    is_rotary = torch.arange(width, device=x.device) < rotary_dims
    return torch.where(is_rotary, turned, x)


def euler_step_times(
    time_span: torch.Tensor,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Each Euler step's time and size, the time accumulated over the steps
    rather than read from time_span."""
    t, dt = time_span[0], time_span[1] - time_span[0]
    for step in range(1, len(time_span)):
        yield t, dt
        t = t + dt
        if step < len(time_span) - 1:
            dt = time_span[step + 1] - t
        else:
            pass


def modulate_block(
    layer_norm: torch.nn.LayerNorm, x: torch.Tensor, modulation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DiT block's AdaLayerNormZero given its modulation, (1, 6 * hidden)."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(
        6, dim=1
    )
    x = layer_norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
    return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


def modulate_final(
    layer_norm: torch.nn.LayerNorm, x: torch.Tensor, modulation: torch.Tensor
) -> torch.Tensor:
    """The DiT's AdaLayerNormZero_Final given its modulation, (1, 2 * hidden)."""
    scale, shift = modulation.chunk(2, dim=1)
    return layer_norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]


def solve_flow_euler_packed(
    estimator: PackedDiT,
    noise: torch.Tensor,
    time_span: torch.Tensor,
    mu: torch.Tensor,
    spks: torch.Tensor,
    cond: torch.Tensor,
    twin_rows: PackedRows,
    attention: PackedRowAttention,
    angles: torch.Tensor,
    *,
    cfg_rate: float,
) -> torch.Tensor:
    """Euler steps with classifier free guidance, the rows and their twins in one
    DiT call. noise, mu, cond: (1, total, channels), spks: (rows, channels),
    twin_rows the rows then their twins, angles covering the widest row."""
    total = noise.shape[1]
    mu_cfg = torch.cat((mu, torch.zeros_like(mu)), dim=1)
    cond_cfg = torch.cat((cond, torch.zeros_like(cond)), dim=1)
    spks_cfg = torch.cat((spks, torch.zeros_like(spks)), dim=0)
    spks_cfg = spks_cfg[twin_rows.row_ids].unsqueeze(0)
    # note(ratish): once per solve and outside the compiled forward,
    # whose graph would otherwise hold RoPE's autocast region and miss the AOT cache.
    angles = angles[:, twin_rows.positions]
    rope = (angles.cos(), angles.sin())
    x = noise
    for step, (_, dt) in enumerate(euler_step_times(time_span)):
        vector_field = estimator.forward(
            torch.cat((x, x), dim=1),
            mu_cfg,
            spks_cfg,
            cond_cfg,
            estimator.block_modulations[step],
            estimator.final_modulations[step],
            twin_rows,
            attention,
            rope,
        )
        conditional = vector_field[:, :total]
        unconditional = vector_field[:, total:]
        x = x + dt * ((1.0 + cfg_rate) * conditional - cfg_rate * unconditional)
    return x.float()
