# SPDX-License-Identifier: Apache-2.0
"""Prefix K/V cache for the chunk-causal streaming DiT.

A causal hop re-solves the whole utterance so far. Under the chunk-causal mask
a frame only attends to its own chunk and the chunks before it, the causal
positional convs only look left and every hop restarts from the same noise, so
a frame whose chunk is complete produces the same K and V at every Euler step
and layer on every later hop. This keeps those in a paged pool and runs a hop
over the frames past them, attending to the cached prefix.

The frames of a reference prompt's whole chunks that read no generated token are the
same in every stream that speaks with it, so the pool keeps them once and those
streams start past them.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from sglang.srt.utils import is_pin_memory_available

from sglang_omni.models.fun_cosyvoice3.packed_dit import (
    CONV_CONTEXT_FRAMES,
    FA3_PAGE_SIZE,
    PACKED_INDUCTOR_OPTIONS,
    PackedDiT,
    euler_step_times,
    modulate_block,
    modulate_final,
    packed_fa3,
    ragged_fa3,
    rotate_in_place,
    rotated,
)

# note (XXXXRT): one chunk of the released model, so a shared prompt ends on a block's edge and no stream writes into its blocks.
BLOCK_FRAMES = 50
# note(ratish): FA3's pick for these segments with a tight page table; pinned, since a
# graph's wider table would change the pick and the result.
PREFIX_FA3_SPLITS = 1


class PrefixForward(Protocol):
    def __call__(
        self,
        estimator: PackedDiT,
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        x: torch.Tensor,
        mu: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
        final_modulation: torch.Tensor,
        attention: PrefixRowAttention,
        rope: tuple[torch.Tensor, torch.Tensor],
        first_context: torch.Tensor,
        second_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


class PrefixKVPool:
    """K and V for every (Euler step, layer) in blocks of BLOCK_FRAMES pages;
    keys[euler_step][layer] is a (pages, 1, head_num, head_dim) tensor of its
    own."""

    def __init__(
        self,
        *,
        layer_num: int,
        euler_steps: int,
        head_num: int,
        head_dim: int,
        capacity_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        block_count = max(int(capacity_frames) // BLOCK_FRAMES, 0)
        self.padding_block = block_count
        shape = ((block_count + 1) * BLOCK_FRAMES, FA3_PAGE_SIZE, head_num, head_dim)
        # Note (Jiaxin Deng): separate storages, not views of one slab: the
        # compiled hop mutates them in place only when its inputs don't alias.
        self.keys = [
            [torch.empty(shape, device=device, dtype=dtype) for _ in range(layer_num)]
            for _ in range(euler_steps)
        ]
        self.values = [
            [torch.empty(shape, device=device, dtype=dtype) for _ in range(layer_num)]
            for _ in range(euler_steps)
        ]
        # note (XXXXRT): a row's conv context sits in the slot of the first block it owns, so the captured solve reads and writes contexts by index. The slot past the blocks stays zero, an empty prefix's context, and unused rows write to the last one.
        self.contexts = torch.empty(
            block_count + 2,
            euler_steps,
            2,
            CONV_CONTEXT_FRAMES,
            head_num * head_dim,
            device=device,
            dtype=dtype,
        )
        self.contexts[self.empty_context_slot] = 0
        self.free_blocks: list[int] = list(range(block_count))
        # note (XXXXRT): least recently used first; one no stream reads gives its blocks up when a row needs them.
        self.prompts: OrderedDict[bytes, PromptPrefix] = OrderedDict()
        self.device = device
        # Note (Jiaxin Deng): the compile warmup installs the compiled contract.
        self.forward: PrefixForward = forward_prefix

    @property
    def empty_context_slot(self) -> int:
        return self.padding_block

    @property
    def unused_context_slot(self) -> int:
        return self.padding_block + 1

    @property
    def free_frames(self) -> int:
        return len(self.free_blocks) * BLOCK_FRAMES

    def reclaim(self, block_count: int) -> bool:
        """Drop unused prompts, least recently used first, until block_count blocks are
        free; False, with nothing dropped, when they cannot be."""
        if block_count <= len(self.free_blocks):
            return True
        else:
            pass
        idle = [prompt for prompt in self.prompts.values() if prompt.reader_count == 0]
        idle_blocks = sum(len(row.blocks) for prompt in idle for row in prompt.pair)
        if block_count > len(self.free_blocks) + idle_blocks:
            return False
        else:
            for prompt in idle:
                if block_count <= len(self.free_blocks):
                    break
                else:
                    self.drop_prompt(prompt)
            return True

    def drop_prompt(self, prompt: PromptPrefix) -> None:
        self.prompts.pop(prompt.key)
        for row in prompt.pair:
            self.release(row.blocks)
            row.blocks = []
            row.context_slot = None

    def allocate(self, block_count: int) -> list[int] | None:
        if not self.reclaim(block_count):
            return None
        else:
            taken = self.free_blocks[-block_count:] if block_count else []
            del self.free_blocks[len(self.free_blocks) - block_count :]
            return taken

    def release(self, blocks: list[int]) -> None:
        self.free_blocks.extend(blocks)

    @staticmethod
    def bytes_per_frame(
        *,
        layer_num: int,
        euler_steps: int,
        head_num: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> int:
        return (
            2
            * layer_num
            * euler_steps
            * head_num
            * head_dim
            * torch.tensor([], dtype=dtype).element_size()
        )


@dataclass
class PrefixCacheRow:
    """One row's (one CFG twin's) cached frames. A row that starts past a shared
    prompt lists the prompt's blocks first and does not own them."""

    blocks: list[int] = field(default_factory=list)
    prompt: PromptPrefix | None = None
    committed_frames: int = 0
    # The pool's context slot holding each positional conv's input over the last committed
    # frames at each Euler step; None before the first solve.
    context_slot: int | None = None

    @property
    def allocated_frames(self) -> int:
        return len(self.blocks) * BLOCK_FRAMES

    @property
    def shared_block_count(self) -> int:
        return 0 if self.prompt is None else len(self.prompt.pair[0].blocks)

    @property
    def own_context_slot(self) -> int:
        return self.blocks[self.shared_block_count]

    def pages(self, device: torch.device) -> torch.Tensor:
        blocks = torch.tensor(self.blocks, dtype=torch.int32, device=device)
        return (
            blocks.unsqueeze(1) * BLOCK_FRAMES
            + torch.arange(BLOCK_FRAMES, dtype=torch.int32, device=device)
        ).reshape(-1)


@dataclass(kw_only=True, eq=False)
class PromptPrefix:
    """The leading whole chunks of one reference prompt, both CFG twins, cached for every
    stream that speaks with it. The step that adds it solves it."""

    key: bytes
    frames: int
    pair: tuple[PrefixCacheRow, PrefixCacheRow]
    reader_count: int = 0

    @property
    def is_solved(self) -> bool:
        return self.pair[0].committed_frames == self.frames


def prompt_prefix_frames(
    prompt_token_count: int, *, lookahead: int, token_mel_ratio: int, chunk_size: int
) -> int:
    """The mel frames of a prompt's whole chunks that read no token after it; 0 when a
    chunk is not one block."""
    if chunk_size == BLOCK_FRAMES:
        frames = max(prompt_token_count - lookahead, 0) * token_mel_ratio
        return frames // chunk_size * chunk_size
    else:
        return 0


def rows_after_prompt(
    pool: PrefixKVPool, key: bytes, prompt_frames: int, total_frames: int
) -> tuple[PrefixCacheRow, PrefixCacheRow] | None:
    """A fresh twin pair past the prompt's cached frames with room for total_frames,
    the prompt added to the pool when it is new; None without room."""
    prompt = pool.prompts.get(key)
    if prompt is None:
        twins = (PrefixCacheRow(), PrefixCacheRow())
        if not grow_rows(pool, list(twins), [prompt_frames, prompt_frames]):
            return None
        else:
            prompt = PromptPrefix(key=key, frames=prompt_frames, pair=twins)
            pool.prompts[key] = prompt
    else:
        pool.prompts.move_to_end(key)
    pair = (PrefixCacheRow(), PrefixCacheRow())
    for row, prompt_row in zip(pair, prompt.pair, strict=True):
        row.blocks = list(prompt_row.blocks)
        row.prompt = prompt
        row.committed_frames = prompt.frames
        row.context_slot = prompt_row.context_slot
        prompt.reader_count += 1
    if grow_rows(pool, list(pair), [total_frames, total_frames]):
        return pair
    else:
        release_rows(pool, list(pair))
        return None


def grow_rows(
    pool: PrefixKVPool, rows: list[PrefixCacheRow], total_frames: list[int]
) -> bool:
    """Give every row enough blocks for its total frames; on a shortfall
    nothing is taken and False is returned."""
    needed_blocks = [
        max((frames + BLOCK_FRAMES - 1) // BLOCK_FRAMES - len(row.blocks), 0)
        for row, frames in zip(rows, total_frames, strict=True)
    ]
    if not pool.reclaim(sum(needed_blocks)):
        return False
    else:
        for row, block_count in zip(rows, needed_blocks, strict=True):
            taken = pool.allocate(block_count)
            assert taken is not None
            row.blocks.extend(taken)
        return True


def release_rows(pool: PrefixKVPool, rows: list[PrefixCacheRow]) -> None:
    for row in rows:
        prompt = row.prompt
        if prompt is None:
            pool.release(row.blocks)
        else:
            pool.release(row.blocks[row.shared_block_count :])
            row.prompt = None
            prompt.reader_count -= 1
            # note (XXXXRT): the step that was to solve it failed.
            if prompt.reader_count == 0 and not prompt.is_solved:
                pool.drop_prompt(prompt)
            else:
                pass
        row.blocks = []
        row.committed_frames = 0
        row.context_slot = None


def commit_rows(rows: list[PrefixCacheRow], committed_frames: list[int]) -> None:
    """The rows after a solve that wrote their contexts to their own slots."""
    for row, frames in zip(rows, committed_frames, strict=True):
        row.committed_frames = frames
        row.context_slot = row.own_context_slot


@dataclass(frozen=True, kw_only=True)
class PrefixStepLayout:
    """Frames and row slots are per CFG half; frames past a step's own are padding."""

    half_frames: int
    row_slots: int
    segment_count: int
    page_table_width: int

    @property
    def block_table_width(self) -> int:
        return -(-self.page_table_width // BLOCK_FRAMES)

    @property
    def index_sizes(self) -> tuple[int, ...]:
        """The lengths of a PrefixRowAttention's parts in the vector load_step_indices
        fills."""
        frames = 2 * self.half_frames
        twin_slots = 2 * self.row_slots
        context_frames = twin_slots * CONV_CONTEXT_FRAMES
        return (
            frames,
            frames,
            frames,
            frames,
            frames + context_frames,
            context_frames,
            self.segment_count,
            self.segment_count,
            self.segment_count + 1,
            (twin_slots + 1) * self.block_table_width,
            twin_slots,
            twin_slots,
        )


def load_step_indices(
    indices: np.ndarray,
    *,
    rows: list[PrefixCacheRow],
    new_frames: Sequence[int],
    layout: PrefixStepLayout,
    pool: PrefixKVPool,
    chunk_size: int,
    is_final: Sequence[bool] = (),
    context_rows: Sequence[int | None] = (),
) -> list[int]:
    """Fill indices, sum(layout.index_sizes) int64, for a step and return the frames each
    row holds complete after it. rows: the conditional rows, then their unconditional
    twins; new_frames, is_final and context_rows are per row of one CFG half, the last
    the row whose final frames this step are the row's conv context, None for its cached
    one.

    Queries are each row's new frames in chunk segments; keys are the row's cached prefix
    plus its new frames, all addressed through pool pages. A segment reads up to its own
    end, in a final row up to the row's end. The convs read one packed sequence: unused
    slots' contexts, then per CFG half each row's context and new frames, then the half's
    padding frames."""
    assert chunk_size <= BLOCK_FRAMES, "a padding segment reads one block"
    row_count = len(rows) // 2
    row_slots = layout.row_slots
    padding_frames = layout.half_frames - sum(new_frames)
    assert padding_frames >= 0 and row_count <= row_slots
    indices[:] = 0
    (
        positions,
        conv_output_index,
        speaker_index,
        write_index,
        extended_index,
        tail_index,
        segment_rows,
        segment_ends,
        offsets,
        block_table,
        context_slots,
        next_context_slots,
    ) = np.split(indices, np.cumsum(layout.index_sizes)[:-1])
    block_table = block_table.reshape(2 * row_slots + 1, layout.block_table_width)
    padding_row = 2 * row_slots
    block_table[padding_row, 0] = pool.padding_block
    context_slots[:] = pool.empty_context_slot
    next_context_slots[:] = pool.unused_context_slot
    segment_rows[:] = padding_row
    context_frames = np.arange(CONV_CONTEXT_FRAMES)
    first_new_frame = 2 * row_slots * CONV_CONTEXT_FRAMES
    committed_frames: list[int] = []
    packed_frame = 0
    extended_frame = 2 * (row_slots - row_count) * CONV_CONTEXT_FRAMES
    segment = 0
    for half in range(2):
        row_ends: list[int] = []
        for index in range(row_count + 1):
            if index == row_count:
                slot, length, end_frame = row_slots, padding_frames, padding_frames
                frames = np.arange(length) % chunk_size
                pages = pool.padding_block * BLOCK_FRAMES + frames
                segment_row, is_final_row = padding_row, False
                starts = np.arange(0, length, chunk_size)
                ends = np.minimum(starts + chunk_size, length)
                read_ends = ends - starts
            else:
                row = rows[half * row_count + index]
                slot = segment_row = half * row_slots + index
                start_frame, length = row.committed_frames, new_frames[index]
                end_frame = start_frame + length
                assert (
                    row.allocated_frames >= end_frame
                ), "row holds fewer pages than frames"
                is_final_row = bool(is_final) and is_final[index]
                frames = np.arange(start_frame, end_frame)
                blocks = np.array(row.blocks)
                read_blocks = blocks[: layout.block_table_width]
                block_table[slot, : len(read_blocks)] = read_blocks
                pages = (
                    blocks[frames // BLOCK_FRAMES] * BLOCK_FRAMES
                    + frames % BLOCK_FRAMES
                )
                # note(ratish): a frame's K and V are final once its whole chunk exists,
                # so a row keeps whole chunks and recomputes the rest on its next hop.
                committed = end_frame // chunk_size * chunk_size
                committed_frames.append(committed)
                context_row = context_rows[index] if context_rows else None
                if context_row is None:
                    context_start = slot * CONV_CONTEXT_FRAMES
                else:
                    assert new_frames[context_row] >= CONV_CONTEXT_FRAMES
                    context_start = (
                        first_new_frame + row_ends[context_row] - CONV_CONTEXT_FRAMES
                    )
                extended_index[
                    extended_frame : extended_frame + len(context_frames)
                ] = (context_start + context_frames)
                tail_index[slot * CONV_CONTEXT_FRAMES :][: len(context_frames)] = (
                    extended_frame + committed - start_frame + context_frames
                )
                extended_frame += CONV_CONTEXT_FRAMES
                if row.context_slot is None:
                    pass
                else:
                    context_slots[slot] = row.context_slot
                next_context_slots[slot] = row.own_context_slot
                starts = np.arange(
                    start_frame // chunk_size * chunk_size, end_frame, chunk_size
                )
                ends = np.minimum(starts + chunk_size, end_frame)
                starts[:1] = start_frame
                read_ends = end_frame if is_final_row else ends
            packed = slice(packed_frame, packed_frame + length)
            positions[packed] = frames
            speaker_index[packed] = slot
            write_index[packed] = pages
            conv_output_index[packed] = np.arange(length) + (
                extended_frame - CONV_CONTEXT_FRAMES
            )
            extended_index[extended_frame : extended_frame + length] = np.arange(
                first_new_frame + packed_frame, first_new_frame + packed_frame + length
            )
            segments = slice(segment, segment + len(starts))
            assert (
                segments.stop <= layout.segment_count
            ), "the layout holds fewer segments"
            segment_rows[segments] = segment_row
            segment_ends[segments] = read_ends
            offsets[segment + 1 : segment + 1 + len(starts)] = (
                packed_frame + (ends - starts).cumsum()
            )
            packed_frame += length
            extended_frame += length
            segment += len(starts)
            row_ends.append(packed_frame)
    offsets[segment + 1 :] = packed_frame
    return committed_frames


class PrefixRowAttention:
    """A step's rows as the solve reads them, from load_step_indices' vector on the
    device."""

    def __init__(
        self, indices: torch.Tensor, layout: PrefixStepLayout, *, max_seqlen_q: int
    ) -> None:
        (
            self.positions,
            self.conv_output_index,
            self.speaker_index,
            # every new frame's page, in packed order: where this hop writes K and V
            self.write_index,
            self.extended_index,
            tail_index,
            segment_rows,
            segment_ends,
            offsets,
            block_table,
            self.context_slots,
            self.next_context_slots,
        ) = indices.split(list(layout.index_sizes))
        self.max_seqlen_q = max_seqlen_q
        self.tail_index = tail_index.view(-1, CONV_CONTEXT_FRAMES)
        self.cache_seqlens = segment_ends.to(torch.int32)
        self.cu_seqlens_q = offsets.to(torch.int32)
        segment_blocks = block_table.view(-1, layout.block_table_width)[segment_rows]
        block_pages = torch.arange(BLOCK_FRAMES, device=indices.device)
        pages = (segment_blocks.unsqueeze(2) * BLOCK_FRAMES + block_pages).flatten(1)
        self.page_table = pages[:, : layout.page_table_width].to(torch.int32)

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_pool: torch.Tensor,
        value_pool: torch.Tensor,
        head_num: int,
        head_dim: int,
    ) -> torch.Tensor:
        # Note (Jiaxin Deng): head_num and head_dim come from the module so the
        # dynamic graph keeps them constant and the reshapes vectorize.
        page_shape = (-1, FA3_PAGE_SIZE, head_num, head_dim)
        key_pool.index_copy_(0, self.write_index, key[0].reshape(page_shape))
        value_pool.index_copy_(0, self.write_index, value[0].reshape(page_shape))
        if torch.compiler.is_compiling():
            fa3 = packed_fa3
        else:
            fa3 = ragged_fa3
        out = fa3(
            query[0].reshape(-1, head_num, head_dim),
            key_pool,
            value_pool,
            self.cache_seqlens,
            self.page_table,
            self.cu_seqlens_q,
            self.max_seqlen_q,
            PREFIX_FA3_SPLITS,
        )
        return out.reshape(1, -1, head_num * head_dim)

    def mark_dynamic(self) -> None:
        # Note (Jiaxin Deng): the row count and width reach the compiled graph
        # only as these tensors' shapes, which are marked dynamic, not as guards.
        dynamo.mark_dynamic(self.page_table, (0, 1))
        dynamo.mark_dynamic(self.tail_index, 0)
        for tensor in (
            self.cu_seqlens_q,
            self.cache_seqlens,
            self.write_index,
            self.extended_index,
            self.conv_output_index,
        ):
            dynamo.mark_dynamic(tensor, 0)


def upload_row_attention(
    *,
    rows: list[PrefixCacheRow],
    new_frames: Sequence[int],
    layout: PrefixStepLayout,
    pool: PrefixKVPool,
    chunk_size: int,
    is_final: Sequence[bool] = (),
    context_rows: Sequence[int | None] = (),
) -> tuple[PrefixRowAttention, list[int]]:
    """One step's PrefixRowAttention for an eager solve, and the frames each row holds
    complete after it."""
    # note (ratish): one upload from pinned memory; a pageable copy past 64 KB waits on
    # the host for the stream's queued work.
    indices = torch.empty(
        sum(layout.index_sizes),
        dtype=torch.int64,
        pin_memory=is_pin_memory_available(pool.device),
    )
    committed_frames = load_step_indices(
        indices.numpy(),
        rows=rows,
        new_frames=new_frames,
        layout=layout,
        pool=pool,
        chunk_size=chunk_size,
        is_final=is_final,
        context_rows=context_rows,
    )
    attention = PrefixRowAttention(
        indices.to(pool.device, non_blocking=True), layout, max_seqlen_q=chunk_size
    )
    return attention, committed_frames


def conv_pos_embed_prefix(
    estimator: PackedDiT,
    hidden_states: torch.Tensor,
    first_context: torch.Tensor,
    second_context: torch.Tensor,
    attention: PrefixRowAttention,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The two causal positional convs over each row's new frames, each fed
    the last CONV_CONTEXT_FRAMES of its own input from the prefix (zeros for
    an empty prefix, the padding the whole-sequence call uses); each context
    is (twin row slots, CONV_CONTEXT_FRAMES, hidden_size). Returns the new frames'
    embedding and the two next contexts."""
    # Note (Jiaxin Deng): the whole-sequence call zero-pads conv2's input,
    # not conv1's output, so the second conv needs its own cached tail.
    hidden_size = hidden_states.shape[2]
    first_input = torch.cat(
        (
            first_context.reshape(-1, hidden_size).to(hidden_states.dtype),
            hidden_states[0],
        )
    )[attention.extended_index]
    first_output = estimator.positional_conv(first_input, 0)
    second_input = torch.cat(
        (
            second_context.reshape(-1, hidden_size).to(first_output.dtype),
            first_output[attention.conv_output_index],
        )
    )[attention.extended_index]
    second_output = estimator.positional_conv(second_input, 1)
    return (
        second_output[attention.conv_output_index].unsqueeze(0),
        first_input[attention.tail_index],
        second_input[attention.tail_index],
    )


def forward_prefix(
    estimator: PackedDiT,
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    x: torch.Tensor,
    mu: torch.Tensor,
    speaker_embeddings: torch.Tensor,
    mel_conditioning: torch.Tensor,
    block_modulations: tuple[torch.Tensor, ...],
    final_modulation: torch.Tensor,
    attention: PrefixRowAttention,
    rope: tuple[torch.Tensor, torch.Tensor],
    first_context: torch.Tensor,
    second_context: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DiT.forward over the new frames only. keys, values: each layer's
    (pages, 1, head_num, head_dim) pool for this Euler step; x, mu,
    mel_conditioning, speaker_embeddings: (1, total new frames, channels);
    block_modulations: each block's (1, 6 * hidden) at the Euler step,
    final_modulation: (1, 2 * hidden);
    rope covers the rows' absolute positions. Returns the vector field and
    the two next positional-conv contexts."""
    dit = estimator.dit
    hidden_states = dit.input_embed.proj(
        torch.cat((x, mel_conditioning, mu, speaker_embeddings), dim=-1)
    )
    embedded, first_tail, second_tail = conv_pos_embed_prefix(
        estimator, hidden_states, first_context, second_context, attention
    )
    hidden_states = embedded + hidden_states
    residual = hidden_states
    for layer, block in enumerate(dit.transformer_blocks):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulate_block(
            block.attn_norm.norm, hidden_states, block_modulations[layer]
        )
        attn = block.attn
        query, key, value = F.linear(
            norm, estimator.qkv_weights[layer], estimator.qkv_biases[layer]
        ).chunk(3, dim=-1)
        if torch.compiler.is_compiling():
            query = rotated(query, *rope)
            key = rotated(key, *rope)
        else:
            rotate_in_place(query, *rope)
            rotate_in_place(key, *rope)
        head_num = attn.heads
        out = attention(
            query,
            key,
            value,
            keys[layer],
            values[layer],
            head_num,
            attn.inner_dim // head_num,
        ).to(query.dtype)
        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn.to_out[1](
            attn.to_out[0](out)
        )
        ff_norm = (
            block.ff_norm(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        )
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * block.ff(ff_norm)
    if dit.long_skip_connection is not None:
        hidden_states = dit.long_skip_connection(
            torch.cat((hidden_states, residual), dim=-1)
        )
    else:
        pass
    hidden_states = modulate_final(dit.norm_out.norm, hidden_states, final_modulation)
    return dit.proj_out(hidden_states), first_tail, second_tail


def compile_forward_prefix() -> PrefixForward:
    """forward_prefix under Inductor with the packed contracts' precision
    options; dynamic=True, so row counts and widths stay symbolic."""
    return torch.compile(
        forward_prefix,
        backend="inductor",
        dynamic=True,
        fullgraph=True,
        options=dict(PACKED_INDUCTOR_OPTIONS),
    )


def run_prefix_solve(
    estimator: PackedDiT,
    pool: PrefixKVPool,
    noise: torch.Tensor,
    time_span: torch.Tensor,
    mu: torch.Tensor,
    speaker_embeddings: torch.Tensor,
    mel_conditioning: torch.Tensor,
    attention: PrefixRowAttention,
    angles: torch.Tensor,
    *,
    cfg_rate: float,
) -> torch.Tensor:
    """noise, mu, mel_conditioning: (1, half frames, channels); speaker_embeddings:
    (row slots, channels). Reads and writes the rows' conv contexts in the pool."""
    half_frames = noise.shape[1]
    # (euler_steps, twin row slots, 2, CONV_CONTEXT_FRAMES, hidden_size)
    context = pool.contexts[attention.context_slots].transpose(0, 1)
    next_context = torch.empty_like(context)
    mu_cfg = torch.cat((mu, torch.zeros_like(mu)), dim=1)
    mel_conditioning_cfg = torch.cat(
        (mel_conditioning, torch.zeros_like(mel_conditioning)), dim=1
    )
    speaker_embeddings_cfg = torch.cat(
        (speaker_embeddings, torch.zeros_like(speaker_embeddings)), dim=0
    )[attention.speaker_index].unsqueeze(0)
    angles = angles[:, attention.positions]
    rope = (angles.cos(), angles.sin())
    x = noise
    for euler_step, (_, dt) in enumerate(euler_step_times(time_span)):
        (
            vector_field,
            next_context[euler_step, :, 0],
            next_context[euler_step, :, 1],
        ) = pool.forward(
            estimator,
            pool.keys[euler_step],
            pool.values[euler_step],
            torch.cat((x, x), dim=1),
            mu_cfg,
            speaker_embeddings_cfg,
            mel_conditioning_cfg,
            estimator.block_modulations[euler_step],
            estimator.final_modulations[euler_step],
            attention,
            rope,
            context[euler_step, :, 0],
            context[euler_step, :, 1],
        )
        conditional = vector_field[:, :half_frames]
        unconditional = vector_field[:, half_frames:]
        x = x + dt * ((1.0 + cfg_rate) * conditional - cfg_rate * unconditional)
    pool.contexts.index_copy_(
        0, attention.next_context_slots, next_context.transpose(0, 1)
    )
    return x.float()


def solve_flow_euler_prefix(
    estimator: PackedDiT,
    pool: PrefixKVPool,
    noise: torch.Tensor,
    time_span: torch.Tensor,
    mu: torch.Tensor,
    speaker_embeddings: torch.Tensor,
    mel_conditioning: torch.Tensor,
    new_frames: list[int],
    caches: list[tuple[PrefixCacheRow, PrefixCacheRow]],
    *,
    cfg_rate: float,
    is_final: Sequence[bool] = (),
    context_rows: Sequence[int | None] = (),
) -> torch.Tensor:
    """Euler steps over the new frames of each row with classifier free
    guidance; the conditional rows and their unconditional twins each keep
    their own cached prefix. noise, mu, mel_conditioning: (1, total new frames,
    channels) in row order; speaker_embeddings: (rows, channels); context_rows as in
    load_step_indices. Commits every cache up to its last whole chunk."""
    chunk_size = estimator.chunk_size
    twin_caches = [pair[0] for pair in caches] + [pair[1] for pair in caches]
    end_frames = [
        pair[0].committed_frames + new_frame_count
        for pair, new_frame_count in zip(caches, new_frames, strict=True)
    ]
    attention, committed_frames = upload_row_attention(
        rows=twin_caches,
        new_frames=new_frames,
        layout=PrefixStepLayout(
            half_frames=sum(new_frames),
            row_slots=len(caches),
            segment_count=2
            * sum(
                -(-end_frame // chunk_size) - pair[0].committed_frames // chunk_size
                for pair, end_frame in zip(caches, end_frames, strict=True)
            ),
            page_table_width=max(end_frames),
        ),
        pool=pool,
        chunk_size=chunk_size,
        is_final=is_final,
        context_rows=context_rows,
    )
    angles, scale = estimator.dit.rotary_embed.forward_from_seq_len(max(end_frames))
    assert not isinstance(scale, torch.Tensor), "the DiT's RoPE has no xpos scale"
    if pool.forward is not forward_prefix:
        attention.mark_dynamic()
    else:
        pass
    x = run_prefix_solve(
        estimator,
        pool,
        noise,
        time_span,
        mu,
        speaker_embeddings,
        mel_conditioning,
        attention,
        angles,
        cfg_rate=cfg_rate,
    )
    commit_rows(twin_caches, committed_frames)
    return x
