# SPDX-License-Identifier: Apache-2.0
"""Drop whole units of retained history from an idle SGLang streaming session, in place.

This module is the only code that edits SGLang's streaming session for a history cut: its committed
token arrays and lengths, and the session's KV row, as the pinned SGLang lays them out. After a cut,
ARSessionBridge checks that SGLang put exactly the expected history ahead of the next unit.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.session.session_controller import Session
from sglang.srt.utils.common import ceil_align


class RetainedKV(Protocol):
    req_pool_idx: int | None
    cache_protected_len: int
    kv_committed_len: int
    kv_allocated_len: int

    def set_row_len(self, end: int) -> None:
        pass

    def truncate_committed(self, end: int) -> None:
        pass


class RequestRows(Protocol):
    req_to_token: torch.Tensor


class SessionRows(Protocol):
    req_to_token_pool: RequestRows
    page_size: int

    def free_kv_row(self, kv: RetainedKV, ranges: list[tuple[int, int]]) -> None:
        pass


class LayerKVCache(Protocol):
    size: int
    page_size: int
    start_layer: int
    layer_num: int

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        pass

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        pass


def attention_kv_cache(kv_cache: LayerKVCache | HybridLinearKVPool) -> LayerKVCache:
    """Select the full-attention pool without moving the session's recurrent state."""
    if isinstance(kv_cache, HybridLinearKVPool):
        return kv_cache.full_kv_pool
    else:
        return kv_cache


class KeyPositionShifter(Protocol):
    def __call__(self, keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        pass


@dataclass(frozen=True)
class DraftSessionKV:
    """A static draft pool sharing the target's token slots and using full Neox RoPE."""

    cache: LayerKVCache
    cos_sin_cache: torch.Tensor

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        cosine, sine = self.cos_sin_cache[distances].float().unsqueeze(1).chunk(2, -1)
        first_half, second_half = keys.float().chunk(2, -1)
        return torch.cat(
            (
                first_half * cosine + second_half * sine,
                second_half * cosine - first_half * sine,
            ),
            dim=-1,
        ).to(keys.dtype)


@dataclass(frozen=True)
class HistoryCut:
    """Retained session positions to drop before the next unit: [start, end) ranges, ascending and apart."""

    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        bounds = [bound for cut_range in self.ranges for bound in cut_range]
        if (
            not bounds
            or bounds[0] < 0
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError(f"invalid history cut {self.ranges}")
        else:
            pass

    @property
    def length(self) -> int:
        return sum(end - start for start, end in self.ranges)

    def new_position(self, position: int) -> int:
        """Where a position kept by the cut lands once the cut is applied."""
        return position - sum(
            min(end, position) - start for start, end in self.ranges if start < position
        )

    def drops(self, start: int, end: int) -> bool:
        """Whether [start, end) goes with the cut; it may not straddle a cut bound."""
        for cut_start, cut_end in self.ranges:
            if cut_start <= start and end <= cut_end:
                return True
            else:
                assert end <= cut_start or cut_end <= start, (
                    f"[{start}, {end}) crosses the history cut {self.ranges}"
                )
        return False


def retained_history_length(native_session: Session) -> int:
    """Tokens Session.create_req puts ahead of the next request: the committed ids, then the last outputs up to max_new_tokens."""
    if not native_session.turns:
        return 0
    else:
        [last_request] = native_session.turns.values()
        return native_session.committed_origin_len + len(
            last_request.output_ids[: last_request.sampling_params.max_new_tokens]
        )


def read_retained_keys(
    rows: SessionRows,
    kv_cache: LayerKVCache | HybridLinearKVPool,
    kv: RetainedKV,
    start: int,
    end: int,
    layer_stride: int,
    shift_key_positions: KeyPositionShifter,
) -> Iterator[torch.Tensor]:
    """Float32 keys of session positions [start, end) rotated back to position zero, one [tokens, kv heads, head dim] tensor per layer_stride-th full-attention layer."""
    attention_cache = attention_kv_cache(kv_cache)
    slot_indices = rows.req_to_token_pool.req_to_token[kv.req_pool_idx, start:end].to(
        torch.int64
    )
    position_indices = torch.arange(start, end, device=slot_indices.device)
    for layer_id in range(
        attention_cache.start_layer,
        attention_cache.start_layer + attention_cache.layer_num,
        layer_stride,
    ):
        key_buffer = attention_cache.get_key_buffer(layer_id)
        # note (0xtoward): index_select has no float8 kernel, so FP8 rows are read as bytes.
        key_rows = (
            key_buffer.view(torch.uint8)
            if key_buffer.dtype.itemsize == 1
            else key_buffer
        )
        keys = key_rows.index_select(0, slot_indices).view(key_buffer.dtype)
        yield shift_key_positions(keys.to(torch.float32), position_indices)


def cut_token_ids(native_session: Session, cut: HistoryCut) -> None:
    """Drop the cut from the committed token arrays that the next request extends in place."""
    [last_request] = native_session.turns.values()
    assert cut.ranges[-1][1] <= min(
        native_session.committed_origin_len,
        native_session.committed_unpadded_len,
        native_session.committed_fill_len,
    ), f"history cut {cut.ranges} leaves the committed token ids"
    # note (0xtoward): The unpadded ids usually alias the origin ids, so each array is cut once.
    token_id_arrays = {
        id(token_ids): token_ids
        for token_ids in (
            last_request.origin_input_ids,
            last_request.origin_input_ids_unpadded,
            last_request.full_untruncated_fill_ids,
        )
    }
    # note (0xtoward): Rebuilding once avoids O(tokens * ranges) shifts on fragmented cuts.
    for token_ids in token_id_arrays.values():
        rebuilt = token_ids[:0]
        cursor = 0
        for start, end in cut.ranges:
            rebuilt.extend(token_ids[cursor:start])
            cursor = end
        rebuilt.extend(token_ids[cursor:])
        token_ids[:] = rebuilt
    native_session.committed_origin_len -= cut.length
    native_session.committed_unpadded_len -= cut.length
    native_session.committed_fill_len -= cut.length


def cut_retained_kv(
    rows: SessionRows,
    kv_cache: LayerKVCache | HybridLinearKVPool,
    kv: RetainedKV,
    cut: HistoryCut,
    shift_key_positions: KeyPositionShifter,
    *,
    draft_kv: DraftSessionKV | None = None,
) -> None:
    """Move the KV kept after the cut down the session row, with each key re-encoded at its new position, and free the row tail.

    The row keeps its slots, so pages stay whole and captured graphs keep reading the same buffers.
    """
    first_start = cut.ranges[0][0]
    assert first_start >= kv.cache_protected_len, (
        f"history cut at {first_start} reaches the tree-owned prefix of {kv.cache_protected_len} tokens"
    )
    assert cut.ranges[-1][1] <= kv.kv_committed_len, (
        f"history cut {cut.ranges} passes the committed KV of {kv.kv_committed_len} tokens"
    )
    kept_length = kv.kv_committed_len - cut.length
    row = rows.req_to_token_pool.req_to_token[kv.req_pool_idx]
    # note (0xtoward): One mask build avoids launching one arange kernel per dropped range.
    kept_mask = torch.ones(kv.kv_committed_len - first_start, dtype=torch.bool)
    for start, end in cut.ranges:
        kept_mask[start - first_start : end - first_start] = False
    kept_positions = (
        torch.nonzero(kept_mask, as_tuple=False).squeeze(-1) + first_start
    ).to(row.device)
    distances = kept_positions - torch.arange(
        first_start, kept_length, device=row.device
    )
    source_slots = row[kept_positions].to(torch.int64)
    target_slots = row[first_start:kept_length].to(torch.int64)
    move_retained_kv(
        kv_cache, source_slots, target_slots, distances, shift_key_positions
    )
    if draft_kv is not None:
        move_retained_kv(
            draft_kv.cache,
            source_slots,
            target_slots,
            distances,
            draft_kv.shift_key_positions,
        )
    else:
        pass
    truncate_kv_row(rows, kv, kept_length)


def move_retained_kv(
    kv_cache: LayerKVCache | HybridLinearKVPool,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    shift_key_positions: KeyPositionShifter,
) -> None:
    """Move one model's retained keys and values without releasing shared slots."""
    attention_cache = attention_kv_cache(kv_cache)
    for layer_id in range(
        attention_cache.start_layer,
        attention_cache.start_layer + attention_cache.layer_num,
    ):
        key_buffer = attention_cache.get_key_buffer(layer_id)
        value_buffer = attention_cache.get_value_buffer(layer_id)
        assert (
            key_buffer.shape[0] == attention_cache.size + attention_cache.page_size
        ), "history cut needs one KV row per token slot"
        # note (0xtoward): An FP8 cache is uint8 storage behind float8 views, and index_copy_ has no float8 kernel, so its rows move as bytes.
        key_rows, value_rows = (
            (key_buffer.view(torch.uint8), value_buffer.view(torch.uint8))
            if key_buffer.dtype.itemsize == 1
            else (key_buffer, value_buffer)
        )
        shifted_keys = shift_key_positions(
            key_rows.index_select(0, source_slots).view(key_buffer.dtype), distances
        )
        key_rows.index_copy_(0, target_slots, shifted_keys.view(key_rows.dtype))
        value_rows.index_copy_(
            0, target_slots, value_rows.index_select(0, source_slots)
        )


def truncate_kv_row(rows: SessionRows, kv: RetainedKV, kept_length: int) -> None:
    """Free the row past kept_length tokens and shrink the row's lengths to it.

    A paged free returns whole pages, so a partial page past the kept tokens stays with the row.
    """
    tail_start = ceil_align(kept_length, rows.page_size)
    if tail_start < kv.kv_allocated_len:
        rows.free_kv_row(kv, [(tail_start, kv.kv_allocated_len)])
    else:
        pass
    previous_committed = kv.kv_committed_len
    kv.set_row_len(kept_length)
    if previous_committed < kept_length:
        kv.truncate_committed(previous_committed)
    else:
        pass


def keep_extended_prefix(
    schedule_batch: ScheduleBatch,
    row: int,
    *,
    prompt_token_count: int,
    kept_token_count: int,
) -> None:
    """Retain verified outputs after a whole-prompt prefill; KV lengths count logical tokens, including in paged allocators.

    It rewrites the native request and its KV record, like the cuts above, and no model state.
    """
    request = schedule_batch.reqs[row]
    assert not request.output_ids, f"extended request {request.rid} already has outputs"
    assert request.kv.kv_allocated_len == len(request.origin_input_ids)
    # note (bianyutong): A streaming session's request shares one array as its prompt and its unpadded prompt, and builds its fill ids as a separate prompt plus outputs, so trimming the prompt and the fill ids covers all three.
    assert request.origin_input_ids_unpadded is request.origin_input_ids
    request.output_ids.extend(
        request.origin_input_ids[prompt_token_count:kept_token_count]
    )
    del request.full_untruncated_fill_ids[kept_token_count:]
    del request.origin_input_ids[prompt_token_count:]
    request.extend_end = kept_token_count
    truncate_kv_row(schedule_batch.tree_cache, request.kv, kept_token_count)
    schedule_batch.seq_lens[row] = kept_token_count
    schedule_batch.seq_lens_cpu[row] = kept_token_count
    schedule_batch.orig_seq_lens[row] = kept_token_count
    schedule_batch.seq_lens_sum = int(schedule_batch.seq_lens_cpu.sum())
