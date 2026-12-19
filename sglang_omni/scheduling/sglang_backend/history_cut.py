# SPDX-License-Identifier: Apache-2.0
"""Drop whole units from an idle streaming session while preserving its KV slot layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.session.session_controller import Session
from sglang.srt.utils.common import ceil_align

from sglang_omni.scheduling.sglang_backend.history_cut_kernels import (
    LayerKVBuffers,
    LayerKVCache,
    layer_kv_buffers,
    try_move_retained_kv_triton,
)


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


class KeyPositionShifter(Protocol):
    def __call__(self, keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        pass


def shift_neox_key_positions(
    keys: torch.Tensor,
    distances: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Shift Neox keys backwards, leaving the unrotated tail intact."""
    rotary_dimension = cos_sin_cache.shape[1]
    cosine, sine = (
        cos_sin_cache[distances].to(torch.float32).unsqueeze(1).chunk(2, dim=-1)
    )
    first_half, second_half = (
        keys[..., :rotary_dimension].to(torch.float32).chunk(2, dim=-1)
    )
    rotated_keys = torch.cat(
        (
            first_half * cosine + second_half * sine,
            second_half * cosine - first_half * sine,
        ),
        dim=-1,
    ).to(keys.dtype)
    if rotary_dimension == keys.shape[-1]:
        return rotated_keys
    else:
        return torch.cat((rotated_keys, keys[..., rotary_dimension:]), dim=-1)


@dataclass(frozen=True)
class NeoxKeyPositionShifter:
    """Neox RoPE with a cache shaped [positions, rotary_dimension]."""

    cos_sin_cache: torch.Tensor

    def __call__(self, keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        return shift_neox_key_positions(keys, distances, self.cos_sin_cache)


@dataclass(frozen=True)
class DraftSessionKV:
    """A draft pool sharing the target's slots with its own Neox RoPE cache."""

    cache: LayerKVCache
    cos_sin_cache: torch.Tensor

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        return self.key_position_shifter()(keys, distances)

    def key_position_shifter(self) -> NeoxKeyPositionShifter:
        return NeoxKeyPositionShifter(self.cos_sin_cache)


@dataclass(frozen=True)
class HistoryCut:
    """Ascending, separated [start, end) token ranges to drop."""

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
        """Return whether the cut drops an entire span and reject partial overlaps."""
        for cut_start, cut_end in self.ranges:
            if cut_start <= start and end <= cut_end:
                return True
            else:
                assert (
                    end <= cut_start or cut_end <= start
                ), f"[{start}, {end}) crosses the history cut {self.ranges}"
        return False


def retained_history_length(native_session: Session) -> int:
    """Count the committed ids and capped outputs prepended to the next request."""
    if not native_session.turns:
        return 0
    else:
        [last_request] = native_session.turns.values()
        return native_session.committed_origin_len + len(
            last_request.output_ids[: last_request.sampling_params.max_new_tokens]
        )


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
    for token_ids in token_id_arrays.values():
        for start, end in reversed(cut.ranges):
            del token_ids[start:end]
    native_session.committed_origin_len -= cut.length
    native_session.committed_unpadded_len -= cut.length
    native_session.committed_fill_len -= cut.length


def max_key_shift_distance(cut: HistoryCut, committed_token_count: int) -> int:
    """A trailing cut range shifts no keys."""
    last_start, last_end = cut.ranges[-1]
    if last_end < committed_token_count:
        return cut.length
    else:
        return cut.length - (last_end - last_start)


def session_kv_pools(
    kv_cache: LayerKVCache,
    shift_key_positions: KeyPositionShifter,
    draft_kv: DraftSessionKV | None,
) -> list[tuple[LayerKVCache, KeyPositionShifter]]:
    """Pair each pool sharing the session row with its own key shift."""
    if draft_kv is None:
        return [(kv_cache, shift_key_positions)]
    else:
        return [
            (kv_cache, shift_key_positions),
            (draft_kv.cache, draft_kv.key_position_shifter()),
        ]


def check_retained_kv_cut(
    kv: RetainedKV,
    cut: HistoryCut,
    kv_cache: LayerKVCache,
    shift_key_positions: KeyPositionShifter,
    *,
    draft_kv: DraftSessionKV | None = None,
) -> list[tuple[LayerKVBuffers, KeyPositionShifter]]:
    """Validate both pools before editing and return the exact buffers checked."""
    first_start = cut.ranges[0][0]
    assert (
        first_start >= kv.cache_protected_len
    ), f"history cut at {first_start} reaches the tree-owned prefix of {kv.cache_protected_len} tokens"
    assert (
        cut.ranges[-1][1] <= kv.kv_committed_len
    ), f"history cut {cut.ranges} passes the committed KV of {kv.kv_committed_len} tokens"
    max_shift_distance = max_key_shift_distance(cut, kv.kv_committed_len)
    checked_pools: list[tuple[LayerKVBuffers, KeyPositionShifter]] = []
    for pool, shifter in session_kv_pools(kv_cache, shift_key_positions, draft_kv):
        if pool.size + pool.page_size < kv_cache.size + kv_cache.page_size:
            raise ValueError("draft KV pool cannot address all target slots")
        else:
            pass
        buffers = layer_kv_buffers(pool)
        assert all(
            keys.shape[0] == values.shape[0] == pool.size + pool.page_size
            for keys, values in buffers
        ), "history cut needs one KV row per token slot"
        checked_pools.append((buffers, shifter))
        if not isinstance(shifter, NeoxKeyPositionShifter):
            continue
        else:
            cos_sin_cache = shifter.cos_sin_cache
        if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[0] <= max_shift_distance:
            raise ValueError(
                f"history cut {cut.ranges} needs a 2-D RoPE cache with a row for shift "
                f"{max_shift_distance}, got shape {tuple(cos_sin_cache.shape)}"
            )
        else:
            rotary_dimension = cos_sin_cache.shape[1]
            head_dimension = min(keys.shape[-1] for keys, _ in buffers)
            if not 0 < rotary_dimension <= head_dimension or rotary_dimension % 2:
                raise ValueError(
                    f"history cut rotary dimension {rotary_dimension} must be positive, "
                    f"even and at most the head dimension {head_dimension}"
                )
            else:
                pass
    return checked_pools


def cut_retained_kv(
    rows: SessionRows,
    kv_cache: LayerKVCache,
    kv: RetainedKV,
    cut: HistoryCut,
    shift_key_positions: KeyPositionShifter,
    *,
    draft_kv: DraftSessionKV | None = None,
    native_session: Session | None = None,
) -> None:
    """Check both KV pools, cut the native ids if present, then compact KV and free whole tail pages."""
    checked_pools = check_retained_kv_cut(
        kv, cut, kv_cache, shift_key_positions, draft_kv=draft_kv
    )
    if native_session is not None:
        cut_token_ids(native_session, cut)
    else:
        pass
    first_start = cut.ranges[0][0]
    kept_token_count = kv.kv_committed_len - cut.length
    row = rows.req_to_token_pool.req_to_token[kv.req_pool_idx]
    kept_ends = [start for start, _ in cut.ranges[1:]] + [kv.kv_committed_len]
    kept_positions = torch.cat(
        [
            torch.arange(end, kept_end, device=row.device)
            for (_, end), kept_end in zip(cut.ranges, kept_ends)
        ]
    )
    distances = kept_positions - torch.arange(
        first_start, kept_token_count, device=row.device
    )
    source_slots = row[kept_positions].to(torch.int64)
    target_slots = row[first_start:kept_token_count].to(torch.int64)
    for buffers, shifter in checked_pools:
        if isinstance(shifter, NeoxKeyPositionShifter) and try_move_retained_kv_triton(
            buffers,
            source_slots,
            target_slots,
            distances,
            shifter.cos_sin_cache,
            chunk_size=cut.ranges[0][1] - first_start,
        ):
            continue
        else:
            move_retained_kv(buffers, source_slots, target_slots, distances, shifter)
    truncate_kv_row(rows, kv, kept_token_count)


def move_retained_kv(
    buffers: LayerKVBuffers,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    shift_key_positions: KeyPositionShifter,
) -> None:
    """Move one model's retained keys and values without releasing shared slots."""
    for key_buffer, value_buffer in buffers:
        # note (0xtoward): FP8 rows move as bytes because index_copy_ lacks a float8 kernel.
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
