# SPDX-License-Identifier: Apache-2.0
"""Drop whole units of retained history from an idle SGLang streaming session, in place.

This module is the only code that edits SGLang's streaming session for a history cut: its committed
token arrays and lengths, and the session's KV row, as the pinned SGLang lays them out. After a cut,
ARSessionBridge checks that SGLang put exactly the expected history ahead of the next unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.session.session_controller import Session
from sglang.srt.utils.common import ceil_align

from sglang_omni.scheduling.sglang_backend.history_cut_kernels import (
    LayerKVCache,
    try_move_retained_kv_triton,
)


class RetainedKV(Protocol):
    req_pool_idx: int | None
    cache_protected_len: int
    kv_committed_len: int
    kv_allocated_len: int

    def set_row_len(self, end: int) -> None:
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
    *,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    """Re-encode each cached Neox RoPE key distances[i] positions earlier; dims past rotary_dim stay as cached."""
    effective_rotary_dim = int(keys.shape[-1]) if rotary_dim is None else rotary_dim
    cosine, sine = (
        cos_sin_cache[distances].to(torch.float32).unsqueeze(1).chunk(2, dim=-1)
    )
    first_half, second_half = (
        keys[..., :effective_rotary_dim].to(torch.float32).chunk(2, dim=-1)
    )
    rotated_keys = torch.cat(
        (
            first_half * cosine + second_half * sine,
            second_half * cosine - first_half * sine,
        ),
        dim=-1,
    ).to(keys.dtype)
    if effective_rotary_dim == int(keys.shape[-1]):
        return rotated_keys
    else:
        return torch.cat((rotated_keys, keys[..., effective_rotary_dim:]), dim=-1)


@dataclass(frozen=True)
class NeoxKeyPositionShifter:
    """A Neox RoPE key shift whose cos_sin_cache the fused history cut kernel can read directly."""

    cos_sin_cache: torch.Tensor
    rotary_dim: int | None = None

    def __call__(self, keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        return shift_neox_key_positions(
            keys, distances, self.cos_sin_cache, rotary_dim=self.rotary_dim
        )


@dataclass(frozen=True)
class DraftSessionKV:
    """A static draft pool sharing the target's token slots and using full Neox RoPE."""

    cache: LayerKVCache
    cos_sin_cache: torch.Tensor

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        return shift_neox_key_positions(keys, distances, self.cos_sin_cache)

    def key_position_shifter(self) -> NeoxKeyPositionShifter:
        return NeoxKeyPositionShifter(self.cos_sin_cache)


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
                assert (
                    end <= cut_start or cut_end <= start
                ), f"[{start}, {end}) crosses the history cut {self.ranges}"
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


def max_key_shift_distance(cut: HistoryCut, kv_committed_len: int) -> int:
    """The farthest a kept key moves down: every cut range ahead of it, so the last range counts only when keys follow it."""
    last_start, last_end = cut.ranges[-1]
    if last_end < kv_committed_len:
        return cut.length
    else:
        return cut.length - (last_end - last_start)


def session_kv_pools(
    kv_cache: LayerKVCache,
    shift_key_positions: KeyPositionShifter,
    draft_kv: DraftSessionKV | None,
) -> list[tuple[LayerKVCache, KeyPositionShifter]]:
    """Each pool a cut moves with its key shift; a draft pool shares the target's token slots."""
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
) -> None:
    """Check cut bounds and each pool's RoPE cache and rotary dimensions before any edit."""
    first_start = cut.ranges[0][0]
    assert (
        first_start >= kv.cache_protected_len
    ), f"history cut at {first_start} reaches the tree-owned prefix of {kv.cache_protected_len} tokens"
    assert (
        cut.ranges[-1][1] <= kv.kv_committed_len
    ), f"history cut {cut.ranges} passes the committed KV of {kv.kv_committed_len} tokens"
    max_shift_distance = max_key_shift_distance(cut, kv.kv_committed_len)
    for pool, shifter in session_kv_pools(kv_cache, shift_key_positions, draft_kv):
        key_buffers = [
            pool.get_key_buffer(layer_id)
            for layer_id in range(pool.start_layer, pool.start_layer + pool.layer_num)
        ]
        assert all(
            key_buffer.shape[0] == pool.size + pool.page_size
            for key_buffer in key_buffers
        ), "history cut needs one KV row per token slot"
        if not isinstance(shifter, NeoxKeyPositionShifter):
            continue
        elif (
            shifter.cos_sin_cache.dim() != 2
            or shifter.cos_sin_cache.shape[0] <= max_shift_distance
        ):
            raise ValueError(
                f"history cut {cut.ranges} needs a 2-D RoPE cache with a row for shift "
                f"{max_shift_distance}, got shape {tuple(shifter.cos_sin_cache.shape)}"
            )
        else:
            for key_buffer in key_buffers:
                head_dim = key_buffer.shape[-1]
                effective_rotary_dim = (
                    head_dim if shifter.rotary_dim is None else shifter.rotary_dim
                )
                if (
                    not 0 < effective_rotary_dim <= head_dim
                    or effective_rotary_dim % 2 != 0
                ):
                    raise ValueError(
                        f"history cut rotary_dim {effective_rotary_dim} must be positive, "
                        f"even and at most the head dimension {head_dim}"
                    )
                elif shifter.cos_sin_cache.shape[1] != effective_rotary_dim:
                    raise ValueError(
                        f"history cut RoPE cache width {shifter.cos_sin_cache.shape[1]} "
                        f"must match rotary_dim {effective_rotary_dim}"
                    )
                else:
                    pass


def cut_retained_kv(
    rows: SessionRows,
    kv_cache: LayerKVCache,
    kv: RetainedKV,
    cut: HistoryCut,
    shift_key_positions: KeyPositionShifter,
    *,
    draft_kv: DraftSessionKV | None = None,
    validated: bool = False,
) -> None:
    """Move the KV kept after the cut down the session row, with each key re-encoded at its new position, and free the row tail.

    The row keeps its slots, so pages stay whole and captured graphs keep reading the same buffers.
    """
    if not validated:
        check_retained_kv_cut(kv, cut, kv_cache, shift_key_positions, draft_kv=draft_kv)
    else:
        pass
    first_start = cut.ranges[0][0]
    kept_length = kv.kv_committed_len - cut.length
    row = rows.req_to_token_pool.req_to_token[kv.req_pool_idx]
    kept_ends = [start for start, _ in cut.ranges[1:]] + [kv.kv_committed_len]
    kept_positions = torch.cat(
        [
            torch.arange(end, kept_end, device=row.device)
            for (_, end), kept_end in zip(cut.ranges, kept_ends)
        ]
    )
    distances = kept_positions - torch.arange(
        first_start, kept_length, device=row.device
    )
    source_slots = row[kept_positions].to(torch.int64)
    target_slots = row[first_start:kept_length].to(torch.int64)
    max_shift_distance = max_key_shift_distance(cut, kv.kv_committed_len)
    for pool, shifter in session_kv_pools(kv_cache, shift_key_positions, draft_kv):
        if isinstance(shifter, NeoxKeyPositionShifter) and try_move_retained_kv_triton(
            pool,
            source_slots,
            target_slots,
            distances,
            shifter.cos_sin_cache,
            rotary_dim=shifter.rotary_dim,
            chunk_size=cut.ranges[0][1] - cut.ranges[0][0],
            max_shift_distance=max_shift_distance,
        ):
            pass
        else:
            move_retained_kv(pool, source_slots, target_slots, distances, shifter)
    tail_start = ceil_align(kept_length, rows.page_size)
    if tail_start < kv.kv_allocated_len:
        rows.free_kv_row(kv, [(tail_start, kv.kv_allocated_len)])
    else:
        pass
    kv.set_row_len(kept_length)


def move_retained_kv(
    kv_cache: LayerKVCache,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    shift_key_positions: KeyPositionShifter,
) -> None:
    """Move one model's retained keys and values without releasing shared slots."""
    for layer_id in range(
        kv_cache.start_layer, kv_cache.start_layer + kv_cache.layer_num
    ):
        key_buffer = kv_cache.get_key_buffer(layer_id)
        value_buffer = kv_cache.get_value_buffer(layer_id)
        assert (
            key_buffer.shape[0] == kv_cache.size + kv_cache.page_size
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
