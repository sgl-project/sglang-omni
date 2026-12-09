# SPDX-License-Identifier: Apache-2.0
"""Realization's causal KV: immutable chunks shared by every cache snapshot, block eviction and the attention workspace.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/kv_cache.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from sglang_omni.models.duo.realization_sequence import SequenceGroup


@dataclass(frozen=True)
class ChunkedLayerKV:
    """One layer's committed keys and values; chunks are never modified after commit."""

    chunks: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for chunk in self.chunks for t in chunk)

    def append(self, values: tuple[torch.Tensor, torch.Tensor]) -> ChunkedLayerKV:
        return ChunkedLayerKV(
            self.chunks + (tuple(tensor.detach() for tensor in values),)
        )

    def select_ranges(
        self, ranges: list[tuple[int, int]] | tuple[tuple[int, int], ...]
    ) -> ChunkedLayerKV:
        selected = []
        offset = 0
        for chunk in self.chunks:
            length = chunk[0].shape[1]
            spans = [
                (max(start, offset) - offset, min(stop, offset + length) - offset)
                for start, stop in ranges
                if max(start, offset) < min(stop, offset + length)
            ]
            if spans and sum(stop - start for start, stop in spans) == length:
                selected.append(chunk)
            elif spans:
                # Note (Junnan Li): A partial chunk is copied so eviction can release its original storage.
                selected.append(
                    tuple(
                        torch.cat(
                            [tensor[:, start:stop] for start, stop in spans], dim=1
                        )
                        for tensor in chunk
                    )
                )
            else:
                pass
            offset += length
        return ChunkedLayerKV(tuple(selected))


@dataclass(frozen=True)
class KVCache:
    layers: tuple[ChunkedLayerKV, ...]
    groups: tuple[SequenceGroup, ...]

    @property
    def length(self) -> int:
        return max((group.end for group in self.groups), default=0)

    @property
    def nbytes(self) -> int:
        return sum(layer.nbytes for layer in self.layers)

    def evict(self, first_block: int) -> KVCache:
        kept = [
            group
            for group in self.groups
            if group.kind != "clean" or group.block >= first_block
        ]
        if len(kept) == len(self.groups):
            return self
        else:
            pass
        ranges, groups, cursor = [], [], 0
        for group in kept:
            ranges.append((group.start, group.end))
            rows = group.end - group.start
            groups.append(replace(group, start=cursor, end=cursor + rows))
            cursor += rows
        return KVCache(
            tuple(layer.select_ranges(ranges) for layer in self.layers), tuple(groups)
        )


def commit_rows(
    groups: tuple[SequenceGroup, ...],
    device: torch.device,
    past_length: int,
) -> tuple[torch.Tensor, tuple[SequenceGroup, ...]]:
    """The rows of the groups the cache keeps and those groups at their cache rows after past_length."""
    rows, retained, cursor = [], [], past_length
    for group in groups:
        if group.kind in ("reference", "shared", "clean"):
            rows.extend(range(group.start, group.end))
            retained.append(
                replace(group, start=cursor, end=cursor + group.end - group.start)
            )
            cursor += group.end - group.start
        else:
            pass
    return torch.tensor(rows, device=device, dtype=torch.long), tuple(retained)


class AttentionKVWorkspace:
    def __init__(self, capacity_tokens: int = 0) -> None:
        self.capacity_tokens = capacity_tokens
        self.history: ChunkedLayerKV | None = None
        self.buffers: tuple[torch.Tensor, torch.Tensor] | None = None

    def prepare(self, history: ChunkedLayerKV, current_tokens: int) -> None:
        prefix_tokens = sum(chunk[0].shape[1] for chunk in history.chunks)
        total_tokens = max(self.capacity_tokens, prefix_tokens + current_tokens)
        if self.buffers is None or self.buffers[0].shape[1] < total_tokens:
            self.buffers = tuple(
                tensor.new_empty((tensor.shape[0], total_tokens, *tensor.shape[2:]))
                for tensor in history.chunks[-1]
            )
            self.history = None
        else:
            pass
        if self.history is not history:
            previous_chunks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if self.history is not None:
                offset = 0
                for chunk in self.history.chunks:
                    previous_chunks[offset] = chunk
                    offset += chunk[0].shape[1]
            else:
                pass
            destinations: list[torch.Tensor] = []
            sources: list[torch.Tensor] = []
            offset = 0
            for chunk in history.chunks:
                stop = offset + chunk[0].shape[1]
                previous = previous_chunks.get(offset)
                if previous is None or not all(
                    old is new for old, new in zip(previous, chunk)
                ):
                    for buffer, tensor in zip(self.buffers, chunk):
                        destinations.append(buffer[:, offset:stop])
                        sources.append(tensor)
                else:
                    pass
                offset = stop
            if destinations:
                torch._foreach_copy_(
                    destinations, sources
                )  # noqa: leading-underscore - PyTorch API
            else:
                pass
            self.history = history
        else:
            pass

    def concatenate(
        self, history: ChunkedLayerKV, current: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.prepare(history, current[0].shape[1])
        prefix_tokens = sum(chunk[0].shape[1] for chunk in history.chunks)
        total_tokens = prefix_tokens + current[0].shape[1]
        for buffer, tensor in zip(self.buffers, current):
            buffer[:, prefix_tokens:total_tokens].copy_(tensor)
        return tuple(buffer[:, :total_tokens] for buffer in self.buffers)
