# SPDX-License-Identifier: Apache-2.0
"""Detached immutable KV chunks shared by all historical cache snapshots.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/kv_cache.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LayerKV:
    """Append-only chunk references; tensors are never modified after commit."""

    chunks: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()

    def append(self, values: tuple[torch.Tensor, torch.Tensor]) -> LayerKV:
        chunk = tuple(t.detach() for t in values)
        return LayerKV(self.chunks + (chunk,))

    def concatenate(
        self, current: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        if not self.chunks:
            return current
        else:
            return tuple(
                torch.cat((*parts, value), dim=1)
                for parts, value in zip(zip(*self.chunks), current)
            )

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for chunk in self.chunks for t in chunk)

    def select_ranges(
        self, ranges: list[tuple[int, int]] | tuple[tuple[int, int], ...]
    ) -> LayerKV:
        """Keep complete chunks by reference; compact only partially kept chunks."""
        selected, offset = [], 0
        for chunk in self.chunks:
            length = chunk[0].shape[1]
            ids = [
                i - offset
                for start, stop in ranges
                for i in range(max(start, offset), min(stop, offset + length))
            ]
            if ids:
                if len(ids) == length:
                    selected.append(chunk)
                else:
                    index = torch.tensor(ids, dtype=torch.long, device=chunk[0].device)
                    selected.append(
                        tuple(t.index_select(1, index).detach() for t in chunk)
                    )
            else:
                pass
            offset += length
        if not selected and self.chunks:
            # Note (Junnan Li): An empty clone keeps the shape and device without holding the dropped storage.
            selected.append(tuple(t[:, :0].clone().detach() for t in self.chunks[0]))
        else:
            pass
        return LayerKV(tuple(selected))


@dataclass(frozen=True)
class KVCache:
    layers: tuple[LayerKV, ...]
    groups: tuple[dict[str, object], ...]

    @property
    def length(self) -> int:
        return max((g["end"] for g in self.groups), default=0)

    @property
    def nbytes(self) -> int:
        return sum(layer.nbytes for layer in self.layers)

    def evict(self, first_block: int) -> KVCache:
        kept = [
            g for g in self.groups if g["kind"] != "clean" or g["block"] >= first_block
        ]
        if len(kept) == len(self.groups):
            return self
        else:
            pass
        ranges, groups, cursor = [], [], 0
        for g in kept:
            ranges.append((g["start"], g["end"]))
            n = g["end"] - g["start"]
            groups.append(dict(g, start=cursor, end=cursor + n))
            cursor += n
        return KVCache(
            tuple(layer.select_ranges(ranges) for layer in self.layers), tuple(groups)
        )


def commit_rows(
    groups: tuple[dict[str, object], ...],
    device: torch.device,
    past_length: int = 0,
) -> tuple[torch.Tensor, tuple[dict[str, object], ...]]:
    rows, retained, cursor = [], [], past_length
    for g in groups:
        if g["kind"] in ("reference", "shared", "clean"):
            rows.extend(range(g["start"], g["end"]))
            n = g["end"] - g["start"]
            retained.append(dict(g, start=cursor, end=cursor + n))
            cursor += n
        else:
            pass
    return torch.tensor(rows, device=device, dtype=torch.long), tuple(retained)
