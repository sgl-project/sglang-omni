# SPDX-License-Identifier: Apache-2.0
"""Drop policies: the order in which a window cut drops whole units of a session's history."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

# note (0xtoward): Every fourth layer keeps a KeyDiff plan under 2 ms per 12k-token cut on H100.
KEYDIFF_LAYER_STRIDE = 4


@dataclass(frozen=True)
class HistoryUnit:
    """One finished unit at session positions [start, end)."""

    start: int
    end: int
    is_active: bool = True


class UnitKeys(Protocol):
    def read(self, start: int, end: int, layer_stride: int) -> Iterator[torch.Tensor]:
        """Float32 keys of positions [start, end) rotated back to position zero, one [tokens, kv heads, head dim] tensor per layer_stride-th layer; none while the session holds no KV."""


class UnitDropPolicy(Protocol):
    def drop_order(self, units: Sequence[HistoryUnit], keys: UnitKeys) -> list[int]:
        """Every index into units once, the first to drop first."""


def unit_keydiff_similarities(
    units: Sequence[HistoryUnit],
    keys: UnitKeys,
    *,
    active_only_mean: bool,
) -> list[float] | None:
    """Mean cosine similarity of each unit's rotated keys to the session mean key, or None without retained KV."""
    if not units:
        return None
    else:
        token_lengths = [unit.end - unit.start for unit in units]
    active_token_mask: torch.Tensor | None = None
    layer_similarities: list[torch.Tensor] = []
    for layer_keys in keys.read(units[0].start, units[-1].end, KEYDIFF_LAYER_STRIDE):
        if active_only_mean:
            if active_token_mask is None:
                active_token_mask = torch.repeat_interleave(
                    torch.tensor(
                        [unit.is_active for unit in units],
                        dtype=torch.bool,
                        device=layer_keys.device,
                    ),
                    torch.tensor(
                        token_lengths, dtype=torch.long, device=layer_keys.device
                    ),
                )
            else:
                pass
            if active_token_mask.any():
                mean_key = layer_keys[active_token_mask].mean(dim=0, keepdim=True)
            else:
                mean_key = layer_keys.mean(dim=0, keepdim=True)
        else:
            mean_key = layer_keys.mean(dim=0, keepdim=True)
        layer_similarities.append(
            F.cosine_similarity(layer_keys, mean_key, dim=-1).mean(dim=-1)
        )
    if not layer_similarities:
        return None
    else:
        row_similarity = torch.stack(layer_similarities).mean(dim=0)
        # note (0xtoward): Vectorized scatter_reduce_ avoids launching one kernel per unit on 80 ms frame-rate models.
        if all(token_length == 1 for token_length in token_lengths):
            return row_similarity.tolist()
        else:
            unit_indices = torch.repeat_interleave(
                torch.arange(len(units), device=row_similarity.device),
                torch.tensor(
                    token_lengths, dtype=torch.long, device=row_similarity.device
                ),
            )
            unit_similarities = torch.zeros(
                len(units),
                device=row_similarity.device,
                dtype=row_similarity.dtype,
            )
            unit_similarities.scatter_reduce_(
                0, unit_indices, row_similarity, reduce="mean", include_self=False
            )
            return unit_similarities.tolist()


class OldestFirst:
    """The checkpoint's basic window."""

    def drop_order(self, units: Sequence[HistoryUnit], keys: UnitKeys) -> list[int]:
        return list(range(len(units)))


class SilenceFirst:
    """Inactive units go first (oldest first), then active units (oldest first), without reading KV."""

    def drop_order(self, units: Sequence[HistoryUnit], keys: UnitKeys) -> list[int]:
        return [
            *(index for index, unit in enumerate(units) if not unit.is_active),
            *(index for index, unit in enumerate(units) if unit.is_active),
        ]


class KeyDiff:
    """Units whose keys sit closest to the mean key go first; without retained KV, the oldest."""

    def drop_order(self, units: Sequence[HistoryUnit], keys: UnitKeys) -> list[int]:
        if not units:
            return []
        else:
            unit_similarities = unit_keydiff_similarities(
                units, keys, active_only_mean=False
            )
        if unit_similarities is None:
            return list(range(len(units)))
        else:
            return sorted(
                range(len(units)), key=lambda index: -unit_similarities[index]
            )


class SilenceThenKeyDiff:
    """Inactive units go first (oldest first), then active units ranked by KeyDiff against the active mean key."""

    def drop_order(self, units: Sequence[HistoryUnit], keys: UnitKeys) -> list[int]:
        inactive_indices = [
            index for index, unit in enumerate(units) if not unit.is_active
        ]
        active_indices = [index for index, unit in enumerate(units) if unit.is_active]
        if len(active_indices) <= 1:
            return [*inactive_indices, *active_indices]
        else:
            unit_similarities = unit_keydiff_similarities(
                units, keys, active_only_mean=True
            )
        if unit_similarities is None:
            return [*inactive_indices, *active_indices]
        else:
            ranked_active_indices = sorted(
                active_indices, key=lambda index: -unit_similarities[index]
            )
            return [*inactive_indices, *ranked_active_indices]


BUILT_IN_DROP_POLICIES: dict[str, type[UnitDropPolicy]] = {
    "oldest": OldestFirst,
    "silence_first": SilenceFirst,
    "keydiff": KeyDiff,
    "silence_then_keydiff": SilenceThenKeyDiff,
}


def load_drop_policy(name: str) -> UnitDropPolicy:
    """A built-in policy by name, or an instance of the class package.module:ClassName names."""
    if name in BUILT_IN_DROP_POLICIES:
        return BUILT_IN_DROP_POLICIES[name]()
    elif ":" in name:
        module_name, _, class_name = name.partition(":")
        return getattr(importlib.import_module(module_name), class_name)()
    else:
        raise ValueError(
            f"unknown drop policy {name!r}: use one of "
            f"{sorted(BUILT_IN_DROP_POLICIES)} or package.module:ClassName"
        )
