# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
from torch.nn import functional

from sglang_omni.models.personaplex.components.mimi_transformer import (
    apply_interleaved_rope,
)


@dataclass
class AttentionRing:
    keys: torch.Tensor
    values: torch.Tensor

    @classmethod
    def zeros(
        cls,
        rows: int,
        heads: int,
        capacity: int,
        head_dim: int,
        *,
        device: torch.device,
    ) -> AttentionRing:
        return cls(
            keys=torch.zeros(rows, heads, capacity, head_dim, device=device),
            values=torch.zeros(rows, heads, capacity, head_dim, device=device),
        )


def attend_ring(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    ring: AttentionRing,
    rope_max_period: float,
) -> torch.Tensor:
    q, k = apply_interleaved_rope(q, k, positions[:, None], rope_max_period)
    capacity = ring.keys.shape[2]
    slots = (positions % capacity).view(-1, 1, 1, 1).expand_as(k)
    ring.keys.scatter_(2, slots, k)
    ring.values.scatter_(2, slots, v)
    # Note (Junnan Li): The mask follows from the position alone, so a row restarts by zeroing its position. Attending over the whole ring in slot order keeps the reference's CPU arithmetic bit for bit.
    written = torch.arange(capacity, device=positions.device) <= positions[:, None]
    attended = functional.scaled_dot_product_attention(
        q, ring.keys, ring.values, attn_mask=written[:, None, None]
    )
    return rearrange(attended, "b h t d -> b t (h d)")


__all__ = ["AttentionRing", "attend_ring"]
