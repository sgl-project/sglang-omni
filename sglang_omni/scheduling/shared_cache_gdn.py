# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet (GDN) block-level affine state primitives for shared-cache.

Ports ``async_llm``'s block-level GDN state algebra so hybrid linear-attention
models (e.g. Qwen3.5) can share, reorder, and merge blocks across agents
without recomputing linear-attention histories.

Each block stores, per linear-attention layer ``i``:
- ``linear_affine[i] = (A_hat, B_hat)`` in fp32:
  - ``A_hat``: ``[1, H, d_k, d_k]`` linear transition operator
  - ``B_hat``: ``[1, H, d_v, d_k]`` affine state contribution
  Applying a block to an incoming recurrent state ``S`` (``[1, H, d_v, d_k]``)
  yields: ``S_out = S @ A_hat + B_hat``.
- ``linear_conv_state[i]``: rolling causal-conv tail ``[conv_dim, conv_kernel]``.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch


class GDNStateCache:
    """Invalidation token shared by a block's affine & conv state dicts."""

    __slots__ = ("prepared",)

    def __init__(self) -> None:
        self.prepared: Optional[object] = None


class GDNStateDict(dict):
    """Dict subclass that invalidates ``GDNStateCache`` on any mutation."""

    def __init__(self, cache: GDNStateCache, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cache = cache

    def _invalidate(self) -> None:
        self._cache.prepared = None

    def __setitem__(self, key, value) -> None:
        self._invalidate()
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        self._invalidate()
        super().__delitem__(key)

    def clear(self) -> None:
        self._invalidate()
        super().clear()

    def pop(self, *args, **kwargs):
        self._invalidate()
        return super().pop(*args, **kwargs)

    def update(self, *args, **kwargs) -> None:
        self._invalidate()
        super().update(*args, **kwargs)


def gdn_step_affine(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build single-token GDN affine summary ``(A_step, B_step)``.

    Args:
        k: ``[1, H, d_k]`` normalized key
        v: ``[1, H, d_v]`` value
        beta: ``[1, H]`` update gate in ``(0, 1)``
        decay: ``[1, H]`` exponential decay factor ``exp(g)``

    Returns:
        ``(A_step [1, H, d_k, d_k], B_step [1, H, d_v, d_k])`` in fp32 so that
        ``S_next = S @ A_step + B_step`` matches the delta-rule recurrence:
        ``S_next = decay * S @ (I - beta * k^T k) + beta * v k^T``.
    """
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    bf = beta.to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [1, H, 1, 1]
    df = decay.to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [1, H, 1, 1]

    d_k = kf.shape[-1]
    eye = torch.eye(d_k, dtype=torch.float32, device=kf.device).view(1, 1, d_k, d_k)
    kk = kf.unsqueeze(-1) * kf.unsqueeze(-2)  # [1, H, d_k, d_k]
    a_step = df * (eye - bf * kk)
    b_step = bf * (vf.unsqueeze(-1) * kf.unsqueeze(-2))  # [1, H, d_v, d_k]
    return a_step, b_step


def compose_gdn_affine(
    left: Tuple[torch.Tensor, torch.Tensor],
    right: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compose two consecutive block summaries ``left`` then ``right``.

    Given ``S1 = S0 @ A1 + B1`` and ``S2 = S1 @ A2 + B2``, we have:
      ``A12 = A1 @ A2``
      ``B12 = B1 @ A2 + B2``
    """
    a1, b1 = left
    a2, b2 = right
    a12 = torch.matmul(a1.to(torch.float32), a2.to(torch.float32))
    b12 = torch.matmul(b1.to(torch.float32), a2.to(torch.float32)) + b2.to(torch.float32)
    return a12, b12


def fold_gdn_affine_chain(
    chain: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    init_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fold an ordered list of block affine summaries into a single recurrent state.

    If ``init_state`` is None, starts from zeros of shape ``B_hat.shape``.
    """
    if not chain:
        if init_state is None:
            raise ValueError(
                "fold_gdn_affine_chain requires non-empty chain or init_state"
            )
        return init_state.clone()
    state = (
        torch.zeros_like(chain[0][1], dtype=torch.float32)
        if init_state is None
        else init_state.to(torch.float32).clone()
    )
    for a_hat, b_hat in chain:
        state = torch.matmul(state, a_hat.to(torch.float32)) + b_hat.to(torch.float32)
    return state


def merge_gdn_block_states(
    left_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    left_conv: Dict[int, torch.Tensor],
    right_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    right_conv: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, torch.Tensor]]:
    """Combine GDN affine & rolling conv states when merging/appending two blocks."""
    out_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    out_conv: Dict[int, torch.Tensor] = {}
    all_layers = set(left_affine.keys()) | set(right_affine.keys())
    for lid in all_layers:
        if lid in left_affine and lid in right_affine:
            out_affine[lid] = compose_gdn_affine(left_affine[lid], right_affine[lid])
        elif lid in right_affine:
            a, b = right_affine[lid]
            out_affine[lid] = (a.clone(), b.clone())
        else:
            a, b = left_affine[lid]
            out_affine[lid] = (a.clone(), b.clone())

    for lid in set(left_conv.keys()) | set(right_conv.keys()):
        if lid in right_conv:
            out_conv[lid] = right_conv[lid].clone()
        else:
            out_conv[lid] = left_conv[lid].clone()
    return out_affine, out_conv


def update_rolling_conv_state(
    conv_state: torch.Tensor, new_cols: torch.Tensor
) -> torch.Tensor:
    """Shift a ``[conv_dim, conv_kernel]`` rolling window left and append ``new_cols``.

    ``new_cols`` has shape ``[conv_dim]`` (single decode token) or
    ``[conv_dim, T]`` (prefill chunk).
    """
    if new_cols.ndim == 1:
        new_cols = new_cols.unsqueeze(-1)
    k = conv_state.shape[-1]
    t = new_cols.shape[-1]
    if t >= k:
        return new_cols[:, -k:].contiguous()
    return torch.cat([conv_state[:, t:], new_cols], dim=-1).contiguous()
