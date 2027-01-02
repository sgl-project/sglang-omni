# SPDX-License-Identifier: Apache-2.0
"""Shared-cache scheduler for sglang-omni (single/multi-NPU & CUDA, text-only).

Reuses SGLang's ``ModelRunner``, ``TokenToKVPoolAllocator``,
``NPUMHATokenToKVPool`` / ``MHATokenToKVPool``, ``ReqToTokenPool``, and
device graph primitives, using cross-device Triton kernels
(``sglang_omni.kernels.shared_cache_triton``) instead of FlashInfer.

Features:
- Block-relative RoPE keys + segment-relative RoPE queries + natural-log LSE merge.
- O(S) causal extend prefill self-attention via ``causal_prefill_self_lse``.
- Supports ``page_size >= 1`` (block-level page management with ``free_tail`` reuse).
- Supports ``tp_size >= 1`` (tensor-parallel heads + cross-rank logits gather).
- Optional fixed-shape-bucket NPU/CUDA Graph capture for multi-agent decode
  (``capture_decode_graphs``), with automatic eager fallback when exceeding buckets.
"""

from __future__ import annotations

import contextlib
import types
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang_omni.kernels.shared_cache_triton import (
    apply_mrope_from_cache,
    apply_rope_offset,
    causal_prefill_self_lse,
    fused_multi_seg_decode,
    merge_attn_states,
    segment_attn_lse,
)
from sglang_omni.scheduling.shared_cache_gdn import (
    GDNStateCache,
    GDNStateDict,
    fold_gdn_affine_chain,
    merge_gdn_block_states,
    run_gdn_decode_step_static,
    run_shared_cache_gdn_step,
)

# ---------------------------------------------------------------------------
# Minimal future (swapped for asyncio.Future by SharedCacheAsyncLLM)
# ---------------------------------------------------------------------------


class SimpleFuture:
    """Synchronous future matching the subset of ``asyncio.Future`` we use."""

    __slots__ = ("_result", "_exception", "_done")

    def __init__(self) -> None:
        self._result: Any = None
        self._exception: Optional[BaseException] = None
        self._done = False

    def set_result(self, result: Any) -> None:
        if self._done:
            raise RuntimeError("future already resolved")
        self._result = result
        self._done = True

    def set_exception(self, exception: BaseException) -> None:
        if self._done:
            raise RuntimeError("future already resolved")
        self._exception = exception
        self._done = True

    def done(self) -> bool:
        return self._done

    def exception(self) -> Optional[BaseException]:
        if not self._done:
            raise RuntimeError("future not resolved yet")
        return self._exception

    def result(self) -> Any:
        if not self._done:
            raise RuntimeError("future not resolved yet")
        if self._exception is not None:
            raise self._exception
        return self._result


# ---------------------------------------------------------------------------
# Shared-cache primitives (supports page_size >= 1)
# ---------------------------------------------------------------------------


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


class SharedCacheBlock:
    """A reusable paged KV block owning pages from SGLang's KV pool allocator.

    Keys are stored at block-relative RoPE positions ``0 .. num_tokens - 1``
    and never re-rotated on read.

    For ``page_size > 1``, each owned page is represented by its page-start
    physical token slot (multiple of ``page_size``). The last page may be
    partially filled; new writes consume ``free_tail`` before requesting fresh pages.
    """

    _next_id: int = 0

    def __init__(self, device: torch.device, page_size: int = 1) -> None:
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        self.block_id: int = SharedCacheBlock._next_id
        SharedCacheBlock._next_id += 1
        self.device: torch.device = device
        self.page_size: int = page_size
        # Page-start token slots (multiples of page_size), one per owned page.
        self.page_starts: List[int] = []
        # Flat per-token physical slot list (length == num_tokens).
        self.slots: List[int] = []
        self.token_ids: List[int] = []
        self.ref_count: int = 0
        # Multimodal mRoPE span override (None -> equals num_tokens).
        self.mrope_span_override: Optional[int] = None
        # Gated DeltaNet (Qwen3.5/Qwen4) per-linear-layer block state.
        self._gdn_state_cache: GDNStateCache = GDNStateCache()
        self.linear_affine: GDNStateDict = GDNStateDict(self._gdn_state_cache)
        self.linear_conv_state: GDNStateDict = GDNStateDict(self._gdn_state_cache)
        # Per-block PLE side states (Qwen4): n-gram context tail & short-conv tail.
        self.ple_ngram_state: Optional[torch.Tensor] = None
        self.ple_short_conv_state: Optional[torch.Tensor] = None

    def invalidate_gdn_state(self) -> None:
        self._gdn_state_cache.prepared = None

    @property
    def mrope_span(self) -> int:
        return (
            self.num_tokens
            if self.mrope_span_override is None
            else self.mrope_span_override
        )

    @property
    def num_tokens(self) -> int:
        return len(self.slots)

    @property
    def num_pages(self) -> int:
        return len(self.page_starts)

    @property
    def free_tail(self) -> int:
        return self.num_pages * self.page_size - self.num_tokens

    def pages_needed(self, num_new_tokens: int) -> int:
        return _div_ceil(max(0, num_new_tokens - self.free_tail), self.page_size)

    def slots_tensor(self, dtype: torch.dtype = torch.int32) -> torch.Tensor:
        if not self.slots:
            return torch.empty(0, dtype=dtype, device=self.device)
        return torch.tensor(self.slots, dtype=dtype, device=self.device)

    def append_with_pages(
        self, new_page_starts: Sequence[int], new_token_ids: Sequence[int]
    ) -> List[int]:
        """Append ``new_token_ids`` filling ``free_tail`` first, then ``new_page_starts``.

        Returns the exact physical slots assigned to the newly added tokens.
        """
        n_new = len(new_token_ids)
        expected_pages = self.pages_needed(n_new)
        if len(new_page_starts) != expected_pages:
            raise ValueError(
                f"Expected {expected_pages} new pages for {n_new} tokens "
                f"(free_tail={self.free_tail}, page_size={self.page_size}), "
                f"got {len(new_page_starts)}"
            )
        assigned: List[int] = []
        tail_rem = self.free_tail
        if tail_rem > 0:
            last_start = self.page_starts[-1]
            used_in_last = self.page_size - tail_rem
            take = min(tail_rem, n_new)
            assigned.extend(last_start + used_in_last + k for k in range(take))
        self.page_starts.extend(int(p) for p in new_page_starts)
        remaining = n_new - len(assigned)
        for p in new_page_starts:
            if remaining <= 0:
                break
            take = min(self.page_size, remaining)
            assigned.extend(int(p) + k for k in range(take))
            remaining -= take
        self.slots.extend(assigned)
        self.token_ids.extend(int(t) for t in new_token_ids)
        if self.mrope_span_override is not None:
            self.mrope_span_override += n_new
        return assigned

    def append_slots(self, new_slots: Sequence[int], new_token_ids: Sequence[int]) -> None:
        """Direct slot append helper (only valid for ``page_size == 1``)."""
        if self.page_size != 1:
            raise RuntimeError("Use append_with_pages() when page_size > 1")
        self.append_with_pages(new_slots, new_token_ids)

    def truncate_to(self, old_num_tokens: int, old_num_pages: int) -> List[int]:
        """Roll back the block to an earlier snapshot; returns freed page-start slots."""
        del self.slots[old_num_tokens:]
        del self.token_ids[old_num_tokens:]
        freed_pages = self.page_starts[old_num_pages:]
        del self.page_starts[old_num_pages:]
        return freed_pages

    def retain(self) -> None:
        self.ref_count += 1

    def release(self) -> None:
        if self.ref_count <= 0:
            raise RuntimeError(f"ref_count underflow on {self!r}")
        self.ref_count -= 1

    def clear(self) -> List[int]:
        if self.ref_count > 0:
            raise RuntimeError(
                f"cannot clear {self!r}: still referenced (ref_count={self.ref_count})"
            )
        freed_pages = list(self.page_starts)
        self.page_starts.clear()
        self.slots.clear()
        self.token_ids.clear()
        self.mrope_span_override = None
        self.linear_affine.clear()
        self.linear_conv_state.clear()
        self.ple_ngram_state = None
        self.ple_short_conv_state = None
        self.invalidate_gdn_state()
        return freed_pages

    def __repr__(self) -> str:
        return (
            f"SharedCacheBlock(id={self.block_id}, tokens={self.num_tokens}, "
            f"pages={self.num_pages}, page_size={self.page_size}, refs={self.ref_count})"
        )


class SharedCacheView:
    """An ordered view over ``SharedCacheBlock`` instances forming an agent's KV."""

    def __init__(self, blocks: Sequence[SharedCacheBlock] = ()) -> None:
        self.blocks: List[SharedCacheBlock] = list(blocks)

    @property
    def num_tokens(self) -> int:
        return sum(b.num_tokens for b in self.blocks)

    def non_empty_blocks(self) -> List[SharedCacheBlock]:
        return [b for b in self.blocks if b.num_tokens > 0]

    def flat_slots(self) -> List[int]:
        out: List[int] = []
        for b in self.blocks:
            out.extend(b.slots)
        return out

    def write_to_req_row(self, req_to_token: torch.Tensor, req_idx: int) -> int:
        """View-to-request helper: write flattened physical slots into a row of
        SGLang's ``ReqToTokenPool.req_to_token`` and return total length."""
        slots = self.flat_slots()
        if slots:
            t = torch.tensor(slots, dtype=req_to_token.dtype, device=req_to_token.device)
            req_to_token[req_idx, : len(slots)] = t
        return len(slots)

    def __len__(self) -> int:
        return len(self.blocks)

    def __iter__(self) -> Iterator[SharedCacheBlock]:
        return iter(self.blocks)

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        return self.blocks[idx]

    def __repr__(self) -> str:
        ids = [b.block_id for b in self.blocks]
        return f"SharedCacheView(blocks={ids}, tokens={self.num_tokens})"


@dataclass
class SharedCacheContext:
    """One agent's decoding context: read ``cache_view`` and write ``output_block``."""

    cache_view: SharedCacheView
    output_block: SharedCacheBlock = None  # type: ignore[assignment]
    next_input_id: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.cache_view, SharedCacheView):
            self.cache_view = SharedCacheView(self.cache_view)
        if self.output_block is None:
            if len(self.cache_view) == 0:
                raise ValueError(
                    "SharedCacheContext needs a non-empty cache_view or explicit output_block"
                )
            self.output_block = self.cache_view[-1]

    @property
    def num_cached_tokens(self) -> int:
        return self.cache_view.num_tokens


class SharedCacheWorkerGroup:
    """A group of concurrent agent contexts executed in one batched decode step."""

    def __init__(self, workers: Sequence[SharedCacheContext]) -> None:
        self.workers: List[SharedCacheContext] = list(workers)
        seen_outputs: set[int] = set()
        for ctx in self.workers:
            oid = id(ctx.output_block)
            if oid in seen_outputs:
                raise ValueError(
                    "SharedCacheWorkerGroup has two workers writing the same block in one step"
                )
            seen_outputs.add(oid)

    def __len__(self) -> int:
        return len(self.workers)

    def __iter__(self) -> Iterator[SharedCacheContext]:
        return iter(self.workers)

    def __getitem__(self, idx: int) -> SharedCacheContext:
        return self.workers[idx]

    @property
    def num_workers(self) -> int:
        return len(self.workers)


@dataclass
class SharedCacheSamplingParams:
    """Per-request sampling configuration."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: Optional[int] = None


@dataclass
class _PrefillRequest:
    input_ids: torch.Tensor  # 1-D int64 CPU
    context: SharedCacheView
    write_to: SharedCacheBlock
    return_logits: bool
    future: Any
    pixel_values: Optional[torch.Tensor] = None
    image_grid_thw: Optional[torch.Tensor] = None
    mm_token_type_ids: Optional[torch.Tensor] = None
    mrope_rel: Optional[torch.Tensor] = None
    input_embeds: Optional[torch.Tensor] = None


@dataclass
class _DecodeRequest:
    context: SharedCacheContext
    input_id: int
    forbid_ids: List[int]
    sampling_params: SharedCacheSamplingParams
    return_logits: bool
    future: Any


# ---------------------------------------------------------------------------
# Step plan & static graph bucket
# ---------------------------------------------------------------------------


@dataclass
class _SharedCacheStepPlan:
    out_cache_loc: torch.Tensor  # [total_q_tokens] int64
    key_rope_pos: torch.Tensor  # [total_q_tokens] int32

    # Non-causal context segments (decode: all segments; prefill: context only)
    sub_q_row: torch.Tensor  # [N_sub] int64
    sub_q_rope_pos: torch.Tensor  # [N_sub] int32
    sub_pad_slot: torch.Tensor  # [N_sub] int64
    slots: torch.Tensor  # [total_slot_refs] int32
    slot_offsets: torch.Tensor  # [N_sub] int32
    slot_lens: torch.Tensor  # [N_sub] int32

    num_q_tokens: int
    max_segments: int
    last_indices: torch.Tensor  # [num_outputs] int64

    # Optional O(S) causal self-prefill path
    use_causal_self: bool = False
    uniform_causal_merge: bool = False
    self_req_slots: Optional[torch.Tensor] = None
    self_req_slot_offsets: Optional[torch.Tensor] = None
    self_q_req_id: Optional[torch.Tensor] = None
    self_q_causal_len: Optional[torch.Tensor] = None
    self_q_rope_pos: Optional[torch.Tensor] = None
    self_pad_slot: Optional[torch.Tensor] = None

    # Optional pre-allocated static scratch buffers for graph capture/replay
    static_out_pad: Optional[torch.Tensor] = None
    static_lse_pad: Optional[torch.Tensor] = None

    # Optional per-request GDN layout: (tok_start, tok_end, context_blocks, write_to_block)
    gdn_requests: Tuple[
        Tuple[int, int, Tuple[SharedCacheBlock, ...], SharedCacheBlock], ...
    ] = ()

    # Optional static GDN state buffers for graph-capturable batched decode
    static_gdn_states: Optional[Dict[int, torch.Tensor]] = None
    static_gdn_conv_states: Optional[Dict[int, torch.Tensor]] = None
    static_gdn_conv_ch_last: bool = False

    # Optional eager NPU FlashAttention causal self-prefill ranges:
    # tuple of (q_start, q_end, slot_start, slot_end, prefix_len)
    npu_prefill_self_ranges: Optional[Tuple[Tuple[int, int, int, int, int], ...]] = None

    # Optional 3D M-RoPE positions for multimodal prefill blocks ([3, N] int32)
    key_pos_3d: Optional[torch.Tensor] = None
    self_q_pos_3d: Optional[torch.Tensor] = None
    sub_q_pos_3d: Optional[torch.Tensor] = None


@dataclass
class _StandalonePrefillGraphBucket:
    seq_len: int
    graph: Any
    input_ids: torch.Tensor
    positions: torch.Tensor
    plan: _SharedCacheStepPlan
    forward_batch: Any
    last_hidden_out: torch.Tensor
    gdn_affine_out: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    gdn_conv_out: Dict[int, torch.Tensor]
    has_ple: bool


@dataclass
class _PrefillGraphBucket:
    num_q_tokens: int
    num_reqs: int
    max_ctx_segments: int
    max_slots: int
    graph: Any
    input_ids: torch.Tensor
    positions: torch.Tensor
    plan: _SharedCacheStepPlan
    logits_out: torch.Tensor
    dummy_slot: int
    forward_batch: Any = None


@dataclass
class _DecodeGraphBucket:
    num_workers: int
    max_segments: int
    max_slots: int
    graph: Any
    input_ids: torch.Tensor
    positions: torch.Tensor
    plan: _SharedCacheStepPlan
    logits_out: torch.Tensor
    dummy_slot: int
    # Reusable host staging buffers to avoid per-step allocations and scalar H2D writes
    host_input_ids: torch.Tensor
    host_out_cache_loc: torch.Tensor
    host_key_rope_pos: torch.Tensor
    host_sub_q_rope_pos: torch.Tensor
    host_slot_offsets: torch.Tensor
    host_slot_lens: torch.Tensor
    # Optional static GDN / PLE graph state buffers for hybrid Qwen3.5 / Qwen4
    gdn_states: Optional[Dict[int, torch.Tensor]] = None
    gdn_conv_states: Optional[Dict[int, torch.Tensor]] = None
    gdn_worker_sigs: Optional[List[Optional[Tuple[Any, ...]]]] = None
    ple_stub_backend: Any = None
    forward_batch: Any = None
    # Steady-state incremental slot staging cache (avoids copying full KV slot list every token)
    last_slots_sig: Optional[Tuple[Tuple[int, ...], int, int]] = None
    last_tail_slot: Optional[int] = None


def _apply_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.to(torch.float32)
    return y.to(orig_dtype)


def _get_kv_buffers(kv_pool: Any, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return flat ``[num_total_slots, num_kv_heads, head_dim]`` K/V cache views.

    Works seamlessly for both ``page_size == 1`` (``[S, 1, Hkv, D]``) and
    ``page_size > 1`` (``[P, page_size, Hkv, D]``), as well as SGLang hybrid
    KV pools exposing ``get_kv_buffer(layer_id)``.
    """
    if hasattr(kv_pool, "get_kv_buffer"):
        k, v = kv_pool.get_kv_buffer(layer_id)
    else:
        k = kv_pool.k_buffer[layer_id]
        v = kv_pool.v_buffer[layer_id]
    if k.ndim == 4:
        p, ps, h, d = k.shape
        k = k.view(p * ps, h, d)
        v = v.view(p * ps, h, d)
    elif k.ndim != 3:
        raise ValueError(
            f"Expected KV buffer [S, Hkv, D] or [P, PS, Hkv, D], got {tuple(k.shape)}"
        )
    return k, v


# ---------------------------------------------------------------------------
# SharedCacheScheduler
# ---------------------------------------------------------------------------


_GREEDY = SharedCacheSamplingParams(temperature=0.0)


class SharedCacheScheduler:
    """Shared-cache scheduler reusing SGLang's ``ModelRunner`` and KV pool.

    Supports ``page_size >= 1``, ``tp_size >= 1``, O(S) causal prefill, and
    optional fixed-shape-bucket NPU/CUDA Graph capture for multi-agent decode.
    """

    def __init__(
        self,
        model_runner: Any,
        *,
        max_prefill_tokens: Optional[int] = None,
    ) -> None:
        self.model_runner = model_runner
        self.device: torch.device = torch.device(model_runner.device)
        self.kv_pool = model_runner.token_to_kv_pool
        self.kv_allocator = model_runner.token_to_kv_pool_allocator
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.model = model_runner.model
        self.page_size: int = int(getattr(self.kv_allocator, "page_size", 1) or 1)
        self.max_prefill_tokens: Optional[int] = max_prefill_tokens
        try:
            from sglang.srt.runtime_context import get_parallel

            par = get_parallel()
            self.tp_size: int = int(par.tp_size)
            self.tp_rank: int = int(par.tp_rank)
            self.tp_group = par.tp_group
        except Exception:
            self.tp_size = int(getattr(model_runner, "tp_size", 1) or 1)
            self.tp_rank = int(getattr(model_runner, "tp_rank", 0) or 0)
            self.tp_group = getattr(model_runner, "tp_group", None)

        self.full_attn_layer_ids: List[int] = []
        self.has_linear_attn: bool = False
        # (layer_id, num_v_heads, head_v_dim, head_k_dim, conv_dim, conv_kernel, conv_dtype)
        self._gdn_layer_specs: List[Tuple[int, int, int, int, int, int, torch.dtype]] = []
        first_attn_mod: Any = None
        for idx, layer in enumerate(self.model.model.layers):
            if hasattr(layer, "self_attn"):
                mod = layer.self_attn
                lid = int(mod.attn.layer_id) if hasattr(mod, "attn") and hasattr(mod.attn, "layer_id") else idx
                self.full_attn_layer_ids.append(lid)
                if first_attn_mod is None:
                    first_attn_mod = mod
            elif hasattr(layer, "self_attention"):
                lid = int(layer.attn.layer_id) if hasattr(layer, "attn") and hasattr(layer.attn, "layer_id") else idx
                self.full_attn_layer_ids.append(lid)
                if first_attn_mod is None:
                    first_attn_mod = layer
            if hasattr(layer, "linear_attn"):
                self.has_linear_attn = True
                la_attn = getattr(layer.linear_attn, "attn", None)
                if la_attn is not None and hasattr(la_attn, "conv_weights"):
                    cw = la_attn.conv_weights
                    lid = int(getattr(la_attn, "layer_id", idx))
                    self._gdn_layer_specs.append(
                        (
                            lid,
                            int(la_attn.num_v_heads),
                            int(la_attn.head_v_dim),
                            int(la_attn.head_k_dim),
                            int(cw.shape[0]),
                            int(cw.shape[1]),
                            cw.dtype,
                        )
                    )

        if not self.full_attn_layer_ids:
            raise ValueError("Model contains no supported full-attention layers")

        k0, _ = _get_kv_buffers(self.kv_pool, self.full_attn_layer_ids[0])
        self.num_kv_heads = int(k0.shape[1])
        self.head_dim = int(k0.shape[2])
        self.kv_dtype = k0.dtype

        attn0 = first_attn_mod
        self.num_heads = int(attn0.num_heads)
        self.scaling = float(attn0.scaling)
        self.is_neox_style = bool(getattr(attn0.rotary_emb, "is_neox_style", True))
        rotary_dim_attr = getattr(attn0.rotary_emb, "rotary_dim", None)
        if rotary_dim_attr is not None:
            self.rotary_dim = int(rotary_dim_attr)
        else:
            partial_factor = float(getattr(attn0, "partial_rotary_factor", 1.0))
            self.rotary_dim = int(self.head_dim * partial_factor)
        self.cos_sin_cache = attn0.rotary_emb.cos_sin_cache

        # M-RoPE configuration (Qwen3.5/Qwen4 multimodal spatial grounding)
        model_cfg = getattr(self.model, "config", None)
        text_cfg = getattr(model_cfg, "text_config", model_cfg)
        vis_cfg = getattr(model_cfg, "vision_config", None)
        rope_params = getattr(text_cfg, "rope_parameters", None) or {}
        raw_section = getattr(attn0.rotary_emb, "mrope_section", None)
        if raw_section is None and isinstance(rope_params, dict):
            raw_section = rope_params.get("mrope_section")
        self.mrope_section: Optional[Tuple[int, int, int]] = (
            (int(raw_section[0]), int(raw_section[1]), int(raw_section[2]))
            if raw_section is not None and len(raw_section) == 3
            else None
        )
        raw_interleaved = getattr(attn0.rotary_emb, "mrope_interleaved", None)
        if raw_interleaved is None and isinstance(rope_params, dict):
            raw_interleaved = rope_params.get("mrope_interleaved", False)
        self.mrope_interleaved: bool = bool(raw_interleaved)
        self.spatial_merge_size: int = int(
            getattr(vis_cfg, "spatial_merge_size", 2) or 2
        )
        self.image_token_id: int = int(
            getattr(model_cfg, "image_token_id", 248056) or 248056
        )

        self.future_factory: Callable[[], Any] = SimpleFuture
        self._prefill_queue: Deque[_PrefillRequest] = deque()
        self._decode_queue: Deque[_DecodeRequest] = deque()

        # Optional fixed-shape graph buckets
        self._decode_graphs: Dict[Tuple[int, int, int], _DecodeGraphBucket] = {}
        self._prefill_graphs: Dict[Tuple[int, int, int, int], _PrefillGraphBucket] = {}
        self._standalone_prefill_graphs: Dict[int, _StandalonePrefillGraphBucket] = {}
        self._prefill_graph_pool: Any = None
        self._ple_short_conv_patched: bool = False
        self._ple_slot_idx_cache: Dict[int, torch.Tensor] = {}
        self._ple_working_cache: Dict[int, torch.Tensor] = {}
        self._fb_ones_cache: Dict[int, torch.Tensor] = {}
        self._failed_decode_graph_keys: set[Tuple[int, int, int]] = set()
        # Auto decode graph capture configuration
        self._auto_decode_graphs: bool = False
        self._auto_max_workers: int = 8
        self._auto_max_segments: int = 4
        self._auto_slot_buckets: Tuple[int, ...] = (256, 1024, 4096)
        self._npu_causal_mask_2048: Optional[torch.Tensor] = None
        self._npu_fia_fn: Any = None
        if self.device.type == "npu":
            try:
                import torch_npu as _torch_npu

                self._npu_fia_fn = getattr(
                    _torch_npu, "npu_fused_infer_attention_score", None
                )
            except Exception:
                self._npu_fia_fn = None
        self._install_npu_gemma_rmsnorm_fastpath(self.model)

    def _install_npu_gemma_rmsnorm_fastpath(self, module: Any) -> int:
        """Replace unfused ``GroupedGemmaRMSNorm`` / ``Qwen4ExpPLEGroupedNorm`` fallback with ``npu_gemma_rms_norm``."""
        if self.device.type != "npu":
            return 0
        npu_gemma = getattr(getattr(torch.ops, "npu", None), "npu_gemma_rms_norm", None)
        npu_rms = getattr(getattr(torch.ops, "npu", None), "npu_rms_norm", None)
        if npu_gemma is None:
            return 0
        patched = 0
        ones_cache: Dict[Tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        for mod in module.modules():
            if getattr(mod, "_sc_npu_gemma_norm_patched", False):
                continue
            cls_name = type(mod).__name__
            if cls_name not in ("GroupedGemmaRMSNorm", "Qwen4ExpPLEGroupedNorm"):
                continue
            g_size = getattr(mod, "group_size", None)
            h_size = int(mod.weight.numel())
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            orig_fwd = mod.forward
            use_direct = g_size is None or int(g_size) == h_size

            if use_direct:
                def _make_fast_direct(_orig, _eps):
                    def _fast_fwd(self_mod, x: torch.Tensor) -> torch.Tensor:
                        if x.is_npu and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
                            w = getattr(self_mod, "_sc_w_cached", None)
                            if w is None or w.dtype != x.dtype or w.device != x.device:
                                w = self_mod.weight.detach().to(device=x.device, dtype=x.dtype).contiguous()
                                self_mod._sc_w_cached = w
                            return npu_gemma(x, w, _eps)[0]
                        return _orig(x)

                    return types.MethodType(_fast_fwd, mod)

                mod.forward = _make_fast_direct(orig_fwd, eps)
            elif npu_rms is not None:
                g_int = int(g_size)

                def _make_fast_grouped(_orig, _eps, _g):
                    def _fast_fwd(self_mod, x: torch.Tensor) -> torch.Tensor:
                        if x.is_npu and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
                            orig_shape = x.shape
                            key = (_g, x.dtype, x.device)
                            ones = ones_cache.get(key)
                            if ones is None:
                                ones = torch.ones((_g,), dtype=x.dtype, device=x.device)
                                ones_cache[key] = ones
                            xn = npu_rms(x.reshape(-1, _g), ones, _eps)[0].reshape(orig_shape)
                            wp1 = getattr(self_mod, "_sc_wp1_cached", None)
                            if wp1 is None or wp1.dtype != x.dtype or wp1.device != x.device:
                                wp1 = (self_mod.weight.detach().float() + 1.0).to(device=x.device, dtype=x.dtype).contiguous()
                                self_mod._sc_wp1_cached = wp1
                            return xn * wp1
                        return _orig(x)

                    return types.MethodType(_fast_fwd, mod)

                mod.forward = _make_fast_grouped(orig_fwd, eps, g_int)
            else:
                continue
            mod._sc_npu_gemma_norm_patched = True
            patched += 1
        return patched

    # ------------------------------------------------------------------
    # Block lifecycle (reusing SGLang's token_to_kv_pool_allocator)
    # ------------------------------------------------------------------

    def create_block(self) -> SharedCacheBlock:
        return SharedCacheBlock(device=self.device, page_size=self.page_size)

    def _alloc_pages(self, num_pages: int) -> List[int]:
        """Allocate ``num_pages`` pages from SGLang's allocator and return page-start slots."""
        if num_pages <= 0:
            return []
        num_tokens = num_pages * self.page_size
        allocated = self.kv_allocator.alloc(num_tokens)
        if allocated is None or len(allocated) != num_tokens:
            raise RuntimeError(
                f"KV pool OOM: requested {num_pages} pages ({num_tokens} tokens), "
                f"available={self.kv_allocator.available_size()}"
            )
        if self.page_size == 1:
            return [int(x) for x in allocated.tolist()]
        # SGLang PagedTokenToKVPoolAllocator returns token slots ordered per page.
        return [int(allocated[i * self.page_size].item()) for i in range(num_pages)]

    def _free_pages(self, page_starts: Sequence[int]) -> None:
        if not page_starts:
            return
        if self.page_size == 1:
            t = torch.tensor(list(page_starts), dtype=torch.int64, device=self.device)
        else:
            starts = torch.tensor(list(page_starts), dtype=torch.int64, device=self.device)
            offs = torch.arange(self.page_size, dtype=torch.int64, device=self.device)
            t = (starts[:, None] + offs[None, :]).reshape(-1)
        self.kv_allocator.free(t)

    def _block_in_use(self, block: SharedCacheBlock) -> bool:
        for pf in self._prefill_queue:
            if block is pf.write_to or any(block is b for b in pf.context):
                return True
        for dec in self._decode_queue:
            if block is dec.context.output_block or any(
                block is b for b in dec.context.cache_view
            ):
                return True
        return False

    def free_block(self, block: SharedCacheBlock) -> None:
        if self._block_in_use(block):
            raise RuntimeError(f"cannot free {block!r}: referenced by a queued request")
        freed_pages = block.clear()
        self._free_pages(freed_pages)

    def merge_blocks(
        self, left: SharedCacheBlock, right: SharedCacheBlock
    ) -> SharedCacheBlock:
        """Copy ``left + right`` into a new block, shifting ``right``'s keys by
        ``left.num_tokens`` so the merged block stays in block-relative RoPE."""
        merged = self.create_block()
        n_left = left.num_tokens
        n_right = right.num_tokens
        total = n_left + n_right
        if total == 0:
            return merged
        new_pages = self._alloc_pages(merged.pages_needed(total))
        new_slots = merged.append_with_pages(new_pages, left.token_ids + right.token_ids)

        left_src = left.slots_tensor(torch.long)
        right_src = right.slots_tensor(torch.long)
        left_dst = torch.tensor(new_slots[:n_left], dtype=torch.long, device=self.device)
        right_dst = torch.tensor(new_slots[n_left:], dtype=torch.long, device=self.device)
        shifts = torch.full((n_right,), n_left, dtype=torch.int32, device=self.device)

        with torch.inference_mode():
            for layer_id in self.full_attn_layer_ids:
                k_buf, v_buf = _get_kv_buffers(self.kv_pool, layer_id)
                if n_left > 0:
                    k_buf[left_dst] = k_buf[left_src]
                    v_buf[left_dst] = v_buf[left_src]
                if n_right > 0:
                    k_shifted = apply_rope_offset(
                        k_buf[right_src],
                        shifts,
                        self.cos_sin_cache,
                        is_neox_style=self.is_neox_style,
                        rotary_dim=self.rotary_dim,
                    )
                    k_buf[right_dst] = k_shifted
                    v_buf[right_dst] = v_buf[right_src]
        # Merge GDN linear states and mRoPE span metadata
        if left.linear_affine or right.linear_affine or left.linear_conv_state or right.linear_conv_state:
            aff, conv = merge_gdn_block_states(
                left.linear_affine, left.linear_conv_state,
                right.linear_affine, right.linear_conv_state,
            )
            merged.linear_affine.update(aff)
            merged.linear_conv_state.update(conv)
        if left.mrope_span_override is not None or right.mrope_span_override is not None:
            merged.mrope_span_override = left.mrope_span + right.mrope_span
        if right.ple_ngram_state is not None:
            merged.ple_ngram_state = right.ple_ngram_state.clone()
        elif left.ple_ngram_state is not None:
            merged.ple_ngram_state = left.ple_ngram_state.clone()
        if right.ple_short_conv_state is not None:
            merged.ple_short_conv_state = right.ple_short_conv_state.clone()
        elif left.ple_short_conv_state is not None:
            merged.ple_short_conv_state = left.ple_short_conv_state.clone()
        return merged

    def append_block(
        self, left: SharedCacheBlock, right: SharedCacheBlock
    ) -> SharedCacheBlock:
        """Append ``right``'s KV (and GDN state) onto ``left`` in place.

        Supports ``append_block(x, x)`` self-duplication by snapshotting
        ``right``'s slots/tokens before mutating ``left``.
        """
        n_left = left.num_tokens
        n_right = right.num_tokens
        if n_right == 0:
            return left
        # Snapshot BEFORE mutating left in case left is right
        right_slots_snap = list(right.slots)
        right_tokens_snap = list(right.token_ids)
        right_affine_snap = {k: (a.clone(), b.clone()) for k, (a, b) in right.linear_affine.items()}
        right_conv_snap = {k: c.clone() for k, c in right.linear_conv_state.items()}
        right_ple_ngram_snap = (
            right.ple_ngram_state.clone() if right.ple_ngram_state is not None else None
        )
        right_ple_conv_snap = (
            right.ple_short_conv_state.clone()
            if right.ple_short_conv_state is not None
            else None
        )
        right_span_snap = right.mrope_span
        right_has_mrope_override = right.mrope_span_override is not None

        new_pages = self._alloc_pages(left.pages_needed(n_right))
        new_slots = left.append_with_pages(new_pages, right_tokens_snap)

        right_src = torch.tensor(right_slots_snap, dtype=torch.long, device=self.device)
        right_dst = torch.tensor(new_slots, dtype=torch.long, device=self.device)
        shifts = torch.full((n_right,), n_left, dtype=torch.int32, device=self.device)

        with torch.inference_mode():
            for layer_id in self.full_attn_layer_ids:
                k_buf, v_buf = _get_kv_buffers(self.kv_pool, layer_id)
                if n_left > 0:
                    k_shifted = apply_rope_offset(
                        k_buf[right_src],
                        shifts,
                        self.cos_sin_cache,
                        is_neox_style=self.is_neox_style,
                        rotary_dim=self.rotary_dim,
                    )
                    k_buf[right_dst] = k_shifted
                else:
                    k_buf[right_dst] = k_buf[right_src]
                v_buf[right_dst] = v_buf[right_src]

        if left.linear_affine or right_affine_snap or left.linear_conv_state or right_conv_snap:
            aff, conv = merge_gdn_block_states(
                left.linear_affine, left.linear_conv_state,
                right_affine_snap, right_conv_snap,
            )
            left.linear_affine.clear()
            left.linear_affine.update(aff)
            left.linear_conv_state.clear()
            left.linear_conv_state.update(conv)
        if right_has_mrope_override:
            # left.append_with_pages already added n_right when left had override
            base_span = (left.mrope_span_override - n_right) if left.mrope_span_override is not None else n_left
            left.mrope_span_override = base_span + right_span_snap
        if right_ple_ngram_snap is not None:
            left.ple_ngram_state = right_ple_ngram_snap
        if right_ple_conv_snap is not None:
            left.ple_short_conv_state = right_ple_conv_snap
        return left

    def available_kv_tokens(self) -> int:
        return int(self.kv_allocator.available_size())

    # ------------------------------------------------------------------
    # Request submission
    # ------------------------------------------------------------------

    def submit_prefill(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        write_to: SharedCacheBlock,
        cache_view: Optional[Union[SharedCacheView, Sequence[SharedCacheBlock]]] = None,
        return_logits: bool = False,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        mrope_rel: Optional[torch.Tensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> Any:
        ids = torch.as_tensor(token_ids, dtype=torch.int64, device="cpu").flatten()
        if ids.numel() == 0:
            raise ValueError("submit_prefill requires at least 1 token")
        view = (
            cache_view
            if isinstance(cache_view, SharedCacheView)
            else SharedCacheView(cache_view or ())
        )
        fut = self.future_factory()
        self._prefill_queue.append(
            _PrefillRequest(
                input_ids=ids,
                context=view,
                write_to=write_to,
                return_logits=return_logits,
                future=fut,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                mrope_rel=mrope_rel,
                input_embeds=input_embeds,
            )
        )
        return fut

    def submit_decode(
        self,
        context: SharedCacheContext,
        input_id: int,
        *,
        forbid_ids: Sequence[int] = (),
        sampling_params: Optional[SharedCacheSamplingParams] = None,
        return_logits: bool = False,
    ) -> Any:
        fut = self.future_factory()
        self._decode_queue.append(
            _DecodeRequest(
                context=context,
                input_id=int(input_id),
                forbid_ids=[int(x) for x in forbid_ids],
                sampling_params=sampling_params or _GREEDY,
                return_logits=return_logits,
                future=fut,
            )
        )
        return fut

    @property
    def has_work(self) -> bool:
        return bool(self._prefill_queue or self._decode_queue)

    def tick(self) -> Optional[str]:
        if self._prefill_queue:
            self._run_prefill_batch()
            return "prefill"
        if self._decode_queue:
            self._run_decode_batch()
            return "decode"
        return None

    def _take_prefill_group(self) -> List[_PrefillRequest]:
        group: List[_PrefillRequest] = []
        write_ids: set[int] = set()
        context_ids: set[int] = set()
        while self._prefill_queue:
            req = self._prefill_queue[0]
            wid = id(req.write_to)
            cids = {id(b) for b in req.context}
            if group and (wid in write_ids or wid in context_ids or (cids & write_ids)):
                break
            self._prefill_queue.popleft()
            group.append(req)
            write_ids.add(wid)
            context_ids |= cids
        return group

    # ------------------------------------------------------------------
    # LM head helper (handles tp_size == 1 and tp_size > 1)
    # ------------------------------------------------------------------

    def _compute_logits(self, last_h: torch.Tensor) -> torch.Tensor:
        weight = (
            self.model.lm_head.weight
            if hasattr(self.model, "lm_head")
            else self.model.model.embed_tokens.weight
        )
        local_logits = F.linear(last_h, weight)
        if self.tp_size <= 1:
            return local_logits
        # Vocab-parallel lm_head: gather shards across TP ranks along vocab dim.
        gather_list = [torch.empty_like(local_logits) for _ in range(self.tp_size)]
        dist.all_gather(gather_list, local_logits, group=self.tp_group.device_group)
        return torch.cat(gather_list, dim=-1)

    # ------------------------------------------------------------------
    # Shared-cache full attention helper & scoped layer hooks
    # ------------------------------------------------------------------

    def _build_image_mrope_positions(
        self,
        input_ids_cpu: torch.Tensor,
        image_grid_thw: torch.Tensor,
        base_pos: int = 0,
    ) -> Tuple[torch.Tensor, int]:
        """Build 3D M-RoPE positions ``[3, S]`` matching SGLang ``get_rope_index``.

        Returns ``(pos_3d_on_device, mrope_span_delta)``.
        """
        ids = input_ids_cpu.tolist()
        s_len = len(ids)
        grid = image_grid_thw.detach().cpu().to(torch.int64)
        merge = max(1, self.spatial_merge_size)
        img_tok_id = self.image_token_id

        parts: List[torch.Tensor] = []
        cursor = int(base_pos)
        idx = 0
        img_idx = 0
        n_grids = int(grid.shape[0]) if grid.ndim == 2 else 0

        while idx < s_len:
            if ids[idx] == img_tok_id and img_idx < n_grids:
                run_start = idx
                while idx < s_len and ids[idx] == img_tok_id:
                    idx += 1
                run_len = idx - run_start
                t_v = int(grid[img_idx, 0].item())
                h_v = int(grid[img_idx, 1].item()) // merge
                w_v = int(grid[img_idx, 2].item()) // merge
                expected = t_v * h_v * w_v
                if run_len == expected and expected > 0:
                    t_idx = (
                        torch.arange(t_v, dtype=torch.int32)
                        .view(-1, 1)
                        .expand(t_v, h_v * w_v)
                        .reshape(-1)
                    )
                    h_idx = (
                        torch.arange(h_v, dtype=torch.int32)
                        .view(1, -1, 1)
                        .expand(t_v, h_v, w_v)
                        .reshape(-1)
                    )
                    w_idx = (
                        torch.arange(w_v, dtype=torch.int32)
                        .view(1, 1, -1)
                        .expand(t_v, h_v, w_v)
                        .reshape(-1)
                    )
                    seg = torch.stack([t_idx, h_idx, w_idx], dim=0) + cursor
                    parts.append(seg)
                    cursor = int(seg.max().item()) + 1
                else:
                    seg = (
                        torch.arange(run_len, dtype=torch.int32)
                        .unsqueeze(0)
                        .expand(3, -1)
                        + cursor
                    )
                    parts.append(seg)
                    cursor += run_len
                img_idx += 1
            else:
                run_start = idx
                while idx < s_len and ids[idx] != img_tok_id:
                    idx += 1
                run_len = idx - run_start
                seg = (
                    torch.arange(run_len, dtype=torch.int32)
                    .unsqueeze(0)
                    .expand(3, -1)
                    + cursor
                )
                parts.append(seg)
                cursor += run_len

        pos_3d = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return pos_3d.to(device=self.device, dtype=torch.int32), cursor - int(base_pos)

    def _run_shared_cache_full_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        layer_id: int,
        cos_sin_cache: torch.Tensor,
        scaling: float,
        num_heads: int,
        head_dim: int,
        plan: _SharedCacheStepPlan,
    ) -> torch.Tensor:
        k_buf, v_buf = _get_kv_buffers(self.kv_pool, layer_id)

        # 1. Rotate K to block-relative positions & write ALL new KV FIRST
        if plan.key_pos_3d is not None and self.mrope_section is not None:
            k_rot = apply_mrope_from_cache(
                k,
                plan.key_pos_3d,
                cos_sin_cache,
                self.mrope_section,
                mrope_interleaved=self.mrope_interleaved,
                is_neox_style=self.is_neox_style,
                rotary_dim=self.rotary_dim,
            )
        else:
            k_rot = apply_rope_offset(
                k,
                plan.key_rope_pos,
                cos_sin_cache,
                is_neox_style=self.is_neox_style,
                rotary_dim=self.rotary_dim,
            )
        k_buf[plan.out_cache_loc] = k_rot.to(k_buf.dtype)
        v_buf[plan.out_cache_loc] = v.to(v_buf.dtype)

        if plan.use_causal_self:
            # Prefill mode: O(S) causal self-attention + optional non-causal context
            if plan.self_q_pos_3d is not None and self.mrope_section is not None:
                q_self_rot = apply_mrope_from_cache(
                    q,
                    plan.self_q_pos_3d,
                    cos_sin_cache,
                    self.mrope_section,
                    mrope_interleaved=self.mrope_interleaved,
                    is_neox_style=self.is_neox_style,
                    rotary_dim=self.rotary_dim,
                )
            else:
                q_self_rot = apply_rope_offset(
                    q,
                    plan.self_q_rope_pos,
                    cos_sin_cache,
                    is_neox_style=self.is_neox_style,
                    rotary_dim=self.rotary_dim,
                )
            n_kv_heads = int(k_buf.shape[1])
            use_npu_fia = (
                self._npu_fia_fn is not None
                and plan.npu_prefill_self_ranges is not None
                and not plan.uniform_causal_merge
                and q_self_rot.is_npu
                and q_self_rot.dtype in (torch.bfloat16, torch.float16)
                and k_buf.dtype == q_self_rot.dtype
                and head_dim in (64, 128, 256)
                and num_heads % n_kv_heads == 0
            )
            if use_npu_fia:
                if (
                    self._npu_causal_mask_2048 is None
                    or self._npu_causal_mask_2048.device != q_self_rot.device
                ):
                    self._npu_causal_mask_2048 = torch.triu(
                        torch.ones(
                            (2048, 2048), dtype=torch.bool, device=q_self_rot.device
                        ),
                        diagonal=1,
                    )
                fia = self._npu_fia_fn
                mask = self._npu_causal_mask_2048
                outs: List[torch.Tensor] = []
                lses: List[torch.Tensor] = []
                for q_s, q_e, sl_s, sl_e, prefix_len in plan.npu_prefill_self_ranges:
                    q_req = q_self_rot[q_s:q_e].contiguous().unsqueeze(0)
                    if prefix_len == 0:
                        k_req = k_rot[q_s:q_e].to(k_buf.dtype).contiguous().unsqueeze(0)
                        v_req = v[q_s:q_e].to(v_buf.dtype).contiguous().unsqueeze(0)
                        sparse_mode = 2
                    else:
                        req_sl = plan.self_req_slots[sl_s:sl_e]
                        k_req = k_buf[req_sl].contiguous().unsqueeze(0)
                        v_req = v_buf[req_sl].contiguous().unsqueeze(0)
                        sparse_mode = 3
                    out_r, lse_r = fia(
                        q_req,
                        k_req,
                        v_req,
                        num_heads=num_heads,
                        num_key_value_heads=n_kv_heads,
                        input_layout="BSND",
                        scale=scaling,
                        sparse_mode=sparse_mode,
                        atten_mask=mask,
                        softmax_lse_flag=True,
                    )
                    outs.append(out_r.squeeze(0))
                    lses.append(lse_r[0, :, :, 0].transpose(0, 1).contiguous())
                self_out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
                self_lse = lses[0] if len(lses) == 1 else torch.cat(lses, dim=0)
            else:
                self_out, self_lse = causal_prefill_self_lse(
                    q_self_rot,
                    k_buf,
                    v_buf,
                    plan.self_req_slots,
                    plan.self_req_slot_offsets,
                    plan.self_q_req_id,
                    plan.self_q_causal_len,
                    sm_scale=scaling,
                )
            if plan.sub_q_row.numel() == 0:
                return self_out
            q_ctx = q[plan.sub_q_row]
            if plan.sub_q_pos_3d is not None and self.mrope_section is not None:
                q_ctx_rot = apply_mrope_from_cache(
                    q_ctx,
                    plan.sub_q_pos_3d,
                    cos_sin_cache,
                    self.mrope_section,
                    mrope_interleaved=self.mrope_interleaved,
                    is_neox_style=self.is_neox_style,
                    rotary_dim=self.rotary_dim,
                )
            else:
                q_ctx_rot = apply_rope_offset(
                    q_ctx,
                    plan.sub_q_rope_pos,
                    cos_sin_cache,
                    is_neox_style=self.is_neox_style,
                    rotary_dim=self.rotary_dim,
                )
            ctx_out, ctx_lse = segment_attn_lse(
                q_ctx_rot,
                k_buf,
                v_buf,
                plan.slots,
                plan.slot_offsets,
                plan.slot_lens,
                sm_scale=scaling,
            )
            if plan.uniform_causal_merge:
                m_ctx = plan.max_segments - 1
                out_cat = torch.cat(
                    [
                        ctx_out.view(plan.num_q_tokens, m_ctx, num_heads, head_dim),
                        self_out.unsqueeze(1),
                    ],
                    dim=1,
                )
                lse_cat = torch.cat(
                    [
                        ctx_lse.view(plan.num_q_tokens, m_ctx, num_heads),
                        self_lse.unsqueeze(1),
                    ],
                    dim=1,
                )
                return merge_attn_states(out_cat, lse_cat)
            total_pad = plan.num_q_tokens * plan.max_segments
            out_pad = torch.zeros(
                (total_pad, num_heads, head_dim),
                dtype=self_out.dtype,
                device=self_out.device,
            )
            lse_pad = torch.full(
                (total_pad, num_heads),
                float("-inf"),
                dtype=torch.float32,
                device=self_lse.device,
            )
            out_pad[plan.sub_pad_slot] = ctx_out
            lse_pad[plan.sub_pad_slot] = ctx_lse
            out_pad[plan.self_pad_slot] = self_out
            lse_pad[plan.self_pad_slot] = self_lse
            return merge_attn_states(
                out_pad.view(plan.num_q_tokens, plan.max_segments, num_heads, head_dim),
                lse_pad.view(plan.num_q_tokens, plan.max_segments, num_heads),
            )

        # Decode mode: fused single-kernel Q-RoPE + multi-seg attn + LSE merge
        # (supports both full and partial NeoX RoPE).
        if plan.static_out_pad is not None and self.is_neox_style:
            return fused_multi_seg_decode(
                q,
                cos_sin_cache,
                k_buf,
                v_buf,
                plan.slots,
                plan.sub_q_rope_pos,
                plan.slot_offsets,
                plan.slot_lens,
                max_segments=plan.max_segments,
                sm_scale=scaling,
                is_neox_style=self.is_neox_style,
                rotary_dim=self.rotary_dim,
            )

        q_sub = q[plan.sub_q_row]
        q_sub_rot = apply_rope_offset(
            q_sub,
            plan.sub_q_rope_pos,
            cos_sin_cache,
            is_neox_style=self.is_neox_style,
            rotary_dim=self.rotary_dim,
        )
        seg_out, seg_lse = segment_attn_lse(
            q_sub_rot,
            k_buf,
            v_buf,
            plan.slots,
            plan.slot_offsets,
            plan.slot_lens,
            sm_scale=scaling,
        )
        if plan.max_segments == 1:
            return seg_out
        total_pad = plan.num_q_tokens * plan.max_segments
        out_pad = torch.zeros(
            (total_pad, num_heads, head_dim),
            dtype=seg_out.dtype,
            device=seg_out.device,
        )
        lse_pad = torch.full(
            (total_pad, num_heads),
            float("-inf"),
            dtype=torch.float32,
            device=seg_lse.device,
        )
        out_pad[plan.sub_pad_slot] = seg_out
        lse_pad[plan.sub_pad_slot] = seg_lse
        return merge_attn_states(
            out_pad.view(plan.num_q_tokens, plan.max_segments, num_heads, head_dim),
            lse_pad.view(plan.num_q_tokens, plan.max_segments, num_heads),
        )

    @contextlib.contextmanager
    def _hook_qwen3_moe_attention(self, plan: _SharedCacheStepPlan):
        """Temporarily hook Qwen3Moe / Qwen3.5 / Qwen4 attention & GDN layers."""
        saved_attrs: List[Tuple[Any, str, Any]] = []
        scheduler = self

        for layer_idx, layer in enumerate(self.model.model.layers):
            if hasattr(layer, "self_attn"):
                attn = layer.self_attn
                saved_attrs.append((attn, "forward_prepare", attn.forward_prepare))
                saved_attrs.append((attn, "forward_core", attn.forward_core))

                def _make_prepare(mod):
                    def _prepare(self_mod, positions, hidden_states, forward_batch):
                        if hidden_states.shape[0] == 0:
                            return hidden_states, forward_batch, None
                        qkv, _ = mod.qkv_proj(hidden_states)
                        q, k, v = qkv.split([mod.q_size, mod.kv_size, mod.kv_size], dim=-1)
                        q = q.view(-1, mod.num_heads, mod.head_dim)
                        k = k.view(-1, mod.num_kv_heads, mod.head_dim)
                        v = v.view(-1, mod.num_kv_heads, mod.head_dim)
                        # Q/K RMSNorm ONLY — skip fused absolute-position RoPE!
                        q = _apply_rmsnorm(q, mod.q_norm.weight, mod.q_norm.variance_epsilon)
                        k = _apply_rmsnorm(k, mod.k_norm.weight, mod.k_norm.variance_epsilon)
                        return None, forward_batch, (q, k, v, forward_batch, None)

                    return types.MethodType(_prepare, mod)

                def _make_core(mod):
                    def _core(self_mod, intermediate_state):
                        hidden_states, _, inner_state = intermediate_state
                        if inner_state is None:
                            return hidden_states
                        q, k, v, _, _ = inner_state
                        merged = scheduler._run_shared_cache_full_attn(
                            q,
                            k,
                            v,
                            layer_id=int(mod.attn.layer_id),
                            cos_sin_cache=mod.rotary_emb.cos_sin_cache,
                            scaling=float(mod.scaling),
                            num_heads=int(mod.num_heads),
                            head_dim=int(mod.head_dim),
                            plan=plan,
                        )
                        attn_output = merged.reshape(plan.num_q_tokens, mod.q_size)
                        output, _ = mod.o_proj(attn_output)
                        return output

                    return types.MethodType(_core, mod)

                attn.forward_prepare = _make_prepare(attn)
                attn.forward_core = _make_core(attn)

            elif hasattr(layer, "self_attention"):
                saved_attrs.append((layer, "self_attention", layer.self_attention))
                default_lid = layer_idx

                def _make_qwen4_self_attn(mod, fallback_lid: int):
                    def _self_attn(self_mod, positions, hidden_states, forward_batch):
                        if hidden_states.shape[0] == 0:
                            return hidden_states
                        qkv, _ = mod.qkv_proj(hidden_states)
                        if getattr(mod, "attn_output_gate", False):
                            q_and_gate, k, v = qkv.split(
                                [mod.q_size * 2, mod.kv_size, mod.kv_size], dim=-1
                            )
                            q, gate = q_and_gate.view(
                                -1, mod.num_heads, 2 * mod.head_dim
                            ).chunk(2, dim=-1)
                            gate = gate.reshape(-1, mod.q_size)
                        else:
                            q, k, v = qkv.split(
                                [mod.q_size, mod.kv_size, mod.kv_size], dim=-1
                            )
                            q = q.view(-1, mod.num_heads, mod.head_dim)
                            gate = None
                        k = k.view(-1, mod.num_kv_heads, mod.head_dim)
                        v = v.view(-1, mod.num_kv_heads, mod.head_dim)
                        if hasattr(mod, "q_norm"):
                            q = mod.q_norm(q)
                        if hasattr(mod, "k_norm"):
                            k = mod.k_norm(k)
                        lid = (
                            int(mod.attn.layer_id)
                            if hasattr(mod, "attn") and hasattr(mod.attn, "layer_id")
                            else fallback_lid
                        )
                        merged = scheduler._run_shared_cache_full_attn(
                            q,
                            k,
                            v,
                            layer_id=lid,
                            cos_sin_cache=mod.rotary_emb.cos_sin_cache,
                            scaling=float(mod.scaling),
                            num_heads=int(mod.num_heads),
                            head_dim=int(mod.head_dim),
                            plan=plan,
                        )
                        attn_output = merged.reshape(plan.num_q_tokens, mod.q_size)
                        if gate is not None:
                            attn_output = attn_output * torch.sigmoid(gate)
                        output, _ = mod.o_proj(attn_output)
                        return output

                    return types.MethodType(_self_attn, mod)

                layer.self_attention = _make_qwen4_self_attn(layer, default_lid)

            if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "attn"):
                gdn_attn = layer.linear_attn.attn
                saved_attrs.append((gdn_attn, "forward", gdn_attn.forward))
                default_lid = layer_idx

                def _make_gdn_forward(mod, fallback_lid: int):
                    def _gdn_fwd(self_mod, forward_batch, mixed_qkv, a, b):
                        lid = int(getattr(mod, "layer_id", fallback_lid))
                        if plan.static_gdn_states is not None and plan.static_gdn_conv_states is not None:
                            cw_t = getattr(mod, "_sc_cw_t", None)
                            if cw_t is None:
                                cw_t = mod.conv_weights.detach().t().to(torch.float32).contiguous()
                                mod._sc_cw_t = cw_t
                                mod._sc_neg_exp_alog = -torch.exp(mod.A_log.detach().float()).view(1, 1, int(mod.num_v_heads))
                                mod._sc_dt_bias = mod.dt_bias.detach().float().view(1, 1, int(mod.num_v_heads))
                            return run_gdn_decode_step_static(
                                mixed_qkv,
                                a,
                                b,
                                conv_weights=mod.conv_weights,
                                conv_bias=getattr(mod, "bias", None),
                                activation=getattr(mod, "activation", "silu"),
                                a_log=mod.A_log,
                                dt_bias=mod.dt_bias,
                                num_k_heads=int(mod.num_k_heads),
                                num_v_heads=int(mod.num_v_heads),
                                head_k_dim=int(mod.head_k_dim),
                                head_v_dim=int(mod.head_v_dim),
                                gdn_state=plan.static_gdn_states[lid],
                                conv_state=plan.static_gdn_conv_states[lid],
                                conv_state_ch_last=plan.static_gdn_conv_ch_last,
                                cached_cw_t=cw_t,
                                cached_neg_exp_alog=mod._sc_neg_exp_alog,
                                cached_dt_bias=mod._sc_dt_bias,
                            )
                        return run_shared_cache_gdn_step(
                            mixed_qkv,
                            a,
                            b,
                            conv_weights=mod.conv_weights,
                            conv_bias=getattr(mod, "bias", None),
                            activation=getattr(mod, "activation", "silu"),
                            a_log=mod.A_log,
                            dt_bias=mod.dt_bias,
                            num_k_heads=int(mod.num_k_heads),
                            num_v_heads=int(mod.num_v_heads),
                            head_k_dim=int(mod.head_k_dim),
                            head_v_dim=int(mod.head_v_dim),
                            layer_id=lid,
                            gdn_requests=plan.gdn_requests,
                        )

                    return types.MethodType(_gdn_fwd, mod)

                gdn_attn.forward = _make_gdn_forward(gdn_attn, default_lid)

        try:
            yield
        finally:
            for obj, attr_name, orig_val in saved_attrs:
                setattr(obj, attr_name, orig_val)

    def _make_forward_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        n_tokens: int,
        *,
        plan: Optional[_SharedCacheStepPlan] = None,
    ):
        has_ple = bool(getattr(self.model.model, "has_ple", False))
        # Ensure PLE valid-mask never mistakes physical slot 0 for padding.
        fb_out_cache_loc = torch.ones_like(out_cache_loc) if has_ple else out_cache_loc
        if self.device.type != "cpu":
            try:
                from sglang.srt.model_executor.forward_batch_info import ForwardBatch
                from sglang.srt.model_executor.forward_mode import ForwardMode

                if plan is not None and plan.gdn_requests:
                    req_lens = [end - start for start, end, _, _ in plan.gdn_requests]
                    is_decode = not plan.use_causal_self
                    mode = ForwardMode.DECODE if is_decode else ForwardMode.EXTEND
                    batch_size = len(req_lens)
                    req_pool_indices = torch.arange(
                        1, batch_size + 1, dtype=torch.int64, device=self.device
                    )
                    seq_lens = torch.tensor(req_lens, dtype=torch.int64, device=self.device)
                    return ForwardBatch(
                        forward_mode=mode,
                        batch_size=batch_size,
                        input_ids=input_ids,
                        req_pool_indices=req_pool_indices,
                        seq_lens=seq_lens,
                        out_cache_loc=fb_out_cache_loc,
                        seq_lens_sum=int(sum(req_lens)),
                        global_num_tokens_cpu=[n_tokens],
                        global_num_tokens_for_logprob_cpu=[n_tokens],
                        is_extend_in_batch=not is_decode,
                        seq_lens_cpu=torch.tensor(req_lens, dtype=torch.int64),
                        extend_seq_lens=None if is_decode else seq_lens,
                        extend_seq_lens_cpu=None if is_decode else req_lens,
                        extend_num_tokens=None if is_decode else n_tokens,
                        positions=positions,
                        num_token_non_padded=torch.tensor([n_tokens], dtype=torch.int32, device=self.device),
                    )

                return ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=n_tokens,
                    input_ids=input_ids,
                    req_pool_indices=torch.zeros((n_tokens,), dtype=torch.int64, device=self.device),
                    seq_lens=torch.ones((n_tokens,), dtype=torch.int64, device=self.device),
                    out_cache_loc=fb_out_cache_loc,
                    seq_lens_sum=n_tokens,
                    global_num_tokens_cpu=[n_tokens],
                    global_num_tokens_for_logprob_cpu=[n_tokens],
                    is_extend_in_batch=True,
                    seq_lens_cpu=torch.ones((n_tokens,), dtype=torch.int64),
                    positions=positions,
                    num_token_non_padded=torch.tensor([n_tokens], dtype=torch.int32, device=self.device),
                )
            except ImportError:
                pass
        return types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(
                is_idle=lambda: False,
                is_decode=lambda: False,
                is_extend=lambda: True,
                is_target_verify=lambda: False,
                is_extend_or_draft_extend_or_mixed=lambda: True,
            ),
            logical_forward_mode=types.SimpleNamespace(
                is_extend_without_speculative=lambda: True,
            ),
            batch_size=n_tokens,
            input_ids=input_ids,
            req_pool_indices=torch.zeros((n_tokens,), dtype=torch.int64, device=self.device),
            seq_lens=torch.ones((n_tokens,), dtype=torch.int64, device=self.device),
            out_cache_loc=fb_out_cache_loc,
            seq_lens_sum=n_tokens,
            global_num_tokens_cpu=[n_tokens],
            global_num_tokens_for_logprob_cpu=[n_tokens],
            is_extend_in_batch=True,
            seq_lens_cpu=torch.ones((n_tokens,), dtype=torch.int64),
            positions=positions,
            num_token_non_padded=torch.tensor([n_tokens], dtype=torch.int32, device=self.device),
        )

    @contextlib.contextmanager
    def _ple_forward_context(self, plan: _SharedCacheStepPlan, fb: Any):
        """Provide ForwardContext and per-block PLE side-state isolation for Qwen4."""
        has_ple = bool(getattr(self.model.model, "has_ple", False))
        if not has_ple or self.device.type == "cpu":
            yield
            return

        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        stub_backend = types.SimpleNamespace(
            token_to_kv_pool=self.kv_pool,
            req_to_token_pool=self.req_to_token_pool,
            forward_state_slots=lambda seq_count, _=None: types.SimpleNamespace(
                working=self._get_ple_working_slots(int(seq_count))
            ),
        )
        router = self.kv_pool.layer_router
        ngram_pool = router.part_view(NGRAM_PART)
        conv_pool = router.part_view(SHORT_CONV_PART)

        # Seed per-request PLE slots 1..B from block state before forward
        for i, (start, end, ctx_blocks, write_to) in enumerate(plan.gdn_requests):
            t_req = end - start
            slot_idx = self._ple_slot_idx_cache.get(i + 1)
            if slot_idx is None:
                slot_idx = torch.tensor([i + 1], dtype=torch.long, device=self.device)
                self._ple_slot_idx_cache[i + 1] = slot_idx
            write_in_ctx = any(b is write_to for b in ctx_blocks)

            if ngram_pool.enabled:
                src_ng = None
                if write_to.ple_ngram_state is not None and (
                    write_in_ctx or write_to.num_tokens > t_req
                ):
                    src_ng = write_to.ple_ngram_state
                else:
                    for blk in reversed(ctx_blocks):
                        if blk.ple_ngram_state is not None:
                            src_ng = blk.ple_ngram_state
                            break
                if src_ng is not None:
                    ngram_pool.set_context(slot_idx, src_ng.unsqueeze(0))
                else:
                    ngram_pool.reset_slots(slot_idx)

            if conv_pool.enabled:
                src_cv = None
                if write_to.ple_short_conv_state is not None and (
                    write_in_ctx or write_to.num_tokens > t_req
                ):
                    src_cv = write_to.ple_short_conv_state
                else:
                    for blk in reversed(ctx_blocks):
                        if blk.ple_short_conv_state is not None:
                            src_cv = blk.ple_short_conv_state
                            break
                if src_cv is not None:
                    conv_pool.conv_state[:, i + 1].copy_(
                        src_cv.to(
                            device=conv_pool.conv_state.device,
                            dtype=conv_pool.conv_state.dtype,
                        )
                    )
                else:
                    conv_pool.reset_slots(slot_idx)

        with forward_context(ForwardContext(attn_backend=stub_backend), forward_batch=fb):
            yield

        # Read back updated PLE states after _commit_ple_batch succeeded
        for i, (_, _, _, write_to) in enumerate(plan.gdn_requests):
            if ngram_pool.enabled:
                write_to.ple_ngram_state = ngram_pool.context[i + 1].clone()
            if conv_pool.enabled:
                write_to.ple_short_conv_state = conv_pool.conv_state[:, i + 1].clone()

    def _get_ple_working_slots(self, seq_count: int) -> torch.Tensor:
        t = self._ple_working_cache.get(seq_count)
        if t is None:
            t = torch.arange(1, seq_count + 1, dtype=torch.int32, device=self.device)
            self._ple_working_cache[seq_count] = t
        return t

    def _run_model_forward(
        self,
        input_ids_cpu: torch.Tensor,
        plan: _SharedCacheStepPlan,
        *,
        input_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        return_logits: bool = True,
    ) -> Optional[torch.Tensor]:
        input_ids = input_ids_cpu.to(device=self.device, dtype=torch.int64)
        positions = torch.zeros_like(input_ids)
        fb = self._make_forward_batch(
            input_ids, positions, plan.out_cache_loc, plan.num_q_tokens, plan=plan
        )
        with (
            torch.inference_mode(),
            self._hook_qwen3_moe_attention(plan),
            self._ple_forward_context(plan, fb),
        ):
            kwargs: Dict[str, Any] = dict(
                input_ids=input_ids,
                positions=positions,
                forward_batch=fb,
            )
            if input_embeds is not None:
                kwargs["input_embeds"] = input_embeds.to(device=self.device)
            elif pixel_values is not None and image_grid_thw is not None:
                visual = getattr(self.model, "visual", None)
                if visual is None:
                    raise RuntimeError(
                        "pixel_values provided but model has no visual tower (check language_model_only=False)"
                    )
                pv = pixel_values.to(device=self.device, dtype=visual.dtype)
                grid = image_grid_thw.to(device=self.device, dtype=torch.int64)
                vis_feats = visual(pv, grid_thw=grid)
                embeds = self.model.model.embed_tokens(input_ids).clone()
                img_tok_id = int(
                    getattr(
                        getattr(self.model, "config", None),
                        "image_token_id",
                        248056,
                    )
                )
                img_mask = input_ids == img_tok_id
                n_mask = int(img_mask.sum().item())
                n_vis = int(vis_feats.shape[0])
                if n_mask != n_vis:
                    raise ValueError(
                        f"Vision token count mismatch: {n_mask} image pads vs {n_vis} visual features"
                    )
                embeds[img_mask] = vis_feats.to(dtype=embeds.dtype)
                kwargs["input_embeds"] = embeds
            hidden_states = self.model.model(**kwargs)
            if not return_logits:
                return None
            last_h = hidden_states[plan.last_indices]
            logits = self._compute_logits(last_h)
        return logits

    # ------------------------------------------------------------------
    # Optional NPU/CUDA Graph capture for fixed decode buckets
    # ------------------------------------------------------------------

    def capture_decode_graphs(
        self, buckets: Sequence[Tuple[int, int, int]]
    ) -> None:
        """Capture static decode graphs for ``(num_workers, max_segments, max_slots)``.

        On Ascend NPU uses ``torch.npu.NPUGraph``; on CUDA uses ``torch.cuda.CUDAGraph``.
        Uses a reserved dummy slot (0) for padded writes so live KV blocks are untouched.
        """
        is_npu = self.device.type == "npu"
        graph_cls = torch.npu.NPUGraph if is_npu else torch.cuda.CUDAGraph
        graph_ctx = torch.npu.graph if is_npu else torch.cuda.graph
        sync = torch.npu.synchronize if is_npu else torch.cuda.synchronize

        for key in buckets:
            w, m, max_slots = (int(key[0]), int(key[1]), int(key[2]))
            if (w, m, max_slots) in self._decode_graphs:
                continue
            n_sub = w * m
            input_ids = torch.zeros((w,), dtype=torch.int64, device=self.device)
            positions = torch.zeros((w,), dtype=torch.int64, device=self.device)
            dummy_slot = 0  # SGLang slot 0 is reserved padding slot
            gdn_states: Optional[Dict[int, torch.Tensor]] = None
            gdn_conv_states: Optional[Dict[int, torch.Tensor]] = None
            if self.has_linear_attn and self._gdn_layer_specs:
                gdn_states = {
                    lid: torch.zeros((w, hv, dv, dk), dtype=torch.float32, device=self.device)
                    for lid, hv, dv, dk, _, _, _ in self._gdn_layer_specs
                }
                gdn_conv_states = {
                    lid: torch.zeros((w, ck, cdim), dtype=cdtype, device=self.device)
                    for lid, _, _, _, cdim, ck, cdtype in self._gdn_layer_specs
                }
            plan = _SharedCacheStepPlan(
                out_cache_loc=torch.full((w,), dummy_slot, dtype=torch.long, device=self.device),
                key_rope_pos=torch.zeros((w,), dtype=torch.int32, device=self.device),
                sub_q_row=torch.arange(w, dtype=torch.long, device=self.device).repeat_interleave(m),
                sub_q_rope_pos=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                sub_pad_slot=torch.arange(n_sub, dtype=torch.long, device=self.device),
                slots=torch.full((max_slots,), dummy_slot, dtype=torch.int32, device=self.device),
                slot_offsets=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                slot_lens=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                num_q_tokens=w,
                max_segments=m,
                last_indices=torch.arange(w, dtype=torch.long, device=self.device),
                # Sentinel tensors enable the zero-allocation merge fast path in graph mode
                static_out_pad=torch.empty((0,), device=self.device),
                static_lse_pad=torch.empty((0,), dtype=torch.float32, device=self.device),
                static_gdn_states=gdn_states,
                static_gdn_conv_states=gdn_conv_states,
                static_gdn_conv_ch_last=True,
            )
            has_ple = bool(getattr(self.model.model, "has_ple", False))
            ple_stub_backend: Any = None
            ple_ctx_cm: Any = contextlib.nullcontext()
            if has_ple:
                from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
                from sglang.srt.model_executor.forward_batch_info import ForwardBatch
                from sglang.srt.model_executor.forward_mode import ForwardMode
                from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

                static_working = torch.arange(1, w + 1, dtype=torch.int32, device=self.device)
                ple_stub_backend = types.SimpleNamespace(
                    token_to_kv_pool=self.kv_pool,
                    req_to_token_pool=self.req_to_token_pool,
                    forward_state_slots=lambda seq_count, _=None, _w=static_working: types.SimpleNamespace(
                        working=_w[:seq_count]
                    ),
                )
                router = self.kv_pool.layer_router
                ngram_pool = router.part_view(NGRAM_PART)
                conv_pool = router.part_view(SHORT_CONV_PART)
                reset_idx = torch.arange(1, w + 1, dtype=torch.long, device=self.device)
                if ngram_pool.enabled:
                    ngram_pool.reset_slots(reset_idx)
                if conv_pool.enabled:
                    conv_pool.reset_slots(reset_idx)
                fb = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=w,
                    input_ids=input_ids,
                    req_pool_indices=torch.arange(1, w + 1, dtype=torch.int64, device=self.device),
                    seq_lens=torch.ones((w,), dtype=torch.int64, device=self.device),
                    out_cache_loc=torch.ones((w,), dtype=torch.long, device=self.device),
                    seq_lens_sum=w,
                    global_num_tokens_cpu=[w],
                    global_num_tokens_for_logprob_cpu=[w],
                    is_extend_in_batch=False,
                    seq_lens_cpu=torch.ones((w,), dtype=torch.int64),
                    positions=positions,
                    num_token_non_padded=torch.tensor([w], dtype=torch.int32, device=self.device),
                )
                ple_ctx_cm = forward_context(ForwardContext(attn_backend=ple_stub_backend), forward_batch=fb)
            else:
                fb = self._make_forward_batch(input_ids, positions, plan.out_cache_loc, w)

            # Warmup run in eager mode
            with torch.inference_mode(), self._hook_qwen3_moe_attention(plan), ple_ctx_cm:
                hs = self.model.model(input_ids=input_ids, positions=positions, forward_batch=fb)
                logits_out = self._compute_logits(hs[plan.last_indices])
            sync()

            if has_ple:
                from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

                ple_ctx_cm = forward_context(ForwardContext(attn_backend=ple_stub_backend), forward_batch=fb)
            else:
                ple_ctx_cm = contextlib.nullcontext()

            g = graph_cls()
            with torch.inference_mode(), self._hook_qwen3_moe_attention(plan), ple_ctx_cm, graph_ctx(g):
                hs = self.model.model(input_ids=input_ids, positions=positions, forward_batch=fb)
                captured_logits = self._compute_logits(hs[plan.last_indices])
            sync()

            self._decode_graphs[(w, m, max_slots)] = _DecodeGraphBucket(
                num_workers=w,
                max_segments=m,
                max_slots=max_slots,
                graph=g,
                input_ids=input_ids,
                positions=positions,
                plan=plan,
                logits_out=captured_logits,
                dummy_slot=dummy_slot,
                host_input_ids=torch.zeros((w,), dtype=torch.int64),
                host_out_cache_loc=torch.full((w,), dummy_slot, dtype=torch.long),
                host_key_rope_pos=torch.zeros((w,), dtype=torch.int32),
                host_sub_q_rope_pos=torch.zeros((n_sub,), dtype=torch.int32),
                host_slot_offsets=torch.zeros((n_sub,), dtype=torch.int32),
                host_slot_lens=torch.zeros((n_sub,), dtype=torch.int32),
                gdn_states=gdn_states,
                gdn_conv_states=gdn_conv_states,
                gdn_worker_sigs=[None] * w if (gdn_states is not None or has_ple) else None,
                ple_stub_backend=ple_stub_backend,
                forward_batch=fb,
            )

    def enable_auto_decode_graphs(
        self,
        enabled: bool = True,
        *,
        max_workers: int = 8,
        max_segments: int = 4,
        slot_buckets: Sequence[int] = (256, 1024, 4096),
    ) -> None:
        """Enable/disable lazy auto-capture of decode graph buckets on first miss."""
        self._auto_decode_graphs = bool(enabled)
        self._auto_max_workers = int(max_workers)
        self._auto_max_segments = int(max_segments)
        self._auto_slot_buckets = tuple(sorted(int(s) for s in slot_buckets))

    def _round_up_slot_bucket(self, total_slots: int) -> Optional[int]:
        for s in self._auto_slot_buckets:
            if s >= total_slots:
                return s
        return None

    def _ensure_graph_safe_ple_short_conv(self) -> None:
        if self._ple_short_conv_patched or self.device.type != "npu":
            return
        if not bool(getattr(self.model.model, "has_ple", False)):
            return
        try:
            from sglang.srt.models import qwen4_exp as _q4
        except Exception:
            return

        def _graph_safe_short_conv1d(
            conv_input: torch.Tensor, weight: torch.Tensor, dilation: int
        ) -> torch.Tensor:
            _, channels, in_width = conv_input.shape
            k_sz = int(weight.shape[-1])
            width = in_width - (k_sz - 1) * dilation
            orig_dtype = conv_input.dtype
            xf = conv_input.to(torch.float32)
            w = weight.view(1, channels, k_sz).to(torch.float32)
            out = xf[:, :, :width] * w[:, :, 0:1]
            for j in range(1, k_sz):
                off = j * dilation
                out = out + xf[:, :, off : off + width] * w[:, :, j : j + 1]
            return out.to(orig_dtype)

        _q4._short_conv1d = _graph_safe_short_conv1d
        self._ple_short_conv_patched = True

    def capture_standalone_prefill_graphs(self, seq_lens: Sequence[int]) -> None:
        """Capture NPU/CUDA graphs for standalone root prefills (no prefix blocks).

        Reuses a shared graph memory pool across buckets and keeps ``forward_batch``
        alive on each bucket to avoid dangling references during replay.
        """
        is_npu = self.device.type == "npu"
        graph_cls = torch.npu.NPUGraph if is_npu else torch.cuda.CUDAGraph
        graph_ctx = torch.npu.graph if is_npu else torch.cuda.graph
        sync = torch.npu.synchronize if is_npu else torch.cuda.synchronize
        if is_npu and self._prefill_graph_pool is None:
            self._prefill_graph_pool = torch.npu.graph_pool_handle()
        elif not is_npu and self._prefill_graph_pool is None:
            self._prefill_graph_pool = torch.cuda.graph_pool_handle()

        self._ensure_graph_safe_ple_short_conv()
        has_ple = bool(getattr(self.model.model, "has_ple", False))

        for raw_s in seq_lens:
            s_len = int(raw_s)
            if s_len <= 0 or s_len in self._standalone_prefill_graphs:
                continue
            cap_blk = self.create_block()
            pages = self._alloc_pages(cap_blk.pages_needed(s_len))
            dummy_ids = [0] * s_len
            slots = cap_blk.append_with_pages(pages, dummy_ids)
            try:
                input_ids = torch.zeros((s_len,), dtype=torch.int64, device=self.device)
                positions = torch.zeros((s_len,), dtype=torch.int64, device=self.device)
                out_loc = torch.tensor(slots, dtype=torch.long, device=self.device)
                req_slots = torch.tensor(slots, dtype=torch.int32, device=self.device)
                arange_s = torch.arange(s_len, dtype=torch.int32, device=self.device)
                plan = _SharedCacheStepPlan(
                    out_cache_loc=out_loc,
                    key_rope_pos=arange_s,
                    sub_q_row=torch.empty((0,), dtype=torch.long, device=self.device),
                    sub_q_rope_pos=torch.empty((0,), dtype=torch.int32, device=self.device),
                    sub_pad_slot=torch.empty((0,), dtype=torch.long, device=self.device),
                    slots=torch.empty((0,), dtype=torch.int32, device=self.device),
                    slot_offsets=torch.empty((0,), dtype=torch.int32, device=self.device),
                    slot_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
                    num_q_tokens=s_len,
                    max_segments=1,
                    last_indices=torch.tensor([s_len - 1], dtype=torch.long, device=self.device),
                    use_causal_self=True,
                    self_req_slots=req_slots,
                    self_req_slot_offsets=torch.zeros((1,), dtype=torch.int32, device=self.device),
                    self_q_req_id=torch.zeros((s_len,), dtype=torch.int32, device=self.device),
                    self_q_causal_len=arange_s + 1,
                    self_q_rope_pos=arange_s,
                    self_pad_slot=arange_s.to(torch.long),
                    gdn_requests=((0, s_len, (), cap_blk),),
                    npu_prefill_self_ranges=((0, s_len, 0, s_len, 0),),
                )
                fb = self._make_forward_batch(
                    input_ids, positions, plan.out_cache_loc, s_len, plan=plan
                )
                # Warmup before capture
                for _ in range(2):
                    cap_blk.linear_affine.clear()
                    cap_blk.linear_conv_state.clear()
                    with (
                        torch.inference_mode(),
                        self._hook_qwen3_moe_attention(plan),
                        self._ple_forward_context(plan, fb),
                    ):
                        hs = self.model.model(
                            input_ids=input_ids, positions=positions, forward_batch=fb
                        )
                        _ = hs[plan.last_indices]
                sync()

                g = graph_cls()
                cap_blk.linear_affine.clear()
                cap_blk.linear_conv_state.clear()
                with (
                    torch.inference_mode(),
                    self._hook_qwen3_moe_attention(plan),
                    self._ple_forward_context(plan, fb),
                ):
                    with graph_ctx(g, pool=self._prefill_graph_pool):
                        hs = self.model.model(
                            input_ids=input_ids, positions=positions, forward_batch=fb
                        )
                        last_h = hs[plan.last_indices]
                sync()
                gdn_affine_out = {
                    lid: (a_t, b_t) for lid, (a_t, b_t) in cap_blk.linear_affine.items()
                }
                gdn_conv_out = {
                    lid: c_t for lid, c_t in cap_blk.linear_conv_state.items()
                }
                self._standalone_prefill_graphs[s_len] = _StandalonePrefillGraphBucket(
                    seq_len=s_len,
                    graph=g,
                    input_ids=input_ids,
                    positions=positions,
                    plan=plan,
                    forward_batch=fb,
                    last_hidden_out=last_h,
                    gdn_affine_out=gdn_affine_out,
                    gdn_conv_out=gdn_conv_out,
                    has_ple=has_ple,
                )
            finally:
                # Release scratch KV pages; every replay copies caller's live slots first.
                self.free_block(cap_blk)

    def _replay_standalone_prefill_graph(
        self,
        req: _PrefillRequest,
        new_slots: List[int],
        bucket: _StandalonePrefillGraphBucket,
    ) -> Optional[torch.Tensor]:
        bucket.input_ids.copy_(req.input_ids.to(device=self.device, dtype=torch.int64))
        slots_i64 = torch.tensor(new_slots, dtype=torch.long, device=self.device)
        bucket.plan.out_cache_loc.copy_(slots_i64)
        bucket.plan.self_req_slots.copy_(slots_i64.to(torch.int32))

        ngram_pool = None
        conv_pool = None
        if bucket.has_ple and self.device.type != "cpu":
            from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

            router = self.kv_pool.layer_router
            ngram_pool = router.part_view(NGRAM_PART)
            conv_pool = router.part_view(SHORT_CONV_PART)
            slot1 = self._ple_slot_idx_cache.get(1)
            if slot1 is None:
                slot1 = torch.tensor([1], dtype=torch.long, device=self.device)
                self._ple_slot_idx_cache[1] = slot1
            if ngram_pool.enabled:
                ngram_pool.reset_slots(slot1)
            if conv_pool.enabled:
                conv_pool.reset_slots(slot1)

        with torch.inference_mode():
            bucket.graph.replay()
            if req.return_logits:
                logits = self._compute_logits(bucket.last_hidden_out)
            else:
                logits = None

        for lid, (a_t, b_t) in bucket.gdn_affine_out.items():
            req.write_to.linear_affine[lid] = (a_t.clone(), b_t.clone())
        for lid, c_t in bucket.gdn_conv_out.items():
            req.write_to.linear_conv_state[lid] = c_t.clone()
        if ngram_pool is not None and ngram_pool.enabled:
            req.write_to.ple_ngram_state = ngram_pool.context[1].clone()
        if conv_pool is not None and conv_pool.enabled:
            req.write_to.ple_short_conv_state = conv_pool.conv_state[:, 1].clone()
        return logits

    def capture_prefill_graphs(
        self, buckets: Sequence[Tuple[int, int, int, int]]
    ) -> None:
        """Capture static prefill graphs for ``(num_q_tokens, num_reqs, max_ctx_segments, max_slots)``."""
        is_npu = self.device.type == "npu"
        graph_cls = torch.npu.NPUGraph if is_npu else torch.cuda.CUDAGraph
        graph_ctx = torch.npu.graph if is_npu else torch.cuda.graph
        sync = torch.npu.synchronize if is_npu else torch.cuda.synchronize

        for key in buckets:
            n_q, n_r, m_ctx, max_slots = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
            if (n_q, n_r, m_ctx, max_slots) in self._prefill_graphs:
                continue
            dummy_slot = 0
            input_ids = torch.zeros((n_q,), dtype=torch.int64, device=self.device)
            positions = torch.zeros((n_q,), dtype=torch.int64, device=self.device)
            n_ctx_sub = n_q * m_ctx
            plan = _SharedCacheStepPlan(
                out_cache_loc=torch.full((n_q,), dummy_slot, dtype=torch.long, device=self.device),
                key_rope_pos=torch.zeros((n_q,), dtype=torch.int32, device=self.device),
                sub_q_row=torch.arange(n_q, dtype=torch.long, device=self.device).repeat_interleave(m_ctx)
                if m_ctx > 0
                else torch.empty((0,), dtype=torch.long, device=self.device),
                sub_q_rope_pos=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                sub_pad_slot=torch.arange(n_ctx_sub, dtype=torch.long, device=self.device),
                slots=torch.full((max_slots,), dummy_slot, dtype=torch.int32, device=self.device),
                slot_offsets=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                slot_lens=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                num_q_tokens=n_q,
                max_segments=1 + m_ctx,
                last_indices=torch.arange(n_r, dtype=torch.long, device=self.device),
                use_causal_self=True,
                self_req_slots=torch.full((max_slots,), dummy_slot, dtype=torch.int32, device=self.device),
                self_req_slot_offsets=torch.zeros((n_r,), dtype=torch.int32, device=self.device),
                self_q_req_id=torch.zeros((n_q,), dtype=torch.int32, device=self.device),
                self_q_causal_len=torch.ones((n_q,), dtype=torch.int32, device=self.device),
                self_q_rope_pos=torch.zeros((n_q,), dtype=torch.int32, device=self.device),
                self_pad_slot=torch.arange(n_q, dtype=torch.long, device=self.device) * (1 + m_ctx) + m_ctx,
            )
            fb = self._make_forward_batch(input_ids, positions, plan.out_cache_loc, n_q)
            with torch.inference_mode(), self._hook_qwen3_moe_attention(plan):
                hs = self.model.model(input_ids=input_ids, positions=positions, forward_batch=fb)
                _ = self._compute_logits(hs[plan.last_indices])
            sync()
            g = graph_cls()
            with torch.inference_mode(), self._hook_qwen3_moe_attention(plan), graph_ctx(g):
                hs = self.model.model(input_ids=input_ids, positions=positions, forward_batch=fb)
                captured_logits = self._compute_logits(hs[plan.last_indices])
            sync()
            self._prefill_graphs[(n_q, n_r, m_ctx, max_slots)] = _PrefillGraphBucket(
                num_q_tokens=n_q,
                num_reqs=n_r,
                max_ctx_segments=m_ctx,
                max_slots=max_slots,
                graph=g,
                input_ids=input_ids,
                positions=positions,
                plan=plan,
                logits_out=captured_logits,
                dummy_slot=dummy_slot,
                forward_batch=fb,
            )

    def _find_decode_graph(
        self, n_w: int, max_seg: int, total_slots: int
    ) -> Optional[_DecodeGraphBucket]:
        candidates = [
            (key, bucket)
            for key, bucket in self._decode_graphs.items()
            if key[0] == n_w and key[1] >= max_seg and key[2] >= total_slots
        ]
        if candidates:
            candidates.sort(key=lambda kv: (kv[0][1], kv[0][2]))
            return candidates[0][1]
        if (
            self._auto_decode_graphs
            and n_w <= self._auto_max_workers
            and max_seg <= self._auto_max_segments
        ):
            slot_bucket = self._round_up_slot_bucket(total_slots)
            if slot_bucket is not None:
                key = (n_w, max_seg, slot_bucket)
                if key not in self._failed_decode_graph_keys:
                    try:
                        self.capture_decode_graphs([key])
                        return self._decode_graphs.get(key)
                    except Exception:
                        self._failed_decode_graph_keys.add(key)
        return None

    # ------------------------------------------------------------------
    # Prefill batch (O(S) causal self Triton kernel)
    # ------------------------------------------------------------------

    def _run_prefill_batch(self) -> None:
        raw_reqs = self._take_prefill_group()
        # Chunked prefill / wave splitting when max_prefill_tokens is configured
        reqs: List[_PrefillRequest] = []
        if self.max_prefill_tokens is not None and self.max_prefill_tokens > 0:
            limit = int(self.max_prefill_tokens)
            for req in raw_reqs:
                n = int(req.input_ids.numel())
                if n <= limit:
                    reqs.append(req)
                else:
                    # Run leading chunks synchronously before queuing the tail
                    offset = 0
                    while offset + limit < n:
                        chunk_ids = req.input_ids[offset : offset + limit]
                        chunk_embeds = (
                            req.input_embeds[offset : offset + limit]
                            if req.input_embeds is not None
                            else None
                        )
                        chunk_fut = self.future_factory()
                        self._execute_prefill_reqs(
                            [
                                _PrefillRequest(
                                    input_ids=chunk_ids,
                                    context=req.context,
                                    write_to=req.write_to,
                                    return_logits=False,
                                    future=chunk_fut,
                                    input_embeds=chunk_embeds,
                                )
                            ]
                        )
                        offset += limit
                    tail_embeds = (
                        req.input_embeds[offset:]
                        if req.input_embeds is not None
                        else None
                    )
                    reqs.append(
                        _PrefillRequest(
                            input_ids=req.input_ids[offset:],
                            context=req.context,
                            write_to=req.write_to,
                            return_logits=req.return_logits,
                            future=req.future,
                            pixel_values=req.pixel_values,
                            image_grid_thw=req.image_grid_thw,
                            mm_token_type_ids=req.mm_token_type_ids,
                            mrope_rel=req.mrope_rel,
                            input_embeds=tail_embeds,
                        )
                    )
        else:
            reqs = raw_reqs
        if reqs:
            self._execute_prefill_reqs(reqs)

    def _execute_prefill_reqs(self, reqs: List[_PrefillRequest]) -> None:
        # Fast path: single standalone root prefill matching a captured graph bucket.
        if len(reqs) == 1 and self._standalone_prefill_graphs:
            req0 = reqs[0]
            s_len0 = int(req0.input_ids.numel())
            bucket = self._standalone_prefill_graphs.get(s_len0)
            ctx0 = [b for b in req0.context.non_empty_blocks() if b is not req0.write_to]
            if (
                bucket is not None
                and not ctx0
                and req0.write_to.num_tokens == 0
                and req0.input_embeds is None
                and req0.pixel_values is None
            ):
                old_t, old_p = req0.write_to.num_tokens, req0.write_to.num_pages
                new_pages = self._alloc_pages(req0.write_to.pages_needed(s_len0))
                new_slots = req0.write_to.append_with_pages(
                    new_pages, req0.input_ids.tolist()
                )
                try:
                    logits = self._replay_standalone_prefill_graph(req0, new_slots, bucket)
                except Exception as exc:
                    self._free_pages(req0.write_to.truncate_to(old_t, old_p))
                    if not req0.future.done():
                        req0.future.set_exception(exc)
                    raise
                req0.future.set_result(
                    logits[0].clone() if (req0.return_logits and logits is not None) else None
                )
                return

        snapshots: List[Tuple[SharedCacheBlock, int, int, Optional[int]]] = []
        try:
            all_input_ids: List[torch.Tensor] = []
            all_embeds: List[torch.Tensor] = []
            has_embeds = any(r.input_embeds is not None for r in reqs)
            out_cache_loc: List[int] = []
            key_rope_parts: List[torch.Tensor] = []
            key_pos_3d_t: Optional[torch.Tensor] = None
            self_q_pos_3d_t: Optional[torch.Tensor] = None
            ctx_q_pos_3d_parts: List[torch.Tensor] = []

            # Context (non-causal) sub-rows (vectorized on device)
            ctx_q_row_parts: List[torch.Tensor] = []
            ctx_q_rope_parts: List[torch.Tensor] = []
            ctx_pad_parts: List[torch.Tensor] = []
            ctx_slots_parts: List[torch.Tensor] = []
            ctx_slot_off_parts: List[torch.Tensor] = []
            ctx_slot_len_parts: List[torch.Tensor] = []
            ctx_slot_cursor = 0

            # Self (causal) O(S) metadata (vectorized on device)
            self_req_slots: List[int] = []
            self_req_slot_offsets: List[int] = []
            self_q_req_id_parts: List[torch.Tensor] = []
            self_q_causal_len_parts: List[torch.Tensor] = []
            self_q_rope_parts: List[torch.Tensor] = []
            self_pad_parts: List[torch.Tensor] = []
            npu_prefill_self_ranges: List[Tuple[int, int, int, int, int]] = []

            last_indices: List[int] = []
            gdn_requests: List[
                Tuple[int, int, Tuple[SharedCacheBlock, ...], SharedCacheBlock]
            ] = []
            filtered_ctxs = [
                [b for b in req.context.non_empty_blocks() if b is not req.write_to]
                for req in reqs
            ]
            max_segments = max(1 + len(c) for c in filtered_ctxs)
            row_offset = 0

            for r_idx, req in enumerate(reqs):
                s_len = int(req.input_ids.numel())
                old_tokens = req.write_to.num_tokens
                old_pages = req.write_to.num_pages
                old_mrope_span = req.write_to.mrope_span
                old_mrope_override = req.write_to.mrope_span_override
                new_pages = self._alloc_pages(req.write_to.pages_needed(s_len))
                new_slots = req.write_to.append_with_pages(new_pages, req.input_ids.tolist())
                snapshots.append((req.write_to, old_tokens, old_pages, old_mrope_override))

                all_input_ids.append(req.input_ids)
                if has_embeds:
                    if req.input_embeds is None:
                        raise ValueError("Cannot mix requests with and without input_embeds in one prefill batch")
                    all_embeds.append(req.input_embeds)
                out_cache_loc.extend(new_slots)

                local_arange = torch.arange(s_len, dtype=torch.int32, device=self.device)
                causal_s = local_arange + old_tokens if old_tokens > 0 else local_arange
                use_img_mrope = (
                    len(reqs) == 1
                    and req.pixel_values is not None
                    and req.image_grid_thw is not None
                    and self.mrope_section is not None
                )
                if use_img_mrope:
                    pos_3d_s, mrope_delta = self._build_image_mrope_positions(
                        req.input_ids,
                        req.image_grid_thw,  # type: ignore[arg-type]
                        base_pos=old_mrope_span,
                    )
                    req.write_to.mrope_span_override = old_mrope_span + mrope_delta
                    key_pos_3d_t = pos_3d_s
                    self_q_pos_3d_t = pos_3d_s
                    rope_s = pos_3d_s[0]
                else:
                    rope_s = local_arange + old_mrope_span if old_mrope_span > 0 else local_arange
                key_rope_parts.append(rope_s)

                # Self causal segment metadata: stored ONCE per request (O(S))
                sl_start = len(self_req_slots)
                self_req_slot_offsets.append(sl_start)
                self_req_slots.extend(req.write_to.slots)
                npu_prefill_self_ranges.append(
                    (row_offset, row_offset + s_len, sl_start, len(self_req_slots), old_tokens)
                )

                ctx_blocks = filtered_ctxs[r_idx]
                ctx_mrope_total = sum(b.mrope_span for b in ctx_blocks)
                gdn_requests.append(
                    (row_offset, row_offset + s_len, tuple(ctx_blocks), req.write_to)
                )

                q_rows = local_arange.to(torch.long) + row_offset
                n_ctx = len(ctx_blocks)
                if n_ctx > 0:
                    seg_mrope_start = 0
                    for seg_idx, cb in enumerate(ctx_blocks):
                        cb_len = cb.num_tokens
                        cb_mrope_len = cb.mrope_span
                        cb_slots_t = torch.tensor(cb.slots, dtype=torch.int32, device=self.device)
                        shift = ctx_mrope_total - seg_mrope_start
                        ctx_q_row_parts.append(q_rows)
                        ctx_q_rope_parts.append(rope_s + shift)
                        if key_pos_3d_t is not None:
                            ctx_q_pos_3d_parts.append(key_pos_3d_t + shift)
                        ctx_pad_parts.append(q_rows * max_segments + seg_idx)
                        ctx_slots_parts.append(cb_slots_t.repeat(s_len))
                        ctx_slot_off_parts.append(
                            local_arange * cb_len + ctx_slot_cursor
                        )
                        ctx_slot_len_parts.append(
                            torch.full((s_len,), cb_len, dtype=torch.int32, device=self.device)
                        )
                        ctx_slot_cursor += cb_len * s_len
                        seg_mrope_start += cb_mrope_len

                self_q_req_id_parts.append(
                    torch.full((s_len,), r_idx, dtype=torch.int32, device=self.device)
                )
                self_q_causal_len_parts.append(causal_s + 1)
                self_q_rope_parts.append(rope_s)
                self_pad_parts.append(q_rows * max_segments + n_ctx)

                last_indices.append(row_offset + s_len - 1)
                row_offset += s_len

            out_cache_loc_t = torch.tensor(out_cache_loc, dtype=torch.long, device=self.device)
            if len(reqs) == 1 and reqs[0].write_to.num_tokens == int(reqs[0].input_ids.numel()):
                self_req_slots_t = out_cache_loc_t.to(torch.int32)
            else:
                self_req_slots_t = torch.tensor(self_req_slots, dtype=torch.int32, device=self.device)

            empty_i64 = torch.empty((0,), dtype=torch.long, device=self.device)
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
            sub_q_pos_3d_t = (
                torch.cat(ctx_q_pos_3d_parts, dim=1) if ctx_q_pos_3d_parts else None
            )
            plan = _SharedCacheStepPlan(
                out_cache_loc=out_cache_loc_t,
                key_rope_pos=key_rope_parts[0] if len(key_rope_parts) == 1 else torch.cat(key_rope_parts, dim=0),
                sub_q_row=torch.cat(ctx_q_row_parts, dim=0) if ctx_q_row_parts else empty_i64,
                sub_q_rope_pos=torch.cat(ctx_q_rope_parts, dim=0) if ctx_q_rope_parts else empty_i32,
                sub_pad_slot=torch.cat(ctx_pad_parts, dim=0) if ctx_pad_parts else empty_i64,
                slots=torch.cat(ctx_slots_parts, dim=0) if ctx_slots_parts else empty_i32,
                slot_offsets=torch.cat(ctx_slot_off_parts, dim=0) if ctx_slot_off_parts else empty_i32,
                slot_lens=torch.cat(ctx_slot_len_parts, dim=0) if ctx_slot_len_parts else empty_i32,
                num_q_tokens=row_offset,
                max_segments=max_segments,
                last_indices=torch.tensor(last_indices, dtype=torch.long, device=self.device),
                use_causal_self=True,
                self_req_slots=self_req_slots_t,
                self_req_slot_offsets=torch.tensor(
                    self_req_slot_offsets, dtype=torch.int32, device=self.device
                ),
                self_q_req_id=self_q_req_id_parts[0] if len(self_q_req_id_parts) == 1 else torch.cat(self_q_req_id_parts, dim=0),
                self_q_causal_len=self_q_causal_len_parts[0] if len(self_q_causal_len_parts) == 1 else torch.cat(self_q_causal_len_parts, dim=0),
                self_q_rope_pos=self_q_rope_parts[0] if len(self_q_rope_parts) == 1 else torch.cat(self_q_rope_parts, dim=0),
                self_pad_slot=self_pad_parts[0] if len(self_pad_parts) == 1 else torch.cat(self_pad_parts, dim=0),
                gdn_requests=tuple(gdn_requests),
                npu_prefill_self_ranges=tuple(npu_prefill_self_ranges),
                key_pos_3d=key_pos_3d_t,
                self_q_pos_3d=self_q_pos_3d_t,
                sub_q_pos_3d=sub_q_pos_3d_t,
            )
            flat_ids = all_input_ids[0] if len(all_input_ids) == 1 else torch.cat(all_input_ids, dim=0)
            flat_embeds = (
                (all_embeds[0] if len(all_embeds) == 1 else torch.cat(all_embeds, dim=0))
                if has_embeds
                else None
            )
            need_logits = any(req.return_logits for req in reqs)
            pv_single = reqs[0].pixel_values if len(reqs) == 1 else None
            grid_single = reqs[0].image_grid_thw if len(reqs) == 1 else None
            logits = self._run_model_forward(
                flat_ids,
                plan,
                input_embeds=flat_embeds,
                pixel_values=pv_single,
                image_grid_thw=grid_single,
                return_logits=need_logits,
            )
        except Exception as exc:
            for blk, old_t, old_p, old_mrope_ov in snapshots:
                self._free_pages(blk.truncate_to(old_t, old_p))
                blk.mrope_span_override = old_mrope_ov
            for req in reqs:
                if not req.future.done():
                    req.future.set_exception(exc)
            raise

        for i, req in enumerate(reqs):
            req.future.set_result(
                logits[i].clone() if (req.return_logits and logits is not None) else None
            )

    # ------------------------------------------------------------------
    # Decode batch (multi-agent, same-step visibility, optional graph replay)
    # ------------------------------------------------------------------

    def _run_decode_batch(self) -> None:
        reqs: List[_DecodeRequest] = []
        seen_outputs: set[int] = set()
        while self._decode_queue:
            req = self._decode_queue.popleft()
            oid = id(req.context.output_block)
            if oid in seen_outputs:
                req.future.set_exception(
                    ValueError("two decode requests write the same block in one step")
                )
                continue
            seen_outputs.add(oid)
            reqs.append(req)
        if not reqs:
            return

        snapshots: List[Tuple[SharedCacheBlock, int, int]] = []
        try:
            input_ids_list: List[int] = []
            out_cache_loc: List[int] = []
            key_rope_pos: List[int] = []

            for req in reqs:
                out_blk = req.context.output_block
                old_t = out_blk.num_tokens
                old_p = out_blk.num_pages
                old_mrope = out_blk.mrope_span
                new_pages = self._alloc_pages(out_blk.pages_needed(1))
                new_slots = out_blk.append_with_pages(new_pages, [req.input_id])
                snapshots.append((out_blk, old_t, old_p))
                input_ids_list.append(req.input_id)
                out_cache_loc.append(new_slots[0])
                key_rope_pos.append(old_mrope)

            sub_q_row: List[int] = []
            sub_q_rope_pos: List[int] = []
            sub_pad_slot: List[int] = []
            all_slots: List[int] = []
            slot_offsets: List[int] = []
            slot_lens: List[int] = []

            seg_counts = []
            for req in reqs:
                blocks = req.context.cache_view.non_empty_blocks()
                out_in_view = any(b is req.context.output_block for b in blocks)
                seg_counts.append(len(blocks) + (0 if out_in_view else 1))
            max_segments = max(seg_counts)

            for w, req in enumerate(reqs):
                blocks = req.context.cache_view.non_empty_blocks()
                out_blk = req.context.output_block
                out_in_view = any(b is out_blk for b in blocks)
                total_len = sum(b.mrope_span for b in blocks) + (0 if out_in_view else 1)
                q_pos = total_len - 1

                seg_start = 0
                seg_idx = 0
                for b in blocks:
                    sub_q_row.append(w)
                    sub_q_rope_pos.append(q_pos - seg_start)
                    sub_pad_slot.append(w * max_segments + seg_idx)
                    slot_offsets.append(len(all_slots))
                    slot_lens.append(b.num_tokens)
                    all_slots.extend(b.slots)
                    seg_start += b.mrope_span
                    seg_idx += 1

                if not out_in_view:
                    sub_q_row.append(w)
                    sub_q_rope_pos.append(0)
                    sub_pad_slot.append(w * max_segments + seg_idx)
                    slot_offsets.append(len(all_slots))
                    slot_lens.append(1)
                    all_slots.append(out_blk.slots[-1])

            gdn_requests = tuple(
                (i, i + 1, tuple(req.context.cache_view.non_empty_blocks()), req.context.output_block)
                for i, req in enumerate(reqs)
            )
            n_w = len(reqs)
            bucket = self._find_decode_graph(n_w, max_segments, len(all_slots))
            if bucket is not None:
                # Seed GDN & PLE states ONLY on worker context change; steady-state decode is zero-copy!
                if bucket.gdn_worker_sigs is not None:
                    has_ple = bucket.ple_stub_backend is not None
                    if has_ple:
                        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

                        router = self.kv_pool.layer_router
                        ngram_pool = router.part_view(NGRAM_PART)
                        conv_pool = router.part_view(SHORT_CONV_PART)
                    for w_i, (_, _, ctx_blocks, out_blk) in enumerate(gdn_requests):
                        # Note: out_blk.num_tokens was already incremented by 1 before replay.
                        # Use monotonic block_id (never id()) so freed/reallocated blocks
                        # cannot collide on CPython addresses.
                        expected_sig = (
                            tuple(b.block_id for b in ctx_blocks),
                            out_blk.block_id,
                            out_blk.num_tokens - 1,
                        )
                        if bucket.gdn_worker_sigs[w_i] != expected_sig:
                            write_in_ctx = any(b is out_blk for b in ctx_blocks)
                            if bucket.gdn_states is not None and bucket.gdn_conv_states is not None:
                                for lid, hv, dv, dk, cdim, ck, cdtype in self._gdn_layer_specs:
                                    chain = [
                                        (
                                            b.linear_affine[lid][0].to(self.device),
                                            b.linear_affine[lid][1].to(self.device),
                                        )
                                        for b in ctx_blocks
                                        if lid in b.linear_affine
                                    ]
                                    if not write_in_ctx and lid in out_blk.linear_affine:
                                        wa, wb = out_blk.linear_affine[lid]
                                        chain.append((wa.to(self.device), wb.to(self.device)))
                                    if chain:
                                        bucket.gdn_states[lid][w_i].copy_(
                                            fold_gdn_affine_chain(chain).squeeze(0)
                                        )
                                    else:
                                        bucket.gdn_states[lid][w_i].zero_()
                                    c_src = None
                                    if out_blk.linear_conv_state.get(lid) is not None and (
                                        write_in_ctx or out_blk.num_tokens > 1
                                    ):
                                        c_src = out_blk.linear_conv_state[lid]
                                    else:
                                        for b in reversed(ctx_blocks):
                                            cv = b.linear_conv_state.get(lid)
                                            if cv is not None:
                                                c_src = cv
                                                break
                                    if c_src is not None:
                                        bucket.gdn_conv_states[lid][w_i].copy_(
                                            c_src.to(device=self.device, dtype=cdtype).t()
                                        )
                                    else:
                                        bucket.gdn_conv_states[lid][w_i].zero_()
                            if has_ple:
                                slot_idx = torch.tensor([w_i + 1], dtype=torch.long, device=self.device)
                                if ngram_pool.enabled:
                                    src_ng = None
                                    if out_blk.ple_ngram_state is not None and (
                                        write_in_ctx or out_blk.num_tokens > 1
                                    ):
                                        src_ng = out_blk.ple_ngram_state
                                    else:
                                        for b in reversed(ctx_blocks):
                                            if b.ple_ngram_state is not None:
                                                src_ng = b.ple_ngram_state
                                                break
                                    if src_ng is not None:
                                        ngram_pool.set_context(slot_idx, src_ng.unsqueeze(0))
                                    else:
                                        ngram_pool.reset_slots(slot_idx)
                                if conv_pool.enabled:
                                    src_cv = None
                                    if out_blk.ple_short_conv_state is not None and (
                                        write_in_ctx or out_blk.num_tokens > 1
                                    ):
                                        src_cv = out_blk.ple_short_conv_state
                                    else:
                                        for b in reversed(ctx_blocks):
                                            if b.ple_short_conv_state is not None:
                                                src_cv = b.ple_short_conv_state
                                                break
                                    if src_cv is not None:
                                        conv_pool.conv_state[:, w_i + 1].copy_(
                                            src_cv.to(
                                                device=conv_pool.conv_state.device,
                                                dtype=conv_pool.conv_state.dtype,
                                            )
                                        )
                                    else:
                                        conv_pool.reset_slots(slot_idx)
                        bucket.gdn_worker_sigs[w_i] = (
                            tuple(b.block_id for b in ctx_blocks),
                            out_blk.block_id,
                            out_blk.num_tokens,
                        )

                # Vectorized host staging -> bulk H2D copy (zero scalar NPU writes!)
                m = bucket.max_segments
                h_ids_t = bucket.host_input_ids
                h_loc_t = bucket.host_out_cache_loc
                h_kpos_t = bucket.host_key_rope_pos
                h_qpos_t = bucket.host_sub_q_rope_pos
                h_soff_t = bucket.host_slot_offsets
                h_slen_t = bucket.host_slot_lens
                for i in range(n_w):
                    h_ids_t[i] = input_ids_list[i]
                    h_loc_t[i] = out_cache_loc[i]
                    h_kpos_t[i] = key_rope_pos[i]

                if n_w * m > 0:
                    h_qpos_t.zero_()
                    h_soff_t.zero_()
                    h_slen_t.zero_()
                for qpos, soff, slen, pslot in zip(
                    sub_q_rope_pos, slot_offsets, slot_lens, sub_pad_slot
                ):
                    w_i = pslot // max_segments
                    s_i = pslot % max_segments
                    flat = w_i * m + s_i
                    h_qpos_t[flat] = qpos
                    h_soff_t[flat] = soff
                    h_slen_t[flat] = slen

                bucket.input_ids.copy_(h_ids_t, non_blocking=False)
                bucket.plan.out_cache_loc.copy_(h_loc_t, non_blocking=False)
                bucket.plan.key_rope_pos.copy_(h_kpos_t, non_blocking=False)
                bucket.plan.sub_q_rope_pos.copy_(h_qpos_t, non_blocking=False)
                bucket.plan.slot_offsets.copy_(h_soff_t, non_blocking=False)
                bucket.plan.slot_lens.copy_(h_slen_t, non_blocking=False)
                n_slots = len(all_slots)
                if n_slots > 0:
                    # Fast path: during steady-state single-worker decode on the same
                    # context blocks (including [prefix_blk, turn_blk]), only the last
                    # physical slot changed since the previous step.
                    ctx_blocks0 = gdn_requests[0][2]
                    out_blk0 = gdn_requests[0][3]
                    prev_sig = (
                        tuple(b.block_id for b in ctx_blocks0),
                        out_blk0.block_id,
                        n_slots - 1,
                    )
                    if (
                        n_w == 1
                        and n_slots >= 2
                        and ctx_blocks0
                        and out_blk0 is ctx_blocks0[-1]
                        and bucket.last_slots_sig == prev_sig
                        and bucket.last_tail_slot == all_slots[-2]
                    ):
                        bucket.plan.slots[n_slots - 1].fill_(all_slots[-1])
                    else:
                        slots_cpu = torch.tensor(all_slots, dtype=torch.int32)
                        bucket.plan.slots[:n_slots].copy_(slots_cpu, non_blocking=False)
                    if n_w == 1 and ctx_blocks0 and out_blk0 is ctx_blocks0[-1]:
                        bucket.last_slots_sig = (
                            tuple(b.block_id for b in ctx_blocks0),
                            out_blk0.block_id,
                            n_slots,
                        )
                        bucket.last_tail_slot = all_slots[-1]
                    else:
                        bucket.last_slots_sig = None
                        bucket.last_tail_slot = None
                else:
                    bucket.last_slots_sig = None
                    bucket.last_tail_slot = None
                bucket.graph.replay()
                logits = bucket.logits_out
            else:
                plan = _SharedCacheStepPlan(
                    out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.long, device=self.device),
                    key_rope_pos=torch.tensor(key_rope_pos, dtype=torch.int32, device=self.device),
                    sub_q_row=torch.tensor(sub_q_row, dtype=torch.long, device=self.device),
                    sub_q_rope_pos=torch.tensor(sub_q_rope_pos, dtype=torch.int32, device=self.device),
                    sub_pad_slot=torch.tensor(sub_pad_slot, dtype=torch.long, device=self.device),
                    slots=torch.tensor(all_slots, dtype=torch.int32, device=self.device),
                    slot_offsets=torch.tensor(slot_offsets, dtype=torch.int32, device=self.device),
                    slot_lens=torch.tensor(slot_lens, dtype=torch.int32, device=self.device),
                    num_q_tokens=n_w,
                    max_segments=max_segments,
                    last_indices=torch.arange(n_w, dtype=torch.long, device=self.device),
                    gdn_requests=gdn_requests,
                )
                logits = self._run_model_forward(
                    torch.tensor(input_ids_list, dtype=torch.int64), plan
                )

            raw_logits = {
                i: logits[i].clone() for i, req in enumerate(reqs) if req.return_logits
            }
            next_tokens = self._select_tokens(logits, reqs)
            if self.tp_size > 1:
                dist.broadcast(next_tokens, src=0, group=self.tp_group.device_group)
        except Exception as exc:
            for blk, old_t, old_p in snapshots:
                self._free_pages(blk.truncate_to(old_t, old_p))
            for req in reqs:
                if not req.future.done():
                    req.future.set_exception(exc)
            raise

        for i, (req, tok) in enumerate(zip(reqs, next_tokens.tolist())):
            tok_i = int(tok)
            req.future.set_result((tok_i, raw_logits[i]) if req.return_logits else tok_i)

    @staticmethod
    def sample_logits(
        logits: torch.Tensor,
        params: Optional[SharedCacheSamplingParams] = None,
        *,
        forbid_ids: Sequence[int] = (),
        history_token_ids: Sequence[int] = (),
    ) -> int:
        """Sample a single token from 1-D logits with full penalty/filter support."""
        sp = params or _GREEDY
        row = logits.to(torch.float32).clone()

        # Repetition / presence / frequency penalties
        if history_token_ids and (
            sp.repetition_penalty != 1.0
            or sp.presence_penalty != 0.0
            or sp.frequency_penalty != 0.0
        ):
            counts: Dict[int, int] = {}
            for tid in history_token_ids:
                t = int(tid)
                if 0 <= t < row.numel():
                    counts[t] = counts.get(t, 0) + 1
            if counts:
                idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=row.device)
                if sp.repetition_penalty != 1.0:
                    vals = row[idx]
                    row[idx] = torch.where(
                        vals > 0, vals / sp.repetition_penalty, vals * sp.repetition_penalty
                    )
                if sp.presence_penalty != 0.0:
                    row[idx] = row[idx] - sp.presence_penalty
                if sp.frequency_penalty != 0.0:
                    freq = torch.tensor(
                        list(counts.values()), dtype=torch.float32, device=row.device
                    )
                    row[idx] = row[idx] - sp.frequency_penalty * freq

        if forbid_ids:
            idx = torch.tensor([int(x) for x in forbid_ids], dtype=torch.long, device=row.device)
            row[idx] = float("-inf")

        if sp.temperature <= 0.0:
            return int(row.argmax().item())

        scaled = row / sp.temperature
        if sp.top_k > 0:
            vals, _ = torch.topk(scaled, min(sp.top_k, scaled.numel()))
            scaled = torch.where(
                scaled < vals[-1], torch.full_like(scaled, float("-inf")), scaled
            )

        probs = torch.softmax(scaled, dim=-1)
        if sp.min_p > 0.0:
            max_prob = probs.max()
            probs = torch.where(
                probs < max_prob * sp.min_p, torch.zeros_like(probs), probs
            )
            denom = probs.sum()
            if denom > 0:
                probs = probs / denom

        if 0.0 < sp.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = (cdf - sorted_probs) > sp.top_p
            sorted_probs = torch.where(
                mask, torch.zeros_like(sorted_probs), sorted_probs
            )
            sorted_probs = sorted_probs / sorted_probs.sum()
            gen = None
            if sp.seed is not None:
                gen = torch.Generator(device=sorted_probs.device)
                gen.manual_seed(int(sp.seed))
            choice = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
            return int(sorted_idx[choice].item())

        gen = None
        if sp.seed is not None:
            gen = torch.Generator(device=probs.device)
            gen.manual_seed(int(sp.seed))
        return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

    def _select_tokens(
        self, logits: torch.Tensor, reqs: List[_DecodeRequest]
    ) -> torch.Tensor:
        out = torch.empty(len(reqs), dtype=torch.int64, device=logits.device)
        for i, req in enumerate(reqs):
            tok = self.sample_logits(
                logits[i],
                req.sampling_params,
                forbid_ids=req.forbid_ids,
                history_token_ids=req.context.output_block.token_ids,
            )
            out[i] = tok
        return out
