"""Tree cache factory using upstream SGLang CacheInitParams."""

from __future__ import annotations

import hashlib

import torch
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.pure_swa_radix_cache import PureSWARadixCache
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
    get_memory,
    get_schedule,
    get_serving,
    mamba_cache_chunk_size,
)

from sglang_omni.scheduling.sglang_backend.evict_heap_radix_cache import (
    EvictHeapRadixCache,
)
from sglang_omni.vendor.sglang.radix_cache import slice_keys_without_media


def create_tree_cache(
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    page_size: int,
    sliding_window_size: int | None,
) -> BasePrefixCache:
    """Select the pools' cache: upstream's for radix-disabled and session stages."""
    slice_keys_without_media()
    if not get_memory().disable_radix_cache and isinstance(
        req_to_token_pool, HybridReqToTokenPool
    ):
        raise ValueError(
            "Radix cache restores attention KV but not hybrid linear-attention "
            "state; set disable_radix_cache=True for hybrid models"
        )
    else:
        pass
    kv_storage_of(req_to_token_pool, token_to_kv_pool_allocator).bind_window_retention(
        sliding_window_size, None
    )
    params = CacheInitParams(
        disable=get_memory().disable_radix_cache,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        page_size=page_size,
        sliding_window_size=sliding_window_size,
        chunked_prefill_size=get_schedule().chunked_prefill_size,
        eviction_policy=get_memory().radix_eviction_policy,
        eviction_policy_config=get_memory().radix_eviction_policy_config,
    )

    if (
        get_memory().disable_radix_cache
        and not get_serving().enable_streaming_session
        and isinstance(token_to_kv_pool_allocator, PureSWATokenToKVPoolAllocator)
    ):
        return PureSWARadixCache(params)
    elif get_memory().disable_radix_cache or get_serving().enable_streaming_session:
        # note (ratish): streaming sessions live inside the unified cache, so a
        # session stage takes it whether or not its radix tree is enabled.
        has_state = isinstance(req_to_token_pool, HybridReqToTokenPool)
        storage = kv_storage_of(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            shape=StaticPoolShape(
                has_window=isinstance(
                    token_to_kv_pool_allocator, SWATokenToKVPoolAllocator
                ),
                has_state=has_state,
                token_capacity=token_to_kv_pool_allocator.size,
                window=sliding_window_size,
                checkpoint_interval=mamba_cache_chunk_size() if has_state else None,
            ),
        )
        params.tree_slots = storage.tree_slots()
        return UnifiedRadixCache(params)
    elif params.eviction_policy.lower() == "lru":
        return EvictHeapRadixCache(params)
    else:
        return RadixCache(params)


def prompt_cache_key(model_name: str, *tensors: torch.Tensor | None) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        if tensor is None:
            digest.update(b"None;")
        else:
            tensor = tensor.detach().cpu().contiguous()
            digest.update(f"{tensor.dtype}:{tuple(tensor.shape)};".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return f"{model_name}:prompt:v1:{digest.hexdigest()}"
