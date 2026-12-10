# SPDX-License-Identifier: Apache-2.0
"""Inference-only Fish fast audio decoder for S2-Pro serving."""

from __future__ import annotations

import math
import os
from functools import cache
from typing import Callable

import torch
import torch.nn as nn
from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache
from torch import Tensor
from torch.nn import functional as F
from transformers import PreTrainedModel

from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.configuration import (
    FishQwen3AudioDecoderConfig,
)
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.utils import (
    apply_rotary_emb,
    precompute_freqs_cis,
)

FISH_BATCH_INVARIANT = os.getenv("FISH_BATCH_INVARIANT", "false").lower() in (
    "true",
    "1",
    "yes",
)


@cache
def fast_ar_uses_fa3(device_index: int) -> bool:
    major, minor = torch.cuda.get_device_capability(device_index)
    sm_version = major * 10 + minor
    if sm_version == 90:
        return True
    else:
        pass
    if sm_version in (89, 100, 120):
        return False
    else:
        pass
    raise RuntimeError(
        f"FishAudio S2-Pro Fast-AR does not support SM{sm_version}; "
        "supported architectures: SM89, SM90, SM100, SM120."
    )


def flashinfer_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    causal: bool,
    cache_position: int,
) -> torch.Tensor:
    if k is None or v is None:
        raise ValueError("FlashInfer Fast-AR attention requires k and v")
    else:
        pass
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Fast-AR q, k, and v batch sizes must match")
    else:
        pass

    if cache_position < 0:
        raise ValueError("FlashInfer Fast-AR attention requires cache_position")
    else:
        pass

    cache_end = cache_position + int(k.shape[1])
    k_cache[:, cache_position:cache_end].copy_(k)
    v_cache[:, cache_position:cache_end].copy_(v)

    import flashinfer

    outputs = []
    for batch_index in range(q.shape[0]):
        outputs.append(
            flashinfer.single_prefill_with_kv_cache(
                q[batch_index],
                k_cache[batch_index, :cache_end],
                v_cache[batch_index, :cache_end],
                causal=causal,
                kv_layout="NHD",
            )
        )
    return torch.stack(outputs, dim=0)


def npu_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    cache_position: int,
) -> torch.Tensor:
    """Run single-token Fast-AR attention with the Ascend fused kernel."""
    if k is None or v is None:
        raise ValueError("NPU Fast-AR attention requires k and v")
    else:
        pass
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Fast-AR q, k, and v batch sizes must match")
    else:
        pass
    if cache_position < 0:
        raise ValueError("NPU Fast-AR attention requires cache_position")
    else:
        pass
    if q.shape[1] != 1 or k.shape[1] != 1 or v.shape[1] != 1:
        raise ValueError("NPU Fast-AR attention requires a single-token query/KV")
    else:
        pass

    try:
        fused_attention = torch.ops.npu.npu_fused_infer_attention_score
    except AttributeError as exc:
        raise RuntimeError(
            "FishAudio S2-Pro on NPU requires "
            "torch.ops.npu.npu_fused_infer_attention_score"
        ) from exc

    cache_end = cache_position + int(k.shape[1])
    k_cache[:, cache_position:cache_end].copy_(k)
    v_cache[:, cache_position:cache_end].copy_(v)

    out, _ = fused_attention(
        q.contiguous(),
        k_cache[:, :cache_end].contiguous(),
        v_cache[:, :cache_end].contiguous(),
        num_heads=q.shape[2],
        num_key_value_heads=k_cache.shape[2],
        input_layout="BSND",
        scale=1.0 / math.sqrt(q.shape[-1]),
    )
    return out


def fa3_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    causal: bool,
    num_splits: int,
) -> torch.Tensor:
    """Append the new rows to the cache at each request's length, then attend with FA3."""
    if k is None or v is None:
        raise ValueError("FA3 Fast-AR attention requires k and v")
    else:
        pass
    if cache_seqlens is None:
        raise ValueError("FA3 Fast-AR attention requires cache_seqlens")
    else:
        pass
    # note (ratish): this FA3 kernel cannot append; the rows go in at a tensor position, so
    # one captured graph serves every codebook step.
    new_length = k.shape[1]
    positions = cache_seqlens.long().unsqueeze(1) + torch.arange(
        new_length, device=k.device
    )
    index = positions.view(-1, new_length, 1, 1).expand_as(k)
    k_cache.scatter_(1, index, k)
    v_cache.scatter_(1, index, v)
    return flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=cache_seqlens + new_length,
        causal=causal,
        num_splits=num_splits,
    )


def cuda_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    causal: bool,
    num_splits: int,
    cache_position: int,
) -> torch.Tensor:
    """Dispatch Fast-AR attention to the validated CUDA backend."""
    device_index = q.device.index
    if device_index is None:
        raise RuntimeError("FishAudio S2-Pro Fast-AR requires an indexed CUDA device")
    else:
        pass
    if fast_ar_uses_fa3(device_index):
        return fa3_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            causal=causal,
            num_splits=num_splits,
        )
    else:
        pass
    return flashinfer_kvcache_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k=k,
        v=v,
        causal=causal,
        cache_position=cache_position,
    )


def musa_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    causal: bool,
    num_splits: int,
    cache_position: int,
) -> torch.Tensor:
    """Run Fast-AR attention with MATE's FA3 implementation on MUSA."""
    from flash_attn_interface import flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        causal=causal,
        num_splits=num_splits,
    )


def sdpa_kvcache_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    causal: bool,
    cache_position: int,
) -> torch.Tensor:
    """Run Fast-AR attention with portable Torch SDPA on XPU."""
    if k is None or v is None:
        raise ValueError("SDPA Fast-AR attention requires k and v")
    else:
        pass
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Fast-AR q, k, and v batch sizes must match")
    else:
        pass
    if cache_position < 0:
        raise ValueError("SDPA Fast-AR attention requires cache_position")
    else:
        pass
    if q.shape[1] != k.shape[1] or k.shape != v.shape:
        raise ValueError("Fast-AR q, k, and v sequence shapes must match")
    else:
        pass

    cache_end = cache_position + int(k.shape[1])
    if cache_end > int(k_cache.shape[1]):
        raise ValueError("Fast-AR attention exceeds the allocated KV cache")
    else:
        pass
    k_cache[:, cache_position:cache_end].copy_(k)
    v_cache[:, cache_position:cache_end].copy_(v)

    query = q.transpose(1, 2)
    key = k_cache[:, :cache_end].transpose(1, 2)
    value = v_cache[:, :cache_end].transpose(1, 2)
    if query.shape[1] % key.shape[1] != 0:
        raise ValueError("Fast-AR query heads must be divisible by KV heads")
    else:
        pass
    repeat = int(query.shape[1] // key.shape[1])
    if repeat > 1:
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)
    else:
        pass

    if causal:
        query_positions = torch.arange(
            cache_position, cache_end, device=q.device
        ).unsqueeze(1)
        key_positions = torch.arange(cache_end, device=q.device).unsqueeze(0)
        attention_mask = key_positions <= query_positions
    else:
        attention_mask = None
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=0.0
    )
    return output.transpose(1, 2)


@torch.library.custom_op(
    "mylib::flash_attn_kvcache", mutates_args=("k_cache", "v_cache")
)
def flash_attn_kvcache_op(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    causal: bool = False,
    num_splits: int = 0,
    cache_position: int = -1,
) -> torch.Tensor:
    device_type = q.device.type
    if device_type == "npu":
        output = npu_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_position=cache_position,
        )
    elif device_type == "musa":
        output = musa_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_seqlens=(
                cache_seqlens.contiguous() if cache_seqlens is not None else None
            ),
            causal=causal,
            num_splits=num_splits,
            cache_position=cache_position,
        )
    elif device_type == "cuda":
        output = cuda_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_seqlens=(
                cache_seqlens.contiguous() if cache_seqlens is not None else None
            ),
            causal=causal,
            num_splits=num_splits,
            cache_position=cache_position,
        )
    elif device_type == "xpu":
        output = sdpa_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            causal=causal,
            cache_position=cache_position,
        )
    else:
        raise RuntimeError(
            "FishAudio S2-Pro Fast-AR attention supports CUDA, NPU, MUSA and XPU, "
            f"but got device type {device_type!r}"
        )
    return output


@flash_attn_kvcache_op.register_fake
def _(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    cache_seqlens=None,
    causal=False,
    num_splits=0,
    cache_position=-1,
):
    return torch.empty_like(q)


class MyRMSNorm(nn.Module):
    """RMSNorm implementation used by Fish batch-invariant mode."""

    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm_x = x.norm(2, dim=-1, keepdim=True)
        rms = norm_x * (self.dim**-0.5)
        return x / (rms + self.eps) * self.weight


RMSNorm = MyRMSNorm if FISH_BATCH_INVARIANT else nn.RMSNorm


class Attention(nn.Module):
    """KV-cached attention used by the fast audio decoder."""

    def __init__(self, config: FishQwen3AudioDecoderConfig):
        super().__init__()
        assert config.dim % config.n_head == 0

        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        self.wqkv = nn.Linear(
            config.dim, total_head_dim, bias=config.attention_qkv_bias
        )
        self.wo = nn.Linear(
            config.n_head * config.head_dim, config.dim, bias=config.attention_o_bias
        )

        if config.attention_qk_norm:
            self.q_norm = RMSNorm(config.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(config.head_dim, config.norm_eps)
        else:
            pass

        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_local_heads = config.n_local_heads
        self.attention_qk_norm = config.attention_qk_norm
        self.kv_cache: KVCache | None = None

        self._register_load_state_dict_pre_hook(
            self.load_hook
        )  # noqa: leading-underscore

    def load_hook(self, state_dict, prefix, *args):
        """Normalize legacy split-QKV checkpoints before strict loading."""
        if prefix + "wq.weight" in state_dict:
            wq = state_dict.pop(prefix + "wq.weight")
            wk = state_dict.pop(prefix + "wk.weight")
            wv = state_dict.pop(prefix + "wv.weight")
            state_dict[prefix + "wqkv.weight"] = torch.cat([wq, wk, wv])
        else:
            pass

    def forward_kvcached(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        cache_seqlens: Tensor,
        cache_position: int,
    ) -> Tensor:
        bsz, seqlen, _ = x.shape

        q_size = self.n_head * self.head_dim
        kv_size = self.n_local_heads * self.head_dim
        q, k, v = self.wqkv(x).split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        v = v.view(bsz, seqlen, self.n_local_heads, self.head_dim)

        if self.attention_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        else:
            pass

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        if self.kv_cache is None:
            raise RuntimeError("Fast audio decoder KV cache is not initialized")
        else:
            pass
        k_cache, v_cache = self.kv_cache.get(bsz)
        y = flash_attn_kvcache_op(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            causal=True,
            num_splits=1 if FISH_BATCH_INVARIANT else 0,
            cache_position=cache_position,
        )
        return self.wo(y.contiguous().view(bsz, seqlen, q_size))


class KVCache(nn.Module):
    """Dense NHD KV cache shared by the Fast-AR attention backends."""

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        n_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        cache_shape = (max_batch_size, max_seq_len, n_heads, head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype))

    def get(self, batch_size: int) -> tuple[Tensor, Tensor]:
        return self.k_cache[:batch_size], self.v_cache[:batch_size]


class FeedForward(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, intermediate_size, bias=False)
        self.w3 = nn.Linear(dim, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x1, x3 = self.w1(x), self.w3(x)
        return self.w2(F.silu(x1) * x3)


class TransformerBlock(nn.Module):
    """Fast-decoder transformer block."""

    def __init__(self, config: FishQwen3AudioDecoderConfig) -> None:
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(
            dim=config.dim, intermediate_size=config.intermediate_size
        )
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)

    def forward_kvcached(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        cache_seqlens: Tensor,
        cache_position: int,
    ) -> Tensor:
        h = x + self.attention.forward_kvcached(
            self.attention_norm(x),
            freqs_cis=freqs_cis,
            cache_seqlens=cache_seqlens,
            cache_position=cache_position,
        )
        return h + self.feed_forward(self.ffn_norm(h))


class FishQwen3AudioDecoder(PreTrainedModel):
    """Inference-only fast decoder for S2-Pro residual codebooks."""

    config_class = FishQwen3AudioDecoderConfig
    base_model_prefix = "audio_decoder"

    def __init__(self, config: FishQwen3AudioDecoderConfig):
        super().__init__(config)
        self.config = config

        if config.text_dim != config.dim:
            self.project_in = nn.Linear(config.text_dim, config.dim)
        else:
            self.project_in = nn.Identity()

        self.codebook_embeddings = nn.Embedding(
            config.vocab_size * config.num_codebooks,
            config.text_dim,
        )
        self.embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.eager_forward_kvcached_layers: list[
            Callable[[Tensor, Tensor, Tensor, int], Tensor]
        ] = [layer.forward_kvcached for layer in self.layers]
        self.compiled_forward_kvcached_layers: (
            list[Callable[[Tensor, Tensor, Tensor, int], Tensor]] | None
        ) = None
        self.compiled_forward_kvcached_max_bs = 0
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                config.num_codebooks,
                config.head_dim,
                config.rope_base,
            ),
            persistent=False,
        )
        self.register_buffer(
            "codebook_offsets",
            torch.arange(config.num_codebooks) * config.vocab_size,
            persistent=False,
        )
        self.max_batch_size = -1

    def setup_caches(
        self,
        max_batch_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Allocate persistent KV/input-position buffers for decode."""
        if self.max_batch_size >= max_batch_size:
            return
        else:
            pass

        self.max_batch_size = max_batch_size
        device = next(self.parameters()).device
        max_seq_len = self.config.num_codebooks + 1
        for layer in self.layers:
            layer.attention.kv_cache = KVCache(
                max_batch_size,
                max_seq_len,
                self.config.n_local_heads,
                self.config.head_dim,
                dtype=dtype,
            ).to(device)

        self.register_buffer(
            "input_pos",
            torch.zeros(1, device=device, dtype=torch.long),
            persistent=False,
        )

    @property
    def kv_cache_max_batch_size(self) -> int:
        if not self.layers:
            raise RuntimeError("Audio decoder layers are not initialized")
        else:
            pass
        kv_cache = self.layers[0].attention.kv_cache
        if kv_cache is None:
            raise RuntimeError("Audio decoder KV cache is not initialized")
        else:
            pass
        return int(kv_cache.k_cache.shape[0])

    def reset_caches(self) -> None:
        """Reset all Fast AR KV caches."""
        for layer in self.layers:
            if layer.attention.kv_cache is not None:
                layer.attention.kv_cache.k_cache.zero_()
                layer.attention.kv_cache.v_cache.zero_()
            else:
                pass

    def set_compiled_forward_kvcached_layers(
        self,
        forward_kvcached_layers: list[Callable[[Tensor, Tensor, Tensor, int], Tensor]],
        *,
        max_batch_size: int,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        else:
            pass
        if len(forward_kvcached_layers) != len(self.layers):
            raise ValueError("compiled layer count must match decoder layer count")
        else:
            pass
        self.compiled_forward_kvcached_layers = forward_kvcached_layers
        self.compiled_forward_kvcached_max_bs = max_batch_size

    def select_forward_kvcached_layers(
        self, bsz: int
    ) -> list[Callable[[Tensor, Tensor, Tensor, int], Tensor]]:
        if (
            self.compiled_forward_kvcached_layers is not None
            and bsz <= self.compiled_forward_kvcached_max_bs
        ):
            return self.compiled_forward_kvcached_layers
        else:
            pass
        return self.eager_forward_kvcached_layers

    def forward_kvcached(self, x: Tensor, codebook_idx: int) -> Tensor:
        """Predict one residual codebook step with the persistent KV cache."""
        bsz = x.shape[0]
        self.input_pos.fill_(codebook_idx)
        freqs_cis = self.freqs_cis[self.input_pos]
        cache_seqlens = self.input_pos.expand(bsz).to(torch.int32)

        for layer in self.select_forward_kvcached_layers(bsz):
            x = layer(x, freqs_cis, cache_seqlens, codebook_idx)

        return self.output(self.norm(x))

    def embed_text_dim(
        self,
        x: Tensor,
        vq_parts: Tensor | None = None,
        vq_mask_tokens: Tensor | None = None,
    ) -> Tensor:
        """Inject reference-code embeddings into Slow AR input embeddings."""
        if vq_parts is None or vq_mask_tokens is None:
            return x
        else:
            pass

        offset_parts = vq_parts + self.codebook_offsets[None, :]
        vq_embeds_sum = self.codebook_embeddings(offset_parts).sum(dim=1)
        vq_summed_embeds = x[vq_mask_tokens] + vq_embeds_sum.to(x.dtype)
        return vq_summed_embeds / math.sqrt(self.config.num_codebooks + 1)
