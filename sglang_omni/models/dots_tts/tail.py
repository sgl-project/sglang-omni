# SPDX-License-Identifier: Apache-2.0
"""Batched acoustic-tail state for dots.tts."""

from __future__ import annotations

import heapq
import logging
import math
import time
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from functools import cache, partial
from types import MethodType
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.tail_attention import (
    CacheRows,
    cached_block_attention,
    rotate_cached_query_key,
    store_live_state,
    supports_cached_attention,
)
from sglang_omni.models.dots_tts.tail_modulation import run_modulated_blocks
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph
from sglang_omni.utils.cuda_staging import PinnedTransferSlot

logger = logging.getLogger(__name__)

TAIL_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
GRAPH_CONTEXT_PATCH_BUCKETS = (16, 32, 64, 128)
GRAPH_CAPTURE_DEVICE_TYPES = frozenset({"cuda", "xpu"})
TAIL_STEP_LOG_INTERVAL = 50
# note (0xtoward): Caps batched history activations to 8192 tokens per chunk (~136 CFG prompt patches at 6 tokens/patch) without splitting CFG pairs.
HISTORY_TOKEN_BUDGET = 8192
STAGING_SLOTS = 2


def is_cuda_platform() -> bool:
    return current_platform.is_cuda()


class PinnedHostRing:
    """Stage one metadata tensor per launch, including partial graph batches."""

    def __init__(self, capacity: int, dtype: torch.dtype, device: torch.device) -> None:
        self.device = device
        self.dtype = dtype
        self.slots = (
            [
                PinnedTransferSlot(device, dtype, initial_capacity=capacity)
                for _ in range(STAGING_SLOTS)
            ]
            if device.type == "cuda" and is_cuda_platform()
            else []
        )
        self.index = 0

    def upload(
        self,
        values: torch.Tensor | list[float] | list[list[int]],
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = torch.as_tensor(values, dtype=self.dtype, device="cpu")
        if not self.slots:
            return source.to(self.device) if target is None else target.copy_(source)
        else:
            slot = self.slots[self.index]
            self.index = (self.index + 1) % STAGING_SLOTS
        if slot.recorded and not slot.query():
            slot.synchronize()
        else:
            pass
        slot.ensure_capacity(source.numel())
        host = slot.view(source.numel()).view_as(source)
        host.copy_(source)
        if target is None:
            target = host.to(self.device, non_blocking=True)
        else:
            target.copy_(host, non_blocking=True)
        slot.record(None)
        return target


def contiguous_slot_start(slots: list[int]) -> int | None:
    return (
        slots[0]
        if slots and slots == list(range(slots[0], slots[0] + len(slots)))
        else None
    )


def attention_context(device: torch.device) -> AbstractContextManager[None]:
    """Use the NPU default without changing other backend policies."""
    if current_platform.is_npu() and device.type == current_platform.device_type:
        return nullcontext()
    else:
        return sdpa_kernel(TAIL_SDPA_BACKENDS)


def rotary_forward(module: nn.Module, positions: torch.Tensor) -> torch.Tensor:
    """Preserve float32 rotary positions under accelerator autocast."""
    with torch.autocast(device_type=positions.device.type, enabled=False):
        return type(module).forward(module, positions)


def rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    first_half, second_half = tensor.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def project_attention(
    attn: nn.Module,
    value: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    kv_buffer: tuple[torch.Tensor, torch.Tensor] | None = None,
    kv_prefix_len: int = 0,
    promote_positions: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    cache_rows: CacheRows | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply shared QKV projection and rotary math before SDPA or cached attention."""
    batch, seq_len, _ = value.shape
    qkv = attn.qkv_proj(value).view(batch, seq_len, 3, num_heads, head_dim)
    query, key, item = qkv.permute(2, 0, 3, 1, 4)
    query = attn.q_norm(query)
    key = attn.k_norm(key)
    if (
        cache_rows is not None
        and query.device.type == "cuda"
        and is_cuda_platform()
        and query.is_contiguous()
        and key.is_contiguous()
        and rotary_cos is not None
        and rotary_sin is not None
        and rotary_cos.shape == rotary_sin.shape == (batch, seq_len, head_dim)
        and rotary_cos.dtype == rotary_sin.dtype == torch.float32
        and rotary_cos.is_contiguous()
        and rotary_sin.is_contiguous()
    ):
        query, key = rotate_cached_query_key(query, key, rotary_cos, rotary_sin)
    elif rotary_cos is not None:
        cos, sin = rotary_cos, rotary_sin
        if cos.ndim == 2:
            cos, sin = cos[None, None], sin[None, None]
        elif cos.ndim == 3:
            cos, sin = cos[:, None], sin[:, None]
        else:
            pass
        query = (query * cos + rotate_half(query) * sin).to(query.dtype)
        key = (key * cos + rotate_half(key) * sin).to(key.dtype)
    else:
        pass

    if cache_rows is not None:
        assert kv_buffer is not None and attn_mask is None
        output = cached_block_attention(query, key, item, *kv_buffer, cache_rows)
    else:
        if kv_buffer is None:
            keys, values = key, item
        else:
            key_buffer, value_buffer = kv_buffer
            end = int(kv_prefix_len) + seq_len
            key_buffer[:, :, kv_prefix_len:end] = key
            value_buffer[:, :, kv_prefix_len:end] = item
            keys, values = key_buffer[:, :, :end], value_buffer[:, :, :end]

        output = F.scaled_dot_product_attention(
            query,
            keys,
            values,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        if promote_positions is not None:
            # Padded batches append at capacity, then commit only the accepted prefix per row.
            count = promote_positions.size(1)
            indices = promote_positions[:, None, :, None].expand_as(key[:, :, :count])
            keys.scatter_(2, indices, key[:, :, :count])
            values.scatter_(2, indices, item[:, :, :count])
        else:
            pass
        output = output.permute(0, 2, 1, 3)
    output = output.reshape(batch, seq_len, -1)
    return attn.o_dropout(attn.o_proj(output)), key, item


@cache
def autocast_dit_class() -> type[nn.Module]:
    import_dots_tts()
    from dots_tts.modules.backbone.dit_inference import FusedAdaLNDiT

    class AutocastFusedDiT(FusedAdaLNDiT):
        """Run the float32 timestep embedding under autocast for BF16 weights."""

        def build_mods(
            self,
            timesteps: torch.Tensor,
            *,
            duration: torch.Tensor | None = None,
            g_cond: torch.Tensor | None = None,
        ) -> torch.Tensor:
            dtype = self.fused_adaln[-1].weight.dtype
            device_type = timesteps.device.type
            autocast = device_type != "cpu" and dtype in {
                torch.float16,
                torch.bfloat16,
            }
            autocast |= device_type == "cpu" and dtype == torch.bfloat16
            with torch.autocast(device_type=device_type, dtype=dtype, enabled=autocast):
                return self.fused_adaln(
                    self.build_condition(timesteps, duration=duration, g_cond=g_cond)
                )

    return AutocastFusedDiT


def fuse_dit_for_inference(model: nn.Module) -> nn.Module:
    fused_type = autocast_dit_class()
    dit = model.velocity_field_predictor
    if not isinstance(dit, fused_type):
        dit = fused_type(dit)
        model.velocity_field_predictor = dit
    else:
        pass
    return dit


class SemanticEncoderDecodeStep(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        attention = encoder.encoder.layers[0].attn
        self.num_heads = int(attention.num_heads)
        self.head_dim = int(attention.head_dim)

    def forward(
        self,
        latent_patch: torch.Tensor,
        conv_tail: torch.Tensor,
        kv_buffer: tuple[torch.Tensor, torch.Tensor],
        kv_prefix_len: int,
        attn_mask: torch.Tensor | None,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        promote_positions: torch.Tensor | None = None,
        cache_rows: CacheRows | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoder = self.encoder
        raw = latent_patch.transpose(1, 2)
        projection = encoder.ds_proj
        value = F.conv1d(
            torch.cat([conv_tail, raw], dim=-1),
            projection.weight,
            projection.bias,
            stride=projection.stride[0],
            dilation=projection.dilation[0],
            groups=projection.groups,
        ).transpose(1, 2)
        value = encoder.in_proj(value)
        keys, values = kv_buffer
        for layer_index, layer in enumerate(encoder.encoder.layers):
            output, _, _ = project_attention(
                layer.attn,
                layer.attn_norm(value),
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                rotary_cos=rotary_cos if layer.attn.rotary_bias else None,
                rotary_sin=rotary_sin if layer.attn.rotary_bias else None,
                kv_buffer=(keys[layer_index], values[layer_index]),
                kv_prefix_len=kv_prefix_len,
                promote_positions=promote_positions,
                attn_mask=attn_mask,
                cache_rows=cache_rows,
            )
            value = value + output
            value = value + layer.ffn(layer.ffn_norm(value))
        return (
            encoder._project_embeddings(value),
            raw[..., -projection.left_padding :],
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


@dataclass(frozen=True)
class DotsTtsTailSpec:
    nfe: int
    patch_capacity: int
    num_slots: int
    hidden_patch_size: int
    latent_patch_size: int
    latent_dim: int
    fm_hidden_size: int
    mode: Literal["meanflow", "flow_matching"] = "meanflow"
    dit_patch_capacity: int | None = None
    max_graph_batch: int | None = None

    def __post_init__(self) -> None:
        for name in ("nfe", "patch_capacity", "num_slots"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"dots.tts tail {name} must be positive")
            else:
                pass

        if (
            self.dit_patch_capacity is not None
            and not 0 < self.dit_patch_capacity <= self.patch_capacity
        ):
            raise ValueError("DiT patch capacity must be positive and fit the tail")
        else:
            pass

    @property
    def capture_batch_buckets(self) -> tuple[int, ...]:
        buckets = []
        batch_size = 1
        while batch_size < self.num_slots:
            buckets.append(batch_size)
            batch_size *= 2
        return tuple(
            batch
            for batch in (*buckets, self.num_slots)
            if self.max_graph_batch is None or batch <= self.max_graph_batch
        )

    @property
    def branch_count(self) -> int:
        return 2 if self.mode == "flow_matching" else 1

    @property
    def history_tokens(self) -> int:
        return (
            self.patch_capacity * self.unit_len
            if self.dit_cache_tokens < self.patch_capacity * self.unit_len
            else 0
        )

    @property
    def unit_len(self) -> int:
        return self.hidden_patch_size + self.latent_patch_size

    @property
    def dit_cache_tokens(self) -> int:
        return (self.dit_patch_capacity or self.patch_capacity) * self.unit_len


def dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def gib(num_bytes: int) -> float:
    return float(num_bytes) / float(1 << 30)


PoolTensorSpecs = dict[str, tuple[tuple[int, ...], torch.dtype]]


@dataclass(frozen=True)
class AcousticPoolMemoryEstimate:
    """Eager acoustic-tail pool byte budget matching allocate_pools shapes."""

    dit_kv_bytes: int
    encoder_kv_bytes: int
    scratch_bytes: int
    aux_bytes: int
    total_bytes: int
    num_slots: int
    patch_capacity: int
    nfe: int
    dtype: torch.dtype
    tensor_specs: PoolTensorSpecs = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def bytes_per_slot(self) -> int:
        return self.total_bytes // max(int(self.num_slots), 1)


def pool_tensor_specs(
    *,
    spec: DotsTtsTailSpec,
    dit_layers: int,
    dit_heads: int,
    dit_head_dim: int,
    encoder_layers: int,
    encoder_heads: int,
    encoder_head_dim: int,
    encoder_block: int,
    encoder_conv_channels: int,
    encoder_conv_padding: int,
    mods_width: int,
    dtype: torch.dtype,
    has_padding_slot: bool,
    use_cached_attention: bool = False,
) -> PoolTensorSpecs:
    """Only the masked backend indexes padded rows in the KV pools."""
    slots = spec.num_slots
    state_slots = slots + int(has_padding_slot)
    rows = slots * spec.branch_count
    state_rows = state_slots * spec.branch_count
    kv_rows = rows if use_cached_attention else state_rows
    kv_slots = slots if use_cached_attention else state_slots
    dit_tokens = spec.dit_cache_tokens + spec.unit_len
    encoder_tokens = spec.patch_capacity * encoder_block
    dit_shape = (dit_heads, dit_tokens, dit_head_dim)
    encoder_shape = (encoder_heads, encoder_tokens, encoder_head_dim)
    tensors: PoolTensorSpecs = {
        "encoder_conv_tail": (
            (state_slots, encoder_conv_channels, encoder_conv_padding),
            dtype,
        ),
        "window": ((state_rows, spec.unit_len, spec.fm_hidden_size), dtype),
        "full_history": ((rows, spec.history_tokens, spec.fm_hidden_size), dtype),
        "all_mods": ((spec.nfe, state_rows, mods_width), dtype),
    }
    if not use_cached_attention:
        tensors["dit_mask"] = ((rows, 1, 2 * spec.unit_len, dit_tokens), torch.bool)
        tensors["encoder_mask"] = (
            (slots, 1, encoder_block, encoder_tokens),
            torch.bool,
        )
    else:
        pass
    for suffix in ("k", "v"):
        tensors[f"dit_{suffix}"] = (
            (spec.nfe, dit_layers, kv_rows, *dit_shape),
            dtype,
        )
        tensors[f"encoder_{suffix}"] = (
            (encoder_layers, kv_slots, *encoder_shape),
            dtype,
        )
        if use_cached_attention:
            continue
        else:
            tensors[f"dit_scratch_{suffix}"] = ((dit_layers, rows, *dit_shape), dtype)
            tensors[f"encoder_scratch_{suffix}"] = (
                (encoder_layers, slots, *encoder_shape),
                dtype,
            )
    return tensors


def estimate_acoustic_pool_bytes(
    *,
    spec: DotsTtsTailSpec,
    dit_layers: int,
    dit_heads: int,
    dit_head_dim: int,
    encoder_layers: int,
    encoder_heads: int,
    encoder_head_dim: int,
    encoder_block: int,
    encoder_conv_channels: int,
    encoder_conv_padding: int,
    mods_width: int,
    dtype: torch.dtype,
    has_padding_slot: bool = False,
    use_cached_attention: bool = False,
) -> AcousticPoolMemoryEstimate:
    """Sum pool tensor bytes; excludes weights, backbone KV, and graph workspace."""
    tensors = pool_tensor_specs(
        spec=spec,
        dit_layers=dit_layers,
        dit_heads=dit_heads,
        dit_head_dim=dit_head_dim,
        encoder_layers=encoder_layers,
        encoder_heads=encoder_heads,
        encoder_head_dim=encoder_head_dim,
        encoder_block=encoder_block,
        encoder_conv_channels=encoder_conv_channels,
        encoder_conv_padding=encoder_conv_padding,
        mods_width=mods_width,
        dtype=dtype,
        has_padding_slot=has_padding_slot,
        use_cached_attention=use_cached_attention,
    )
    sizes = {
        name: math.prod(shape) * dtype_nbytes(tensor_dtype)
        for name, (shape, tensor_dtype) in tensors.items()
    }
    dit_kv = sizes["dit_k"] + sizes["dit_v"]
    encoder_kv = sizes["encoder_k"] + sizes["encoder_v"]
    scratch = sum(size for name, size in sizes.items() if "_scratch_" in name)
    total = sum(sizes.values())
    return AcousticPoolMemoryEstimate(
        dit_kv_bytes=dit_kv,
        encoder_kv_bytes=encoder_kv,
        scratch_bytes=scratch,
        aux_bytes=total - dit_kv - encoder_kv - scratch,
        total_bytes=total,
        num_slots=spec.num_slots,
        patch_capacity=spec.patch_capacity,
        nfe=spec.nfe,
        dtype=dtype,
        tensor_specs=tensors,
    )


def validate_acoustic_pool_memory(
    estimate: AcousticPoolMemoryEstimate,
    *,
    device: torch.device,
    headroom_ratio: float = 0.15,
) -> None:
    """Raise if free accelerator memory cannot hold the pools plus headroom."""
    # note (guozhihao-224): CPU paths skip this gate so unit tests can allocate
    # tiny pools; never silently lower max_running_requests or patch capacity.
    if device.type == "cpu":
        return
    else:
        pass
    if headroom_ratio < 0.0:
        raise ValueError("dots.tts acoustic pool headroom_ratio must be non-negative")
    else:
        pass
    device_module = torch.get_device_module(device)
    with device_module.device(device):
        device_module.empty_cache()
    free_bytes, total_bytes = device_module.mem_get_info(device)
    # note (guozhihao-224): 15% headroom covers graph capture and scratch
    # beyond the eager pool tensors themselves.
    required = int(estimate.total_bytes * (1.0 + float(headroom_ratio)))
    if free_bytes >= required:
        return
    else:
        pass
    slot_required = estimate.bytes_per_slot * (1.0 + float(headroom_ratio))
    fit_slots = max(int(free_bytes // max(slot_required, 1.0)), 0)
    raise ValueError(
        "dots.tts acoustic-tail admission failed at startup: estimated pools need "
        f"{gib(required):.2f} GiB "
        f"(pools={gib(estimate.total_bytes):.2f} GiB + "
        f"{headroom_ratio:.0%} headroom for graphs/workspace) but only "
        f"{gib(free_bytes):.2f} GiB is free on {device} "
        f"(device total {gib(total_bytes):.2f} GiB). "
        f"Configured slots={estimate.num_slots} patch_capacity={estimate.patch_capacity} "
        f"nfe={estimate.nfe} dtype={estimate.dtype}. "
        "Lower max_running_requests and/or max_generate_length "
        f"(about {fit_slots} full-length slot(s) would fit at this capacity). "
        "Parameters are not changed automatically."
    )


@dataclass
class CapturedTailGraph:
    graph: ReplayableGraph
    inputs: dict[str, torch.Tensor]
    output: torch.Tensor
    indices: torch.Tensor
    direct: bool


TailGraphs = dict[int | tuple[int, int, bool], CapturedTailGraph]


def batched_causal_update_mask(
    *,
    capacity_tokens: int,
    valid_persistent: torch.Tensor,
    prev_len: int,
    current_len: int,
) -> torch.Tensor:
    """Mask a fresh query block appended after variable-length cached rows."""
    q_len = int(prev_len) + int(current_len)
    device = valid_persistent.device
    total_kv = int(capacity_tokens) + q_len
    kv_idx = torch.arange(total_kv, device=device)
    q_idx = torch.arange(q_len, device=device).reshape(q_len, 1)
    tail_idx = kv_idx.reshape(1, total_kv) - int(capacity_tokens)
    prev_causal = (tail_idx >= 0) & (tail_idx < int(prev_len)) & (tail_idx <= q_idx)
    tail = torch.where(q_idx < int(prev_len), prev_causal, tail_idx >= 0)
    past = kv_idx.reshape(1, 1, total_kv) < valid_persistent.reshape(-1, 1, 1)
    return (past | tail.unsqueeze(0)).unsqueeze(1)


def rotary_cos_sin(
    rotary: nn.Module, starts: torch.Tensor, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build rotary angles from per-slot start positions."""
    offsets = torch.arange(length, device=starts.device, dtype=torch.float32)
    embedding = rotary(starts.reshape(-1, 1).float() + offsets)
    return embedding.cos(), embedding.sin()


class DotsTtsAcousticTail:
    """Slot-pooled DiT and patch encoder for one running batch."""

    encoder_conv_tail: torch.Tensor
    window: torch.Tensor
    all_mods: torch.Tensor
    dit_mask: torch.Tensor
    encoder_mask: torch.Tensor
    dit_k: torch.Tensor
    dit_v: torch.Tensor
    encoder_k: torch.Tensor
    encoder_v: torch.Tensor
    dit_scratch_k: torch.Tensor
    dit_scratch_v: torch.Tensor
    encoder_scratch_k: torch.Tensor
    encoder_scratch_v: torch.Tensor

    def __init__(
        self,
        *,
        dit: nn.Module,
        coordinate_proj: nn.Module,
        latent_proj: nn.Module,
        patch_encoder: nn.Module,
        spec: DotsTtsTailSpec,
        device: torch.device,
        dtype: torch.dtype,
        optimize: bool = False,
        null_hidden_row: torch.Tensor | None = None,
    ) -> None:
        import_dots_tts()
        from dots_tts.modules.backbone.inference_utils import fuse_qkv_projection

        if spec.mode == "flow_matching" and null_hidden_row is None:
            raise ValueError("dots.tts flow matching requires null_hidden_row")
        else:
            pass
        self.null_hidden_row = null_hidden_row
        context_buckets = tuple(
            patches
            for patches in GRAPH_CONTEXT_PATCH_BUCKETS
            if patches < spec.patch_capacity
        )
        capture_graphs = (
            optimize
            and device.type in GRAPH_CAPTURE_DEVICE_TYPES
            and bool(context_buckets)
        )
        batch_buckets = spec.capture_batch_buckets
        self.padding_slot_id = (
            spec.num_slots
            if capture_graphs and len(batch_buckets) < max(batch_buckets, default=0)
            else None
        )
        self.spec = spec
        self.device = device
        self.dtype = dtype
        self.dit = dit
        self.coordinate_proj = coordinate_proj
        self.latent_proj = latent_proj
        self.encoder = patch_encoder
        for layer in patch_encoder.encoder.layers:
            fuse_qkv_projection(layer.attn)
        self.encoder_step = SemanticEncoderDecodeStep(patch_encoder).eval()

        dit_attention = dit.blocks[0].attn
        self.dit_layers = len(dit.blocks)
        self.dit_rotary = dit_attention.rotary
        self.dit_heads = int(dit_attention.num_heads)
        self.dit_head_dim = int(dit_attention.head_dim)
        encoder_attention = patch_encoder.encoder.layers[0].attn
        self.encoder_layers = len(patch_encoder.encoder.layers)
        self.encoder_rotary = (
            encoder_attention.rotary if encoder_attention.rotary_bias else None
        )
        if self.device.type == "npu":
            self.dit_rotary.forward = MethodType(rotary_forward, self.dit_rotary)
        else:
            pass
        self.encoder_block = int(patch_encoder.out_ds_rate)
        self.encoder_heads = int(encoder_attention.num_heads)
        self.encoder_head_dim = int(encoder_attention.head_dim)

        self.use_cached_attention = optimize and supports_cached_attention(
            device,
            dtype,
            (self.dit_head_dim, self.encoder_head_dim),
            max(2 * spec.unit_len, self.encoder_block),
        )
        self.mods_width = int(dit.fused_adaln[-1].out_features)
        self.allocate_pools(self.mods_width)
        if spec.mode == "flow_matching":
            self.times = torch.arange(spec.nfe, device=device, dtype=dtype) / spec.nfe
            self.durations = torch.full_like(self.times, 1.0 / spec.nfe)
            with torch.no_grad():
                self.unconditional_mods = self.dit.build_mods(self.times)
        else:
            grid = torch.linspace(0.0, 1.0, spec.nfe + 1, device=device, dtype=dtype)
            self.durations = grid[1:] - grid[:-1]
            self.times = grid[:-1]
        if self.use_cached_attention:
            pass
        else:
            self.dit_layer_index = torch.arange(self.dit_layers, device=device)
            self.encoder_layer_index = torch.arange(self.encoder_layers, device=device)
        self.fm_sequence_lengths = [0] * spec.num_slots
        self.encoder_seq_len = [0] * spec.num_slots
        self.generators: list[torch.Generator | None] = [None] * spec.num_slots
        self.free_slots = list(range(spec.num_slots))
        self.dit_graphs: TailGraphs = {}
        self.encoder_graphs: TailGraphs = {}
        self.graph_pool: tuple[int, int] | None = None
        self.capture_stream: torch.Stream | None = None
        self.graph_replays: Counter[str] = Counter()
        self.graph_misses: Counter[str] = Counter()
        self.misses_by_shape: Counter[tuple[str, int, int]] = Counter()
        self.direct_by_shape: Counter[tuple[str, int, int]] = Counter()
        self.dit_contiguous_view_steps = 0
        self.tail_steps = 0
        self.dit_index_ring = PinnedHostRing(
            2 * spec.num_slots * spec.branch_count, torch.long, device
        )
        self.encoder_index_ring = PinnedHostRing(2 * spec.num_slots, torch.long, device)
        if capture_graphs:
            self.capture_cuda_graphs(batch_buckets, context_buckets)
        else:
            pass

    def pool_memory_estimate(self, mods_width: int) -> AcousticPoolMemoryEstimate:
        return estimate_acoustic_pool_bytes(
            spec=self.spec,
            dit_layers=self.dit_layers,
            dit_heads=self.dit_heads,
            dit_head_dim=self.dit_head_dim,
            encoder_layers=self.encoder_layers,
            encoder_heads=self.encoder_heads,
            encoder_head_dim=self.encoder_head_dim,
            encoder_block=self.encoder_block,
            encoder_conv_channels=int(self.encoder.ds_proj.in_channels),
            encoder_conv_padding=int(self.encoder.ds_proj.left_padding),
            mods_width=int(mods_width),
            dtype=self.dtype,
            has_padding_slot=self.padding_slot_id is not None,
            use_cached_attention=self.use_cached_attention,
        )

    def allocated_pool_bytes(self) -> int:
        return sum(int(tensor.nbytes) for tensor in self.pool_tensors)

    def allocate_pools(self, mods_width: int) -> None:
        spec = self.spec
        estimate = self.pool_memory_estimate(mods_width)
        free_bytes = total_bytes = None
        if self.device.type != "cpu":
            device_module = torch.get_device_module(self.device)
            free_bytes, total_bytes = device_module.mem_get_info(self.device)
        else:
            pass
        device_memory = (
            f" device_free={gib(free_bytes):.2f} GiB device_total={gib(total_bytes):.2f} GiB"
            if free_bytes is not None and total_bytes is not None
            else ""
        )
        logger.info(
            f"dots.tts acoustic pools (estimate): slots={estimate.num_slots} nfe={estimate.nfe} "
            f"patch_capacity={estimate.patch_capacity} dtype={estimate.dtype} total={gib(estimate.total_bytes):.2f} GiB "
            f"(dit_kv={gib(estimate.dit_kv_bytes):.2f} encoder_kv={gib(estimate.encoder_kv_bytes):.2f} "
            f"scratch={gib(estimate.scratch_bytes):.2f} aux={gib(estimate.aux_bytes):.2f}){device_memory}"
        )
        validate_acoustic_pool_memory(estimate, device=self.device)

        self.pool_tensors: list[torch.Tensor] = []
        for name, (shape, dtype) in estimate.tensor_specs.items():
            tensor = torch.zeros(shape, device=self.device, dtype=dtype)
            setattr(self, name, tensor)
            self.pool_tensors.append(tensor)
        logger.info(
            f"dots.tts acoustic pools allocated: {gib(self.allocated_pool_bytes()):.2f} GiB across {len(self.pool_tensors)} tensors "
            f"(slots={spec.num_slots} patch_capacity={spec.patch_capacity} "
            f"dit_kv_rows={self.dit_k.size(2)} encoder_kv_slots={self.encoder_k.size(1)} "
            f"bytes={estimate.total_bytes})"
        )

    def acquire_slot(self) -> int:
        if not self.free_slots:
            # note (guozhihao-224): slot exhaustion is an admission failure, not a
            # cue to resize the pool under a live request.
            in_use = int(self.spec.num_slots)
            raise RuntimeError(
                "dots.tts acoustic tail admission failed: ran out of slots "
                f"({in_use}/{in_use} in use). Lower client concurrency or "
                "raise max_running_requests; the engine does not silently shrink capacity."
            )
        else:
            pass
        slot = heapq.heappop(self.free_slots)
        self.fm_sequence_lengths[slot] = 0
        self.encoder_seq_len[slot] = 0
        self.generators[slot] = None
        self.encoder_conv_tail[slot].zero_()
        branches = self.spec.branch_count
        self.window[slot * branches : (slot + 1) * branches].zero_()
        return slot

    @property
    def has_captured_graphs(self) -> bool:
        return bool(self.dit_graphs or self.encoder_graphs)

    def log_graph_counters(self, level: int = logging.INFO) -> None:
        # note (Dayuxiaoshui): the counters answer whether serving shapes hit
        # the captured buckets. Without captured graphs every step is a miss
        # by construction, so the line would only restate the eager backend.
        if not self.has_captured_graphs or not logger.isEnabledFor(level):
            return
        else:
            pass
        logger.log(
            level,
            f"dots.tts tail graph counters: steps={self.tail_steps} "
            f"{self.spec.mode}_replays={self.graph_replays[self.spec.mode]} "
            f"{self.spec.mode}_misses={self.graph_misses[self.spec.mode]} "
            f"semantic_encoder_replays={self.graph_replays['semantic_encoder']} "
            f"semantic_encoder_misses={self.graph_misses['semantic_encoder']} "
            f"top_misses(stage,batch,tokens)={self.misses_by_shape.most_common(5)} "
            f"top_direct(stage,batch,tokens)={self.direct_by_shape.most_common(5)}",
        )

    def note_decode_cycle(self) -> None:
        # note (db-ol): one cycle is one batched sample and encode round, so
        # both graph counters are current when the periodic line fires.
        self.tail_steps += 1
        if self.tail_steps % TAIL_STEP_LOG_INTERVAL == 0:
            # note (Dayuxiaoshui): at concurrency 16 this fires every ~5 s;
            # the shutdown line carries the totals at INFO.
            self.log_graph_counters(logging.DEBUG)
        else:
            pass

    def release_slot(self, slot: int) -> None:
        slot = int(slot)
        if slot in self.free_slots:
            return
        else:
            pass
        self.fm_sequence_lengths[slot] = 0
        self.encoder_seq_len[slot] = 0
        self.generators[slot] = None
        heapq.heappush(self.free_slots, slot)

    def initialize_slot_rng(self, slot: int, rng: int | torch.Tensor | None) -> None:
        if rng is None:
            return
        else:
            pass
        generator = torch.Generator(device=self.device)
        if isinstance(rng, torch.Tensor):
            generator.set_state(rng.detach().cpu())
        else:
            generator.manual_seed(int(rng))
        self.generators[int(slot)] = generator

    def slot_rng_state(self, slot: int) -> torch.Tensor | None:
        generator = self.generators[int(slot)]
        return None if generator is None else generator.get_state().clone()

    def build_slot_modulations(
        self, speaker_conditioning: torch.Tensor | None
    ) -> torch.Tensor:
        if self.spec.mode == "meanflow":
            return self.dit.build_mods(
                self.times, duration=self.durations, g_cond=speaker_conditioning
            )
        else:
            conditional = (
                self.unconditional_mods
                if speaker_conditioning is None
                else self.dit.build_mods(self.times, g_cond=speaker_conditioning)
            )
            return torch.stack((conditional, self.unconditional_mods), dim=1)

    def expand_solver_branches(self, projected: torch.Tensor) -> torch.Tensor:
        if self.spec.mode == "flow_matching":
            return projected.repeat_interleave(self.spec.branch_count, dim=0)
        else:
            return projected

    def branch_slot_list(self, slots: list[int]) -> list[int]:
        if self.spec.branch_count == 2:
            return [row for slot in slots for row in (2 * slot, 2 * slot + 1)]
        else:
            return list(slots)

    def branch_indices(self, slots: list[int]) -> torch.Tensor:
        return torch.tensor(
            self.branch_slot_list(slots), device=self.device, dtype=torch.long
        )

    @torch.no_grad()
    def encode_prompt_patches(
        self, slot: int, prompt_latents: torch.Tensor
    ) -> torch.Tensor:
        encoder = self.encoder
        value = encoder.in_proj(
            encoder._downsample(prompt_latents)
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        tokens = int(value.size(1))
        if tokens > int(self.encoder_k.size(3)):
            raise ValueError(
                f"dots.tts prompt encoder needs {tokens} tokens, capacity is "
                f"{int(self.encoder_k.size(3))}"
            )
        else:
            pass
        rotary = None
        if self.encoder_rotary is not None:
            positions = torch.arange(
                tokens, device=value.device, dtype=torch.float32
            ).reshape(1, tokens)
            embedding = self.encoder_rotary(positions)
            rotary = embedding.cos(), embedding.sin()
        else:
            pass
        with attention_context(self.device):
            for layer_index, layer in enumerate(encoder.encoder.layers):
                output, key, item = project_attention(
                    layer.attn,
                    layer.attn_norm(value),
                    num_heads=self.encoder_heads,
                    head_dim=self.encoder_head_dim,
                    rotary_cos=None if rotary is None else rotary[0],
                    rotary_sin=None if rotary is None else rotary[1],
                    is_causal=True,
                )
                self.encoder_k[layer_index, slot, :, :tokens].copy_(key[0])
                self.encoder_v[layer_index, slot, :, :tokens].copy_(item[0])
                value = value + output
                value = value + layer.ffn(layer.ffn_norm(value))
        left_padding = int(encoder.ds_proj.left_padding)
        self.encoder_conv_tail[slot].copy_(
            prompt_latents.transpose(1, 2)[0, :, -left_padding:]
        )
        self.encoder_seq_len[slot] = tokens
        return encoder._project_embeddings(value)[
            0
        ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    @torch.no_grad()
    def seed_fm_history(
        self, slot: int, *, fm_rows: torch.Tensor, all_mods: torch.Tensor
    ) -> None:
        spec = self.spec
        if not 0 <= slot < spec.num_slots:
            raise ValueError("Acoustic slot outside request pool")
        else:
            pass
        total = int(fm_rows.size(0))
        if total % spec.unit_len or total > spec.patch_capacity * spec.unit_len:
            raise ValueError(
                "dots.tts prompt flow history must fit the tail in whole patches"
            )
        else:
            pass
        branch_start = slot * spec.branch_count
        branch_rows = slice(branch_start, branch_start + spec.branch_count)
        history = fm_rows.unsqueeze(0)
        if spec.mode == "flow_matching":
            unconditional = fm_rows.clone()
            unconditional[:: spec.unit_len] = self.null_hidden_row
            history = torch.stack((fm_rows, unconditional))
        else:
            pass
        self.all_mods[:, branch_rows] = all_mods.reshape(
            spec.nfe, spec.branch_count, -1
        )
        self.fm_sequence_lengths[slot] = total
        if spec.history_tokens:
            self.full_history[branch_rows, :total] = history
        else:
            pass
        if total == 0 or total > spec.dit_cache_tokens:
            return
        else:
            pass
        persistent = total - spec.unit_len
        self.window[branch_rows] = history[:, persistent:]
        if persistent == 0:
            return
        else:
            pass
        self.history_forward(history[:, :persistent], branch_rows)

    @torch.no_grad()
    def history_forward(self, prefix: torch.Tensor, branch_rows: slice) -> None:
        spec = self.spec
        prefix_tokens = prefix.size(1)
        positions = torch.arange(
            prefix_tokens, device=prefix.device, dtype=torch.float32
        ).unsqueeze(0)
        rotary = self.dit_rotary(positions)
        cosine, sine = rotary.cos(), rotary.sin()
        # note (0xtoward): Bound activation memory on long re-prefills without splitting CFG pairs.
        steps_per_batch = max(
            1, HISTORY_TOKEN_BUDGET // (spec.branch_count * prefix_tokens)
        )

        with attention_context(self.device):
            for start in range(0, spec.nfe, steps_per_batch):
                step_count = min(steps_per_batch, spec.nfe - start)
                steps = slice(start, start + step_count)
                batch_shape = (step_count, spec.branch_count)

                def seed_layer(
                    layer_index: int, block: nn.Module, value: torch.Tensor
                ) -> torch.Tensor:
                    output, key, item = project_attention(
                        block.attn,
                        value,
                        num_heads=self.dit_heads,
                        head_dim=self.dit_head_dim,
                        rotary_cos=cosine,
                        rotary_sin=sine,
                        is_causal=True,
                    )
                    self.dit_k[
                        steps, layer_index, branch_rows, :, :prefix_tokens
                    ].copy_(key.unflatten(0, batch_shape))
                    self.dit_v[
                        steps, layer_index, branch_rows, :, :prefix_tokens
                    ].copy_(item.unflatten(0, batch_shape))
                    return output

                self.dit.run_modulated_blocks(
                    x=prefix.repeat(step_count, 1, 1),
                    all_mods=self.all_mods[steps, branch_rows].flatten(0, 1),
                    attention=seed_layer,
                )

    def validate_slots(self, slots: list[int]) -> None:
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("Acoustic batch requires distinct live slots")
        elif min(slots) < 0 or max(slots) >= self.spec.num_slots:
            raise ValueError("Acoustic slot outside request pool")
        else:
            pass

    @torch.no_grad()
    def sample_patches(
        self,
        slots: list[int],
        *,
        fm_hidden_rows: torch.Tensor,
        guidance_scales: torch.Tensor | None = None,
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Advance each slot with its sampled patch or the supplied silence patch."""
        spec = self.spec
        self.validate_slots(slots)
        history_token_counts = [self.fm_sequence_lengths[slot] for slot in slots]
        longest_history_tokens = max(history_token_counts)
        if longest_history_tokens + spec.unit_len > spec.patch_capacity * spec.unit_len:
            raise RuntimeError("dots.tts flow history exceeded patch capacity")
        else:
            pass
        noise = self.sample_noise(slots)
        if spec.mode == "flow_matching":
            assert guidance_scales is not None
            guidance_scales = guidance_scales.to(noise)
        else:
            pass
        if (
            min(history_token_counts) > 0
            and longest_history_tokens <= spec.dit_cache_tokens
        ):
            latent = self.sample_cached_patches(
                slots,
                fm_hidden_rows,
                noise,
                guidance_scales,
                preroll_patches,
            )
        else:
            latent = self.sample_session_groups(
                slots,
                history_token_counts,
                self.branch_indices(slots),
                fm_hidden_rows,
                noise,
                guidance_scales,
                preroll_patches or {},
            )
        if spec.history_tokens:
            branch_rows = self.branch_indices(slots)
            starts = torch.tensor(
                history_token_counts, device=self.device
            ).repeat_interleave(spec.branch_count)
            positions = starts[:, None] + torch.arange(
                spec.unit_len, device=self.device
            )
            self.full_history[branch_rows[:, None], positions] = self.window[
                branch_rows
            ]
        else:
            pass
        for slot in slots:
            self.fm_sequence_lengths[slot] += spec.unit_len
        return latent

    def sample_session_groups(
        self,
        slots: list[int],
        history_token_counts: list[int],
        branch_rows: torch.Tensor,
        fm_hidden_rows: torch.Tensor,
        noise: torch.Tensor,
        guidance_scales: torch.Tensor | None,
        preroll_patches: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Group empty and over-cache histories by length, keeping cached rows batched."""
        spec = self.spec
        row_indices_by_history_length: dict[int | None, list[int]] = {}
        for index, history_token_count in enumerate(history_token_counts):
            row_indices_by_history_length.setdefault(
                (
                    None
                    if 0 < history_token_count <= spec.dit_cache_tokens
                    else history_token_count
                ),
                [],
            ).append(index)
        sampled_patches = torch.empty_like(noise)
        for (
            history_token_count,
            group_row_indices,
        ) in row_indices_by_history_length.items():
            group_branch_rows = branch_rows.view(-1, spec.branch_count)[
                group_row_indices
            ].flatten()
            flow_hidden_states = fm_hidden_rows[group_row_indices]
            group_guidance_scales = (
                guidance_scales[group_row_indices]
                if guidance_scales is not None
                else None
            )
            group_preroll_patches = {
                row: preroll_patches[index]
                for row, index in enumerate(group_row_indices)
                if index in preroll_patches
            }
            latent = noise[group_row_indices]
            if history_token_count is None:
                sampled_patches[group_row_indices] = self.sample_cached_patches(
                    [slots[index] for index in group_row_indices],
                    flow_hidden_states,
                    latent,
                    group_guidance_scales,
                    group_preroll_patches,
                )
                continue
            else:
                pass
            flow_hidden_states = self.branch_hidden(flow_hidden_states)
            if group_guidance_scales is not None:
                group_guidance_scales = group_guidance_scales.reshape(-1, 1, 1)
            else:
                pass
            if len(group_preroll_patches) != len(group_row_indices):
                prefix = torch.cat(
                    (
                        self.full_history[group_branch_rows, :history_token_count],
                        flow_hidden_states,
                    ),
                    dim=1,
                )
                positions = torch.arange(
                    history_token_count + spec.unit_len,
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(0)
                mask = (positions[:, :, None] >= positions[:, None, :]) | (
                    positions[:, :, None] >= history_token_count
                )
                with attention_context(self.device):
                    for ode_index in range(spec.nfe):
                        projected = self.expand_solver_branches(
                            self.coordinate_proj(latent)
                        )
                        velocity = self.dit.run_blocks(
                            x=torch.cat((prefix, projected), dim=1),
                            all_mods=self.all_mods[ode_index, group_branch_rows],
                            attn_mask=mask,
                            pos_ids=positions,
                        )[:, -spec.latent_patch_size :]
                        latent = self.advance_latent(
                            latent, velocity, ode_index, group_guidance_scales
                        )
            else:
                pass
            sampled_patches[group_row_indices] = self.carry_window(
                group_branch_rows, flow_hidden_states, latent, group_preroll_patches
            )
        return sampled_patches

    def sample_cached_patches(
        self,
        slots: list[int],
        fm_hidden_rows: torch.Tensor,
        noise: torch.Tensor,
        guidance_scales: torch.Tensor | None,
        preroll_patches: dict[int, torch.Tensor] | None,
    ) -> torch.Tensor:
        spec = self.spec
        persistent = [self.fm_sequence_lengths[slot] - spec.unit_len for slot in slots]
        capacity = max(persistent)
        rows = len(slots)
        start_slot = contiguous_slot_start(slots)
        graph = (
            None
            if preroll_patches
            else self.select_graph(
                spec.mode, self.dit_graphs, rows, capacity, start_slot
            )
        )
        indices = self.stage_indices(graph, slots, persistent, is_dit=True)
        if graph is None:
            latent = self.sample_patches_core(
                indices[0],
                indices[1],
                capacity,
                fm_hidden_rows,
                noise,
                guidance_scales=guidance_scales,
                start_slot=start_slot,
                aligned=min(persistent) == capacity,
                preroll_patches=preroll_patches,
            )
        else:
            graph.inputs["hidden"][:rows].copy_(fm_hidden_rows)
            graph.inputs["noise"][:rows].copy_(noise)
            if "guidance_scales" in graph.inputs:
                assert guidance_scales is not None
                graph.inputs["guidance_scales"][:rows].copy_(guidance_scales)
            else:
                pass
            graph.graph.replay()
            latent = graph.output[:rows].clone()
            self.graph_replays[spec.mode] += 1
            if self.graph_replays[spec.mode] == 1:
                logger.info(f"dots.tts batched {spec.mode} CUDA graph replay is active")
            else:
                pass
        return latent

    def advance_latent(
        self,
        latent: torch.Tensor,
        velocity: torch.Tensor,
        ode_index: int,
        guidance_scales: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.spec.mode == "flow_matching":
            assert guidance_scales is not None
            conditional, unconditional = velocity[0::2], velocity[1::2]
            velocity = conditional + guidance_scales * (conditional - unconditional)
        else:
            pass
        return latent + self.durations[ode_index] * velocity

    def branch_hidden(self, fm_hidden_rows: torch.Tensor) -> torch.Tensor:
        if self.spec.mode == "flow_matching":
            fm_hidden_rows = torch.stack(
                (fm_hidden_rows, self.null_hidden_row.expand_as(fm_hidden_rows)), dim=1
            ).flatten(0, 1)
        else:
            pass
        return fm_hidden_rows.unsqueeze(1).to(self.dtype)

    def carry_window(
        self,
        active: torch.Tensor | slice,
        hidden: torch.Tensor,
        latent: torch.Tensor,
        preroll_patches: dict[int, torch.Tensor] | None,
        cache_rows: CacheRows | None = None,
    ) -> torch.Tensor:
        if preroll_patches:
            for row, patch in preroll_patches.items():
                latent[row] = patch.to(latent).reshape_as(latent[row])
        else:
            pass
        projected = self.expand_solver_branches(self.latent_proj(latent).to(self.dtype))
        window = torch.cat((hidden, projected), dim=1)
        if cache_rows is not None and self.padding_slot_id is not None:
            store_live_state(self.window, window, cache_rows)
        else:
            self.window[active] = window
        return latent

    def sample_patches_core(
        self,
        slot_index: torch.Tensor,
        persistent_index: torch.Tensor,
        capacity: int,
        fm_hidden_rows: torch.Tensor,
        latent: torch.Tensor,
        *,
        guidance_scales: torch.Tensor | None = None,
        start_slot: int | None = None,
        aligned: bool = False,
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        spec = self.spec
        rows = int(slot_index.numel())
        unit = spec.unit_len
        query_len = 2 * unit
        if spec.mode == "flow_matching":
            assert guidance_scales is not None
            guidance_scales = guidance_scales.reshape(-1, 1, 1)
        else:
            pass
        hidden = self.branch_hidden(fm_hidden_rows)
        if start_slot is not None:
            first_row = start_slot * spec.branch_count
            active = slice(first_row, first_row + rows)
            mods = self.all_mods[:, active]
        else:
            active = slot_index
            mods = self.all_mods.index_select(1, slot_index)
        previous = self.window[active]
        latent_slice = slice(
            unit + spec.hidden_patch_size,
            unit + spec.hidden_patch_size + spec.latent_patch_size,
        )
        cos, sin = rotary_cos_sin(self.dit_rotary, persistent_index, query_len)
        if self.use_cached_attention:
            real_rows = spec.num_slots * spec.branch_count
            cache_rows = CacheRows(
                slot_index, persistent_index, slot_index < real_rows, real_rows, unit
            )
            mask = promote_positions = None
        else:
            cache_rows = None
            mask = self.dit_mask[:rows, :, :, : capacity + query_len]
            self.fill_mask(mask, capacity, persistent_index, unit, unit)
            token_index = persistent_index.reshape(1, rows, 1) + torch.arange(
                unit, device=self.device
            ).reshape(1, 1, unit)
            layer_index = self.dit_layer_index.reshape(self.dit_layers, 1, 1)
            batch_index = slot_index.reshape(1, rows, 1)
            promote_positions = (
                token_index[0] if start_slot is not None and not aligned else None
            )
            promote = slice(capacity, capacity + unit)
        run_blocks = (
            partial(run_modulated_blocks, self.dit)
            if cache_rows is not None
            and self.device.type == "cuda"
            and is_cuda_platform()
            else self.dit.run_modulated_blocks
        )
        with attention_context(self.device):
            for ode_index in range(spec.nfe):
                if cache_rows is not None:
                    keys, values = self.dit_k[ode_index], self.dit_v[ode_index]
                elif start_slot is not None:
                    keys = self.dit_k[ode_index, :, active, :, : capacity + query_len]
                    values = self.dit_v[ode_index, :, active, :, : capacity + query_len]
                else:
                    keys = self.dit_scratch_k[:, :rows, :, : capacity + query_len]
                    values = self.dit_scratch_v[:, :rows, :, : capacity + query_len]
                    torch.index_select(
                        self.dit_k[ode_index, :, :, :, :capacity],
                        1,
                        slot_index,
                        out=keys[:, :, :, :capacity],
                    )
                    torch.index_select(
                        self.dit_v[ode_index, :, :, :, :capacity],
                        1,
                        slot_index,
                        out=values[:, :, :, :capacity],
                    )

                def cached_attention(
                    layer: int, block: nn.Module, value: torch.Tensor
                ) -> torch.Tensor:
                    output, _, _ = project_attention(
                        block.attn,
                        value,
                        num_heads=self.dit_heads,
                        head_dim=self.dit_head_dim,
                        rotary_cos=cos,
                        rotary_sin=sin,
                        kv_buffer=(keys[layer], values[layer]),
                        kv_prefix_len=capacity,
                        promote_positions=promote_positions,
                        attn_mask=mask,
                        cache_rows=cache_rows,
                    )
                    return output

                projected = self.expand_solver_branches(self.coordinate_proj(latent))
                value = torch.cat((previous, hidden, projected), dim=1)
                value, final_mods = run_blocks(
                    x=value,
                    all_mods=mods[ode_index],
                    attention=cached_attention,
                )
                velocity = self.dit.apply_final_layer(
                    value[:, latent_slice], final_mods
                )
                latent = self.advance_latent(
                    latent, velocity, ode_index, guidance_scales
                )
                if cache_rows is None and start_slot is None:
                    self.dit_k[ode_index][layer_index, batch_index, :, token_index] = (
                        keys[:, :, :, promote].permute(0, 1, 3, 2, 4)
                    )
                    self.dit_v[ode_index][layer_index, batch_index, :, token_index] = (
                        values[:, :, :, promote].permute(0, 1, 3, 2, 4)
                    )
                else:
                    pass
        return self.carry_window(active, hidden, latent, preroll_patches, cache_rows)

    @staticmethod
    def fill_mask(
        output: torch.Tensor,
        capacity: int,
        valid: torch.Tensor,
        prev_len: int,
        current_len: int,
    ) -> None:
        output.copy_(
            batched_causal_update_mask(
                capacity_tokens=capacity,
                valid_persistent=valid,
                prev_len=prev_len,
                current_len=current_len,
            )
        )

    def sample_noise(self, slots: list[int]) -> torch.Tensor:
        shape = (self.spec.latent_patch_size, self.spec.latent_dim)
        generators = [self.generators[slot] for slot in slots]
        if all(generator is None for generator in generators):
            return torch.randn(
                (len(slots), *shape), device=self.device, dtype=self.dtype
            )
        else:
            pass
        return torch.cat(
            [
                torch.randn(
                    (1, *shape),
                    generator=generator,
                    device=self.device,
                    dtype=self.dtype,
                )
                for generator in generators
            ]
        )

    @torch.no_grad()
    def encode_feedback(
        self, slots: list[int], latent_patches: torch.Tensor
    ) -> torch.Tensor:
        rows = len(slots)
        block = self.encoder_block
        self.validate_slots(slots)
        starts = [self.encoder_seq_len[slot] for slot in slots]
        capacity = max(starts)
        if capacity + block > int(self.encoder_k.size(3)):
            raise RuntimeError("dots.tts patch-encoder cache overflow")
        else:
            pass
        start_slot = contiguous_slot_start(slots)
        graph = self.select_graph(
            "semantic_encoder", self.encoder_graphs, rows, capacity, start_slot
        )
        indices = self.stage_indices(graph, slots, starts, is_dit=False)
        if graph is None:
            embeddings = self.encode_feedback_core(
                indices[0],
                indices[1],
                capacity,
                latent_patches,
                start_slot=start_slot,
                aligned=min(starts) == capacity,
            )
        else:
            graph.inputs["latent"][:rows].copy_(latent_patches)
            graph.graph.replay()
            embeddings = graph.output[:rows].clone()
            self.graph_replays["semantic_encoder"] += 1
            if self.graph_replays["semantic_encoder"] == 1:
                logger.info(
                    "dots.tts batched semantic-encoder CUDA graph replay is active"
                )
            else:
                pass
        for slot in slots:
            self.encoder_seq_len[slot] += block
        return embeddings

    def encode_feedback_core(
        self,
        slot_index: torch.Tensor,
        start_index: torch.Tensor,
        capacity: int,
        latent_patches: torch.Tensor,
        *,
        start_slot: int | None = None,
        aligned: bool = False,
    ) -> torch.Tensor:
        rows = int(slot_index.numel())
        block = self.encoder_block
        if self.encoder_rotary is None:
            cos = sin = torch.empty(0, device=self.device)
        else:
            cos, sin = rotary_cos_sin(self.encoder_rotary, start_index, block)
        if start_slot is not None:
            active = slice(start_slot, start_slot + rows)
            conv_tail = self.encoder_conv_tail[active]
        else:
            conv_tail = self.encoder_conv_tail.index_select(0, slot_index)
        if self.use_cached_attention:
            limit = self.spec.num_slots
            cache_rows = CacheRows(
                slot_index, start_index, slot_index < limit, limit, block
            )
            keys, values = self.encoder_k, self.encoder_v
            mask = promote_positions = None
        else:
            cache_rows = None
            mask = self.encoder_mask[:rows, :, :, : capacity + block]
            self.fill_mask(mask, capacity, start_index, block, 0)
            token_index = start_index[:, None] + torch.arange(block, device=self.device)
            promote_positions = (
                token_index if start_slot is not None and not aligned else None
            )
            if start_slot is not None:
                keys = self.encoder_k[:, active, :, : capacity + block]
                values = self.encoder_v[:, active, :, : capacity + block]
            else:
                keys = self.encoder_scratch_k[:, :rows, :, : capacity + block]
                values = self.encoder_scratch_v[:, :rows, :, : capacity + block]
                torch.index_select(
                    self.encoder_k[:, :, :, :capacity],
                    1,
                    slot_index,
                    out=keys[:, :, :, :capacity],
                )
                torch.index_select(
                    self.encoder_v[:, :, :, :capacity],
                    1,
                    slot_index,
                    out=values[:, :, :, :capacity],
                )
        with attention_context(self.device):
            embeddings, conv_tail = self.encoder_step(
                latent_patches.to(self.dtype),
                conv_tail,
                (keys, values),
                capacity,
                mask,
                cos,
                sin,
                promote_positions,
                cache_rows,
            )
        if cache_rows is None and start_slot is None:
            layer_index = self.encoder_layer_index.reshape(self.encoder_layers, 1, 1)
            batch_index = slot_index.reshape(1, rows, 1)
            promote = slice(capacity, capacity + block)
            self.encoder_k[layer_index, batch_index, :, token_index] = keys[
                :, :, :, promote
            ].permute(0, 1, 3, 2, 4)
            self.encoder_v[layer_index, batch_index, :, token_index] = values[
                :, :, :, promote
            ].permute(0, 1, 3, 2, 4)
        else:
            pass
        if cache_rows is not None and self.padding_slot_id is not None:
            store_live_state(self.encoder_conv_tail, conv_tail, cache_rows)
        elif start_slot is None:
            self.encoder_conv_tail[slot_index] = conv_tail
        else:
            self.encoder_conv_tail[active].copy_(conv_tail)
        return embeddings.reshape(rows, -1)

    def stage_indices(
        self,
        graph: CapturedTailGraph | None,
        slots: list[int],
        starts: list[int],
        *,
        is_dit: bool,
    ) -> torch.Tensor:
        slots, starts = self.pad_graph_rows(graph, slots, starts)
        if is_dit and self.spec.branch_count == 2:
            slots = self.branch_slot_list(slots)
            starts = [start for start in starts for _ in range(2)]
        else:
            pass
        ring = self.dit_index_ring if is_dit else self.encoder_index_ring
        return ring.upload([slots, starts], graph.indices if graph else None)

    def pad_graph_rows(
        self, graph: CapturedTailGraph | None, slots: list[int], starts: list[int]
    ) -> tuple[list[int], list[int]]:
        if graph is None or graph.output.size(0) == len(slots):
            return slots, starts
        else:
            assert self.padding_slot_id is not None
            padding = graph.output.size(0) - len(slots)
            return slots + [self.padding_slot_id] * padding, starts + [0] * padding

    def select_graph(
        self,
        stage: str,
        graphs: TailGraphs,
        rows: int,
        capacity: int,
        start_slot: int | None,
    ) -> CapturedTailGraph | None:
        if self.use_cached_attention:
            limit = self.spec.num_slots if self.padding_slot_id is not None else rows
            for batch in self.spec.capture_batch_buckets:
                if rows <= batch <= limit and batch in graphs:
                    return graphs[batch]
                else:
                    pass
            self.graph_misses[stage] += 1
            self.misses_by_shape[stage, rows, capacity] += 1
            return None
        else:
            pass
        direct = rows == self.spec.num_slots and start_slot == 0
        max_rows = self.spec.num_slots if self.padding_slot_id is not None else rows
        bucket = min(
            (
                key
                for key in graphs
                if key[2] == direct
                and rows <= key[0] <= max_rows
                and key[1] >= capacity
            ),
            default=None,
        )
        shape = (stage, rows, capacity)
        if bucket is None:
            self.graph_misses[stage] += 1
            self.misses_by_shape[shape] += 1
        else:
            pass
        if direct or (bucket is None and start_slot is not None):
            self.direct_by_shape[shape] += 1
            if stage == self.spec.mode:
                self.dit_contiguous_view_steps += self.spec.nfe
            else:
                pass
        else:
            pass
        return None if bucket is None else graphs[bucket]

    @torch.no_grad()
    def capture_cuda_graphs(
        self, batch_buckets: tuple[int, ...], context_buckets: tuple[int, ...]
    ) -> None:
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc

        if self.use_cached_attention:
            capture_shapes = [(batch, False) for batch in reversed(batch_buckets)]
            context_buckets = (0,)
        elif self.spec.num_slots > 1:
            capture_shapes = (
                [(self.spec.num_slots, True)]
                if self.spec.max_graph_batch is None
                or self.spec.num_slots <= self.spec.max_graph_batch
                else []
            )
            capture_shapes.extend((batch, False) for batch in reversed(batch_buckets))
        else:
            capture_shapes = [(1, True)]
        encoder_context_buckets = context_buckets
        max_cached_patches = self.spec.dit_cache_tokens // self.spec.unit_len - 1
        dit_context_buckets = {
            patch_count
            for patch_count in context_buckets
            if patch_count <= max_cached_patches
        }
        if (
            not self.use_cached_attention
            and self.spec.dit_patch_capacity is not None
            and 0 < max_cached_patches < max(GRAPH_CONTEXT_PATCH_BUCKETS)
            and max_cached_patches < self.spec.patch_capacity
        ):
            dit_context_buckets.add(max_cached_patches)
        else:
            pass
        start = time.perf_counter()
        device_module = torch.get_device_module(self.device)
        graph_backend = current_platform.get_device_graph_backend(self.device)
        assert graph_backend is not None, f"{self.device} has no graph backend"
        before = device_module.mem_get_info(self.device)[0]

        current_stream = device_module.current_stream(self.device)
        self.capture_stream = device_module.Stream(device=self.device)
        self.capture_stream.wait_stream(current_stream)
        self.graph_pool = graph_backend.graph_pool_handle()
        with (
            device_module.device(self.device),
            freeze_gc(enable_cudagraph_gc=False),
            device_module.stream(self.capture_stream),
        ):
            for batch_size, direct in capture_shapes:
                for patches in sorted(dit_context_buckets, reverse=True):
                    self.capture_graph(
                        graph_backend,
                        self.dit_graphs,
                        batch_size,
                        patches * self.spec.unit_len,
                        kind="dit",
                        direct=direct,
                    )
                for patches in reversed(encoder_context_buckets):
                    self.capture_graph(
                        graph_backend,
                        self.encoder_graphs,
                        batch_size,
                        patches * self.encoder_block,
                        kind="semantic_encoder",
                        direct=direct,
                    )
        current_stream.wait_stream(self.capture_stream)
        device_module.synchronize(self.device)
        logger.info(
            f"dots.tts acoustic-tail CUDA graphs: {self.spec.mode}={len(self.dit_graphs)} "
            f"semantic_encoder={len(self.encoder_graphs)} batch_buckets={batch_buckets} "
            f"dit_context_patch_buckets={sorted(dit_context_buckets)} encoder_context_patch_buckets={encoder_context_buckets}"
            f" cached_attention={self.use_cached_attention} "
            f"elapsed={time.perf_counter() - start:.2f}s used={gib(before - device_module.mem_get_info(self.device)[0]):.2f} GiB"
        )

    def capture_graph(
        self,
        graph_backend: DeviceGraphBackend,
        destination: TailGraphs,
        batch_size: int,
        capacity: int,
        *,
        kind: Literal["dit", "semantic_encoder"],
        direct: bool,
    ) -> None:
        key = (
            batch_size if self.use_cached_attention else (batch_size, capacity, direct)
        )
        rows = batch_size * self.spec.branch_count if kind == "dit" else batch_size
        indices = torch.empty((2, rows), device=self.device, dtype=torch.long)
        torch.arange(rows, out=indices[0])
        indices[1].fill_(capacity)
        slots, starts = indices.unbind()
        latent = torch.zeros(
            batch_size,
            self.spec.latent_patch_size,
            self.spec.latent_dim,
            device=self.device,
            dtype=self.dtype,
        )
        inputs: dict[str, torch.Tensor] = {"slots": slots, "starts": starts}
        if kind == "dit":
            inputs["hidden"] = latent.new_zeros((batch_size, self.spec.fm_hidden_size))
            inputs["noise"] = latent
            if self.spec.mode == "flow_matching":
                inputs["guidance_scales"] = torch.ones(
                    batch_size,
                    device=self.device,
                    dtype=self.dtype,
                )
            else:
                pass
            run = partial(
                self.sample_patches_core,
                inputs["slots"],
                inputs["starts"],
                capacity,
                inputs["hidden"],
                inputs["noise"],
                guidance_scales=inputs.get("guidance_scales"),
                start_slot=0 if direct else None,
            )
        else:
            inputs["latent"] = latent
            run = partial(
                self.encode_feedback_core,
                inputs["slots"],
                inputs["starts"],
                capacity,
                inputs["latent"],
                start_slot=0 if direct else None,
            )

        for _ in range(2):
            run()
        self.capture_stream.synchronize()
        graph: ReplayableGraph | None = None
        try:
            with graph_backend.capture(
                pool=self.graph_pool,
                stream=self.capture_stream,
                thread_local_errors=True,
            ) as graph:
                output = run()
            destination[key] = CapturedTailGraph(graph, inputs, output, indices, direct)
        except Exception as exc:
            if graph is not None:
                graph.reset()
            else:
                pass
            self.graph_pool = graph_backend.graph_pool_handle()
            logger.warning(
                f"dots.tts {kind} CUDA graph capture failed for batch={batch_size} "
                f"capacity={capacity} direct={direct}: {exc}; using eager fallback"
            )

    @property
    def backend(self) -> str:
        if self.dit_graphs or self.encoder_graphs:
            return (
                "CUDA graph batched tail with eager fallback "
                f"({self.spec.mode}={len(self.dit_graphs)}, "
                f"semantic_encoder={len(self.encoder_graphs)})"
            )
        else:
            return "fused eager batched tail"


__all__ = [
    "AcousticPoolMemoryEstimate",
    "DotsTtsAcousticTail",
    "DotsTtsTailSpec",
    "batched_causal_update_mask",
    "estimate_acoustic_pool_bytes",
    "fuse_dit_for_inference",
    "validate_acoustic_pool_memory",
]
