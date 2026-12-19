# SPDX-License-Identifier: Apache-2.0
"""Beam-group descriptor packing and install-time eligibility checks for Whisper shared cross-attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    WrapperDispatch,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.models.whisper_asr.shared_cross_attention_kernels import (
    MAX_SHARED_GROUP_WIDTH,
    METADATA_COLUMN_GROUP_SIZE,
    has_triton_support,
)

# note (330205812): Triton tl.dot requires K >= 16; 128 covers Whisper head_dim (64) and standard MHA heads up to 128.
MIN_SUPPORTED_HEAD_DIM = 16
MAX_SUPPORTED_HEAD_DIM = 128


@dataclass(frozen=True, kw_only=True)
class DecodeGroupDescriptor:
    """One active request group sharing a single cached encoder K/V sequence."""

    leader_request_pool_index: int
    encoder_length: int
    row_indices: tuple[int, ...]


def build_decode_group_descriptors(
    schedule_batch: ScheduleBatch,
) -> list[DecodeGroupDescriptor] | None:
    """Group each request leader row with its beam member rows for shared encoder K/V."""
    encoder_lengths_cpu = schedule_batch.encoder_lens_cpu
    request_pool_indices_cpu = schedule_batch.req_pool_indices_cpu
    if encoder_lengths_cpu is None or request_pool_indices_cpu is None:
        return None
    else:
        pass

    beam_tail = schedule_batch.beam_tail
    if beam_tail is not None:
        num_base_rows = int(beam_tail.num_base_rows)
        member_ranges: dict[int, tuple[int, int]] = {
            int(entry.leader_idx): (
                num_base_rows + int(entry.start),
                num_base_rows + int(entry.end),
            )
            for entry in beam_tail.entries
        }
    else:
        num_base_rows = len(schedule_batch.reqs)
        member_ranges = {}

    total_rows = int(request_pool_indices_cpu.numel())
    if num_base_rows <= 0 or len(encoder_lengths_cpu) < num_base_rows:
        return None
    else:
        pass

    request_pool_list = request_pool_indices_cpu.tolist()
    descriptors: list[DecodeGroupDescriptor] = []
    seen_rows: set[int] = set()
    for leader_row in range(num_base_rows):
        encoder_length = int(encoder_lengths_cpu[leader_row])
        member_span = member_ranges.get(leader_row)
        row_indices = [leader_row]
        if member_span is not None:
            member_start, member_end = member_span
            row_indices.extend(range(member_start, member_end))
        else:
            pass
        if encoder_length <= 0 or len(row_indices) > MAX_SHARED_GROUP_WIDTH:
            return None
        else:
            pass
        for row_index in row_indices:
            if row_index < 0 or row_index >= total_rows or row_index in seen_rows:
                return None
            else:
                seen_rows.add(row_index)
        descriptors.append(
            DecodeGroupDescriptor(
                leader_request_pool_index=int(request_pool_list[leader_row]),
                encoder_length=encoder_length,
                row_indices=tuple(row_indices),
            )
        )

    if len(seen_rows) != total_rows:
        return None
    else:
        return descriptors


def write_group_descriptors_to_host_buffer(
    host_buffer: torch.Tensor,
    descriptors: list[DecodeGroupDescriptor],
) -> None:
    """Populate a pinned host staging buffer in bulk from decode group descriptors."""
    num_groups = len(descriptors)
    packed_rows: list[list[int]] = [
        [
            len(descriptor.row_indices),
            descriptor.leader_request_pool_index,
            descriptor.encoder_length,
            *descriptor.row_indices,
            *([0] * (MAX_SHARED_GROUP_WIDTH - len(descriptor.row_indices))),
        ]
        for descriptor in descriptors
    ]
    if num_groups > 0:
        host_buffer[:num_groups].copy_(torch.tensor(packed_rows, dtype=torch.int32))
    else:
        pass
    # note (330205812): zero every inactive group_size slot so padded graph buckets skip stale entries.
    if num_groups < int(host_buffer.shape[0]):
        host_buffer[num_groups:, METADATA_COLUMN_GROUP_SIZE].zero_()
    else:
        pass


def unsupported_cross_attention_layer_reason(
    token_to_kv_pool: MHATokenToKVPool,
    cross_attention_layers: list[RadixAttention],
    *,
    num_heads: int,
    head_dim: int,
) -> str | None:
    """Return why any decoder cross-attention layer is incompatible, or None."""
    for layer in cross_attention_layers:
        key_cache, value_cache = token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if layer.logit_cap != 0.0:
            return f"attention logit_cap {layer.logit_cap} is not supported"
        elif layer.tp_q_head_num != num_heads or layer.tp_k_head_num != num_heads:
            return (
                f"layer {layer.layer_id} heads ({layer.tp_q_head_num}, "
                f"{layer.tp_k_head_num}) do not match MHA {num_heads}"
            )
        elif key_cache.ndim != 3 or value_cache.ndim != 3:
            return "KV cache buffer is not 3D MHA layout"
        elif (int(key_cache.shape[1]), int(key_cache.shape[2])) != (
            num_heads,
            head_dim,
        ) or (int(value_cache.shape[1]), int(value_cache.shape[2])) != (
            num_heads,
            head_dim,
        ):
            return (
                f"layer {layer.layer_id} KV cache shape "
                f"({tuple(key_cache.shape)}, {tuple(value_cache.shape)}) "
                f"does not match NHD (*, {num_heads}, {head_dim})"
            )
        else:
            pass
    return None


def unsupported_shared_cross_attention_reason(
    model_runner: SGLModelRunner,
    *,
    num_heads: int,
    head_dim: int,
    cross_attention_layers: list[RadixAttention],
    has_draft_model: bool,
    enable_torch_compile: bool,
) -> str | None:
    """Return why shared beam cross-attention cannot be installed, or None when eligible."""
    attention_backend = model_runner.attn_backend
    token_to_kv_pool = model_runner.token_to_kv_pool
    if not has_triton_support():
        return "triton is not installed"
    elif has_draft_model:
        return "speculative decoding is enabled"
    elif enable_torch_compile:
        return "torch.compile is enabled"
    elif envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get():
        # note (330205812): skipping decode_wrappers[1] removes its D2H sync, letting MetadataGlueGraph capture host-fed FlashInfer fast_decode_plan on decode_wrappers[0].
        return "SGLANG_ENABLE_METADATA_GLUE_GRAPH is enabled"
    elif (
        torch.device(model_runner.device).type != "cuda"
        or torch.version.hip is not None
    ):
        return f"device {model_runner.device} is not NVIDIA CUDA"
    elif model_runner.dtype not in (torch.float16, torch.bfloat16):
        return f"model dtype {model_runner.dtype} is not float16 or bfloat16"
    elif model_runner.kv_cache_dtype != model_runner.dtype:
        return (
            f"KV cache dtype {model_runner.kv_cache_dtype} does not match "
            f"model dtype {model_runner.dtype}"
        )
    elif head_dim < MIN_SUPPORTED_HEAD_DIM or head_dim > MAX_SUPPORTED_HEAD_DIM:
        return (
            f"head_dim {head_dim} is outside supported range "
            f"{MIN_SUPPORTED_HEAD_DIM}..{MAX_SUPPORTED_HEAD_DIM}"
        )
    elif not isinstance(attention_backend, FlashInferAttnBackend):
        return (
            f"attention backend {type(attention_backend).__name__} is not "
            "FlashInferAttnBackend"
        )
    elif attention_backend.dispatch_reason != WrapperDispatch.CROSS_ATTENTION:
        return (
            f"attention dispatch reason {attention_backend.dispatch_reason} is not "
            "CROSS_ATTENTION"
        )
    elif attention_backend.decode_uses_dequant_workspace:
        return "FP4 dequant KV cache workspace is enabled"
    elif attention_backend.runner_ids.reads_are_translated:
        return "KV cache reads are translated"
    elif not isinstance(token_to_kv_pool, MHATokenToKVPool):
        return (
            f"KV cache pool {type(token_to_kv_pool).__name__} is not MHATokenToKVPool"
        )
    elif token_to_kv_pool.use_hnd or token_to_kv_pool.kv_cache_layout != "nhd":
        return f"KV cache layout {token_to_kv_pool.kv_cache_layout} is not NHD"
    elif not cross_attention_layers:
        return "model exposes no cross-attention layers"
    else:
        return unsupported_cross_attention_layer_reason(
            token_to_kv_pool,
            cross_attention_layers,
            num_heads=num_heads,
            head_dim=head_dim,
        )


__all__ = [
    "DecodeGroupDescriptor",
    "MAX_SUPPORTED_HEAD_DIM",
    "MIN_SUPPORTED_HEAD_DIM",
    "build_decode_group_descriptors",
    "unsupported_shared_cross_attention_reason",
    "write_group_descriptors_to_host_buffer",
]
