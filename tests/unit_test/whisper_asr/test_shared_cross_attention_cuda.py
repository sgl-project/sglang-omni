# SPDX-License-Identifier: Apache-2.0
"""CUDA accelerator tests for opt-in Whisper shared beam cross-attention."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as functional
from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.models.whisper_asr.shared_cross_attention import (
    HOST_STAGING_RING_SIZE,
    WhisperSharedCrossAttentionController,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_descriptors import (
    DecodeGroupDescriptor,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_kernels import (
    GROUP_METADATA_COLUMNS,
    MAX_SHARED_GROUP_WIDTH,
    METADATA_COLUMN_ENCODER_LENGTH,
    METADATA_COLUMN_GROUP_SIZE,
    METADATA_COLUMN_LEADER_POOL_INDEX,
    METADATA_COLUMN_ROW_INDICES_START,
    SPLIT_KV_SMALL_SPLITS,
    has_triton_support,
    launch_shared_cross_attention,
)

# note (330205812): tolerances reflect measured fp16/bf16 vs float32 SDPA error on RTX PRO 5000 (max <= 9.7e-4 fp16, <= 4.4e-3 bf16).
FP16_PARITY_TOLERANCE = 2e-3
BF16_PARITY_TOLERANCE = 1.5e-2
REQUIRES_CUDA_AND_TRITON = pytest.mark.skipif(
    not torch.cuda.is_available() or not has_triton_support(),
    reason="CUDA and Triton are required for grouped cross-attention kernel tests",
)


@dataclass
class CudaDummyRequest:
    request_index: int = 0


@dataclass
class CudaScheduleBatch:
    reqs: list[CudaDummyRequest]
    encoder_lens_cpu: list[int]
    req_pool_indices_cpu: torch.Tensor
    beam_tail: BeamTail | None = None


@dataclass
class CudaForwardBatch:
    forward_mode: ForwardMode
    batch_size: int = 0
    req_pool_indices: torch.Tensor | None = None
    encoder_lens: torch.Tensor | None = None


@dataclass
class CudaAttentionLayer:
    layer_id: int
    scaling: float
    logit_cap: float = 0.0


@dataclass
class CudaTokenToKVPool:
    key_cache: torch.Tensor
    value_cache: torch.Tensor

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_id
        return self.key_cache, self.value_cache


def make_cuda_schedule_batch(
    *,
    num_base_rows: int,
    request_pool_indices: list[int],
    encoder_lengths: list[int],
    beam_entries: list[tuple[int, int, int]] | None = None,
) -> CudaScheduleBatch:
    beam_tail = None
    if beam_entries is not None:
        beam_tail = BeamTail(
            num_base_rows=num_base_rows,
            entries=[
                BeamTailEntry(CudaDummyRequest(leader_row), leader_row, start, end)
                for leader_row, start, end in beam_entries
            ],
        )
    else:
        pass
    return CudaScheduleBatch(
        reqs=[CudaDummyRequest(index) for index in range(num_base_rows)],
        encoder_lens_cpu=encoder_lengths,
        req_pool_indices_cpu=torch.tensor(request_pool_indices, dtype=torch.int32),
        beam_tail=beam_tail,
    )


def reference_cross_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    descriptors: list[DecodeGroupDescriptor],
    scaling: float,
) -> torch.Tensor:
    """Compute exact float32 SDPA reference over shared group KV slots."""
    output = torch.zeros_like(query)
    for descriptor in descriptors:
        slots = req_to_token[
            descriptor.leader_request_pool_index, : descriptor.encoder_length
        ].to(torch.int64)
        key = key_cache[slots].transpose(0, 1).unsqueeze(0).float()
        value = value_cache[slots].transpose(0, 1).unsqueeze(0).float()
        row_tensor = torch.tensor(
            descriptor.row_indices, device=query.device, dtype=torch.int64
        )
        group_query = query[row_tensor].transpose(0, 1).unsqueeze(0).float()
        group_output = functional.scaled_dot_product_attention(
            group_query, key, value, scale=scaling
        )
        output[row_tensor] = group_output.squeeze(0).transpose(0, 1).to(query.dtype)
    return output


@pytest.mark.accelerator
@REQUIRES_CUDA_AND_TRITON
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("group_widths", "encoder_lengths", "head_dim"),
    [
        ([5], [1500], 64),
        ([5], [3], 64),
        ([1, 5, 3, 8], [3, 65, 257, 1500], 64),
        ([16], [129], 80),
        ([5] * 6, [1500, 1200, 900, 600, 300, 77], 64),
    ],
)
def test_shared_cross_attention_cuda_parity(
    dtype: torch.dtype,
    group_widths: list[int],
    encoder_lengths: list[int],
    head_dim: int,
) -> None:
    """Grouped Triton cross-attention matches float32 SDPA across beam widths, splits, and fragmented slots."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_heads = 20
    scaling = head_dim**-0.5

    max_encoder_length = max(encoder_lengths)
    total_slots = sum(encoder_lengths) + 256
    key_cache = torch.randn(
        total_slots, num_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        total_slots, num_heads, head_dim, device=device, dtype=dtype
    )
    req_to_token = torch.zeros(
        len(group_widths) + 4, max_encoder_length, device=device, dtype=torch.int32
    )
    slot_permutation = torch.randperm(total_slots, device=device, dtype=torch.int32)
    slot_cursor = 0

    num_base_rows = len(group_widths)
    request_pool_indices: list[int] = list(range(num_base_rows))
    beam_entries: list[tuple[int, int, int]] = []
    descriptors: list[DecodeGroupDescriptor] = []
    tail_offset = 0
    for leader_row, (width, encoder_length) in enumerate(
        zip(group_widths, encoder_lengths, strict=True)
    ):
        req_to_token[leader_row, :encoder_length] = slot_permutation[
            slot_cursor : slot_cursor + encoder_length
        ]
        slot_cursor += encoder_length
        row_indices = [leader_row]
        if width > 1:
            start = tail_offset
            for _ in range(width - 1):
                request_pool_indices.append(leader_row)
                row_indices.append(num_base_rows + tail_offset)
                tail_offset += 1
            beam_entries.append((leader_row, start, tail_offset))
        else:
            pass
        descriptors.append(
            DecodeGroupDescriptor(
                leader_request_pool_index=leader_row,
                encoder_length=encoder_length,
                row_indices=tuple(row_indices),
            )
        )

    total_rows = sum(group_widths)
    expanded_encoder_lengths = list(encoder_lengths)
    for leader_row, start, end in beam_entries:
        expanded_encoder_lengths.extend([encoder_lengths[leader_row]] * (end - start))

    schedule_batch = make_cuda_schedule_batch(
        num_base_rows=num_base_rows,
        request_pool_indices=request_pool_indices,
        encoder_lengths=expanded_encoder_lengths,
        beam_entries=beam_entries if beam_entries else None,
    )
    token_to_kv_pool = CudaTokenToKVPool(key_cache=key_cache, value_cache=value_cache)
    controller = WhisperSharedCrossAttentionController(
        req_to_token=req_to_token,
        token_to_kv_pool=token_to_kv_pool,
        num_heads=num_heads,
        head_dim=head_dim,
        max_groups=64,
        device=device,
    )
    query = torch.randn(total_rows, num_heads, head_dim, device=device, dtype=dtype)
    layer = CudaAttentionLayer(layer_id=0, scaling=scaling)
    decode_batch = CudaForwardBatch(
        forward_mode=ForwardMode.DECODE, batch_size=total_rows
    )

    controller.prepare_decode_step(schedule_batch, decode_batch)
    actual = controller.forward_layer(query, layer, decode_batch)
    controller.clear_decode_step()
    assert actual is not None

    expected = reference_cross_attention(
        query, key_cache, value_cache, req_to_token, descriptors, scaling
    )
    tolerance = (
        FP16_PARITY_TOLERANCE if dtype == torch.float16 else BF16_PARITY_TOLERANCE
    )
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.accelerator
@REQUIRES_CUDA_AND_TRITON
def test_shared_cross_attention_int64_kv_slot_indexing() -> None:
    """KV slot * stride_key_slot beyond 2**31 must not wrap int32 and crash."""
    torch.manual_seed(9)
    device = torch.device("cuda")
    dtype = torch.float16
    num_heads = 20
    head_dim = 64
    scaling = head_dim**-0.5
    # note (330205812): slot 1_700_000 * stride 1280 = 2_176_000_000 > 2**31 - 1; sharing one 4.35 GiB cache halves VRAM vs allocating two caches.
    large_slot = 1_700_000
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 6 * 1024**3:
        pytest.skip(
            "Not enough free GPU memory for int64 slot overflow regression test"
        )
    else:
        pass
    shared_cache = torch.empty(
        large_slot + 4, num_heads, head_dim, device=device, dtype=dtype
    )
    shared_cache[large_slot : large_slot + 4] = torch.randn(
        4, num_heads, head_dim, device=device, dtype=dtype
    )
    req_to_token = torch.tensor(
        [[large_slot, large_slot + 1, large_slot + 2, large_slot + 3]],
        device=device,
        dtype=torch.int32,
    )
    group_metadata = torch.zeros(
        (1, GROUP_METADATA_COLUMNS), device=device, dtype=torch.int32
    )
    group_metadata[0, METADATA_COLUMN_GROUP_SIZE] = 2
    group_metadata[0, METADATA_COLUMN_LEADER_POOL_INDEX] = 0
    group_metadata[0, METADATA_COLUMN_ENCODER_LENGTH] = 4
    group_metadata[0, METADATA_COLUMN_ROW_INDICES_START] = 0
    group_metadata[0, METADATA_COLUMN_ROW_INDICES_START + 1] = 1
    partial_output = torch.zeros(
        (1, num_heads, SPLIT_KV_SMALL_SPLITS, MAX_SHARED_GROUP_WIDTH, head_dim),
        device=device,
        dtype=torch.float32,
    )
    partial_logsumexp = torch.full(
        (1, num_heads, SPLIT_KV_SMALL_SPLITS, MAX_SHARED_GROUP_WIDTH),
        -float("inf"),
        device=device,
        dtype=torch.float32,
    )
    query = torch.randn(2, num_heads, head_dim, device=device, dtype=dtype)

    actual = launch_shared_cross_attention(
        query,
        shared_cache,
        shared_cache,
        group_metadata,
        req_to_token,
        partial_output,
        partial_logsumexp,
        grid_groups=1,
        schedule_batch_size=2,
        scaling=scaling,
    )
    torch.cuda.synchronize()
    expected = reference_cross_attention(
        query,
        shared_cache,
        shared_cache,
        req_to_token,
        [
            DecodeGroupDescriptor(
                leader_request_pool_index=0, encoder_length=4, row_indices=(0, 1)
            )
        ],
        scaling,
    )
    torch.testing.assert_close(
        actual, expected, rtol=FP16_PARITY_TOLERANCE, atol=FP16_PARITY_TOLERANCE
    )


@pytest.mark.accelerator
@REQUIRES_CUDA_AND_TRITON
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shared_cross_attention_cuda_graph_capture_and_ring_cycling_replays(
    dtype: torch.dtype,
) -> None:
    """Replaying one captured graph across >8 steps zeroes stale tail groups and padded output rows."""
    torch.manual_seed(77)
    device = torch.device("cuda")
    num_heads = 20
    head_dim = 64
    scaling = head_dim**-0.5
    capture_batch_size = 16
    max_encoder_length = 1500

    total_slots = capture_batch_size * max_encoder_length + 64
    key_cache = torch.randn(
        total_slots, num_heads, head_dim, device=device, dtype=dtype
    )
    value_cache = torch.randn(
        total_slots, num_heads, head_dim, device=device, dtype=dtype
    )
    req_to_token = torch.zeros(
        capture_batch_size + 8, max_encoder_length, device=device, dtype=torch.int32
    )
    for request_index in range(capture_batch_size):
        req_to_token[request_index, :max_encoder_length] = torch.arange(
            request_index * max_encoder_length,
            (request_index + 1) * max_encoder_length,
            device=device,
            dtype=torch.int32,
        )

    token_to_kv_pool = CudaTokenToKVPool(key_cache=key_cache, value_cache=value_cache)
    controller = WhisperSharedCrossAttentionController(
        req_to_token=req_to_token,
        token_to_kv_pool=token_to_kv_pool,
        num_heads=num_heads,
        head_dim=head_dim,
        max_groups=capture_batch_size,
        device=device,
    )
    # note (330205812): poison ring slots and run 8 full 16-group steps before shrinking to narrow batches so unzeroed tail slots corrupt row 0.
    for host_slot in controller.host_metadata_ring:
        host_slot[:, METADATA_COLUMN_GROUP_SIZE] = 1
        host_slot[:, METADATA_COLUMN_LEADER_POOL_INDEX] = capture_batch_size - 1
        host_slot[:, METADATA_COLUMN_ENCODER_LENGTH] = 64
        host_slot[:, METADATA_COLUMN_ROW_INDICES_START] = 0

    static_query = torch.randn(
        capture_batch_size, num_heads, head_dim, device=device, dtype=dtype
    )
    layer = CudaAttentionLayer(layer_id=0, scaling=scaling)
    capture_batch = CudaForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=capture_batch_size,
        req_pool_indices=torch.arange(
            capture_batch_size, device=device, dtype=torch.int64
        ),
        encoder_lens=torch.full(
            (capture_batch_size,), max_encoder_length, device=device, dtype=torch.int32
        ),
    )

    controller.prepare_capture(capture_batch_size, capture_batch)
    warmup_output = controller.forward_layer(static_query, layer, capture_batch)
    assert warmup_output is not None
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = controller.forward_layer(static_query, layer, capture_batch)
    controller.finish_capture()
    assert static_output is not None

    replay_scenarios: list[tuple[list[int], list[int]]] = [
        ([1] * 16, [64] * 16) for _ in range(HOST_STAGING_RING_SIZE)
    ] + [
        ([5], [1500]),
        ([1, 5, 3], [5, 129, 1500]),
        ([2], [3]),
    ]
    tolerance = (
        FP16_PARITY_TOLERANCE if dtype == torch.float16 else BF16_PARITY_TOLERANCE
    )
    for group_widths, encoder_lengths in replay_scenarios:
        num_groups = len(group_widths)
        total_rows = sum(group_widths)
        static_query.normal_()
        request_pool_indices = list(range(num_groups))
        beam_entries: list[tuple[int, int, int]] = []
        descriptors: list[DecodeGroupDescriptor] = []
        tail_offset = 0
        for leader_row, (width, encoder_length) in enumerate(
            zip(group_widths, encoder_lengths, strict=True)
        ):
            row_indices = [leader_row]
            if width > 1:
                start = tail_offset
                for _ in range(width - 1):
                    request_pool_indices.append(leader_row)
                    row_indices.append(num_groups + tail_offset)
                    tail_offset += 1
                beam_entries.append((leader_row, start, tail_offset))
            else:
                pass
            descriptors.append(
                DecodeGroupDescriptor(
                    leader_request_pool_index=leader_row,
                    encoder_length=encoder_length,
                    row_indices=tuple(row_indices),
                )
            )
        expanded_encoder_lengths = list(encoder_lengths)
        for leader_row, start, end in beam_entries:
            expanded_encoder_lengths.extend(
                [encoder_lengths[leader_row]] * (end - start)
            )

        schedule_batch = make_cuda_schedule_batch(
            num_base_rows=num_groups,
            request_pool_indices=request_pool_indices,
            encoder_lengths=expanded_encoder_lengths,
            beam_entries=beam_entries if beam_entries else None,
        )
        replay_batch = CudaForwardBatch(
            forward_mode=ForwardMode.DECODE, batch_size=total_rows
        )
        controller.prepare_decode_step(schedule_batch, replay_batch)
        graph.replay()
        controller.clear_decode_step()
        torch.cuda.synchronize()

        expected = reference_cross_attention(
            static_query[:total_rows],
            key_cache,
            value_cache,
            req_to_token,
            descriptors,
            scaling,
        )
        torch.testing.assert_close(
            static_output[:total_rows], expected, rtol=tolerance, atol=tolerance
        )
        if total_rows < capture_batch_size:
            assert torch.all(static_output[total_rows:] == 0)
        else:
            pass
