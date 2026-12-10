# SPDX-License-Identifier: Apache-2.0
"""Cross-attention decode plans for Cohere ASR v2 graph replays, built from host encoder lengths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
)
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.spec_info import SpecInput

# Cross-attention plans whose host encoder lengths are checked against the replay buffer.
VERIFIED_CROSS_PLAN_COUNT = 4


class DecodeAttentionWrapper(Protocol):
    """The FlashInfer decode wrapper state read here; the wrappers are otherwise passed through."""

    is_cuda_graph_enabled: bool


class GraphEligibilityCheck(Protocol):
    def __call__(self, forward_batch: ForwardBatch) -> bool: ...


@dataclass(frozen=True, kw_only=True)
class DecodeHostLengths:
    """One decode forward's request ids and encoder lengths, tied to that forward's iteration ids."""

    iteration_ids: IterationIds
    request_ids: tuple[str, ...]
    encoder_lengths: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class CrossAttentionPlanKey:
    """What a graph replay's cross-attention plan reads; the padded lengths also fix the replay bucket."""

    request_ids: tuple[str, ...]
    padded_encoder_lengths: tuple[int, ...]
    fixed_split_size: int | None
    disable_split_kv: bool | None


class CohereAsrV2DecodeAttentionMetadata:
    """Host encoder lengths for decode replays and the cross-attention plan they last built."""

    def __init__(self, graph_runner: DecodeCudaGraphRunner) -> None:
        self.graph_runner = graph_runner
        self.upstream_can_run_graph: GraphEligibilityCheck = graph_runner.can_run_graph
        self.graph_encoder_lengths: torch.Tensor = graph_runner.buffers.encoder_lens
        # note (0xjeffro): a replay copies only its live rows, so the padded rows
        # keep the lengths of earlier, larger batches; the host copy tracks them.
        self.graph_encoder_lengths_host: list[int] = self.graph_encoder_lengths.tolist()
        self.cross_start_offsets = torch.zeros_like(self.graph_encoder_lengths)
        self.pending: DecodeHostLengths | None = None
        self.cross_plan_key: CrossAttentionPlanKey | None = None
        self.verified_cross_plans = 0

    def observe_forward(self, forward_batch: ForwardBatch) -> None:
        if forward_batch.forward_mode.is_decode() and forward_batch.spec_info is None:
            self.pending = DecodeHostLengths(
                iteration_ids=forward_batch.iteration_ids,
                request_ids=tuple(forward_batch.rids),
                encoder_lengths=tuple(forward_batch.encoder_lens_cpu),
            )
        else:
            # Other forwards plan through the same cross-attention index pointer.
            self.pending = None
            self.cross_plan_key = None

    def take_host_lengths(
        self, iteration_ids: IterationIds
    ) -> DecodeHostLengths | None:
        pending = self.pending
        self.pending = None
        if pending is not None and pending.iteration_ids is iteration_ids:
            return pending
        else:
            return None

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        """The graph runner's check, with its encoder-length condition answered from host lengths."""
        encoder_lengths = forward_batch.encoder_lens_cpu
        if (
            encoder_lengths is None
            or len(encoder_lengths) != forward_batch.batch_size
            or min(encoder_lengths, default=0) <= 0
        ):
            return self.upstream_can_run_graph(forward_batch)
        else:
            # note (0xjeffro): within the check, is_encoder_decoder only gates the
            # device read of every encoder length, which the host lengths answer.
            self.graph_runner.is_encoder_decoder = False
            try:
                return self.upstream_can_run_graph(forward_batch)
            finally:
                self.graph_runner.is_encoder_decoder = True


class CohereAsrV2DecodeIndicesUpdater(FlashInferIndicesUpdaterDecode):
    """Plans decode cross-attention from host lengths and keeps the plan while the batch is unchanged."""

    def __init__(
        self,
        model_runner: ModelRunner,
        attn_backend: FlashInferAttnBackend,
        metadata: CohereAsrV2DecodeAttentionMetadata,
    ) -> None:
        super().__init__(model_runner, attn_backend)
        self.metadata = metadata

    def update_cross_attention(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor | None,
        seq_lens_sum: int,
        decode_wrappers: list[DecodeAttentionWrapper],
        encoder_lens: torch.Tensor | None,
        spec_info: SpecInput | None,
        fixed_split_size: int | None = None,
        disable_split_kv: bool | None = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
    ) -> None:
        metadata = self.metadata
        host_lengths = metadata.take_host_lengths(plan)
        replays_graph = (
            encoder_lens is not None
            and encoder_lens.data_ptr() == metadata.graph_encoder_lengths.data_ptr()
            and decode_wrappers[1].is_cuda_graph_enabled
        )
        if host_lengths is None or not replays_graph:
            metadata.cross_plan_key = None
            super().update_cross_attention(
                seq_lens,
                seq_lens_cpu,
                seq_lens_sum,
                decode_wrappers,
                encoder_lens,
                spec_info,
                fixed_split_size,
                disable_split_kv,
                plan=plan,
                req_pool_indices=req_pool_indices,
            )
            if replays_graph:
                # This replay copied rows the host copy has not seen.
                metadata.graph_encoder_lengths_host[: encoder_lens.shape[0]] = (
                    encoder_lens.tolist()
                )
            else:
                pass
        else:
            row_count = encoder_lens.shape[0]
            live_row_count = len(host_lengths.encoder_lengths)
            assert live_row_count <= row_count, (live_row_count, row_count)
            lengths_host = metadata.graph_encoder_lengths_host
            lengths_host[:live_row_count] = host_lengths.encoder_lengths
            padded_encoder_lengths = tuple(lengths_host[:row_count])
            # Self-attention reads the decoder tokens stored after each request's encoder slots.
            self.call_begin_forward(
                decode_wrappers[0],
                seq_lens,
                seq_lens_sum,
                self.kv_indptr[0],
                encoder_lens,
                spec_info,
                seq_lens_cpu=seq_lens_cpu,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
                plan=plan,
                req_pool_indices=req_pool_indices,
            )
            plan_key = CrossAttentionPlanKey(
                request_ids=host_lengths.request_ids,
                padded_encoder_lengths=padded_encoder_lengths,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
            )
            if plan_key == metadata.cross_plan_key:
                # The wrapper, its index buffers and its workspace still hold this plan.
                pass
            else:
                if metadata.verified_cross_plans < VERIFIED_CROSS_PLAN_COUNT:
                    device_encoder_lengths = encoder_lens.tolist()
                    if list(padded_encoder_lengths) != device_encoder_lengths:
                        raise RuntimeError(
                            "Cohere ASR v2 host encoder lengths "
                            f"{list(padded_encoder_lengths)} differ from the decode "
                            f"replay buffer {device_encoder_lengths}"
                        )
                    else:
                        metadata.verified_cross_plans += 1
                else:
                    pass
                self.call_begin_forward(
                    decode_wrappers[1],
                    encoder_lens,
                    sum(padded_encoder_lengths),
                    self.kv_indptr[1],
                    metadata.cross_start_offsets[:row_count],
                    spec_info,
                    seq_lens_cpu=torch.tensor(
                        padded_encoder_lengths, dtype=encoder_lens.dtype
                    ),
                    fixed_split_size=fixed_split_size,
                    disable_split_kv=disable_split_kv,
                    plan=plan,
                    req_pool_indices=req_pool_indices,
                )
                metadata.cross_plan_key = plan_key
