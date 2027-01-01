# SPDX-License-Identifier: Apache-2.0
"""Cross-attention plans built from host encoder lengths for decode graph replays."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
    WrapperDispatch,
)
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.spec_info import SpecInput

from sglang_omni.model_runner.decode_graph_indices import (
    DecodeAttentionWrapper,
    DecodeGraphIndices,
)
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner

logger = logging.getLogger(__name__)

# Cross-attention plans whose host encoder lengths are checked against the replay buffer.
VERIFIED_CROSS_PLAN_COUNT = 4


class GraphEligibilityCheck(Protocol):
    def __call__(self, forward_batch: ForwardBatch) -> bool: ...


@dataclass(frozen=True, kw_only=True)
class DecodeHostLengths:
    """One decode forward's request ids and encoder lengths, tied to that forward's iteration ids."""

    iteration_ids: IterationIds
    request_ids: tuple[str, ...] | None
    encoder_lengths: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class CrossAttentionPlanKey:
    """What a graph replay's cross-attention plan reads; the padded lengths also fix the replay bucket."""

    request_ids: tuple[str, ...]
    padded_encoder_lengths: tuple[int, ...]
    fixed_split_size: int | None
    disable_split_kv: bool | None


class DecodeAttentionMetadata:
    """Host encoder lengths for decode replays and the cross-attention plan they last built."""

    def __init__(
        self, graph_runner: DecodeCudaGraphRunner, *, reuse_cross_attention_plan: bool
    ) -> None:
        self.reuse_cross_attention_plan = reuse_cross_attention_plan
        self.bind_graph(graph_runner)

    def bind_graph(self, graph_runner: DecodeCudaGraphRunner) -> None:
        """Bind the eligibility check and start with fresh plans for this capture."""
        self.graph_runner = graph_runner
        self.upstream_can_run_graph: GraphEligibilityCheck = graph_runner.can_run_graph
        self.graph_encoder_lengths: torch.Tensor = graph_runner.buffers.encoder_lens
        # note (0xjeffro): a replay copies only its live rows, so the padded rows
        # keep the lengths of earlier, larger batches; the host copy tracks them.
        self.graph_encoder_lengths_host: list[int] | None = None
        self.cross_start_offsets = torch.zeros_like(self.graph_encoder_lengths)
        self.pending: DecodeHostLengths | None = None
        self.cross_plan_key: CrossAttentionPlanKey | None = None
        self.verified_cross_plans = 0
        graph_runner.can_run_graph = self.can_run_graph

    def forget_graph_encoder_lengths(self) -> None:
        """After a write outside graph replays, such as an eager batch load, the next replay reads the buffer back."""
        self.graph_encoder_lengths_host = None

    def observe_forward(self, forward_batch: ForwardBatch) -> None:
        if (
            forward_batch.forward_mode.is_decode()
            and forward_batch.spec_info is None
            and forward_batch.encoder_lens_cpu is not None
            and len(forward_batch.encoder_lens_cpu) == forward_batch.batch_size
        ):
            self.pending = DecodeHostLengths(
                iteration_ids=forward_batch.iteration_ids,
                request_ids=(
                    tuple(forward_batch.rids)
                    if self.reuse_cross_attention_plan
                    and forward_batch.rids is not None
                    else None
                ),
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


class DecodeIndicesUpdater(FlashInferIndicesUpdaterDecode):
    """Plan cross-attention from host lengths and optionally reuse plans for stable request rows."""

    def __init__(
        self,
        model_runner: ModelRunner,
        attn_backend: FlashInferAttnBackend,
        metadata: DecodeAttentionMetadata,
        graph_indices: DecodeGraphIndices | None,
    ) -> None:
        super().__init__(model_runner, attn_backend)
        self.metadata = metadata
        # Decode graphs that build the self-attention indices themselves, if any.
        self.graph_indices = graph_indices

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
        graph_indices = self.graph_indices
        if host_lengths is None or not replays_graph:
            metadata.cross_plan_key = None
            if graph_indices is not None:
                graph_indices.forget_plan(decode_wrappers)
            else:
                pass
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
                metadata.graph_encoder_lengths_host = (
                    metadata.graph_encoder_lengths.tolist()
                )
            else:
                pass
        else:
            row_count = encoder_lens.shape[0]
            live_row_count = len(host_lengths.encoder_lengths)
            assert live_row_count <= row_count, (live_row_count, row_count)
            lengths_host = metadata.graph_encoder_lengths_host
            if lengths_host is None:
                lengths_host = metadata.graph_encoder_lengths.tolist()
                metadata.graph_encoder_lengths_host = lengths_host
            else:
                pass
            lengths_host[:live_row_count] = host_lengths.encoder_lengths
            padded_encoder_lengths = tuple(lengths_host[:row_count])
            if graph_indices is not None and graph_indices.covers(
                decode_wrappers,
                seq_lens,
                seq_lens_cpu,
                encoder_lens,
                spec_info,
                req_pool_indices,
            ):
                # The graph head builds the self-attention indices before the replay reads them.
                graph_indices.plan_self_attention(
                    self,
                    decode_wrappers[0],
                    seq_lens_cpu,
                    fixed_split_size,
                    disable_split_kv,
                )
            else:
                if graph_indices is not None:
                    graph_indices.forget_plan(decode_wrappers)
                else:
                    pass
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
            plan_key = (
                CrossAttentionPlanKey(
                    request_ids=host_lengths.request_ids,
                    padded_encoder_lengths=padded_encoder_lengths,
                    fixed_split_size=fixed_split_size,
                    disable_split_kv=disable_split_kv,
                )
                if host_lengths.request_ids is not None
                else None
            )
            if plan_key is not None and plan_key == metadata.cross_plan_key:
                # The wrapper, its index buffers and its workspace still hold this plan.
                pass
            else:
                if metadata.verified_cross_plans < VERIFIED_CROSS_PLAN_COUNT:
                    device_encoder_lengths = encoder_lens.tolist()
                    if list(padded_encoder_lengths) != device_encoder_lengths:
                        raise RuntimeError(
                            "Host encoder lengths "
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


def install_decode_host_lengths(
    sglang_runner: SGLModelRunner,
    *,
    reuse_cross_attention_plan: bool,
    graph_indices: DecodeGraphIndices | None = None,
) -> None:
    """Plan decode cross-attention from host encoder lengths when decode replays FlashInfer cross-attention graphs.

    With graph_indices, a replay leaves the self-attention index build to the decode graph head.
    """
    attn_backend = sglang_runner.attn_backend
    graph_runner = sglang_runner.decode_cuda_graph_runner
    if (
        not isinstance(attn_backend, FlashInferAttnBackend)
        or attn_backend.dispatch_reason != WrapperDispatch.CROSS_ATTENTION
        # note (zhumengzhiren): A custom updater may have captured graphs without the FlashInfer cross-attention wrapper.
        or type(attn_backend.indices_updater_decode)
        is not FlashInferIndicesUpdaterDecode
        or not isinstance(graph_runner, DecodeCudaGraphRunner)
        or graph_runner.attn_backend is not attn_backend
        or not graph_runner.is_encoder_decoder
    ):
        return
    else:
        metadata = DecodeAttentionMetadata(
            graph_runner, reuse_cross_attention_plan=reuse_cross_attention_plan
        )
        updater = DecodeIndicesUpdater(
            sglang_runner, attn_backend, metadata, graph_indices
        )
        attn_backend.indices_updater_decode = updater
        capture_decode_graph = sglang_runner.init_decode_cuda_graph

        # note (zhumengzhiren): A weight reload replaces the runner and replay buffers but keeps the FlashInfer updater.
        def recapture_decode_graph() -> None:
            metadata.pending = None
            metadata.cross_plan_key = None
            metadata.forget_graph_encoder_lengths()
            capture_decode_graph()
            captured = sglang_runner.decode_cuda_graph_runner
            if (
                isinstance(captured, DecodeCudaGraphRunner)
                and captured is not metadata.graph_runner
                and captured.attn_backend is attn_backend
                and captured.is_encoder_decoder
                and attn_backend.indices_updater_decode is updater
            ):
                metadata.bind_graph(captured)
            else:
                pass

        sglang_runner.init_decode_cuda_graph = recapture_decode_graph
        eager_runner = sglang_runner.eager_runner
        eager_load_batch = eager_runner.load_batch

        # note (0xjeffro): the eager registry coalesces its encoder_lens with the decode graph's through the process-wide input-buffer pool.
        def load_eager_batch(
            forward_batch: ForwardBatch, pp_proxy_tensors: PPProxyTensors | None = None
        ) -> ForwardBatch:
            metadata.forget_graph_encoder_lengths()
            return eager_load_batch(forward_batch, pp_proxy_tensors)

        eager_runner.load_batch = load_eager_batch
        sglang_runner.model.decode_attention_metadata = metadata
        logger.info(
            f"Decode graphs use host encoder lengths, reuse_cross_attention_plan={reuse_cross_attention_plan}"
        )
