# SPDX-License-Identifier: Apache-2.0
"""Controller, FlashInfer decode updater subclass, and runner for Whisper shared beam cross-attention."""

from __future__ import annotations

import logging
import math
from typing import Protocol

import torch
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.utils.device import is_pin_memory_available

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.models.whisper_asr.request_builders import WhisperASRRequestData
from sglang_omni.models.whisper_asr.shared_cross_attention_descriptors import (
    build_decode_group_descriptors,
    write_group_descriptors_to_host_buffer,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_kernels import (
    GROUP_METADATA_COLUMNS,
    MAX_SHARED_GROUP_WIDTH,
    METADATA_COLUMN_ENCODER_LENGTH,
    METADATA_COLUMN_GROUP_SIZE,
    METADATA_COLUMN_LEADER_POOL_INDEX,
    METADATA_COLUMN_ROW_INDICES_START,
    SPLIT_KV_MAX_BATCH_SIZE,
    SPLIT_KV_SMALL_SPLITS,
    launch_shared_cross_attention,
    next_power_of_two,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest

logger = logging.getLogger(__name__)

# note (330205812): SGLangExecutionBridge keeps at most 2 lookahead steps in flight; 8 pinned slots provide ample headroom without per-step sync.
HOST_STAGING_RING_SIZE = 8


class DecodeAttentionWrapper(Protocol):
    """Opaque FlashInfer decode wrapper forwarded to call_begin_forward."""


class GraphEligibilityCheck(Protocol):
    def __call__(self, forward_batch: ForwardBatch) -> bool: ...


class DecodeGraphRunner(Protocol):
    can_run_graph: GraphEligibilityCheck


class InitDecodeCudaGraph(Protocol):
    def __call__(self) -> None: ...


class WhisperSharedCrossAttentionIndicesUpdater(FlashInferIndicesUpdaterDecode):
    """Skip FlashInfer cross-attention decode wrapper planning when shared attention owns decode."""

    def __init__(
        self,
        model_runner: SGLModelRunner,
        attention_backend: FlashInferAttnBackend,
        controller: WhisperSharedCrossAttentionController,
    ) -> None:
        super().__init__(model_runner, attention_backend)
        self.controller: WhisperSharedCrossAttentionController = controller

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
        if self.controller.should_skip_flashinfer_cross_attention():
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
        else:
            super().update_cross_attention(
                seq_lens,
                seq_lens_cpu,
                seq_lens_sum,
                decode_wrappers=decode_wrappers,
                encoder_lens=encoder_lens,
                spec_info=spec_info,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
                plan=plan,
                req_pool_indices=req_pool_indices,
            )


class WhisperSharedCrossAttentionController:
    """Own static group metadata buffers and decode hooks for shared cross-attention."""

    def __init__(
        self,
        *,
        req_to_token: torch.Tensor,
        token_to_kv_pool: MHATokenToKVPool,
        num_heads: int,
        head_dim: int,
        max_groups: int,
        device: torch.device,
    ) -> None:
        self.req_to_token: torch.Tensor = req_to_token
        self.token_to_kv_pool: MHATokenToKVPool = token_to_kv_pool
        self.num_heads: int = int(num_heads)
        self.head_dim: int = int(head_dim)
        self.head_dim_block: int = next_power_of_two(self.head_dim)
        self.device: torch.device = device
        self.max_groups: int = int(max_groups)
        pin_host_memory = is_pin_memory_available(device)
        self.group_metadata: torch.Tensor = torch.zeros(
            (self.max_groups, GROUP_METADATA_COLUMNS),
            dtype=torch.int32,
            device=device,
        )
        self.host_metadata_ring: list[torch.Tensor] = [
            torch.zeros(
                (self.max_groups, GROUP_METADATA_COLUMNS),
                dtype=torch.int32,
                pin_memory=pin_host_memory,
            )
            for _ in range(HOST_STAGING_RING_SIZE)
        ]
        self.host_ring_index: int = 0

        split_capacity = min(self.max_groups, SPLIT_KV_MAX_BATCH_SIZE)
        self.partial_output: torch.Tensor = torch.zeros(
            (
                split_capacity,
                self.num_heads,
                SPLIT_KV_SMALL_SPLITS,
                MAX_SHARED_GROUP_WIDTH,
                self.head_dim_block,
            ),
            dtype=torch.float32,
            device=device,
        )
        self.partial_logsumexp: torch.Tensor = torch.full(
            (
                split_capacity,
                self.num_heads,
                SPLIT_KV_SMALL_SPLITS,
                MAX_SHARED_GROUP_WIDTH,
            ),
            -math.inf,
            dtype=torch.float32,
            device=device,
        )

        self.active_for_step: bool = False
        self.active_num_groups: int = 0
        self.capture_batch_size: int | None = None
        self.logged_eager_fallback: bool = False
        self.gated_decode_graph_runner: DecodeGraphRunner | None = None

    def should_skip_flashinfer_cross_attention(self) -> bool:
        """Whether the current decode capture or step handles cross-attention itself."""
        return self.active_for_step or self.capture_batch_size is not None

    def prepare_capture(self, batch_size: int, forward_batch: ForwardBatch) -> None:
        """Populate singleton group metadata for capturing a decode CUDA graph bucket."""
        assert batch_size > 0
        assert batch_size <= self.max_groups, (
            f"Decode graph capture batch_size={batch_size} exceeds "
            f"shared cross-attention max_groups={self.max_groups}"
        )
        assert forward_batch.encoder_lens is not None
        assert forward_batch.req_pool_indices is not None

        req_pool_indices = forward_batch.req_pool_indices[:batch_size]
        assert int(req_pool_indices.min().item()) >= 0
        assert int(req_pool_indices.max().item()) < int(self.req_to_token.shape[0])
        clamped_encoder_lengths = (
            forward_batch.encoder_lens[:batch_size]
            .to(dtype=torch.int32)
            .clamp(max=int(self.req_to_token.shape[1]))
        )
        self.group_metadata.zero_()
        row_positions = torch.arange(batch_size, dtype=torch.int32, device=self.device)
        self.group_metadata[:batch_size, METADATA_COLUMN_GROUP_SIZE] = 1
        self.group_metadata[:batch_size, METADATA_COLUMN_LEADER_POOL_INDEX] = (
            req_pool_indices.to(dtype=torch.int32)
        )
        self.group_metadata[:batch_size, METADATA_COLUMN_ENCODER_LENGTH] = (
            clamped_encoder_lengths
        )
        self.group_metadata[:batch_size, METADATA_COLUMN_ROW_INDICES_START] = (
            row_positions
        )
        self.capture_batch_size = int(batch_size)
        self.active_num_groups = int(batch_size)
        self.active_for_step = False

    def finish_capture(self) -> None:
        """Clear capture-mode state after SGLang finishes capturing decode graphs."""
        self.capture_batch_size = None
        self.active_for_step = False
        self.active_num_groups = 0

    def prepare_decode_step(
        self,
        schedule_batch: ScheduleBatch,
        forward_batch: ForwardBatch,
    ) -> None:
        """Stage grouped beam metadata asynchronously before a decode forward."""
        self.capture_batch_size = None
        if not forward_batch.forward_mode.is_decode():
            self.active_for_step = False
            self.active_num_groups = 0
            return
        else:
            pass

        descriptors = build_decode_group_descriptors(schedule_batch)
        max_pool_rows = int(self.req_to_token.shape[0])
        max_encoder_columns = int(self.req_to_token.shape[1])
        request_pool_indices_cpu = schedule_batch.req_pool_indices_cpu
        descriptors_in_bounds = (
            descriptors is not None
            and request_pool_indices_cpu is not None
            and int(request_pool_indices_cpu.numel()) == int(forward_batch.batch_size)
            and len(descriptors) <= self.max_groups
            and all(
                0 <= descriptor.leader_request_pool_index < max_pool_rows
                and descriptor.encoder_length <= max_encoder_columns
                for descriptor in descriptors
            )
        )
        if not descriptors_in_bounds or descriptors is None:
            if not self.logged_eager_fallback:
                self.logged_eager_fallback = True
                logger.warning(
                    "Whisper shared cross-attention could not group a decode batch "
                    "and fell back to eager FlashInfer cross-attention."
                )
            else:
                pass
            self.active_for_step = False
            self.active_num_groups = 0
            return
        else:
            pass

        host_buffer = self.host_metadata_ring[self.host_ring_index]
        self.host_ring_index = (self.host_ring_index + 1) % HOST_STAGING_RING_SIZE
        write_group_descriptors_to_host_buffer(host_buffer, descriptors)
        self.group_metadata.copy_(host_buffer, non_blocking=True)
        self.active_num_groups = len(descriptors)
        self.active_for_step = True

    def clear_decode_step(self) -> None:
        """Reset per-step decode state so no metadata leaks into later forwards."""
        self.active_for_step = False
        self.active_num_groups = 0

    def forward_layer(
        self,
        query: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor | None:
        """Compute grouped cross-attention when active for decode, or return None when inactive."""
        if not forward_batch.forward_mode.is_decode():
            return None
        elif not self.active_for_step and self.capture_batch_size is None:
            return None
        else:
            pass

        assert layer.logit_cap == 0.0
        if self.capture_batch_size is not None:
            grid_groups = self.capture_batch_size
            schedule_batch_size = self.capture_batch_size
        else:
            grid_groups = self.active_num_groups
            schedule_batch_size = int(query.shape[0])
        assert grid_groups > 0

        key_cache, value_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        assert key_cache.ndim == 3 and value_cache.ndim == 3

        return launch_shared_cross_attention(
            query.contiguous(),
            key_cache,
            value_cache,
            self.group_metadata,
            self.req_to_token,
            self.partial_output,
            self.partial_logsumexp,
            grid_groups=grid_groups,
            schedule_batch_size=schedule_batch_size,
            scaling=layer.scaling,
        )

    def install_flashinfer_hooks(
        self,
        model_runner: SGLModelRunner,
        attention_backend: FlashInferAttnBackend,
    ) -> None:
        """Install decode updater subclass, capture wrapper, and graph-recapture gate."""
        attention_backend.indices_updater_decode = (
            WhisperSharedCrossAttentionIndicesUpdater(
                model_runner, attention_backend, self
            )
        )
        upstream_init_forward_metadata_out_graph = (
            attention_backend.init_forward_metadata_out_graph
        )

        def wrapped_init_forward_metadata_out_graph(
            forward_batch: ForwardBatch,
            in_capture: bool = False,
        ) -> None:
            if in_capture and forward_batch.forward_mode.is_decode():
                self.prepare_capture(int(forward_batch.batch_size), forward_batch)
            else:
                self.capture_batch_size = None
            upstream_init_forward_metadata_out_graph(
                forward_batch, in_capture=in_capture
            )

        attention_backend.init_forward_metadata_out_graph = (
            wrapped_init_forward_metadata_out_graph
        )

        upstream_init_decode_cuda_graph: InitDecodeCudaGraph = (
            model_runner.init_decode_cuda_graph
        )

        # note (330205812): wrap init_decode_cuda_graph so both startup capture and runtime weight-reload recapture clear capture state and gate the new runner.
        def wrapped_init_decode_cuda_graph() -> None:
            try:
                upstream_init_decode_cuda_graph()
            finally:
                self.finish_capture()
                self.install_decode_graph_gate(model_runner)

        model_runner.init_decode_cuda_graph = wrapped_init_decode_cuda_graph

    def install_decode_graph_gate(self, model_runner: SGLModelRunner) -> None:
        """Prevent replaying shared-attention decode graphs on fallback steps."""
        decode_graph_runner = model_runner.decode_cuda_graph_runner
        if decode_graph_runner is None or (
            decode_graph_runner is self.gated_decode_graph_runner
        ):
            return
        else:
            pass
        upstream_can_run_graph: GraphEligibilityCheck = (
            decode_graph_runner.can_run_graph
        )

        def can_run_shared_decode_graph(forward_batch: ForwardBatch) -> bool:
            if not self.active_for_step:
                return False
            else:
                return bool(upstream_can_run_graph(forward_batch))

        decode_graph_runner.can_run_graph = can_run_shared_decode_graph
        self.gated_decode_graph_runner = decode_graph_runner


class WhisperSharedCrossAttentionModelRunner(ModelRunner[WhisperASRRequestData]):
    """Stage grouped beam cross-attention metadata around each decode forward."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        shared_cross_attention: WhisperSharedCrossAttentionController,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.shared_cross_attention: WhisperSharedCrossAttentionController = (
            shared_cross_attention
        )

    def custom_decode_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        del requests
        if forward_batch is None:
            return None
        else:
            pass
        self.shared_cross_attention.prepare_decode_step(schedule_batch, forward_batch)
        try:
            return self.tp_worker.forward_batch_generation(forward_batch)
        finally:
            self.shared_cross_attention.clear_decode_step()


__all__ = [
    "HOST_STAGING_RING_SIZE",
    "WhisperSharedCrossAttentionController",
    "WhisperSharedCrossAttentionIndicesUpdater",
    "WhisperSharedCrossAttentionModelRunner",
]
