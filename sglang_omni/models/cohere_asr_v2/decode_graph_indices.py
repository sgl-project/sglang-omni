# SPDX-License-Identifier: Apache-2.0
"""Self-attention indices Cohere ASR v2 builds at the head of its decode CUDA graphs, and the self-attention plans the host keeps for them."""

from __future__ import annotations

import functools
import logging
import weakref
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.kernels.ops.attention.kv_indices import create_flashinfer_kv_indices_triton
from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_backend
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
    WrapperDispatch,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.spec_info import SpecInput

from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner

logger = logging.getLogger(__name__)

# FlashInfer DecodePlanInfo::ToVector() has 10 fields: the int-workspace offset of the KV chunk size, then the split-KV flag last.
DECODE_PLAN_INFO_FIELDS = 10
DECODE_PLAN_CHUNK_SIZE_OFFSET_INDEX = 7
DECODE_PLAN_SPLIT_KV_INDEX = 9
# Covered decode replays between two counter log lines.
GRAPH_INDEX_LOG_EVERY_REPLAYS = 50_000


class DecodeAttentionWrapper(Protocol):
    """The FlashInfer decode wrapper state Cohere ASR v2 reads and plans with; the underscored names are FlashInfer's own."""

    is_cuda_graph_enabled: bool
    _plan_info: list[int] | None
    _paged_kv_indices_buf: torch.Tensor
    _pin_memory_int_workspace_buffer: torch.Tensor

    def begin_forward(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        data_type: torch.dtype,
        q_data_type: torch.dtype,
        non_blocking: bool,
        fixed_split_size: int | None,
        disable_split_kv: bool,
        global_override_indptr_cpu: torch.Tensor,
    ) -> None: ...


@dataclass(frozen=True, kw_only=True)
class SelfAttentionGraphBuild:
    """The replay buffers a decode bucket's graph head builds wrapper 0's indices from."""

    batch_size: int
    seq_lens_ptr: int
    req_pool_indices_ptr: int
    encoder_lens_ptr: int


@dataclass(frozen=True, kw_only=True)
class HeldSelfAttentionPlan:
    """A split-KV self-attention plan with one KV chunk per row; any rows of at most max_tokens get these plan bytes again."""

    fixed_split_size: int | None
    disable_split_kv: bool | None
    max_tokens: int


class CohereAsrV2DecodeGraphIndices:
    """Records the self-attention index build into decode graphs and plans that wrapper from host lengths."""

    def __init__(
        self, attn_backend: FlashInferAttnBackend, *, reuse_self_attention_plans: bool
    ) -> None:
        self.attn_backend = attn_backend
        self.req_to_token: torch.Tensor = attn_backend.runner_ids.req_to_token
        self.reuse_self_attention_plans = reuse_self_attention_plans
        # Both keyed by wrapper 0 of each captured bucket; a recapture's new wrappers start unknown.
        self.graph_builds: weakref.WeakKeyDictionary[
            DecodeAttentionWrapper, SelfAttentionGraphBuild
        ] = weakref.WeakKeyDictionary()
        self.held_plans: weakref.WeakKeyDictionary[
            DecodeAttentionWrapper, HeldSelfAttentionPlan
        ] = weakref.WeakKeyDictionary()
        self.graph_replays = 0
        self.reused_plans = 0

    def capture_head_hook(
        self, runner: DecodeCudaGraphRunner, forward_batch: ForwardBatch
    ) -> None:
        """Record wrapper 0's index build at the head of a decode graph, before any KV read."""
        attn_backend = self.attn_backend
        if (
            runner.attn_backend is not attn_backend
            or not runner.is_encoder_decoder
            or not forward_batch.forward_mode.is_decode()
            or forward_batch.spec_info is not None
            or runner.captured_req_width != 1
            or runner.buffers.encoder_lens is None
        ):
            return
        else:
            pass
        batch_size = forward_batch.batch_size
        wrapper = attn_backend.decode_cuda_graph_metadata[batch_size][0]
        buffers = runner.buffers
        seq_lens = buffers.seq_lens[:batch_size]
        req_pool_indices = buffers.req_pool_indices[:batch_size]
        encoder_lens = buffers.encoder_lens[:batch_size]
        kv_indptr = attn_backend.kv_indptr[0]
        # The cumsum and index kernel of the untranslated read the decode updater makes for wrapper 0, each row starting after its encoder slots.
        kv_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens, dim=0)
        create_flashinfer_kv_indices_triton[(batch_size, 1)](
            self.req_to_token,
            req_pool_indices,
            seq_lens,
            kv_indptr[: batch_size + 1],
            encoder_lens,
            wrapper._paged_kv_indices_buf,  # noqa: leading-underscore  # FlashInfer's graph index buffer
            self.req_to_token.stride(0),
            ENTRY_PAGE_SIZE=1,
            TOKEN_BLOCK_PARALLEL=False,
            token_mapping=None,
        )
        begin_forward = wrapper.begin_forward
        if (
            wrapper.is_cuda_graph_enabled
            and isinstance(begin_forward, functools.partial)
            and begin_forward.func is flashinfer_backend.fast_decode_plan
        ):
            # Replays of this bucket leave the build to the graph.
            self.graph_builds[wrapper] = SelfAttentionGraphBuild(
                batch_size=batch_size,
                seq_lens_ptr=seq_lens.data_ptr(),
                req_pool_indices_ptr=req_pool_indices.data_ptr(),
                encoder_lens_ptr=encoder_lens.data_ptr(),
            )
        else:
            # The out-of-graph build still runs and writes the same values first.
            pass

    def covers(
        self,
        decode_wrappers: list[DecodeAttentionWrapper],
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor | None,
        encoder_lens: torch.Tensor | None,
        spec_info: SpecInput | None,
        req_pool_indices: torch.Tensor,
    ) -> bool:
        """Whether this prep's replay builds wrapper 0's indices in its graph head, leaving the prep only the plan."""
        graph_build = self.graph_builds.get(decode_wrappers[0])
        return (
            graph_build is not None
            and spec_info is None
            and seq_lens_cpu is not None
            and encoder_lens is not None
            and flashinfer_backend.global_override_indptr_cpu is None
            and seq_lens.shape[0] == graph_build.batch_size
            and seq_lens.data_ptr() == graph_build.seq_lens_ptr
            and encoder_lens.data_ptr() == graph_build.encoder_lens_ptr
            and req_pool_indices.data_ptr() == graph_build.req_pool_indices_ptr
        )

    def forget_plan(self, decode_wrappers: list[DecodeAttentionWrapper]) -> None:
        """Wrapper 0 is about to be planned with lengths this class does not check."""
        self.held_plans.pop(decode_wrappers[0], None)

    def plan_self_attention(
        self,
        updater: FlashInferIndicesUpdaterDecode,
        wrapper: DecodeAttentionWrapper,
        seq_lens_cpu: torch.Tensor,
        fixed_split_size: int | None,
        disable_split_kv: bool | None,
    ) -> None:
        """Plan wrapper 0 as call_begin_forward does, without its device index build, unless the held plan covers these rows."""
        longest_row_tokens = int(seq_lens_cpu.max())
        held_plan = self.held_plans.get(wrapper)
        if (
            held_plan is not None
            and held_plan.fixed_split_size == fixed_split_size
            and held_plan.disable_split_kv == disable_split_kv
            and longest_row_tokens <= held_plan.max_tokens
        ):
            # The wrapper's workspace already holds the plan this one would write.
            self.reused_plans += 1
        else:
            batch_size = seq_lens_cpu.shape[0]
            index_dtype = updater.kv_indptr[0].dtype
            indptr_host = torch.empty(batch_size + 1, dtype=index_dtype)
            indptr_host[0] = 0
            indptr_host[1:] = torch.cumsum(seq_lens_cpu, dim=0)
            # The graph-mode fast plan neither reads nor copies the device indptr and indices; the replay writes them before the attention reads them.
            wrapper.begin_forward(
                updater.kv_indptr[0][: batch_size + 1],
                wrapper._paged_kv_indices_buf,  # noqa: leading-underscore  # FlashInfer's graph index buffer
                updater.kv_last_page_len[:batch_size],
                updater.num_qo_heads,
                updater.num_kv_heads,
                updater.head_dim,
                1,
                data_type=updater.data_type,
                q_data_type=updater.q_data_type,
                non_blocking=True,
                fixed_split_size=fixed_split_size,
                disable_split_kv=(
                    disable_split_kv if disable_split_kv is not None else False
                ),
                global_override_indptr_cpu=indptr_host,
            )
            # FlashInfer's plan, and the host copy of its bytes.
            plan_info = wrapper._plan_info  # noqa: leading-underscore
            plan_bytes = (
                wrapper._pin_memory_int_workspace_buffer  # noqa: leading-underscore
            )
            if (
                not self.reuse_self_attention_plans
                or plan_info is None
                or len(plan_info) != DECODE_PLAN_INFO_FIELDS
                or not plan_info[DECODE_PLAN_SPLIT_KV_INDEX]
            ):
                self.held_plans.pop(wrapper, None)
            else:
                chunk_offset = plan_info[DECODE_PLAN_CHUNK_SIZE_OFFSET_INDEX]
                chunk_tokens = int(
                    plan_bytes[chunk_offset : chunk_offset + index_dtype.itemsize]
                    .clone()
                    .view(index_dtype)[0]
                )
                # note (zhaochenyang20): a chunk longer than every row means FlashInfer's split-KV search stopped at its floor, so rows that all fit that chunk plan to these same bytes; rows that need more chunks are planned again.
                if longest_row_tokens < chunk_tokens:
                    self.held_plans[wrapper] = HeldSelfAttentionPlan(
                        fixed_split_size=fixed_split_size,
                        disable_split_kv=disable_split_kv,
                        max_tokens=chunk_tokens,
                    )
                else:
                    self.held_plans.pop(wrapper, None)
        self.graph_replays += 1
        if self.graph_replays % GRAPH_INDEX_LOG_EVERY_REPLAYS == 0:
            logger.info(
                f"Cohere ASR v2 decode graph index builds: {self.graph_replays} "
                f"replays, {self.reused_plans} kept self-attention plans"
            )
        else:
            pass


def install_cohere_asr_v2_decode_graph_indices(
    sglang_runner: SGLModelRunner, *, model_name: str
) -> CohereAsrV2DecodeGraphIndices | None:
    """Make the decode graphs build wrapper 0's indices, before they are captured, where the backend supports it."""
    attn_backend = sglang_runner.attn_backend
    if not isinstance(attn_backend, FlashInferAttnBackend):
        reason = "the attention backend is not FlashInfer"
    elif attn_backend.dispatch_reason != WrapperDispatch.CROSS_ATTENTION:
        reason = "the FlashInfer backend does not dispatch cross-attention"
    elif attn_backend.decode_backend != "fa2":
        # cuDNN and auto backends may plan through the regular planner, which copies the device indptr and indices at plan time.
        reason = f"the decode backend is {attn_backend.decode_backend!r}, not 'fa2'"
    elif attn_backend.runner_ids.reads_are_translated:
        # The out-of-graph build would gather through a per-step read table.
        reason = "KV reads are translated"
    elif envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get():
        reason = "the metadata glue graph captures the out-of-graph prep"
    else:
        reason = None
    if reason is not None:
        logger.info(
            f"{model_name} decode self-attention indices stay out of the graph: {reason}"
        )
        return None
    else:
        pass
    # The kept plans rely on the CUDA-core decode plan; the tensor-core planner is a prefill plan with other inputs.
    reuse_plans = not attn_backend.decode_use_tensor_cores
    graph_indices = CohereAsrV2DecodeGraphIndices(
        attn_backend, reuse_self_attention_plans=reuse_plans
    )
    wrapped_prep = attn_backend.init_forward_metadata_out_graph

    def init_forward_metadata_out_graph(
        forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        # A decode capture preps its bucket in full; its graph head then arms the bucket again, with no plan held.
        wrappers = (
            attn_backend.decode_cuda_graph_metadata.get(forward_batch.batch_size)
            if in_capture and forward_batch.forward_mode.is_decode()
            else None
        )
        if wrappers:
            graph_indices.graph_builds.pop(wrappers[0], None)
            graph_indices.forget_plan(wrappers)
        else:
            pass
        wrapped_prep(forward_batch, in_capture=in_capture)

    attn_backend.init_forward_metadata_out_graph = init_forward_metadata_out_graph
    sglang_runner.capture_head_hooks.append(graph_indices.capture_head_hook)
    # Nothing is captured yet: CohereAsrV2GreedyGraphIds logs the first step that takes the graph's greedy tokens after a kept self-attention plan was reused.
    logger.info(
        f"{model_name} decode graph captures add the self-attention index build"
        + (
            "; covered replays keep self-attention plans that fit the rows"
            if reuse_plans
            else "; self-attention plans run every step"
        )
    )
    return graph_indices
