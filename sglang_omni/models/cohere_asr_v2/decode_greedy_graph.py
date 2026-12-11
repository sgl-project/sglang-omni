# SPDX-License-Identifier: Apache-2.0
"""The greedy argmax Cohere ASR v2 records at the tail of its decode CUDA graphs, and the model runner that takes it in place of the sampler's."""

from __future__ import annotations

import logging
import weakref

import torch
from sglang.kernels.ops.sampling import argmax_jit
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel

from sglang_omni.model_runner.base import ModelRunner, request_suppress_tokens
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.models.cohere_asr_v2.decode_graph_indices import (
    CohereAsrV2DecodeGraphIndices,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestDataInput,
    SchedulerOutput,
    SchedulerRequest,
)

logger = logging.getLogger(__name__)


class CohereAsrV2GreedyGraphIds:
    """The greedy argmax each decode graph records, and when it equals the sampler's pick."""

    def __init__(
        self,
        *,
        max_rows: int,
        device: torch.device,
        graph_indices: CohereAsrV2DecodeGraphIndices | None,
    ) -> None:
        # note (0xjeffro): replays write these in place, and capture runs under inference mode, so they are made as normal tensors up front.
        with torch.inference_mode(False):
            self.ids = torch.zeros((max_rows,), dtype=torch.int64, device=device)
            # The argmax kernel's cross-block slots; each launch zeroes the ones it used.
            self.argmax_workspace = torch.zeros(
                (max_rows,), dtype=torch.int64, device=device
            )
        # The decode buckets of each graph runner whose graphs record the argmax.
        self.recorded_batch_sizes: weakref.WeakKeyDictionary[
            DecodeCudaGraphRunner, set[int]
        ] = weakref.WeakKeyDictionary()
        # The decode graphs' index build, whose first kept plan the first-use line also waits for.
        self.graph_indices = graph_indices
        self.has_logged_first_use = False

    def capture_tail_hook(
        self,
        runner: DecodeCudaGraphRunner,
        out: LogitsProcessorOutput | torch.Tensor,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ) -> None:
        """Record the sampler's greedy pick of each captured row at the tail of a decode graph."""
        logits = (
            out.next_token_logits if isinstance(out, LogitsProcessorOutput) else None
        )
        if (
            logits is None
            or not forward_batch.forward_mode.is_decode()
            or forward_batch.spec_info is not None
            or runner.captured_req_width != 1
            or logits.ndim != 2
            or logits.shape[0] != forward_batch.batch_size
            or logits.shape[0] != num_tokens
            or logits.shape[0] > self.ids.shape[0]
        ):
            return
        else:
            pass
        ids = self.ids[: logits.shape[0]]
        # The sampler's argmax kernel, given a workspace so a capture never allocates one; the pick does not depend on where the partial maxima go.
        if logits.is_cuda and argmax_jit.can_argmax(logits):
            argmax_jit.argmax(logits, out=ids, workspace=self.argmax_workspace)
        else:
            torch.argmax(logits, dim=-1, out=ids)
        self.recorded_batch_sizes.setdefault(runner, set()).add(
            forward_batch.batch_size
        )

    def recorded_ids(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
        *,
        sglang_runner: SGLModelRunner,
    ) -> torch.Tensor | None:
        """The ids this forward's graph replay recorded, if they are what the sampler would pick."""
        graph_runner = sglang_runner.decode_cuda_graph_runner
        batch_sizes = (
            self.recorded_batch_sizes.get(graph_runner)
            if graph_runner is not None
            else None
        )
        logits_output = result.logits_output
        logits = (
            logits_output.next_token_logits
            if isinstance(logits_output, LogitsProcessorOutput)
            else None
        )
        rows = len(requests)
        if (
            forward_batch is None
            or batch_sizes is None
            or logits is None
            or rows == 0
            # This very forward replayed a decode graph, and the runner still holds that replay's bucket (load_batch set both).
            or not result.can_run_cuda_graph
            or not forward_batch.forward_mode.is_decode()
            or graph_runner.bs not in batch_sizes
            or graph_runner.raw_bs != rows
            or logits.ndim != 2
            or logits.shape[0] != rows
        ):
            return None
        elif not greedy_ids_match_sampler(forward_batch, requests, sglang_runner):
            return None
        else:
            if self.has_logged_first_use:
                pass
            elif self.graph_indices is None:
                logger.info(
                    "Cohere ASR v2 decode takes its greedy tokens from the argmax "
                    "recorded in the decode graph"
                )
                self.has_logged_first_use = True
            elif self.graph_indices.reused_plans > 0:
                logger.info(
                    "Cohere ASR v2 decode graphs built the self-attention indices, "
                    "kept a self-attention plan and supplied the greedy tokens"
                )
                self.has_logged_first_use = True
            else:
                pass
            return self.ids[:rows]


def greedy_ids_match_sampler(
    forward_batch: ForwardBatch,
    requests: list[SchedulerRequest],
    sglang_runner: SGLModelRunner,
) -> bool:
    """Whether ModelRunner.sample_next_token_ids would return the plain argmax of the replayed logits.

    Every step between the graph's logits and the sampler's greedy argmax must leave the logits unchanged and add nothing else: suppress tokens, seeds, logprobs, logit bias, grammar, penalties, custom processors, watermark, sampling observer and mask capture, canary, n-gram embedding update and token sync.
    """
    sampling_info = forward_batch.sampling_info
    observer = sglang_runner.sampling_observer
    penalizer = sampling_info.penalizer_orchestrator
    if (
        not sampling_info.is_all_greedy
        or forward_batch.return_logprob
        or forward_batch.spec_info is not None
        or forward_batch.ngram_embedding_info is not None
        or sampling_info.logit_bias is not None
        or sampling_info.grammars
        or sampling_info.grammar_mask is not None
        or sampling_info.has_custom_logit_processor
        or (penalizer is not None and penalizer.is_required)
        or sampling_info.acc_additive_penalties is not None
        or sampling_info.acc_scaling_penalties is not None
        or sampling_info.sampling_mask_batch_indices is not None
        or sampling_info.sampling_seed is not None
        or sampling_info.rows_with_seed is not None
        or (
            sglang_runner.watermark_state is not None
            and sampling_info.has_watermark_candidates
        )
        or (observer is not None and observer.is_active(sampling_info))
        or sglang_runner.canary_manager is not None
        or sglang_runner.uocr_greedy_graph is not None
    ):
        return False
    else:
        return all(
            not request.data.return_logprob
            and not request_suppress_tokens(request)
            and request.data.req.sampling_params.sampling_seed is None
            for request in requests
        )


class CohereAsrV2ModelRunner(ModelRunner[RequestDataInput]):
    """Takes greedy decode tokens from the argmax the decode graph recorded."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        greedy_ids: CohereAsrV2GreedyGraphIds,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.greedy_ids = greedy_ids

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor | None:
        self.take_graph_greedy_ids(result, forward_batch, requests)
        return super().post_decode_launch(result, forward_batch, requests)

    def ensure_next_token_ids(
        self,
        batch_result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        scheduler_output: SchedulerOutput,
    ) -> None:
        if schedule_batch.is_prefill_only:
            pass
        else:
            self.take_graph_greedy_ids(
                batch_result, forward_batch, scheduler_output.requests
            )
        super().ensure_next_token_ids(
            batch_result, forward_batch, schedule_batch, scheduler_output
        )

    def take_graph_greedy_ids(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """Use the graph-recorded argmax as this step's tokens when it is the sampler's pick."""
        if result.next_token_ids is not None or (
            self.beam_coordinator is not None and self.beam_coordinator.has_live_groups
        ):
            return
        else:
            pass
        ids = self.greedy_ids.recorded_ids(
            result,
            forward_batch,
            requests,
            sglang_runner=self.tp_worker.model_runner,
        )
        if ids is None:
            pass
        else:
            # ModelRunner.sample clears this first: graph replays reuse the output.
            result.logits_output.auxiliary_device_output = None
            # note (0xjeffro): a view of the graph's fixed buffer, which the next replay overwrites. Every reader is queued on this stream before that replay: the pinned host snapshot of post_decode_launch, the FutureMap copy of publish_next_tokens, and the synchronous loop's own result processing.
            result.next_token_ids = ids


def install_cohere_asr_v2_greedy_graph_ids(
    sglang_runner: SGLModelRunner,
    *,
    model_name: str,
    graph_indices: CohereAsrV2DecodeGraphIndices | None,
) -> CohereAsrV2GreedyGraphIds | None:
    """Make the decode graphs record the greedy argmax, before they are captured, where the sampler would return it."""
    if get_parallel().tp_size != 1:
        reason = "tensor parallelism may sync sampled tokens across ranks"
    elif envs.SGLANG_SANITIZE_NAN_LOGITS.get():
        reason = "the sampler rewrites NaN logits before its argmax"
    elif (
        envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
    ):
        reason = "the sampler checks its logits for NaN"
    elif sglang_runner.plain_decode_runner is not None:
        reason = "plain decode forwards replay another runner's graphs"
    elif sglang_runner.uocr_greedy_graph is not None:
        reason = "the model already records a greedy argmax"
    else:
        reason = None
    if reason is not None:
        logger.info(
            f"{model_name} decode greedy tokens stay with the sampler: {reason}"
        )
        return None
    else:
        req_to_token_pool = sglang_runner.req_to_token_pool
        greedy_ids = CohereAsrV2GreedyGraphIds(
            max_rows=req_to_token_pool.size,
            device=req_to_token_pool.req_to_token.device,
            graph_indices=graph_indices,
        )
        sglang_runner.capture_tail_hooks.append(greedy_ids.capture_tail_hook)
        logger.info(f"{model_name} decode graph captures add the greedy argmax")
        return greedy_ids
