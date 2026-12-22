# SPDX-License-Identifier: Apache-2.0
"""Serve an Omni model worker as the target of SGLang's speculative workers."""

from __future__ import annotations

from typing import Protocol

import torch
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.scheduling.types import SchedulerRequest


class SamplingBarrier(Protocol):
    def __call__(self) -> dict[Req, list[int]]: ...


class SpeculativeTargetWorker:
    """Prefill through the Omni model runner, verify through the SGLang forward."""

    def __init__(
        self, model_worker: ModelWorker, speculative_algorithm: SpeculativeAlgorithm
    ) -> None:
        self.model_worker: ModelWorker = model_worker
        self.model_runner: SGLModelRunner = model_worker.model_runner
        self.model_config: ModelConfig = model_worker.model_config
        self.device: str = model_worker.device
        self.random_seed: int = model_worker.random_seed
        # note (wilsonzheng0327): drafts read a tokenizer only to resolve a mask token
        # their config does not name, and every supported draft names it.
        self.tokenizer: None = None
        # An EAGLE draft extends on the embeddings the target prefilled with.
        self.publishes_prefill_input_embeds: bool = speculative_algorithm.is_eagle()
        # SGLang's EAGLE sampler scales verify rows by acc_scaling_penalties, its relaxed repetition_penalty.
        self.verify_applies_relaxed_penalty: bool = speculative_algorithm.is_eagle()
        self.omni_runner: ModelRunner | None = None
        # note (0xtoward): the step in flight, in verify-row order; set by the scheduler.
        self.verify_requests: list[SchedulerRequest] = []
        # Returns the output ids the queued results have yet to append; set by a scheduler that launches before them.
        self.sampling_barrier: SamplingBarrier | None = None

    def attach_runner(self, omni_runner: ModelRunner) -> None:
        if omni_runner.tp_worker is not self.model_worker:
            raise ValueError("the speculative target runner must use the target worker")
        else:
            omni_runner.retain_prefill_input_embeds = (
                self.publishes_prefill_input_embeds
            )
            self.omni_runner = omni_runner

    def get_memory_pool(self) -> tuple[ReqToTokenPool, BaseTokenToKVPoolAllocator]:
        return self.model_worker.get_memory_pool()

    def forward_batch_generation(
        self,
        batch: ScheduleBatch | None,
        forward_batch: ForwardBatch | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        is_verify: bool = False,
        skip_attn_backend_init: bool | None = None,
        *,
        capture_hidden_mode: CaptureHiddenMode | None = None,
        return_iteration_ids: bool = False,
    ) -> GenerationBatchResult:
        if pp_proxy_tensors is not None:
            raise ValueError("speculative decoding does not support pipeline parallel")
        elif self.omni_runner is None:
            raise RuntimeError("the speculative target runner is not attached")
        elif forward_batch is not None:
            assert batch is None and is_verify
            forward_batch.apply_deprecated_skip_attn_backend_init(
                skip_attn_backend_init
            )
            output = self.model_runner.forward(forward_batch=forward_batch)
            requests = self.verify_requests
            logits = output.logits_output.next_token_logits
            # note (wilsonzheng0327): a compact verify's graph epilogue copies the logits
            # before these hooks would run, so the scheduler admits under it only requests
            # whose hooks change nothing (speculative_request_error).
            is_compact_verify = forward_batch.ragged_verify_layout is not None
            if requests and logits is not None and not is_compact_verify:
                assert logits.shape[0] % len(requests) == 0, (
                    f"{logits.shape[0]} verify rows do not split over "
                    f"{len(requests)} requests"
                )
                rows_per_request = logits.shape[0] // len(requests)
                if self.omni_runner.speculative_verify_takes_logits_hooks:
                    self.omni_runner.apply_speculative_verify_logits(
                        output.logits_output, requests, rows_per_request
                    )
                else:
                    pass
                if (
                    self.omni_runner.speculative_repetition_penalty_owner
                    == "verify_logits"
                ):
                    self.omni_runner.apply_speculative_output_penalties(
                        logits.view(len(requests), rows_per_request, -1),
                        forward_batch,
                        requests,
                    )
                    if self.verify_applies_relaxed_penalty:
                        # note (wilsonzheng0327): repetition_penalty is SGLang's only scaling penalty and the rows
                        # above already carry it exactly, so the sampler must not scale them again.
                        forward_batch.sampling_info.acc_scaling_penalties = None
                    else:
                        pass
                else:
                    pass
                if self.omni_runner.speculative_verify_masks_min_p:
                    self.omni_runner.apply_speculative_min_p(
                        logits.view(len(requests), rows_per_request, -1), requests
                    )
                else:
                    pass
            else:
                pass
            batch_result = GenerationBatchResult(
                logits_output=output.logits_output,
                can_run_cuda_graph=output.can_run_graph,
                expert_distribution_metrics=output.expert_distribution_metrics,
                routed_experts_output=output.routed_experts_output,
                indexer_topk_output=output.indexer_topk_output,
                iteration_ids=(
                    None if not return_iteration_ids else forward_batch.iteration_ids
                ),
                kv_weight_version_record=output.kv_weight_version_record,
            )
            self.omni_runner.post_speculative_target_forward(
                batch_result, forward_batch, None, []
            )
            return batch_result
        else:
            # Prefill runs the model's own hooks and samples with its own sampler.
            assert batch is not None and not is_verify
            omni_runner = self.omni_runner
            forward_batch = ForwardBatch.init_new(
                batch,
                self.model_runner,
                capture_hidden_mode=capture_hidden_mode,
                return_hidden_states_before_norm=False,
            )
            requests = [
                SchedulerRequest(request_id=request.rid, data=request.omni_data)
                for request in batch.reqs
            ]
            batch_result = omni_runner.prepare_and_forward(
                forward_batch, batch, requests, is_prefill=True
            )
            omni_runner.post_speculative_target_forward(
                batch_result, forward_batch, batch, requests
            )
            if omni_runner.retain_prefill_input_embeds:
                batch_result.logits_output.mm_input_embeds = (
                    omni_runner.retained_prefill_input_embeds
                )
                omni_runner.retained_prefill_input_embeds = None
            else:
                pass
            if batch.is_prefill_only:
                batch_result.next_token_ids = torch.zeros(
                    len(forward_batch.seq_lens),
                    dtype=torch.long,
                    device=forward_batch.input_ids.device,
                )
            elif batch_result.next_token_ids is None:
                batch_result.next_token_ids = omni_runner.sample_next_token_ids(
                    batch_result.logits_output, forward_batch, batch, requests
                )
            else:
                pass
            # note (wilsonzheng0327): The draft writes its KV into the slots this
            # plan resolved for the target.
            batch_result.iteration_ids = (
                forward_batch.iteration_ids if return_iteration_ids else None
            )
            return batch_result
