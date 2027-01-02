# SPDX-License-Identifier: Apache-2.0
"""Length-aware prefill admission for continuous VoxCPM prompts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.prefill_admission import (
    CLIP_MAX_NEW_TOKENS,
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from typing_extensions import Unpack

from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, OmniSchedulerArguments

ESTIMATED_SECONDS_PER_TEXT_TOKEN = 0.32  # Allow roughly three spoken tokens per second.
ESTIMATED_BASE_SECONDS = 1.28  # Allow eight 160 ms patches for pauses in short prompts.
TAIL_RUNWAY_PATCHES = 8  # Keep 0.64 to 1.28 seconds in reserve for slower speech.
PREFILL_TO_DECODE_WORK_DIVISOR = 16.0  # Discount prefill for token parallelism.
DEFAULT_LENGTH_AGING_PATCHES_PER_STEP = 0.5
DEFAULT_MAX_BACKFILL_BYPASSES = 4


@dataclass(kw_only=True)
class VoxCPMPrefillSelection:
    admitted_request_limit: int = 0
    bypassed_heads_by_request_id: dict[str, list[Req]] = field(default_factory=dict)
    drain_head: Req | None = None
    blocking_heads: tuple[Req, ...] = ()

    @property
    def is_drain_hold_active(self) -> bool:
        return self.drain_head is not None


PREFILL_SELECTION: ContextVar[VoxCPMPrefillSelection] = ContextVar("PREFILL_SELECTION")
PATCH_DURATION_SECONDS: ContextVar[float] = ContextVar("PATCH_DURATION_SECONDS")


def estimate_decode_patches(
    target_text_token_count: int,
    min_length: int,
    max_new_tokens: int,
    patch_duration_seconds: float,
) -> int:
    if not math.isfinite(patch_duration_seconds) or patch_duration_seconds <= 0:
        raise ValueError("patch_duration_seconds must be finite and positive")
    elif min(target_text_token_count, min_length, max_new_tokens) < 0:
        raise ValueError("VoxCPM token and patch counts must be nonnegative")
    else:
        estimated_patches = math.ceil(
            target_text_token_count
            * (ESTIMATED_SECONDS_PER_TEXT_TOKEN / patch_duration_seconds)
        ) + math.ceil(ESTIMATED_BASE_SECONDS / patch_duration_seconds)
        return min(max_new_tokens, max(min_length + 1, estimated_patches))


def estimated_decode_kv_tokens(request: Req, patch_duration_seconds: float) -> int:
    max_new_tokens = request.sampling_params.max_new_tokens
    generated_patches = len(request.output_ids)
    remaining_cap = max(0, min(max_new_tokens - generated_patches, CLIP_MAX_NEW_TOKENS))
    if request.retracted_stain:
        return remaining_cap
    else:
        request_data: VoxCPMSGLangRequestData = request.omni_data
        assert request_data.state is not None
        estimated_total = estimate_decode_patches(
            request_data.target_text_token_count,
            int(request_data.state.generation_kwargs["min_len"]),
            max_new_tokens,
            patch_duration_seconds,
        )
        remaining_estimate = estimated_total - generated_patches
        return min(max(remaining_estimate, TAIL_RUNWAY_PATCHES), remaining_cap)


def select_backfill_batch(
    waiting: Iterable[Req],
    running_reqs: Sequence[Req],
    *,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    tree_cache: BasePrefixCache,
    max_prefill_tokens: int,
    num_allocatable_reqs: int,
    scheduling_step_count: int,
    patch_duration_seconds: float,
    length_aging_patches_per_step: float,
    max_backfill_bypasses: int,
) -> tuple[list[Req], VoxCPMPrefillSelection]:
    """Plan a queue permutation against a private budget without touching request state."""
    decode_tokens = {
        request: estimated_decode_kv_tokens(request, patch_duration_seconds)
        for request in waiting
    }
    work_patches = {
        request: tokens + len(request.origin_input_ids) / PREFILL_TO_DECODE_WORK_DIVISOR
        for request, tokens in decode_tokens.items()
    }

    def priority(request: Req) -> tuple[int, float, int]:
        request_data: VoxCPMSGLangRequestData = request.omni_data
        assert request_data.queue_entry_step is not None
        assert request_data.queue_entry_sequence is not None
        waited_forward_steps = max(
            0, scheduling_step_count - request_data.queue_entry_step
        )
        aged_score = (
            work_patches[request] - length_aging_patches_per_step * waited_forward_steps
        )
        return (
            0 if request.retracted_stain else 1,
            aged_score,
            request_data.queue_entry_sequence,
        )

    ordered = sorted(decode_tokens, key=priority)
    budget = create_prefill_budget(token_to_kv_pool_allocator, tree_cache)
    budget.total_offset += sum(
        estimated_decode_kv_tokens(request, patch_duration_seconds)
        for request in running_reqs
    )
    selection = VoxCPMPrefillSelection()
    admitted: list[Req] = []
    blocked_heads: list[Req] = []
    blocking_head_count = 0
    shortest_blocked_patches = math.inf
    admission_limit = num_allocatable_reqs
    for request in ordered:
        if len(admitted) >= admission_limit:
            break
        else:
            pass
        # A retracted prompt replays its generated patches without prefix sharing.
        prompt_tokens = len(request.origin_input_ids) + len(request.output_ids)
        paged_tokens = budget.ceil_paged_tokens(prompt_tokens)
        slot_tokens = token_to_kv_pool_allocator.request_slot_reserve(
            has_req_pool_slot=request.kv.req_pool_idx is not None,
            prefill_tokens=prompt_tokens,
        )
        request_rows = budget.request_rows(request)
        total_tokens = (
            prompt_tokens + decode_tokens[request] + budget.page_size + slot_tokens
        )
        fits_memory, _ = budget.check_prefill(
            extend_input_len=prompt_tokens,
            total_tokens=total_tokens,
            max_new_tokens=decode_tokens[request],
            input_tokens=prompt_tokens,
            request_rows=request_rows,
            chunk_limit=None,
        )
        # With chunking disabled, the first prompt may exceed the compute budget.
        fits_prefill = not admitted or paged_tokens < max_prefill_tokens
        if budget.unschedulable:
            # Let the native adder abort a request that can never fit an empty pool.
            admitted.append(request)
            selection.bypassed_heads_by_request_id[request.rid] = []
            break
        elif not fits_memory or not fits_prefill:
            remaining_bypasses = (
                0
                if request.retracted_stain
                else max_backfill_bypasses - request.omni_data.backfill_bypass_count
            )
            if remaining_bypasses <= 0:
                selection.drain_head = request
                break
            else:
                blocked_heads.append(request)
                shortest_blocked_patches = min(
                    shortest_blocked_patches, work_patches[request]
                )
                # Each later admission would spend one bypass from every blocked head.
                admission_limit = min(
                    admission_limit, len(admitted) + remaining_bypasses
                )
        elif work_patches[request] < shortest_blocked_patches:
            admitted.append(request)
            selection.bypassed_heads_by_request_id[request.rid] = blocked_heads.copy()
            budget.reserve(
                prompt_tokens,
                decode_tokens[request],
                extra_tokens=slot_tokens,
                request_rows=request_rows,
            )
            max_prefill_tokens -= paged_tokens
        else:
            # Only heads preceding a skipped fitting request can unblock it on abort.
            blocking_head_count = len(blocked_heads)

    selection.admitted_request_limit = len(admitted)
    if not admitted and blocking_head_count:
        selection.blocking_heads = tuple(blocked_heads[:blocking_head_count])
    else:
        pass
    selected = set(admitted)
    deferred = [request for request in ordered if request not in selected]
    return admitted + deferred, selection


class VoxCPMPrefillAdder(PrefillAdder):
    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: int | None
    ) -> AddReqResult:
        selection = PREFILL_SELECTION.get()
        # The last chunk can already be in the batch after its queue marker clears.
        if has_chunked_req:
            return AddReqResult.OTHER
        elif selection.admitted_request_limit == 0 and not self.can_run_list:
            return AddReqResult.NO_TOKEN
        elif (
            len(self.can_run_list) >= selection.admitted_request_limit
            or req.rid not in selection.bypassed_heads_by_request_id
        ):
            return AddReqResult.OTHER
        else:
            return super().add_one_req(req, has_chunked_req, truncation_align_size)

    def _get_running_request_total_token_offset(  # noqa: leading-underscore  # upstream PrefillAdder hook
        self, req: Req
    ) -> int:
        # The acoustic estimate already accounts for early stops.
        return estimated_decode_kv_tokens(req, PATCH_DURATION_SECONDS.get())

    def _swa_new_tokens(
        self, req: Req
    ) -> int:  # noqa: leading-underscore  # upstream PrefillAdder hook
        return estimated_decode_kv_tokens(req, PATCH_DURATION_SECONDS.get())

    def _commit_prefill_admission(  # noqa: leading-underscore  # upstream PrefillAdder hook
        self, req: Req, admission: _PrefillAdmission, state_slots: int
    ) -> None:
        # Charge and selection use _swa_new_tokens, but the admission carries the stopping cap.
        if not admission.is_chunked:
            decode_tokens = estimated_decode_kv_tokens(
                req, PATCH_DURATION_SECONDS.get()
            )
            admission = replace(admission, max_new_tokens=decode_tokens)
        else:
            pass
        super()._commit_prefill_admission(req, admission, state_slots)


class VoxCPMSchedulePlanner(SchedulePlanner):
    scheduler: VoxCPMScheduler

    def calc_priority(
        self,
        waiting: Iterable[Req],
        running_reqs: list[Req] | None = None,
        processed_tokens: int = 0,
        bootstrap_queue: Iterable[Req] = (),
    ) -> list[Req]:
        scheduler = self.scheduler
        if scheduler.chunked_req is not None:
            return list(waiting)
        elif running_reqs is None or PREFILL_SELECTION.get(None) is None:
            return super().calc_priority(
                waiting, running_reqs, processed_tokens, bootstrap_queue
            )
        else:
            ordered, selection = select_backfill_batch(
                waiting,
                running_reqs,
                token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
                tree_cache=self.tree_cache,
                max_prefill_tokens=scheduler.max_prefill_tokens,
                num_allocatable_reqs=scheduler.get_num_allocatable_reqs(
                    len(running_reqs)
                ),
                scheduling_step_count=scheduler.scheduling_step_count,
                patch_duration_seconds=scheduler.patch_duration_seconds,
                length_aging_patches_per_step=scheduler.length_aging_patches_per_step,
                max_backfill_bypasses=scheduler.max_backfill_bypasses,
            )
            PREFILL_SELECTION.set(selection)
            return ordered


class VoxCPMScheduler(OmniScheduler[VoxCPMSGLangRequestData]):
    schedule_planner_class = VoxCPMSchedulePlanner

    def __init__(
        self,
        *,
        patch_duration_seconds: float,
        length_aging_patches_per_step: float,
        max_backfill_bypasses: int,
        **kwargs: Unpack[OmniSchedulerArguments[VoxCPMSGLangRequestData]],
    ) -> None:
        if (
            isinstance(length_aging_patches_per_step, bool)
            or not isinstance(length_aging_patches_per_step, (int, float))
            or not math.isfinite(length_aging_patches_per_step)
            or length_aging_patches_per_step <= 0
        ):
            raise ValueError(
                "length_aging_patches_per_step must be finite and positive"
            )
        else:
            super().__init__(**kwargs)
        self.patch_duration_seconds = patch_duration_seconds
        self.length_aging_patches_per_step = length_aging_patches_per_step
        self.max_backfill_bypasses = max_backfill_bypasses
        self.scheduling_step_count = 0
        self.next_queue_sequence = 0
        self.has_new_waiting_requests = False
        self.drain_head: Req | None = None
        self.blocking_heads: tuple[Req, ...] = ()
        self.schedule_planner.scheduler = self
        self.enable_priority_preemption = False

    def run_batch(
        self, batch: ScheduleBatch, pp_proxy_tensors: PPProxyTensors | None = None
    ) -> GenerationBatchResult:
        self.scheduling_step_count += 1
        return super().run_batch(batch, pp_proxy_tensors)

    def is_waiting_request(self, request: Req) -> bool:
        return request in self.waiting_queue

    def record_queue_entry(self, request: Req) -> None:
        if not self.is_waiting_request(request):
            return
        else:
            self.has_new_waiting_requests = True
        request_data: VoxCPMSGLangRequestData = request.omni_data
        if request_data.queue_entry_step is None:
            request_data.queue_entry_step = self.scheduling_step_count
            request_data.queue_entry_sequence = self.next_queue_sequence
            self.next_queue_sequence += 1
        else:
            pass

    def enqueue_built_request(
        self,
        payload: StagePayload,
        pending_stream_done: bool,
        req_data: VoxCPMSGLangRequestData,
        *,
        request_admission_lock_held: bool = False,
    ) -> None:
        super().enqueue_built_request(
            payload,
            pending_stream_done,
            req_data,
            request_admission_lock_held=request_admission_lock_held,
        )
        self.record_queue_entry(req_data.req)

    def _add_request_to_queue(  # noqa: leading-underscore  # upstream scheduler contract
        self, req: Req, is_retracted: bool = False
    ) -> None:
        super()._add_request_to_queue(req, is_retracted=is_retracted)
        self.record_queue_entry(req)

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return VoxCPMPrefillAdder

    @property
    def is_drain_hold_active(self) -> bool:
        if self.drain_head is not None and self.is_waiting_request(self.drain_head):
            return True
        else:
            return any(
                request.retracted_stain
                or (
                    self.max_backfill_bypasses > 0
                    and request.omni_data.backfill_bypass_count
                    >= self.max_backfill_bypasses
                )
                for request in self.waiting_queue
            )

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        continuing_chunk = self.chunked_req is not None
        has_recorded_heads = self.drain_head is not None or bool(self.blocking_heads)
        if (
            not continuing_chunk
            and running_batch.batch_is_full
            and (self.has_new_waiting_requests or has_recorded_heads)
            and self.get_num_allocatable_reqs(
                len(running_batch.reqs), running_batch=running_batch
            )
            > 0
        ):
            if (
                self.has_new_waiting_requests
                and self.drain_head is None
                and not self.is_drain_hold_active
            ):
                running_batch.batch_is_full = False
            elif has_recorded_heads:
                drain_held = self.drain_head is None or self.is_waiting_request(
                    self.drain_head
                )
                blocking_held = all(
                    self.is_waiting_request(head) for head in self.blocking_heads
                )
                running_batch.batch_is_full = drain_held and blocking_held
                # The shared prefill path snapshots the entire queue before checking fullness.
                if (
                    running_batch.batch_is_full
                    and not running_batch.is_empty()
                    and not self.is_hybrid_swa
                ):
                    self.prefill_admission_no_token = False
                    return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
                else:
                    pass
            else:
                pass
        else:
            pass

        preserve_full_batch = continuing_chunk and running_batch.batch_is_full
        pending = VoxCPMPrefillSelection()
        selection_token = PREFILL_SELECTION.set(pending)
        duration_token = PATCH_DURATION_SECONDS.set(self.patch_duration_seconds)
        try:
            plan = super().get_new_batch_prefill(running_batch)
            selection = PREFILL_SELECTION.get()
            # Preserve pending work across early returns unless the queue emptied.
            if not self.waiting_queue:
                self.drain_head = None
                self.blocking_heads = ()
            elif selection is pending:
                return plan
            else:
                self.drain_head = selection.drain_head
                self.blocking_heads = selection.blocking_heads
            self.has_new_waiting_requests = False
            if plan.batch_to_run is None:
                return plan
            else:
                for request in plan.batch_to_run.reqs:
                    for head in selection.bypassed_heads_by_request_id.get(
                        request.rid, ()
                    ):
                        head.omni_data.backfill_bypass_count += 1
                return plan
        finally:
            PATCH_DURATION_SECONDS.reset(duration_token)
            PREFILL_SELECTION.reset(selection_token)
            if preserve_full_batch:
                running_batch.batch_is_full = True
            else:
                pass
