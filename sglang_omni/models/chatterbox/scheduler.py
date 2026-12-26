# SPDX-License-Identifier: Apache-2.0
"""OmniScheduler that pairs every guided Chatterbox request with its unconditional row.

The pairing follows the yue2 CFG runner: the unconditional row is enqueued right
behind its request, admission admits a whole pair or nothing, retractions requeue
both rows together, and aborts cover both ids.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass

from sglang.srt.managers.schedule_batch import NextBatchPlan, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    CLIP_MAX_NEW_TOKENS,
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.runtime_context import get_schedule
from typing_extensions import Unpack

from sglang_omni.models.chatterbox.model_runner import (
    GUIDANCE_SUFFIX,
    ChatterboxRequestData,
    public_request_id,
    rewind_sampling,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, OmniSchedulerArguments


def request_data(req: Req) -> ChatterboxRequestData | None:
    return req.omni_data


def admission_width(queue: list[Req], index: int) -> int:
    """Rows the queue entry at index occupies: two when its CFG twin follows it."""
    data = request_data(queue[index])
    if (
        data is not None
        and data.cfg_uncond is not None
        and index + 1 < len(queue)
        and request_data(queue[index + 1]) is data.cfg_uncond
    ):
        return 2
    else:
        return 1


def paired_queue(queue: list[Req]) -> list[Req]:
    """The queue with each unconditional row moved right behind its request."""
    queued = {id(req) for req in queue}
    twins = {
        id(data.cfg_uncond.req)
        for req in queue
        if (data := request_data(req)) is not None
        and data.cfg_uncond is not None
        and id(data.cfg_uncond.req) in queued
    }
    ordered: list[Req] = []
    for req in queue:
        data = request_data(req)
        if id(req) in twins:
            pass
        elif (
            data is not None
            and data.cfg_uncond is not None
            and id(data.cfg_uncond.req) in twins
        ):
            ordered.extend([req, data.cfg_uncond.req])
        else:
            ordered.append(req)
    return ordered


def copy_queue_sort_key(conditional: Req, unconditional: Req) -> None:
    """Give the unconditional row the priority and queue entry time of its request."""
    unconditional.priority = conditional.priority
    unconditional.time_stats.wait_queue_entry_time = (
        conditional.time_stats.wait_queue_entry_time
    )


def prefill_token_count(req: Req) -> int:
    """Tokens a prefill of req computes; a retracted request replays its output."""
    return len(req.origin_input_ids) + len(req.output_ids)


@dataclass(kw_only=True)
class PrefillSelection:
    admitted_rows: int = 0


# note: the adder is built inside the borrowed prefill pass, so the pass's row limit reaches it here.
PREFILL_SELECTION: ContextVar[PrefillSelection] = ContextVar("PREFILL_SELECTION")


class ChatterboxSchedulePolicy(SchedulePolicy):
    """Order the waiting queue by the configured policy, keeping each CFG pair together."""

    def __init__(self, scheduler: ChatterboxScheduler) -> None:
        policy = scheduler.policy
        super().__init__(
            scheduler.schedule_policy,
            policy.tree_cache,
            policy.enable_hierarchical_cache,
            policy.enable_priority_scheduling,
            policy.schedule_low_priority_values_first,
        )
        self.scheduler: ChatterboxScheduler = scheduler

    def calc_priority(
        self,
        waiting: Iterable[Req],
        running_batch: ScheduleBatch | None = None,
        processed_tokens: int = 0,
        bootstrap_queue: Iterable[Req] = (),
    ) -> list[Req]:
        ordered = super().calc_priority(
            waiting, running_batch, processed_tokens, bootstrap_queue
        )
        # note: a policy such as random places each row alone, and the prefill row cap then admits rows of different requests.
        rows = paired_queue(ordered)
        selection = PREFILL_SELECTION.get(None)
        if running_batch is not None and selection is not None:
            self.scheduler.select_prefill_rows(rows, running_batch, selection)
        else:
            pass
        return rows


class ChatterboxPrefillAdder(PrefillAdder):
    """Admit a CFG request together with its unconditional row, or neither."""

    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: int | None
    ) -> AddReqResult:
        if len(self.can_run_list) >= PREFILL_SELECTION.get().admitted_rows:
            result = AddReqResult.OTHER
        else:
            result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        data = request_data(req)
        admitted = bool(self.can_run_list) and self.can_run_list[-1] is req
        previous = (
            request_data(self.can_run_list[-1])
            if self.can_run_list and not admitted
            else None
        )
        if data is None:
            pass
        elif (
            data.cfg_uncond is not None and admitted and result != AddReqResult.CONTINUE
        ):
            # note: admission stops before the twin, so the request waits with it.
            self.withdraw_last()
        elif (
            data.is_cfg_uncond and previous is not None and previous.cfg_uncond is data
        ):
            self.withdraw_last()
        else:
            pass
        return result

    def withdraw_last(self) -> None:
        req = self.can_run_list.pop()
        self.tree_cache.unlock(req.lock)


class ChatterboxScheduler(OmniScheduler[ChatterboxRequestData]):
    """Admit CFG pairs as units and publish one result per speech request."""

    def __init__(
        self, **kwargs: Unpack[OmniSchedulerArguments[ChatterboxRequestData]]
    ) -> None:
        super().__init__(**kwargs)
        self.policy = ChatterboxSchedulePolicy(self)
        self.decoding_batch: ScheduleBatch | None = None

    def enqueue_built_request(
        self,
        payload: StagePayload,
        pending_stream_done: bool,
        req_data: ChatterboxRequestData,
        *,
        request_admission_lock_held: bool = False,
    ) -> None:
        admission_error = self.kv_capacity_error(req_data) or self.prefill_batch_error(
            req_data
        )
        if admission_error is not None:
            self.emit_request_error(payload.request_id, ValueError(admission_error))
            self.abort(payload.request_id)
            return
        else:
            pass
        super().enqueue_built_request(
            payload,
            pending_stream_done,
            req_data,
            request_admission_lock_held=request_admission_lock_held,
        )
        unconditional = req_data.cfg_uncond
        if unconditional is None:
            return
        elif request_admission_lock_held:
            self.enqueue_unconditional(req_data, unconditional)
        else:
            with self.request_admission_lock:
                self.enqueue_unconditional(req_data, unconditional)

    def kv_capacity_error(self, req_data: ChatterboxRequestData) -> str | None:
        """Reject a request whose rows can never hold the KV cache together."""
        guided = req_data.cfg_uncond is not None
        rows = [req_data, req_data.cfg_uncond] if guided else [req_data]
        page = self.page_size
        required = sum(
            -(-len(row.req.origin_input_ids) // page) * page
            + row.req.sampling_params.max_new_tokens
            for row in rows
        )
        if guided:
            # note: a retracted pair replays its output, and SGLang reserves the first row's whole budget again on top of it.
            required += page + min(
                req_data.req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS
            )
        else:
            pass
        # note: SGLang admits a row only with one spare page, and keeps one token free.
        capacity = (
            self.tp_worker.model_runner.effective_max_total_num_tokens
            - 1
            - len(rows) * self.page_size
        )
        if required <= capacity:
            return None
        else:
            rows_note = " for its two classifier-free guidance rows" if guided else ""
            pool_setting = (
                "max_total_tokens"
                if self.tp_worker.kv_cache_bytes is None
                else "kv_cache_bytes"
            )
            return (
                f"Chatterbox request: needs {required} KV cache tokens{rows_note}, "
                f"above the {capacity}-token limit. Lower max_new_tokens or raise "
                f"--tts_engine.engine.{pool_setting}."
            )

    @staticmethod
    def prefill_batch_error(req_data: ChatterboxRequestData) -> str | None:
        """Reject a guided request when one prefill batch cannot hold its two rows."""
        if req_data.cfg_uncond is None:
            return None
        else:
            prefill_max_requests = get_schedule().prefill_max_requests
            if prefill_max_requests is None or prefill_max_requests >= 2:
                return None
            else:
                return (
                    "Chatterbox request: classifier-free guidance needs "
                    "prefill_max_requests of at least 2"
                )

    def enqueue_unconditional(
        self, req_data: ChatterboxRequestData, unconditional: ChatterboxRequestData
    ) -> None:
        conditional = req_data.req
        if not self.waiting_queue or self.waiting_queue[-1] is not conditional:
            return
        else:
            pass
        req = unconditional.req
        self.normalize_req_token_arrays(req)
        copy_queue_sort_key(conditional, req)
        req._coalesce_enqueue_t = (
            conditional._coalesce_enqueue_t
        )  # noqa: leading-underscore  # upstream spelling
        req._omni_terminal_claimed = (
            False  # noqa: leading-underscore  # upstream spelling
        )
        req.omni_data = unconditional
        move([req], self.waiting_queue)

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return ChatterboxPrefillAdder

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        token_budget = self.max_prefill_tokens
        selection_token = PREFILL_SELECTION.set(PrefillSelection())
        try:
            return super().get_new_batch_prefill(running_batch)
        finally:
            PREFILL_SELECTION.reset(selection_token)
            self.max_prefill_tokens = token_budget

    def select_prefill_rows(
        self,
        rows: list[Req],
        running_batch: ScheduleBatch,
        selection: PrefillSelection,
    ) -> None:
        """Admit only the leading whole CFG pairs of the ordered queue in this pass."""
        limit = self.admission_limit(rows, running_batch)
        token_budget = self.max_prefill_tokens
        if limit >= 2 and admission_width(rows, 0) == 2:
            leading_pair_tokens = prefill_token_count(rows[0]) + prefill_token_count(
                rows[1]
            )
        else:
            leading_pair_tokens = 0
        if leading_pair_tokens >= token_budget:
            # note: SGLang admits only one request above the prefill budget; a CFG pair needs both.
            self.max_prefill_tokens = token_budget + leading_pair_tokens
        else:
            pass
        selection.admitted_rows = limit

    def admission_limit(self, queue: list[Req], running_batch: ScheduleBatch) -> int:
        """How many leading queue entries the adder may see, never splitting a CFG pair."""
        allocatable = int(self.get_num_allocatable_reqs(len(running_batch.reqs)))
        budget = int(self.max_prefill_tokens)
        index = tokens = 0
        while index < len(queue):
            width = admission_width(queue, index)
            group_tokens = sum(
                prefill_token_count(queue[row]) for row in range(index, index + width)
            )
            if index + width > allocatable or (
                index and tokens + group_tokens > budget
            ):
                break
            else:
                tokens += group_tokens
                index += width
        return index

    def update_running_batch(self, batch: ScheduleBatch) -> ScheduleBatch | None:
        self.decoding_batch = batch
        try:
            return super().update_running_batch(batch)
        finally:
            self.decoding_batch = None

    def requeue_cfg_pair(
        self, req: Req, data: ChatterboxRequestData, batch: ScheduleBatch
    ) -> None:
        """Retract both rows of a CFG pair when SGLang retracts one, then queue them in order."""
        if any(queued is req for queued in self.waiting_queue):
            return
        elif data.is_cfg_uncond:
            guided = next(
                (
                    running
                    for running in batch.reqs
                    if (running_data := request_data(running)) is not None
                    and running_data.cfg_uncond is data
                ),
                None,
            )
            # note: a request that left the batch was retracted in this step and queues both rows, or was aborted.
            pair = [] if guided is None else [guided, req]
        else:
            assert data.cfg_uncond is not None
            twin = data.cfg_uncond.req
            if twin.to_finish is not None and req.to_finish is None:
                # note: SGLang aborts the last row when even it does not fit the KV cache.
                self.emit_request_error(
                    req.rid, RuntimeError("Chatterbox CFG rows do not fit the KV cache")
                )
                pair = []
            else:
                # note: an aborted pair is requeued whole and finishes on its next step.
                pair = [req, twin]
        for row in pair:
            index = next(
                (
                    position
                    for position, running in enumerate(batch.reqs)
                    if running is row
                ),
                None,
            )
            if index is None:
                pass
            else:
                batch.release_req(index, len(batch.reqs) - 1, self.request_retirer)
                batch.filter_batch(
                    keep_indices=[
                        position
                        for position in range(len(batch.reqs))
                        if position != index
                    ]
                )
        for row in pair:
            self.requeue(row, True)

    def _add_request_to_queue(  # noqa: leading-underscore  # upstream spelling
        self, req: Req, is_retracted: bool = False
    ) -> None:
        data = request_data(req)
        batch = self.decoding_batch
        if (
            is_retracted
            and batch is not None
            and data is not None
            and (data.cfg_uncond is not None or data.is_cfg_uncond)
        ):
            self.requeue_cfg_pair(req, data, batch)
        else:
            self.requeue(req, is_retracted)

    def requeue(self, req: Req, is_retracted: bool) -> None:
        data = request_data(req)
        if req.is_retracted and data is not None:
            # note: SGLang drops the token a retracted row sampled one step ahead.
            rewind_sampling(data, req.output_ids)
        else:
            pass
        super()._add_request_to_queue(req, is_retracted=is_retracted)

    def retract_running_requests(self) -> int:
        retracted = super().retract_running_requests()
        # note: this path queues rows one by one in batch order, which SGLang reorders when it retracts for memory.
        queue = paired_queue(list(self.waiting_queue))
        for index in range(len(queue) - 1):
            if admission_width(queue, index) == 2:
                copy_queue_sort_key(queue[index], queue[index + 1])
            else:
                pass
        self.waiting_queue.reorder(queue)
        return retracted

    def emit_request_error(self, request_id: str, error: Exception) -> None:
        super().emit_request_error(public_request_id(request_id), error)

    def abort(self, request_id: str, *, defer_running_cleanup: bool = True) -> None:
        public_id = public_request_id(request_id)
        # note: both rows of a guided request must stop together between steps.
        if self.handle_abort_before_row_cleanup(public_id):
            return
        else:
            pass
        for internal_id in (public_id, f"{public_id}{GUIDANCE_SUFFIX}"):
            super().abort(internal_id, defer_running_cleanup=defer_running_cleanup)
