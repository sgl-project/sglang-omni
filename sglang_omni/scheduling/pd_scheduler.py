# SPDX-License-Identifier: Apache-2.0
"""Scheduler roles for explicit Prefill/Decode pipeline stages."""

from __future__ import annotations

import logging
import queue
import threading
import types
from collections.abc import Mapping
from contextlib import nullcontext
from uuid import uuid4

import torch
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.scheduler import Scheduler as _Upstream
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

from sglang_omni.admission import AdminDroppedRequestError
from sglang_omni.comm.kv_transfer import KVPageTransfer
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import AdminActionResult, OmniScheduler
from sglang_omni.scheduling.pd_receiver import DecodeKVReceiver
from sglang_omni.scheduling.pd_utils import (
    DecodeAdmission,
    SGLangKVLease,
    StateBuilder,
    StateRestorer,
    build_kv_pool,
    continuation_from_req,
    defer_first_token_finish,
    req_from_continuation,
    request_page_indices,
    serialize_kv_allocator,
)
from sglang_omni.scheduling.types import RequestOutput

logger = logging.getLogger(__name__)

DEFAULT_MAX_IN_FLIGHT_HANDOFFS = 32


class PrefillChunkReserveAdder(PrefillAdder):
    """Reserve unscheduled tail pages for an in-progress chunked prefill request."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.chunked_req_parked = False

    def budget_state(self) -> AddReqResult:
        if self.chunked_req_parked:
            return AddReqResult.OTHER
        else:
            return super().budget_state()

    def reserve_chunk_tail(self, req: Req) -> None:
        unscheduled_tail_tokens = max(
            len(req.full_untruncated_fill_ids) - req.extend_end,
            0,
        )
        if unscheduled_tail_tokens > 0:
            self.memory_budget.total_offset += unscheduled_tail_tokens
            self.memory_budget.current_offset += unscheduled_tail_tokens
        else:
            pass

    def add_chunked_req(self, req: Req) -> Req | None:
        remaining_req = super().add_chunked_req(req)
        if remaining_req is req:
            was_admitted = bool(self.can_run_list) and self.can_run_list[-1] is req
            if was_admitted:
                self.reserve_chunk_tail(req)
            else:
                self.chunked_req_parked = True
                self.rem_input_tokens = 0
        else:
            pass
        return remaining_req

    def add_one_req(
        self,
        req: Req,
        has_chunked_req: bool,
        truncation_align_size: int | None,
    ) -> AddReqResult:
        result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        if self.new_chunked_req is req:
            self.reserve_chunk_tail(req)
            return self.budget_state()
        else:
            return result


class LeasedPrefillChunkReserveAdder(PrefillChunkReserveAdder):
    """Park a continuing chunked prefill safely when leased KV exhausts free pages."""

    def add_chunked_req(self, req: Req) -> Req | None:
        if (
            int(self.token_to_kv_pool_allocator.available_size()) < self.page_size
            or int(self.memory_budget.remaining_total) < self.page_size
            or int(self.memory_budget.remaining_current) < self.page_size
        ):
            self.chunked_req_parked = True
            self.rem_input_tokens = 0
            return req
        else:
            return super().add_chunked_req(req)


class PDKVLifecycle(OmniScheduler):
    """Own PD-only KV state that upstream scheduler lifecycle checks cannot see."""

    def __init__(self, *args, **kwargs) -> None:
        self.pd_due_releases: queue.SimpleQueue[Req] = queue.SimpleQueue()
        self.pd_outstanding_releases: set[str] = set()
        self.pd_wakeup_lock = threading.Lock()
        self.pd_wakeup_pending = False
        super().__init__(*args, **kwargs)

    def notify_pd_wakeup(self) -> None:
        with self.pd_wakeup_lock:
            if self.pd_wakeup_pending:
                return
            else:
                pass
            self.pd_wakeup_pending = True
            self.inbox.put(IncomingMessage(request_id="", type="wakeup"))

    def reset_pd_wakeup(self) -> None:
        with self.pd_wakeup_lock:
            self.pd_wakeup_pending = False

    def pd_holds_kv(self) -> bool:
        return bool(self.pd_outstanding_releases)

    def pd_lifecycle_guard(self):
        return nullcontext()

    def lease_pd_kv(self, req: Req) -> SGLangKVLease:
        lease = SGLangKVLease(
            req,
            self.pd_due_releases,
            on_release=self.notify_pd_wakeup,
        )
        self.pd_outstanding_releases.add(req.rid)
        return lease

    def defer_pd_kv_release(self, req: Req) -> None:
        self.pd_outstanding_releases.add(req.rid)
        self.pd_due_releases.put(req)
        self.notify_pd_wakeup()

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        # Health checks only care whether a running request can carry their
        # result. Destructive operations must also see PD-owned KV.
        if not for_health_check and self.pd_holds_kv():
            return False
        else:
            pass
        return _Upstream.is_fully_idle(
            self, for_health_check=for_health_check, ignore_waiting=ignore_waiting
        )

    def drain_due_releases(self) -> None:
        while True:
            try:
                req = self.pd_due_releases.get_nowait()
            except queue.Empty:
                return
            try:
                self.release_request_kv_cache(req)
            except Exception:
                # One bad request must not strand the rest of the queue.
                logger.exception(f"PD release failed for {getattr(req, 'rid', req)!r}")
            else:
                self.pd_outstanding_releases.discard(req.rid)

    def run_weight_update_with_lifecycle(
        self,
        payload: dict[str, object],
        update_fn,
        result_data: Mapping[str, object],
        *,
        keep_pause_on_failure: bool = False,
    ) -> AdminActionResult:
        def update_after_pd_drains(update_payload):
            self.drain_due_releases()
            if self.pd_holds_kv():
                return False, "PD-owned KV is still in flight"
            else:
                pass
            return update_fn(update_payload)

        with self.pd_lifecycle_guard():
            return super().run_weight_update_with_lifecycle(
                payload,
                update_after_pd_drains,
                result_data,
                keep_pause_on_failure=keep_pause_on_failure,
            )

    def flush_cache(self, *args, **kwargs):
        with self.pd_lifecycle_guard():
            # Upstream clears both pools once it reads the scheduler as idle.
            self.drain_due_releases()
            return _Upstream.flush_cache(self, *args, **kwargs)


class OmniPrefillScheduler(PDKVLifecycle):
    """Omni scheduler whose generated requests stop after Prefill."""

    scheduler_role = "prefill"

    def __init__(
        self,
        *args,
        stage_name: str,
        partner_stage: str,
        state_builder: StateBuilder,
        max_in_flight_handoffs: int = DEFAULT_MAX_IN_FLIGHT_HANDOFFS,
        **kwargs,
    ) -> None:
        if max_in_flight_handoffs < 1:
            raise ValueError(
                f"max_in_flight_handoffs must be at least 1, got {max_in_flight_handoffs}"
            )
        else:
            pass
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)

        self.pd_stage_name = stage_name
        self.pd_partner_stage = partner_stage
        self.pd_state_builder = state_builder
        self.max_in_flight_handoffs = max_in_flight_handoffs
        self.pd_pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=self.pd_pool_id,
        )
        self.kv_registrations = ((pool, None),)

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: int | None = None,
        running_batch: ScheduleBatch | None = None,
        num_held_rows: int = 0,
    ) -> int:
        base_allocatable = super().get_num_allocatable_reqs(
            running_bs,
            beam_width=beam_width,
            running_batch=running_batch,
            num_held_rows=num_held_rows,
        )
        remaining_handoff_budget = max(
            self.max_in_flight_handoffs
            - len(self.pd_outstanding_releases)
            - running_bs,
            0,
        )
        return min(base_allocatable, remaining_handoff_budget)

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        if self.beam_coordinator is not None and self.beam_coordinator.has_live_groups:
            return super().get_prefill_adder_class()
        elif self.pd_outstanding_releases:
            return LeasedPrefillChunkReserveAdder
        else:
            return PrefillChunkReserveAdder

    def get_next_batch_to_run(self):
        self.reset_pd_wakeup()
        self.drain_due_releases()
        if (
            self.running_batch.is_empty()
            and self.running_batch.batch_is_full
            and self.req_to_token_pool.available_size() > 0
            and len(self.pd_outstanding_releases) < self.max_in_flight_handoffs
        ):
            self.running_batch.batch_is_full = False
        else:
            pass
        return super().get_next_batch_to_run()

    def process_batch_result(self, batch, result):
        if not batch.forward_mode.is_extend():
            return _Upstream.process_batch_result(self, batch, result)
        else:
            pass

        output_lengths = {id(req): len(req.output_ids) for req in batch.reqs}
        # The Prefill process owns the first sample but never terminalizes it.
        # Decode's existing PREBUILT result path applies the real stop policy.
        with defer_first_token_finish(batch.reqs):
            _Upstream.process_batch_result(self, batch, result)
        sampled = {
            id(req)
            for req in batch.reqs
            if len(req.output_ids) > output_lengths[id(req)]
        }
        self.handoff_prefilled_requests(batch, sampled)
        return None

    def stream_output(self, reqs, return_logprob=False, skip_req=None):
        # A Prefill result must never become a normal StagePayload edge. Normal
        # stop conditions are deferred; anything else is a failed handoff.
        for req in reqs:
            if (
                req is skip_req
                or not req.finished()
                or isinstance(req.finished_reason, FINISH_ABORT)
            ):
                continue
            else:
                pass
            error = RuntimeError(
                f"Prefill request {req.rid!r} terminated before KV handoff"
            )
            self.emit_request_error(req.rid, error)
            req.finished_reason = FINISH_ABORT(str(error))
        return super().stream_output(reqs, return_logprob, skip_req)

    def handoff_prefilled_requests(
        self,
        batch: ScheduleBatch,
        sampled: set[int],
    ) -> None:
        retained = []
        batch_ready_event: torch.cuda.Event | None = None
        for req in batch.reqs:
            if id(req) not in sampled or req.inflight_middle_chunks > 0:
                retained.append(req)
                continue
            else:
                pass
            if req.finished():
                # Abort and invalid-token failures still terminalize locally.
                continue
            else:
                pass
            try:
                transfer_id = f"{req.rid}:pd:{uuid4().hex}"
                continuation = continuation_from_req(
                    req, transfer_id, self.pd_state_builder
                )
                source_page_indices = request_page_indices(self.req_to_token_pool, req)
                metadata = {"decode_continuation": continuation.encode()}
            except Exception as exc:
                terminal_error, _ = self.finalize_prefill_request(
                    req, terminal_error=exc
                )
                self.release_request_kv_cache(req)
                self.emit_request_error(req.rid, terminal_error)
                continue

            terminal_error, abort_cleanup_needed = self.finalize_prefill_request(req)
            if terminal_error is not None or abort_cleanup_needed:
                self.release_request_kv_cache(req)
                if terminal_error is not None:
                    self.emit_request_error(req.rid, terminal_error)
                else:
                    pass
                continue
            else:
                pass

            if (
                batch_ready_event is None
                and self.req_to_token_pool.req_to_token.is_cuda
            ):
                device = self.req_to_token_pool.req_to_token.device
                with torch.cuda.device(device):
                    batch_ready_event = torch.cuda.Event(interprocess=True)
                    batch_ready_event.record(torch.cuda.current_stream(device))
            else:
                pass

            transfer = KVPageTransfer(
                request_id=req.rid,
                transfer_id=transfer_id,
                source_pool_id=self.pd_pool_id,
                target_pool_id=f"{self.pd_partner_stage}:kv",
                source_page_indices=source_page_indices,
                to_stage=self.pd_partner_stage,
                metadata=metadata,
                lease=self.lease_pd_kv(req),
                ready_event=batch_ready_event,
            )
            self.outbox.put(
                OutgoingMessage(
                    request_id=req.rid,
                    type="kv_transfer",
                    data=transfer,
                )
            )
        batch.reqs = retained
        if not retained:
            batch.batch_is_full = False
        else:
            pass

    def finalize_prefill_request(
        self,
        req: Req,
        *,
        terminal_error: Exception | None = None,
    ) -> tuple[Exception | None, bool]:
        callback_error = self.run_request_finished_callback(req.rid)
        if terminal_error is None:
            terminal_error = callback_error
        else:
            pass

        if req.rid in self.aborted_request_ids:
            status = "aborted"
        elif terminal_error is not None:
            status = "error"
        else:
            status = "success"
        self.emit_model_path_end_once(req.rid, status=status)

        abort_cleanup_needed = self.close_completed_request(req)
        if abort_cleanup_needed:
            self.run_abort_callback(req.rid)
        else:
            pass
        return terminal_error, abort_cleanup_needed

    def active_request_ids(self) -> list[str]:
        request_ids = set(super().active_request_ids())
        if self.chunked_req is not None and self.chunked_req.rid is not None:
            request_ids.add(self.chunked_req.rid)
        else:
            pass
        return sorted(request_ids)

    def is_request_in_live_batches(
        self,
        target_req: Req,
        batch_to_abort: ScheduleBatch | None,
    ) -> bool:
        # Off-thread aborts route through inbox, so scheduler-thread abort runs
        # between passes where cur_batch and last_batch hold the prior step.
        for batch in (
            self.running_batch,
            *self.pending_batches(),
            batch_to_abort,
        ):
            if batch is not None and any(req is target_req for req in batch.reqs):
                return True
            else:
                pass
        return False

    def abort(
        self,
        request_id: str,
        *,
        defer_running_cleanup: bool = True,
        batch_to_abort: ScheduleBatch | None = None,
    ) -> None:
        if (
            self.scheduler_thread_id is not None
            and self.scheduler_thread_id != threading.get_ident()
        ):
            # Off-thread aborts must serialize parked chunked_req teardown onto
            # the scheduler thread and wake an idle loop immediately.
            self.inbox.put(
                IncomingMessage(
                    request_id=request_id,
                    type="abort",
                    data=defer_running_cleanup,
                )
            )
            return
        else:
            pass

        parked_chunked_req: Req | None = None
        if self.chunked_req is not None and self.chunked_req.rid == request_id:
            if not self.is_request_in_live_batches(self.chunked_req, batch_to_abort):
                parked_chunked_req = self.chunked_req
                self.chunked_req = None
            elif not defer_running_cleanup:
                self.chunked_req = None
            else:
                pass
        else:
            pass

        effective_defer = (
            False if parked_chunked_req is not None else defer_running_cleanup
        )
        super().abort(
            request_id,
            defer_running_cleanup=effective_defer,
            batch_to_abort=batch_to_abort,
        )
        if parked_chunked_req is not None:
            if not parked_chunked_req.finished():
                parked_chunked_req.finished_reason = FINISH_ABORT(
                    "Aborted parked chunked prefill request"
                )
            else:
                pass
            if parked_chunked_req.kv.holds_kv:
                self.release_request_kv_cache(parked_chunked_req)
            else:
                pass
            if parked_chunked_req.omni_data is not None:
                self.close_completed_request(parked_chunked_req)
            else:
                pass
        else:
            pass


class OmniDecodeScheduler(PDKVLifecycle):
    """Omni scheduler that admits transferred Prefill state for Decode."""

    scheduler_role = "decode"

    def __init__(
        self,
        *args,
        stage_name: str,
        state_restorer: StateRestorer,
        resume_schema: str,
        emit_transferred_token: bool = False,
        **kwargs,
    ) -> None:
        self.pd_admissions: queue.SimpleQueue[DecodeAdmission] = queue.SimpleQueue()
        self.pd_lifecycle_lock = threading.RLock()
        self.pd_state_restorer = state_restorer
        self.emit_transferred_token = emit_transferred_token
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)

        pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=pool_id,
        )
        serialize_kv_allocator(
            self.token_to_kv_pool_allocator,
            lock=self.pd_lifecycle_lock,
            sync_cuda_streams=True,
            device=pool.device,
        )
        receiver = DecodeKVReceiver(
            pool_id=pool_id,
            allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            admissions=self.pd_admissions,
            resume_schema=resume_schema,
            lifecycle_lock=self.pd_lifecycle_lock,
            has_active_requests=self.has_active_requests,
            on_admission_committed=self.notify_pd_wakeup,
        )
        self.pd_receiver = receiver
        self.kv_registrations = ((pool, receiver),)
        self.disagg_decode_prealloc_queue = types.SimpleNamespace(
            queue=[],
            retracted_queue=[],
            num_tokens_pre_allocated=0,
            pre_allocated_token_counts=lambda: (0, 0),
        )
        self.disagg_decode_transfer_queue = types.SimpleNamespace(
            queue=[],
            num_pending_deferred_releases=lambda: 0,
            has_pending_deferred_releases=lambda: False,
        )

    def has_active_requests(self) -> bool:
        with self.pd_lifecycle_lock:
            running_batch = self.running_batch
            has_unfinished_running = running_batch is not None and any(
                not req.finished() for req in running_batch.reqs
            )
            return (
                has_unfinished_running
                or bool(self.waiting_queue)
                or self.async_pending is not None
                or not self.pd_admissions.empty()
                or self.pd_receiver.has_reservations()
                or bool(self.pd_outstanding_releases)
            )

    def pd_holds_kv(self) -> bool:
        with self.pd_lifecycle_lock:
            return (
                not self.pd_admissions.empty()
                or self.pd_receiver.has_reservations()
                or self.pd_receiver.has_waiters()
                or super().pd_holds_kv()
            )

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        # note (ratish): an admitted request waits holding its transferred KV,
        # so the waiting queue counts even when a paused flush asks to skip it.
        with self.pd_lifecycle_lock:
            return super().is_fully_idle(for_health_check=for_health_check)

    def active_request_ids(self) -> list[str]:
        with self.pd_lifecycle_lock:
            request_ids = set(super().active_request_ids())
            request_ids.update(self.pd_receiver.active_waiter_request_ids())
            return sorted(request_ids)

    def abort_all_requests(self) -> list[str]:
        with self.pd_lifecycle_lock:
            rejected_waiter_ids = self.pd_receiver.reject_waiters(
                AdminDroppedRequestError()
            )
            self.pd_receiver.mark_reservations_admin_dropped()
            dropped_admission_ids: list[str] = []
            while True:
                try:
                    admission = self.pd_admissions.get_nowait()
                except queue.Empty:
                    break
                request_id = admission.continuation.request_id
                self.token_to_kv_pool_allocator.free(admission.allocation.slots)
                admission.allocation.release_row_credit()
                if self.record_aborted_request_id(request_id):
                    self.outbox.put(
                        OutgoingMessage(
                            request_id=request_id,
                            type="admitted",
                            metadata={"replica_bindings": admission.replica_bindings},
                        )
                    )
                    self.emit_request_error(request_id, AdminDroppedRequestError())
                    dropped_admission_ids.append(request_id)
                else:
                    pass
            dropped_scheduler_ids = super().abort_all_requests()
            self.drain_due_releases()
            self.pd_receiver.notify_capacity_released()
            return list(
                dict.fromkeys(
                    [
                        *dropped_scheduler_ids,
                        *dropped_admission_ids,
                        *rejected_waiter_ids,
                    ]
                )
            )

    def drain_due_releases(self) -> None:
        with self.pd_lifecycle_lock:
            had_releases = not self.pd_due_releases.empty()
            super().drain_due_releases()
            if had_releases:
                self.pd_receiver.notify_capacity_released()
            else:
                pass

    def process_batch_result(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        super().process_batch_result(batch, result)
        self.pd_receiver.notify_capacity_released()

    def resolve_pending_async(self) -> None:
        super().resolve_pending_async()
        self.pd_receiver.notify_capacity_released()

    def handle_batch_failure(self, batch: ScheduleBatch, error: Exception) -> None:
        super().handle_batch_failure(batch, error)
        self.pd_receiver.notify_capacity_released()

    def pd_lifecycle_guard(self):
        return self.pd_receiver.suspend_reservations()

    def initial_disaggregation_mode(self) -> DisaggregationMode:
        return DisaggregationMode.DECODE

    def get_next_batch_to_run(self):
        with self.pd_lifecycle_lock:
            self.reset_pd_wakeup()
            self.drain_due_releases()
            self.drain_decode_admissions()
            # Do not let a new transfer consume the space between the decode
            # memory check and allocation.
            plan = _Upstream.get_next_disagg_decode_batch_to_run(
                self, self.running_batch
            )
            self.running_batch = plan.running_batch
            # Prebuilt stop checks (e.g. max_new_tokens=1 or EOS) and retraction
            # inside get_next_disagg_decode_batch_to_run can free KV and rows
            # while returning an empty batch_to_run.
            self.pd_receiver.notify_capacity_released()
            return plan.batch_to_run

    def _add_request_to_queue(self, req, is_retracted=False):
        # Upstream retraction frees KV and expects its own rebootstrap queues.
        # This handoff has no re-prefill protocol; fail only the affected request.
        self.emit_request_error(
            req.rid, RuntimeError("PD decode cannot resume a retracted request")
        )
        self.abort(req.rid)

    def process_input_requests(self, recv_reqs):
        for payload in recv_reqs:
            self.emit_request_error(
                payload.request_id,
                TypeError("Decode stages accept committed KV transfers only"),
            )
            self.abort(payload.request_id)

    def drain_decode_admissions(self) -> None:
        released_capacity = False
        with self.pd_lifecycle_lock:
            while True:
                try:
                    admission = self.pd_admissions.get_nowait()
                except queue.Empty:
                    break
                request_id = admission.continuation.request_id
                admitted = OutgoingMessage(
                    request_id=request_id,
                    type="admitted",
                    metadata={"replica_bindings": admission.replica_bindings},
                )
                if request_id in self.aborted_request_ids:
                    self.token_to_kv_pool_allocator.free(admission.allocation.slots)
                    admission.allocation.release_row_credit()
                    released_capacity = True
                    continue
                else:
                    pass
                try:
                    req = req_from_continuation(
                        admission.continuation,
                        admission.allocation,
                        req_to_token_pool=self.req_to_token_pool,
                        state_restorer=self.pd_state_restorer,
                    )
                except Exception as exc:
                    self.token_to_kv_pool_allocator.free(admission.allocation.slots)
                    admission.allocation.release_row_credit()
                    self.outbox.put(admitted)
                    self.emit_request_error(request_id, exc)
                    released_capacity = True
                    continue
                admission.allocation.release_row_credit()
                self.waiting_queue.append(req)
                self.outbox.put(admitted)
            if released_capacity:
                self.pd_receiver.notify_capacity_released()
            else:
                pass

    def stream_output(
        self,
        reqs: list[Req],
        return_logprob: bool = False,
        skip_req: Req | None = None,
    ) -> None:
        if not self.emit_transferred_token:
            super().stream_output(reqs, return_logprob, skip_req)
            return
        else:
            pass
        step_messages: list[OutgoingMessage] = []
        for request in reqs:
            if (
                request is skip_req
                or request.rid in self.aborted_request_ids
                or isinstance(request.finished_reason, FINISH_ABORT)
                or request.rid in self.first_emit_done
                or request.omni_data is None
                or len(request.output_ids) != 1
                or self.stream_output_builder is None
            ):
                continue
            else:
                pass
            try:
                messages = list(
                    self.stream_output_builder(
                        request.rid,
                        request.omni_data,
                        RequestOutput(
                            request_id=request.rid, data=request.output_ids[0]
                        ),
                    )
                )
            except Exception as error:
                logger.exception(f"PD first-token stream failed for {request.rid}")
                request.finished_reason = FINISH_ABORT(str(error))
                self.release_request_kv_cache(request)
                self.emit_model_path_end_once(request.rid, status="error")
                self.close_completed_request(request)
                self.emit_request_error(request.rid, error)
            else:
                self.stage_stream_messages(request.rid, messages, step_messages)
        put_messages(self.outbox, step_messages)
        super().stream_output(reqs, return_logprob, skip_req)

    def discard_pending_request_admissions(self) -> None:
        super().discard_pending_request_admissions()
        self.pd_receiver.close()
        with self.pd_lifecycle_lock:
            while True:
                try:
                    admission = self.pd_admissions.get_nowait()
                except queue.Empty:
                    return
                self.token_to_kv_pool_allocator.free(admission.allocation.slots)
                admission.allocation.release_row_credit()

    def abort(
        self,
        request_id: str,
        *,
        defer_running_cleanup: bool = True,
        batch_to_abort: ScheduleBatch | None = None,
    ) -> None:
        with self.pd_lifecycle_lock:
            self.pd_receiver.cancel_request_waiters(
                request_id,
                RuntimeError(f"request {request_id!r} was aborted"),
            )
            for req in self.waiting_queue:
                if req.rid == request_id:
                    # Note(Yue Yin): abort runs on the Stage event loop, and
                    # only the scheduler thread may mutate the request table.
                    self.defer_pd_kv_release(req)
                    break
                else:
                    pass
            super().abort(
                request_id,
                defer_running_cleanup=defer_running_cleanup,
                batch_to_abort=batch_to_abort,
            )
            if not self.pd_admissions.empty():
                self.notify_pd_wakeup()
            else:
                pass
            if not defer_running_cleanup:
                self.pd_receiver.notify_capacity_released()
            else:
                pass


def validate_pd_runtime(scheduler: OmniScheduler) -> None:
    if scheduler.session_adapter is not None:
        raise NotImplementedError(
            "PD session adapters require a retained-state ownership contract"
        )
    else:
        pass
    if isinstance(scheduler.req_to_token_pool, HybridReqToTokenPool):
        raise NotImplementedError("PD does not transfer linear-attention state")
    elif isinstance(
        scheduler.token_to_kv_pool_allocator,
        (PureSWATokenToKVPoolAllocator, SWATokenToKVPoolAllocator),
    ):
        raise NotImplementedError("PD does not transfer sliding-window KV ownership")
    else:
        pass
    if scheduler.tp_size != 1:
        raise NotImplementedError("PD currently requires tp_size == 1")
    else:
        pass
    if scheduler.page_size != 1:
        raise NotImplementedError("PD currently requires page_size == 1")
    else:
        pass
    if not scheduler.server_args.disable_radix_cache:
        raise NotImplementedError("PD currently requires RadixCache disabled")
    else:
        pass
    if not scheduler.spec_algorithm.is_none():
        raise NotImplementedError("PD does not support speculative decoding")
    else:
        pass
