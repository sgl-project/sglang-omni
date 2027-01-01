# SPDX-License-Identifier: Apache-2.0
"""Scheduler roles for explicit Prefill/Decode pipeline stages."""

from __future__ import annotations

import logging
import queue
import threading
import types
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Callable
from uuid import uuid4

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler as _Upstream
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.runtime_context import get_context

from sglang_omni.comm import KVPageTransfer
from sglang_omni.comm.engine import CommEngine
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import AdminActionResult, OmniScheduler
from sglang_omni.scheduling.pd_tp import DecodeBarrier, validate_pair
from sglang_omni.scheduling.pd_utils import (
    DecodeAdmission,
    DecodeKVReceiver,
    DecodeRequestPoolExhausted,
    SGLangKVLease,
    build_kv_pool,
    continuation_from_req,
    defer_first_token_finish,
    req_from_continuation,
    request_page_indices,
    serialize_kv_allocator,
)
from sglang_omni.scheduling.types import RequestOutput

logger = logging.getLogger(__name__)


class PDKVLifecycle(OmniScheduler):
    """Own PD-only KV state that upstream scheduler lifecycle checks cannot see."""

    pd_tp_partner: str | None = None
    pd_barrier: DecodeBarrier | None = None

    def bind_pd_comm(self, comm: CommEngine) -> None:
        assert self.pd_tp_partner is not None
        validate_pair(comm, self.pd_stage_name, self.pd_tp_partner, self.tp_rank)
        if self.pd_barrier is not None:
            self.pd_barrier.timeout_seconds = comm.ack_timeout_s
        else:
            pass

    def __init__(self, *args, **kwargs) -> None:
        self.pd_due_releases: queue.SimpleQueue = queue.SimpleQueue()
        self.pd_outstanding_releases: set[str] = set()
        super().__init__(*args, **kwargs)

    def stop(self) -> None:
        # All TP ranks must leave the planning loop on the same scheduler tick.
        if self.pd_tp_partner is None or self.scheduler_thread_id is None:
            super().stop()
        elif self.is_entry_rank:
            self.inbox.put(IncomingMessage(request_id="", type="stop"))
        else:
            pass

    def pd_holds_kv(self) -> bool:
        return bool(self.pd_outstanding_releases)

    def pd_lifecycle_guard(self):
        return nullcontext()

    def lease_pd_kv(self, req) -> SGLangKVLease:
        lease = SGLangKVLease(req, self.pd_due_releases)
        self.pd_outstanding_releases.add(req.rid)
        return lease

    def defer_pd_kv_release(self, req) -> None:
        self.pd_outstanding_releases.add(req.rid)
        self.pd_due_releases.put(req)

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
                # note (ratish): PD runs with the radix cache off, so the KV
                # leaves without a checkpoint.
                self.request_retirer.release(req, checkpoint=False)
            except Exception:
                # One bad request must not strand the rest of the queue.
                logger.exception("PD release failed for %r", getattr(req, "rid", req))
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
        state_builder: Callable,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)

        self.pd_stage_name = stage_name
        if self.tp_size == 2:
            self.pd_tp_partner = partner_stage
            self.pd_routes: dict[str, tuple[str, int, dict[str, int]]] = {}
            self.pd_source_errors: queue.SimpleQueue[tuple[str, int, str]] = (
                queue.SimpleQueue()
            )
            self.pd_local_releases: dict[str, Req] = {}
            self.pd_acks: queue.SimpleQueue[Req] = queue.SimpleQueue()
        else:
            pass
        self.pd_partner_stage = partner_stage
        self.pd_state_builder = state_builder
        self.pd_pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=self.pd_pool_id,
        )
        self.kv_registrations = ((pool, None),)

    def recv_scheduler_messages(self) -> list[IncomingMessage]:
        messages = super().recv_scheduler_messages()
        if self.pd_tp_partner is None:
            return messages
        else:
            pass
        for message in messages:
            request_id = message.request_id
            if (
                message.type == "new_request"
                and request_id not in self.aborted_request_ids
            ):
                if (
                    not message.pd_handoff
                    or request_id in self.pd_routes
                    or request_id in self.pd_outstanding_releases
                ):
                    raise RuntimeError("missing or overlapping TP2 PD request identity")
                else:
                    self.pd_routes[request_id] = (
                        message.pd_handoff,
                        message.generation,
                        message.replica_bindings or {},
                    )
            elif message.type == "abort":
                self.pd_routes.pop(request_id, None)
            else:
                pass
        return messages

    def lease_pd_kv(self, req: Req) -> SGLangKVLease:
        if self.pd_tp_partner is None:
            return super().lease_pd_kv(req)
        else:
            self.pd_outstanding_releases.add(req.rid)
            return SGLangKVLease(req, self.pd_acks)

    def emit_request_error(self, request_id: str, error: Exception) -> None:
        if self.pd_tp_partner is not None:
            self.pd_routes.pop(request_id, None)
        else:
            pass
        super().emit_request_error(request_id, error)

    def synchronize_prefill(self) -> None:
        while not self.pd_acks.empty():
            request = self.pd_acks.get_nowait()
            self.pd_local_releases[request.rid] = request
        errors = []
        while not self.pd_source_errors.empty():
            errors.append(self.pd_source_errors.get_nowait())
        # Local ACK timing must not change the next Prefill batch on one rank.
        leader, follower = self.tp_all_gather_objects(
            (tuple(self.pd_local_releases), errors)
        )
        for request_id in sorted(set(leader[0]).intersection(follower[0])):
            self.pd_due_releases.put(self.pd_local_releases.pop(request_id))
        if self.is_entry_rank:
            for request_id, generation, error in leader[1] + follower[1]:
                self.outbox.put(
                    OutgoingMessage(
                        request_id,
                        "pd_failure",
                        error,
                        metadata={"generation": generation},
                    )
                )
        else:
            pass

    def get_next_batch_to_run(self):
        if self.pd_tp_partner is not None:
            self.synchronize_prefill()
        else:
            pass
        self.drain_due_releases()
        if (
            self.running_batch.is_empty()
            and self.running_batch.batch_is_full
            and self.req_to_token_pool.available_size() > 0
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
            req.finish_outside_step(FINISH_ABORT(str(error)))
        return super().stream_output(reqs, return_logprob, skip_req)

    def handoff_prefilled_requests(
        self,
        batch: ScheduleBatch,
        sampled: set[int],
    ) -> None:
        retained = []
        for req in batch.reqs:
            if id(req) not in sampled or req is batch.chunked_req:
                retained.append(req)
                continue
            else:
                pass
            if req.finished():
                if self.pd_tp_partner is not None:
                    self.pd_routes.pop(req.rid, None)
                else:
                    pass
                # Abort and invalid-token failures still terminalize locally.
                continue
            else:
                pass
            if self.pd_tp_partner is not None:
                handoff, generation, bindings = self.pd_routes.pop(req.rid)
                transfer_id = f"{handoff}:{self.tp_rank}"
            else:
                transfer_id = f"{req.rid}:pd:{uuid4().hex}"
            try:
                continuation = continuation_from_req(
                    req, transfer_id, self.pd_state_builder
                )
                source_page_indices = request_page_indices(self.req_to_token_pool, req)
                metadata = {"decode_continuation": continuation.encode()}
                if self.pd_tp_partner is not None:
                    metadata.update(
                        pd_handoff=handoff,
                        pd_rank=self.tp_rank,
                        generation=generation,
                        replica_bindings=bindings,
                    )
                else:
                    pass
            except Exception as exc:
                terminal_error, abort_cleanup_needed = self.finalize_prefill_request(
                    req, terminal_error=exc
                )
            else:
                terminal_error, abort_cleanup_needed = self.finalize_prefill_request(
                    req
                )
            if terminal_error is not None or abort_cleanup_needed:
                if self.pd_tp_partner is not None:
                    move([req], self.disagg_prefill_transfer_queue)
                    self.lease_pd_kv(req).release()
                    if terminal_error is not None:
                        self.pd_source_errors.put(
                            (req.rid, generation, str(terminal_error))
                        )
                    else:
                        pass
                else:
                    self.request_retirer.release(req, checkpoint=False)
                if terminal_error is not None and self.pd_tp_partner is None:
                    self.emit_request_error(req.rid, terminal_error)
                else:
                    pass
                continue
            else:
                pass

            move([req], self.disagg_prefill_transfer_queue)
            transfer = KVPageTransfer(
                request_id=req.rid,
                transfer_id=transfer_id,
                source_pool_id=self.pd_pool_id,
                target_pool_id=f"{self.pd_partner_stage}:kv",
                source_page_indices=source_page_indices,
                to_stage=self.pd_partner_stage,
                metadata=metadata,
                lease=self.lease_pd_kv(req),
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
        req,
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


class OmniDecodeScheduler(PDKVLifecycle):
    """Omni scheduler that admits transferred Prefill state for Decode."""

    scheduler_role = "decode"

    def __init__(
        self,
        *args,
        stage_name: str,
        state_restorer: Callable,
        resume_schema: str,
        emit_transferred_token: bool = False,
        partner_stage: str | None = None,
        **kwargs,
    ) -> None:
        self.pd_admissions = queue.SimpleQueue()
        self.pd_deferred_admission = None
        self.pd_lifecycle_lock = threading.RLock()
        self.pd_state_restorer = state_restorer
        self.emit_transferred_token = emit_transferred_token
        get_context().override(
            "sglang_omni.pd_decode",
            disaggregation_mode=DisaggregationMode.DECODE.value,
            disaggregation_decode_retraction_backup="none",
            disaggregation_decode_first_token_stream=(
                "admission" if emit_transferred_token else "first_decode"
            ),
        )
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)
        self.pd_stage_name = stage_name
        if self.tp_size == 2:
            if not partner_stage:
                raise ValueError("TP2 Decode requires the Prefill partner_stage")
            else:
                self.pd_tp_partner = partner_stage
                self.pd_barrier = DecodeBarrier(stage_name, partner_stage, self.tp_rank)
                self.pd_copied: dict[str, DecodeAdmission] = {}
                self.pd_prepared: dict[str, Req] = {}
        else:
            pass
        serialize_kv_allocator(
            self.token_to_kv_pool_allocator,
            lock=self.pd_lifecycle_lock,
        )

        pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=pool_id,
        )
        receiver = DecodeKVReceiver(
            pool_id=pool_id,
            allocator=self.token_to_kv_pool_allocator,
            admissions=self.pd_admissions,
            resume_schema=resume_schema,
            lifecycle_lock=self.pd_lifecycle_lock,
            barrier=self.pd_barrier,
        )
        self.pd_receiver = receiver
        self.kv_registrations = ((pool, receiver),)
        receiving_queue = IndexedReqList(ListKind.PD_RECEIVING)
        self.disagg_decode_transfer_queue = types.SimpleNamespace(
            queue=receiving_queue,
            num_pending_deferred_releases=lambda: 0,
            has_pending_deferred_releases=lambda: False,
            num_host_staged_landed=0,
            request_lists=lambda: {ListKind.PD_RECEIVING: receiving_queue},
        )
        prealloc_queue = IndexedReqList(ListKind.PD_PREALLOC)
        retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
        self.disagg_decode_prealloc_queue = types.SimpleNamespace(
            queue=prealloc_queue,
            retracted_queue=retracted_queue,
            num_tokens_pre_allocated=0,
            num_tokens_pending_prealloc=0,
            pre_allocated_token_counts=lambda window_sub_pools: (
                0,
                {sub_pool: 0 for sub_pool in window_sub_pools},
            ),
            host_pool_blocked=False,
            transfer_queue=self.disagg_decode_transfer_queue,
            request_lists=lambda: {
                ListKind.PD_PREALLOC: prealloc_queue,
                ListKind.PD_RETRACTED: retracted_queue,
            },
        )

    def pd_holds_kv(self) -> bool:
        with self.pd_lifecycle_lock:
            return (
                (self.pd_barrier is not None and bool(self.pd_barrier.votes))
                or self.pd_deferred_admission is not None
                or not self.pd_admissions.empty()
                or self.pd_receiver.has_reservations()
                or super().pd_holds_kv()
            )

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        # note (ratish): an admitted request waits holding its transferred KV,
        # so the waiting queue counts even when a paused flush asks to skip it.
        with self.pd_lifecycle_lock:
            return super().is_fully_idle(for_health_check=for_health_check)

    def drain_due_releases(self) -> None:
        with self.pd_lifecycle_lock:
            super().drain_due_releases()

    def pd_lifecycle_guard(self):
        return self.pd_receiver.suspend_reservations()

    def initial_disaggregation_mode(self):
        return DisaggregationMode.DECODE

    def event_loop_async_decode(self) -> None:
        # note (ratish): an admission reuses a row only after the held step, an order it takes between these two streams; the loop launches on its own stream.
        self.schedule_stream = self.forward_stream = self.device_module.current_stream()
        super().event_loop_async_decode()

    def get_next_batch_to_run(self):
        with self.pd_lifecycle_lock:
            self.drain_due_releases()
            allocator = self.token_to_kv_pool_allocator
            available = allocator.available_size
            if self.pd_barrier is None:
                self.drain_decode_admissions()
            else:
                # Rank-local copies can leave different numbers of free pages during the same decode step.
                common_pages = self.synchronize_decode()
                surplus = available() - common_pages
                allocator.available_size = lambda: available() - surplus
            try:
                plan = _Upstream.get_next_disagg_decode_batch_to_run(
                    self, self.running_batch
                )
            finally:
                if self.pd_barrier is not None:
                    allocator.available_size = available
                else:
                    pass
            self.running_batch = plan.running_batch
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

    def release_unadmitted(self, request_id: str) -> None:
        request = self.pd_prepared.pop(request_id, None)
        if request is not None:
            self.req_to_token_pool.free(request)
        else:
            pass
        admission = self.pd_copied.pop(request_id, None)
        if admission is not None:
            self.token_to_kv_pool_allocator.free(admission.allocation.slots)
        else:
            pass

    def synchronize_decode(self) -> int:
        barrier = self.pd_barrier
        assert barrier is not None
        while not self.pd_admissions.empty():
            admission = self.pd_admissions.get_nowait()
            self.pd_copied[admission.continuation.request_id] = admission
        tick = barrier.snapshot(
            self.req_to_token_pool.available_size(),
            self.token_to_kv_pool_allocator.available_size(),
            self.aborted_request_ids,
        )
        plan = barrier.decide(self.tp_all_gather_objects(tick))
        for request_id, (generation, error) in plan.discard.items():
            self.release_unadmitted(request_id)
            self.outbox.put(
                OutgoingMessage(
                    request_id,
                    "pd_failure",
                    error,
                    metadata={"generation": generation},
                )
            )
        for request_id in plan.admit:
            admission = self.pd_copied.pop(request_id)
            request = self.pd_prepared.pop(request_id)
            move([request], self.waiting_queue)
            self.outbox.put(
                OutgoingMessage(
                    request_id,
                    "admitted",
                    metadata={
                        "generation": admission.generation,
                        "replica_bindings": admission.replica_bindings,
                    },
                )
            )
        for request_id in plan.prepare:
            admission = self.pd_copied[request_id]
            try:
                request = req_from_continuation(
                    admission.continuation,
                    admission.allocation,
                    req_to_token_pool=self.req_to_token_pool,
                    state_restorer=self.pd_state_restorer,
                )
            except Exception as error:
                barrier.fail(request_id, error)
            else:
                self.pd_prepared[request_id] = request
                barrier.votes[request_id].phase = "prepared"
        return plan.free_pages

    def drain_decode_admissions(self) -> None:
        if self.pd_barrier is not None:
            raise RuntimeError("TP2 admissions require a common scheduling tick")
        else:
            pass
        with self.pd_lifecycle_lock:
            while True:
                admission = self.pd_deferred_admission
                if admission is None:
                    try:
                        admission = self.pd_admissions.get_nowait()
                    except queue.Empty:
                        return
                else:
                    pass
                request_id = admission.continuation.request_id
                admitted = OutgoingMessage(
                    request_id=request_id,
                    type="admitted",
                    metadata={
                        "replica_bindings": admission.replica_bindings,
                        "generation": admission.generation,
                    },
                )
                if request_id in self.aborted_request_ids:
                    self.pd_deferred_admission = None
                    self.token_to_kv_pool_allocator.free(admission.allocation.slots)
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
                except DecodeRequestPoolExhausted:
                    self.pd_deferred_admission = admission
                    return
                except Exception as exc:
                    self.pd_deferred_admission = None
                    self.token_to_kv_pool_allocator.free(admission.allocation.slots)
                    self.outbox.put(admitted)
                    self.emit_request_error(request_id, exc)
                    continue
                self.pd_deferred_admission = None
                move([req], self.waiting_queue)
                self.outbox.put(admitted)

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
                was_finished = request.finished()
                request.finish_outside_step(FINISH_ABORT(str(error)))
                if was_finished:
                    # note (ratish): a request that finished on this token was released before the stream.
                    pass
                else:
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
            if self.pd_barrier is not None:
                for request_id in tuple(self.pd_copied):
                    self.release_unadmitted(request_id)
                self.pd_barrier.votes.clear()
                self.pd_barrier.deadlines.clear()
            else:
                pass
            admission = self.pd_deferred_admission
            self.pd_deferred_admission = None
            if admission is not None:
                self.token_to_kv_pool_allocator.free(admission.allocation.slots)
            else:
                pass
            while True:
                try:
                    admission = self.pd_admissions.get_nowait()
                except queue.Empty:
                    return
                self.token_to_kv_pool_allocator.free(admission.allocation.slots)

    def abort(self, request_id: str, *, defer_running_cleanup: bool = True) -> None:
        with self.pd_lifecycle_lock:
            if self.pd_barrier is not None and request_id in self.pd_barrier.votes:
                self.pd_barrier.fail(request_id, RuntimeError("request cancelled"))
            else:
                pass
            super().abort(
                request_id,
                defer_running_cleanup=defer_running_cleanup,
            )

    def release_aborted_waiting_request(self, req: Req) -> None:
        if req.rid not in self.pd_outstanding_releases:
            # Note(Yue Yin): abort runs on the Stage event loop, and
            # only the scheduler thread may mutate the request table.
            self.defer_pd_kv_release(req)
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
    if scheduler.tp_size not in (1, 2):
        raise NotImplementedError("PD supports only TP1 or symmetric TP2")
    elif scheduler.tp_size == 2 and (
        scheduler.tp_rank not in (0, 1)
        or scheduler.tp_cpu_group is None
        or scheduler.attn_tp_size != 2
        or scheduler.attn_tp_rank != scheduler.tp_rank
        or scheduler.is_entry_rank != (scheduler.tp_rank == 0)
        or scheduler.enable_async_decode
        or scheduler.attn_cp_size != 1
        or scheduler.pp_size != 1
        or scheduler.attn_dp_size != 1
        or type(scheduler.token_to_kv_pool_allocator) is not TokenToKVPoolAllocator
    ):
        raise NotImplementedError(
            "TP2 PD requires synchronous scheduling, matching attention ranks, "
            "one CPU group and a regular token allocator"
        )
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
