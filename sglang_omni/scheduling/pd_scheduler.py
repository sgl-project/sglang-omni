# SPDX-License-Identifier: Apache-2.0
"""Scheduler roles for explicit Prefill/Decode pipeline stages."""

from __future__ import annotations

import logging
import queue
import threading
import time
import types
from collections.abc import Iterable, Iterator, Mapping
from itertools import chain
from typing import Callable
from uuid import uuid4

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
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
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

from sglang_omni.admission import AdminDroppedRequestError
from sglang_omni.comm import KVPageDestination, KVPageTransfer
from sglang_omni.comm.kv_transfer import KVReceiveResult, KVReservation
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import (
    AdminActionResult,
    OmniScheduler,
    SchedulerExecutionError,
)
from sglang_omni.scheduling.pd_utils import (
    DecodeAdmission,
    SGLangKVLease,
    StateBuilder,
    StateRestorer,
    build_kv_pool,
    continuation_from_req,
    decode_admission,
    defer_first_token_finish,
    peak_pages,
    request_page_indices,
)
from sglang_omni.scheduling.types import RequestOutput

logger = logging.getLogger(__name__)


class PDKVLifecycle(OmniScheduler):
    """Keep the two stages on the same immutable model revision."""

    def stop(self) -> None:
        with self.shutdown_lock:
            self.stop_requested = True
            self.running = False
        self.inbox.put(IncomingMessage("", "stop"))

    def event_loop_normal(self) -> None:
        super().event_loop_normal()
        self.drain_pd()

    def event_loop_async_decode(self) -> None:
        super().event_loop_async_decode()
        self.resolve_pending_async()
        self.drain_pd()

    def admin_pause_generation(self, payload: dict[str, object]) -> AdminActionResult:
        try:
            return super().admin_pause_generation(payload)
        except SchedulerExecutionError:
            raise
        except Exception as error:
            # Aborting may have detached a request before its KV was freed.
            # Returning an ordinary admin error would allow the worker to resume.
            raise SchedulerExecutionError("PD pause failed during cleanup") from error

    def run_weight_update_with_lifecycle(
        self,
        payload: dict[str, object],
        update_fn,
        result_data: Mapping[str, object],
        *,
        keep_pause_on_failure: bool = False,
    ) -> AdminActionResult:
        message = "PD stages require a paired restart to change weights"
        return {"success": False, "error": message, "message": message}


class OmniPrefillScheduler(PDKVLifecycle):
    """Omni scheduler whose generated requests stop after Prefill."""

    scheduler_role = "prefill"

    def __init__(
        self,
        *args,
        stage_name: str,
        partner_stage: str | None = None,
        state_builder: StateBuilder,
        **kwargs,
    ) -> None:
        # A lookahead step could merge this batch into local decode before handoff.
        kwargs.update(enable_async_decode=False, async_prefill=False)
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)

        self.pd_due_releases: queue.SimpleQueue[Req] = queue.SimpleQueue()
        self.pd_partner_stage = partner_stage
        self.pd_state_builder = state_builder
        self.pd_pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=self.pd_pool_id,
        )
        self.kv_registrations = ((pool, None),)

    wait_for_decode_exit: Callable[[], None] | None = None

    def shutdown_resources(self) -> None:
        if self.wait_for_decode_exit is not None:
            self.wait_for_decode_exit()
        else:
            pass
        super().shutdown_resources()

    def drain_pd(self) -> None:
        self.drain_due_releases()

    def bind_transfer(
        self,
        target: str,
        submit: Callable[[KVPageTransfer, list[OutgoingMessage]], None],
        timeout_s: float,
    ) -> None:
        if self.pd_partner_stage is not None and self.pd_partner_stage != target:
            raise ValueError("Prefill partner must match the configured Decode stage")
        else:
            pass
        self.pd_partner_stage = target
        self.pd_submit = submit
        self.pd_streams: dict[str, list[OutgoingMessage]] = {}
        self.pd_timeout_s = timeout_s

    def drain_due_releases(self, deadline: float | None = None) -> None:
        while self.disagg_prefill_transfer_queue:
            try:
                if deadline is None:
                    req = self.pd_due_releases.get_nowait()
                else:
                    req = self.pd_due_releases.get(
                        timeout=max(0, deadline - time.monotonic())
                    )
            except queue.Empty:
                if deadline is not None:
                    raise TimeoutError(
                        "Prefill still holds unacknowledged KV"
                    ) from None
                else:
                    pass
                return
            try:
                self.request_retirer.release(req, checkpoint=False)
            except Exception as error:
                raise SchedulerExecutionError("Failed to release Prefill KV") from error

    def process_input_requests(self, recv_reqs):
        self.drain_due_releases()
        if not self.stop_requested:
            super().process_input_requests(recv_reqs)
        else:
            pass

    def admin_pause_generation(self, payload: dict[str, object]) -> AdminActionResult:
        result = super().admin_pause_generation(payload)
        deadline = payload.get("pd_drain_deadline")
        if result["success"] and isinstance(deadline, float):
            self.drain_due_releases(deadline)
        else:
            pass
        return result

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
            self.inbox.put(IncomingMessage(request_id, "abort"))
        else:
            super().abort(
                request_id,
                defer_running_cleanup=defer_running_cleanup,
                batch_to_abort=batch_to_abort,
            )

    def get_next_batch_to_run(self):
        return None if self.stop_requested else super().get_next_batch_to_run()

    def stage_stream_messages(
        self,
        request_id: str,
        messages: Iterable[OutgoingMessage],
        staged: list[OutgoingMessage],
    ) -> None:
        # A direct handoff can overtake the ordinary outbox. Send this batch's
        # optional sample with its own transfer before detaching the request.
        super().stage_stream_messages(
            request_id, messages, self.pd_streams.setdefault(request_id, [])
        )

    def handle_batch_failure(self, batch: ScheduleBatch, error: Exception) -> None:
        self.pd_streams.clear()
        super().handle_batch_failure(batch, error)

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
        streams, self.pd_streams = self.pd_streams, {}
        retained = []
        for req in batch.reqs:
            if id(req) not in sampled or req is batch.chunked_req:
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
                self.request_retirer.release(req, checkpoint=False)
                self.emit_request_error(req.rid, terminal_error)
                continue

            terminal_error, abort_cleanup_needed = self.finalize_prefill_request(req)
            if terminal_error is not None or abort_cleanup_needed:
                self.request_retirer.release(req, checkpoint=False)
                if terminal_error is not None:
                    self.emit_request_error(req.rid, terminal_error)
                else:
                    pass
                continue
            else:
                pass

            move([req], self.disagg_prefill_transfer_queue)
            budget = self.pd_timeout_s
            running_timeout = envs.SGLANG_REQ_RUNNING_TIMEOUT.get()
            if running_timeout > 0 and req.time_stats.forward_entry_time > 0:
                elapsed = time.perf_counter() - req.time_stats.forward_entry_time
                budget = min(budget, running_timeout - elapsed)
            else:
                pass
            metadata["prepare_deadline"] = time.monotonic() + budget
            transfer = KVPageTransfer(
                request_id=req.rid,
                transfer_id=transfer_id,
                source_pool_id=self.pd_pool_id,
                target_pool_id=f"{self.pd_partner_stage}:kv",
                source_page_indices=source_page_indices,
                to_stage=self.pd_partner_stage,
                metadata=metadata,
                lease=SGLangKVLease(req, self.pd_due_releases, self.inbox),
            )
            try:
                self.pd_submit(transfer, streams.get(req.rid, []))
            except Exception as exc:
                transfer.lease.release()
                self.emit_request_error(req.rid, exc)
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
        state_restorer: StateRestorer,
        resume_schema: str,
        emit_transferred_token: bool = False,
        **kwargs,
    ) -> None:
        self.pd_admissions: queue.SimpleQueue[
            KVReservation | KVReceiveResult | str | None
        ] = queue.SimpleQueue()
        self.pd_resume_schema = resume_schema
        self.pd_state_restorer = state_restorer
        self.emit_transferred_token = emit_transferred_token
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)
        self.enable_skip_finishing_decode = self.enable_async_decode
        pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=pool_id,
        )
        self.kv_registrations = ((pool, self),)
        self.init_pd_queues()

    def init_pd_queues(self) -> None:
        receiving_queue = IndexedReqList(
            ListKind.PD_RECEIVING, req_of=lambda item: item.req
        )
        self.disagg_decode_transfer_queue = types.SimpleNamespace(
            queue=receiving_queue,
            num_pending_deferred_releases=lambda: 0,
            has_pending_deferred_releases=lambda: False,
            num_host_staged_landed=0,
            request_lists=lambda: {ListKind.PD_RECEIVING: receiving_queue},
        )
        prealloc_queue = IndexedReqList(
            ListKind.PD_PREALLOC, req_of=lambda item: item.req
        )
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

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        return (
            for_health_check or self.pd_admissions.empty()
        ) and _Upstream.is_fully_idle(
            self, for_health_check=for_health_check, ignore_waiting=ignore_waiting
        )

    def drain_pd(self) -> None:
        self.abort_all_requests()

    def initial_disaggregation_mode(self):
        return DisaggregationMode.DECODE

    def get_next_batch_to_run(self) -> ScheduleBatch | None:
        if self.pause_state.paused or self.stop_requested:
            return None
        else:
            pass
        self.approve_transfers()
        plan = _Upstream.get_next_disagg_decode_batch_to_run(self, self.running_batch)
        self.running_batch = plan.running_batch
        return plan.batch_to_run

    def approve_transfers(self) -> None:
        waiting = self.disagg_decode_prealloc_queue.queue
        if not waiting:
            return
        else:
            pass
        lists = self.request_lists()
        remaining = self.token_to_kv_pool_allocator.available_size() - sum(
            max(0, peak_pages(req) - req.kv.kv_allocated_len)
            for kind in (ListKind.PD_RECEIVING, ListKind.WAITING, ListKind.DECODING)
            for req in lists[kind]
        )
        pending = list(waiting.items())
        if self.enable_priority_scheduling:
            pending.sort(
                key=lambda item: item.req.priority,
                reverse=not self.schedule_low_priority_values_first,
            )
        else:
            pass
        for admission in pending:
            reservation = admission.reservation
            req = admission.req
            if req.rid in self.aborted_request_ids:
                continue
            elif time.monotonic() >= reservation.deadline:
                reservation.reply(TimeoutError("KV preparation timed out"))
                self.request_retirer.release(req, checkpoint=False)
                continue
            else:
                pass
            required = peak_pages(req)
            if required > remaining:
                break
            else:
                pass
            try:
                destination = self.allocate_destination(admission)
            except Exception as exc:
                self.request_retirer.release(req, checkpoint=False)
                reservation.reply(exc)
                continue
            if destination is None:
                break
            else:
                pass
            move([admission], self.disagg_decode_transfer_queue.queue)
            remaining -= required
            reservation.reply(destination)

    def allocate_destination(
        self, admission: DecodeAdmission
    ) -> KVPageDestination | None:
        req = admission.req
        table = self.req_to_token_pool
        storage = kv_storage_of(table, self.token_to_kv_pool_allocator)
        if storage.acquire([req]) is None:
            return None
        else:
            pass
        length = len(req.origin_input_ids)
        slots = None
        try:
            slots = storage.take_tokens(length, make_room=lambda _: None, receive=True)
            if slots is None:
                return None
            else:
                pass
            table.write((req.kv.req_pool_idx, slice(0, length)), slots)
            req.kv.set_row_len(length)
        finally:
            # A partially written row can still name another request's pages.
            if not req.kv.kv_allocated_len:
                if slots is not None:
                    storage.free_tokens(slots)
                else:
                    pass
                storage.release_row(req)
            else:
                pass
        req.prefix_len = req.extend_end = length
        # Reading the mapping on the decode stream fences prior users before IPC.
        return KVPageDestination(
            admission.reservation.request.target_pool_id,
            request_page_indices(table, req),
        )

    def _add_request_to_queue(self, req, is_retracted=False):
        # Upstream retraction frees KV and expects its own rebootstrap queues.
        # This handoff has no re-prefill protocol; fail only the affected request.
        self.emit_request_error(
            req.rid, RuntimeError("PD decode cannot resume a retracted request")
        )
        self.abort(req.rid)

    def reserve(self, reservation: KVReservation) -> None:
        self.post_pd_event(reservation)

    def finish(self, result: KVReceiveResult) -> None:
        self.post_pd_event(result)

    def post_pd_event(self, event: KVReservation | KVReceiveResult | str) -> None:
        self.pd_admissions.put(event)
        self.inbox.put(IncomingMessage("", "wakeup"))

    def process_input_requests(self, recv_reqs):
        self.drain_decode_admissions()
        for payload in recv_reqs:
            self.emit_request_error(
                payload.request_id,
                TypeError("Decode stages accept committed KV transfers only"),
            )
            self.abort(payload.request_id)

    def drain_decode_admissions(self) -> None:
        if self.pd_admissions.empty():
            return
        else:
            pass
        # Bound each pass even when producers continuously submit new transfers.
        self.pd_admissions.put(None)
        while (event := self.pd_admissions.get_nowait()) is not None:
            if isinstance(event, KVReservation):
                try:
                    if event.request.request_id in self.aborted_request_ids:
                        raise RuntimeError("KV request aborted")
                    elif time.monotonic() >= event.deadline:
                        raise TimeoutError("KV preparation timed out")
                    else:
                        pass
                    admission = decode_admission(event, self.pd_resume_schema)
                    required = peak_pages(admission.req)
                    if required > self.max_req_len:
                        raise ValueError(
                            f"request requires {required} KV pages and cannot fit on Decode (limit {self.max_req_len})"
                        )
                    elif self.enable_priority_scheduling:
                        self._set_or_validate_priority(
                            admission.req
                        )  # noqa: leading-underscore  # upstream priority defaults
                    else:
                        pass
                except Exception as exc:
                    event.reply(exc)
                else:
                    move([admission], self.disagg_decode_prealloc_queue.queue)
            elif isinstance(event, str):
                self.abort(event)
            else:
                self.complete_transfer(event)

    def pending_transfers(self) -> Iterator[DecodeAdmission]:
        return chain(
            self.disagg_decode_transfer_queue.queue.items(),
            self.disagg_decode_prealloc_queue.queue.items(),
        )

    def complete_transfer(self, result: KVReceiveResult) -> None:
        admission = next(
            (
                item
                for item in self.pending_transfers()
                if item.reservation.request.transfer_id == result.transfer_id
            ),
            None,
        )
        if admission is None:
            return
        else:
            pass
        req = admission.req
        if not result.committed or req.rid in self.aborted_request_ids:
            self.request_retirer.release(req, checkpoint=False)
            return
        else:
            pass
        self.announce_admission(admission)
        length = len(req.origin_input_ids)
        limit = req.sampling_params.max_new_tokens
        try:
            self.pd_state_restorer(req, req.omni_data, admission.multimodal_resume)
            if (
                length != len(req.origin_input_ids)
                or limit != req.sampling_params.max_new_tokens
            ):
                raise ValueError("PD state_restorer changed the admission budget")
            else:
                pass
            if req.tokenizer is None and (
                req.sampling_params.stop_strs or req.sampling_params.stop_regex_strs
            ):
                raise ValueError(
                    "PD state_restorer must provide a tokenizer for stop strings"
                )
            else:
                pass
        except Exception as exc:
            self.request_retirer.release(req, checkpoint=False)
            self.emit_request_error(req.rid, exc)
            return
        req.time_stats.set_wait_queue_entry_time(time.perf_counter())
        move([req], self.waiting_queue)

    def announce_admission(self, admission: DecodeAdmission) -> None:
        bindings = admission.reservation.request.metadata.get("replica_bindings")
        self.outbox.put(
            OutgoingMessage(
                admission.req.rid, "admitted", metadata={"replica_bindings": bindings}
            )
        )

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
                request.finish_outside_step(FINISH_ABORT(str(error)))
                self.release_request_kv_cache(request)
                self.emit_model_path_end_once(request.rid, status="error")
                self.close_completed_request(request)
                self.emit_request_error(request.rid, error)
            else:
                self.stage_stream_messages(request.rid, messages, step_messages)
        put_messages(self.outbox, step_messages)
        super().stream_output(reqs, return_logprob, skip_req)

    def admin_pause_generation(self, payload: dict[str, object]) -> AdminActionResult:
        if payload.get("mode") == "retract":
            message = "PD Decode cannot retract transferred KV"
            return {"success": False, "message": message, "error": message}
        else:
            pass
        return super().admin_pause_generation(payload)

    def abort_all_requests(self) -> list[str]:
        self.drain_decode_admissions()
        dropped = []
        for admission in self.pending_transfers():
            request_id = admission.req.rid
            if request_id in self.aborted_request_ids:
                continue
            else:
                pass
            error = AdminDroppedRequestError()
            self.announce_admission(admission)
            admission.reservation.reply(error)
            super().abort(request_id, defer_running_cleanup=False)
            self.emit_request_error(request_id, error)
            dropped.append(request_id)
        return dropped + super().abort_all_requests()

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
            self.post_pd_event(request_id)
            return
        else:
            pass
        paused = self.pause_state.paused and self.async_pending is None
        if (
            request_id in self.aborted_request_ids
            and defer_running_cleanup
            and not paused
        ):
            return
        else:
            pass
        for admission in self.pending_transfers():
            if admission.req.rid == request_id:
                admission.reservation.reply(RuntimeError("KV request aborted"))
            else:
                pass
        super().abort(
            request_id,
            defer_running_cleanup=defer_running_cleanup and not paused,
            batch_to_abort=batch_to_abort,
        )
        if paused and defer_running_cleanup:
            for batch in (self.running_batch, self.cur_batch, self.last_batch):
                if batch is not None and batch.reqs:
                    batch.filter_batch()
                    if not batch.reqs:
                        batch.batch_is_full = False
                    else:
                        pass
                else:
                    pass
        else:
            pass

    def process_batch_result(self, batch, result) -> None:
        try:
            super().process_batch_result(batch, result)
        except Exception as error:
            raise SchedulerExecutionError("Decode result commit failed") from error

    def handle_batch_failure(self, batch: ScheduleBatch, error: Exception) -> None:
        if isinstance(error, SchedulerExecutionError):
            raise error
        else:
            pass
        try:
            self.device_module.synchronize(self.gpu_id)
        except Exception as sync_error:
            raise SchedulerExecutionError(
                "Cannot confirm Decode has stopped"
            ) from sync_error
        for req in list(batch.reqs):
            if req.finished() or req.is_retracted:
                continue
            else:
                pass
            req.skip_radix_cache_insert = True
            self.emit_request_error(req.rid, error)
            self.emit_model_path_end_once(req.rid, status="error")
            self.abort(req.rid, defer_running_cleanup=False, batch_to_abort=batch)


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
