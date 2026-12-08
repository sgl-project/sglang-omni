# SPDX-License-Identifier: Apache-2.0
"""Single-thread scheduler roles for explicit Prefill/Decode pipeline stages."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import queue
import threading
import types
from collections.abc import Mapping
from typing import Protocol

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler as UpstreamScheduler
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

from sglang_omni.admission import QueueFullError
from sglang_omni.comm import KVPageDestination, KVPageTransfer
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import (
    AdminActionResult,
    AdminDroppedRequestError,
    OmniScheduler,
    detach_request_data,
)
from sglang_omni.scheduling.pd_utils import (
    DECODE_KV_OVERSIZE_ERROR_PREFIX,
    TRANSFER_TOMBSTONE_LIMIT,
    DecodeKVReceiver,
    PDAbort,
    PDCommit,
    PDEvent,
    PDRelease,
    PDStateBuilder,
    PDStateRestorer,
    PendingPrealloc,
    SGLangKVLease,
    build_kv_pool,
    continuation_from_req,
    defer_first_token_finish,
    req_from_continuation,
    request_page_indices,
)
from sglang_omni.scheduling.types import RequestOutput

logger = logging.getLogger(__name__)

DEFAULT_MAX_IN_FLIGHT_HANDOFFS = 8


class WeightUpdateFn(Protocol):
    def __call__(self, payload: dict[str, object]) -> tuple[bool, str]: ...


@dataclasses.dataclass
class InflightTransfer:
    """Decode-side reserved Req pinned while Prefill-to-Decode DMA copies KV."""

    req: Req
    replica_bindings: dict[str, int]
    page_indices: tuple[int, ...]
    admin_dropped: bool = False


def complete_prealloc_future(
    future: asyncio.Future[KVPageDestination],
    destination: KVPageDestination | None,
    error: BaseException | None,
) -> None:
    if future.done():
        return
    else:
        pass
    if error is not None:
        future.set_exception(error)
    elif destination is not None:
        future.set_result(destination)
    else:
        pass


def resolve_prealloc_future(
    future: asyncio.Future[KVPageDestination],
    *,
    destination: KVPageDestination | None = None,
    error: BaseException | None = None,
) -> None:
    try:
        future.get_loop().call_soon_threadsafe(
            complete_prealloc_future, future, destination, error
        )
    except RuntimeError:
        # note (YzXiao): the receiver event loop may already be closed during teardown.
        return


class PDSchedulerBase(OmniScheduler):
    """Single-thread scheduler base owning all PD KV and request-table mutations."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.pd_events: queue.SimpleQueue[PDEvent] = queue.SimpleQueue()
        super().__init__(*args, **kwargs)

    def enqueue_pd_event(self, event: PDEvent) -> None:
        self.pd_events.put(event)
        if self.is_entry_rank:
            self.inbox.put(IncomingMessage(request_id="", type="wakeup"))
        else:
            pass

    def handle_pd_event(self, event: PDEvent) -> None:
        logger.warning(f"Ignoring unhandled PD event {type(event).__name__}")

    def drain_pd_events(self) -> None:
        while True:
            try:
                event = self.pd_events.get_nowait()
            except queue.Empty:
                return
            self.handle_pd_event(event)

    def on_pd_abort(self, request_id: str) -> None:
        return None

    def pd_holds_kv(self) -> bool:
        return False

    def abortable_request_ids(self) -> list[str]:
        # In-flight PD KV transfers are pinned until DMA/ACK settles, so
        # super().abort_all_requests() only drops scheduler-owned requests.
        return OmniScheduler.active_request_ids(self)

    def process_admin_requests(self) -> int:
        self.drain_pd_events()
        return super().process_admin_requests()

    def recv_requests(self) -> list[StagePayload]:
        self.drain_pd_events()
        return super().recv_requests()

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
            if self.is_entry_rank:
                self.inbox.put(IncomingMessage(request_id=request_id, type="abort"))
            else:
                pass
            return
        else:
            pass
        self.on_pd_abort(request_id)
        super().abort(
            request_id,
            defer_running_cleanup=defer_running_cleanup,
            batch_to_abort=batch_to_abort,
        )

    def stop(self) -> None:
        with self.shutdown_lock:
            self.stop_requested = True
            has_scheduler_thread = self.scheduler_thread_id is not None
        if has_scheduler_thread:
            if self.is_entry_rank:
                self.inbox.put(IncomingMessage(request_id="", type="stop"))
            else:
                pass
            return
        else:
            pass
        super().stop()

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        # Health checks only care whether a running request can carry their
        # result. Destructive operations must also see PD-owned KV.
        if not for_health_check and self.pd_holds_kv():
            return False
        else:
            pass
        return UpstreamScheduler.is_fully_idle(
            self, for_health_check=for_health_check, ignore_waiting=ignore_waiting
        )

    def run_weight_update_with_lifecycle(
        self,
        payload: dict[str, object],
        update_fn: WeightUpdateFn,
        result_data: Mapping[str, object],
        *,
        keep_pause_on_failure: bool = False,
    ) -> AdminActionResult:
        def update_after_pd_drains(
            update_payload: dict[str, object],
        ) -> tuple[bool, str]:
            self.drain_pd_events()
            if self.pd_holds_kv():
                return False, "PD-owned KV is still in flight"
            else:
                pass
            return update_fn(update_payload)

        return super().run_weight_update_with_lifecycle(
            payload,
            update_after_pd_drains,
            result_data,
            keep_pause_on_failure=keep_pause_on_failure,
        )

    def flush_cache(self, empty_cache: bool = True) -> bool:
        # Base scheduler clears both pools once it reads the scheduler as idle.
        self.drain_pd_events()
        return UpstreamScheduler.flush_cache(self, empty_cache=empty_cache)


class OmniPrefillScheduler(PDSchedulerBase):
    """Omni scheduler whose generated requests hand off KV after Prefill."""

    scheduler_role = "prefill"

    def __init__(
        self,
        *args: object,
        stage_name: str,
        partner_stage: str,
        state_builder: PDStateBuilder,
        max_in_flight_handoffs: int = DEFAULT_MAX_IN_FLIGHT_HANDOFFS,
        **kwargs: object,
    ) -> None:
        if max_in_flight_handoffs < 1:
            raise ValueError(
                f"max_in_flight_handoffs must be >= 1, got {max_in_flight_handoffs}"
            )
        else:
            pass
        self.pd_stage_name = stage_name
        self.pd_partner_stage = partner_stage
        self.pd_state_builder = state_builder
        self.max_in_flight_handoffs = max_in_flight_handoffs
        self.pd_handoff_seq = 0
        self.pd_in_flight: dict[str, Req] = {}
        self.pd_pool_id = f"{stage_name}:kv"
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)
        if self.stream_output_builder is not None:
            raise ValueError(
                "OmniPrefillScheduler must not configure stream_output_builder"
            )
        else:
            pass
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=self.pd_pool_id,
        )
        self.kv_registrations = ((pool, None),)

    def pd_holds_kv(self) -> bool:
        return bool(self.pd_in_flight)

    def active_request_ids(self) -> list[str]:
        request_ids = set(super().active_request_ids())
        for req in self.pd_in_flight.values():
            request_ids.add(req.rid)
        return sorted(request_ids)

    def abort_all_requests(self) -> list[str]:
        self.drain_pd_events()
        return super().abort_all_requests()

    def is_async_prefill_batch(self, batch: ScheduleBatch) -> bool:
        return False

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: int | None = None,
        running_batch: ScheduleBatch | None = None,
        num_held_rows: int = 0,
    ) -> int:
        # note (YzXiao): get_new_batch_prefill adds an active chunked_req
        # before calling get_num_allocatable_reqs, so returning 0 here freezes
        # new request admission until the parked chunked prompt finishes.
        if self.chunked_req is not None:
            return 0
        else:
            pass
        remaining_handoff_slots = self.max_in_flight_handoffs - len(self.pd_in_flight)
        if remaining_handoff_slots <= 0:
            return 0
        else:
            pass
        return min(
            super().get_num_allocatable_reqs(
                running_bs,
                beam_width=beam_width,
                running_batch=running_batch,
                num_held_rows=num_held_rows,
            ),
            remaining_handoff_slots,
        )

    def handle_pd_event(self, event: PDEvent) -> None:
        if not isinstance(event, PDRelease):
            super().handle_pd_event(event)
            return
        else:
            pass
        req = self.pd_in_flight.get(event.transfer_id)
        if req is None:
            return
        else:
            pass
        try:
            self.release_request_kv_cache(req)
        except Exception:
            # One bad request must not strand the rest of the queue, and keeping
            # the entry in pd_in_flight ensures pd_holds_kv stays truthful.
            logger.exception(
                f"PD release failed for transfer {event.transfer_id!r} req={req.rid!r}"
            )
        else:
            self.pd_in_flight.pop(event.transfer_id, None)

    def on_pd_abort(self, request_id: str) -> None:
        chunked = self.chunked_req
        if chunked is None or chunked.rid != request_id:
            return
        else:
            pass
        self.chunked_req = None
        chunked.skip_radix_cache_insert = True
        chunked.finished_reason = FINISH_ABORT("aborted while chunked prefill parked")
        self.release_request_kv_cache(chunked)
        detach_request_data(chunked)
        last_batch = self.last_batch
        if last_batch is not None:
            if getattr(last_batch, "chunked_req", None) is chunked:
                last_batch.chunked_req = None
            else:
                pass
            if chunked in last_batch.reqs:
                last_batch.reqs = [req for req in last_batch.reqs if req is not chunked]
                if not last_batch.reqs:
                    last_batch.batch_is_full = False
                else:
                    pass
            else:
                pass
        else:
            pass

    def process_batch_result(self, batch: ScheduleBatch, result: object) -> None:
        if not batch.forward_mode.is_extend():
            UpstreamScheduler.process_batch_result(self, batch, result)
            return
        else:
            pass

        output_lengths = {id(req): len(req.output_ids) for req in batch.reqs}
        # The Prefill process owns the first sample but never terminalizes it.
        # Decode's existing PREBUILT result path applies the real stop policy.
        with defer_first_token_finish(batch.reqs):
            UpstreamScheduler.process_batch_result(self, batch, result)
        sampled = {
            id(req)
            for req in batch.reqs
            if len(req.output_ids) > output_lengths[id(req)]
        }
        self.handoff_prefilled_requests(batch, sampled)

    def stream_output(
        self,
        reqs: list[Req],
        return_logprob: bool = False,
        skip_req: Req | None = None,
    ) -> None:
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
        super().stream_output(reqs, return_logprob, skip_req)

    def handoff_prefilled_requests(
        self,
        batch: ScheduleBatch,
        sampled: set[int],
    ) -> None:
        retained: list[Req] = []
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
                self.pd_handoff_seq += 1
                transfer_id = f"{req.rid}:pd:{self.pd_stage_name}:{self.pd_handoff_seq}"
                continuation = continuation_from_req(
                    req, transfer_id, self.pd_state_builder
                )
                source_page_indices = request_page_indices(self.req_to_token_pool, req)
                metadata: dict[str, object] = {
                    "decode_continuation": continuation.encode()
                }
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

            self.pd_in_flight[transfer_id] = req
            transfer = KVPageTransfer(
                request_id=req.rid,
                transfer_id=transfer_id,
                source_pool_id=self.pd_pool_id,
                target_pool_id=f"{self.pd_partner_stage}:kv",
                source_page_indices=source_page_indices,
                to_stage=self.pd_partner_stage,
                metadata=metadata,
                lease=SGLangKVLease(transfer_id, self),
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

    def discard_pending_request_admissions(self) -> None:
        super().discard_pending_request_admissions()
        self.drain_pd_events()


class OmniDecodeScheduler(PDSchedulerBase):
    """Omni scheduler that admits transferred Prefill state for Decode."""

    scheduler_role = "decode"

    def __init__(
        self,
        *args: object,
        stage_name: str,
        state_restorer: PDStateRestorer,
        resume_schema: str,
        emit_transferred_token: bool = False,
        **kwargs: object,
    ) -> None:
        self.pd_stage_name = stage_name
        self.pd_state_restorer = state_restorer
        self.emit_transferred_token = emit_transferred_token
        self.pd_prealloc_queue: dict[str, PendingPrealloc] = {}
        self.pd_inflight_transfers: dict[str, InflightTransfer] = {}
        self.pd_finished_transfers: dict[str, None] = {}
        self.pd_closed = False
        super().__init__(*args, **kwargs)
        validate_pd_runtime(self)

        pool_id = f"{stage_name}:kv"
        pool = build_kv_pool(
            self.token_to_kv_pool_allocator.get_kvcache(),
            pool_id=pool_id,
        )
        receiver = DecodeKVReceiver(
            pool_id=pool_id,
            resume_schema=resume_schema,
            event_sink=self,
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

    def remember_finished_transfer(self, transfer_id: str) -> None:
        self.pd_finished_transfers[transfer_id] = None
        if len(self.pd_finished_transfers) > TRANSFER_TOMBSTONE_LIMIT:
            oldest_key = next(iter(self.pd_finished_transfers))
            self.pd_finished_transfers.pop(oldest_key, None)
        else:
            pass

    def reject_prealloc(self, item: PendingPrealloc, error: BaseException) -> None:
        self.remember_finished_transfer(item.transfer_id)
        resolve_prealloc_future(item.future, error=error)

    def reject_all_queued_preallocs(self, error: BaseException) -> None:
        items = list(self.pd_prealloc_queue.values())
        self.pd_prealloc_queue.clear()
        for item in items:
            self.reject_prealloc(item, error)

    def discard_decode_req(self, req: Req) -> None:
        req.skip_radix_cache_insert = True
        self.release_request_kv_cache(req)

    def filter_running_batch(self) -> None:
        if self.running_batch is None or self.running_batch.is_empty():
            return
        else:
            pass
        previous_size = len(self.running_batch.reqs)
        self.running_batch.filter_batch()
        if (
            len(self.running_batch.reqs) < previous_size
            or self.running_batch.is_empty()
        ):
            self.running_batch.batch_is_full = False
        else:
            pass

    def pd_holds_kv(self) -> bool:
        return bool(self.pd_inflight_transfers or self.pd_prealloc_queue)

    def is_fully_idle(
        self, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        # note (ratish): an admitted request waits holding its transferred KV,
        # so the waiting queue counts even when a paused flush asks to skip it.
        return super().is_fully_idle(
            for_health_check=for_health_check,
            ignore_waiting=False,
        )

    def initial_disaggregation_mode(self) -> DisaggregationMode:
        return DisaggregationMode.DECODE

    def active_request_ids(self) -> list[str]:
        request_ids = set(super().active_request_ids())
        for item in self.pd_prealloc_queue.values():
            request_ids.add(item.request_id)
        for entry in self.pd_inflight_transfers.values():
            request_ids.add(entry.req.rid)
        return sorted(request_ids)

    def handle_pd_event(self, event: PDEvent) -> None:
        if isinstance(event, PendingPrealloc):
            self.handle_pending_prealloc(event)
        elif isinstance(event, PDCommit):
            self.handle_pd_commit(event)
        elif isinstance(event, PDAbort):
            self.handle_pd_abort(event)
        else:
            super().handle_pd_event(event)

    def handle_pending_prealloc(self, item: PendingPrealloc) -> None:
        if self.pd_closed:
            self.reject_prealloc(item, RuntimeError("decode KV receiver is closed"))
            return
        else:
            pass
        if self._engine_paused:  # noqa: leading-underscore
            self.reject_prealloc(
                item,
                QueueFullError(f"{QueueFullError.MESSAGE}: decode engine is paused"),
            )
            return
        else:
            pass
        is_duplicate = (
            item.transfer_id in self.pd_finished_transfers
            or item.transfer_id in self.pd_inflight_transfers
            or item.transfer_id in self.pd_prealloc_queue
        )
        if is_duplicate:
            resolve_prealloc_future(
                item.future,
                error=RuntimeError(f"duplicate KV transfer {item.transfer_id!r}"),
            )
            return
        else:
            pass
        if item.request_id in self.aborted_request_ids:
            self.reject_prealloc(
                item, RuntimeError(f"request {item.request_id!r} was aborted")
            )
            return
        else:
            pass
        self.pd_prealloc_queue[item.transfer_id] = item

    def handle_pd_commit(self, event: PDCommit) -> None:
        entry = self.pd_inflight_transfers.pop(event.transfer_id, None)
        if entry is None:
            logger.warning(
                f"Ignoring PDCommit for unknown or aborted transfer {event.transfer_id!r}"
            )
            return
        else:
            pass
        req = entry.req
        self.remember_finished_transfer(event.transfer_id)
        if (
            self.pd_closed
            or event.request_id != req.rid
            or event.destination.page_indices != entry.page_indices
        ):
            self.discard_decode_req(req)
            logger.warning(
                f"Dropped mismatched or post-close KV commit for transfer {event.transfer_id!r}"
            )
            return
        else:
            pass

        admitted = OutgoingMessage(
            request_id=req.rid,
            type="admitted",
            metadata={"replica_bindings": entry.replica_bindings},
        )
        if entry.admin_dropped:
            self.discard_decode_req(req)
            self.outbox.put(admitted)
            self.emit_request_error(req.rid, AdminDroppedRequestError())
            return
        else:
            pass
        if req.rid in self.aborted_request_ids:
            self.discard_decode_req(req)
            return
        else:
            pass
        self.waiting_queue.append(req)
        self.outbox.put(admitted)

    def handle_pd_abort(self, event: PDAbort) -> None:
        queued = self.pd_prealloc_queue.pop(event.transfer_id, None)
        if queued is not None:
            self.reject_prealloc(queued, RuntimeError(event.reason))
            return
        else:
            pass
        inflight = self.pd_inflight_transfers.pop(event.transfer_id, None)
        self.remember_finished_transfer(event.transfer_id)
        if inflight is not None:
            self.discard_decode_req(inflight.req)
        else:
            pass

    def try_prealloc_pending(self) -> None:
        if not self.pd_prealloc_queue:
            return
        else:
            pass
        if self.pd_closed:
            self.reject_all_queued_preallocs(
                RuntimeError("decode KV receiver is closed")
            )
            return
        else:
            pass
        if self._engine_paused:  # noqa: leading-underscore
            self.reject_all_queued_preallocs(
                QueueFullError(f"{QueueFullError.MESSAGE}: decode engine is paused")
            )
            return
        else:
            pass

        kv_capacity = int(self.token_to_kv_pool_allocator.size)
        max_context_len = int(self.req_to_token_pool.max_context_len)
        physical_limit = min(kv_capacity, max_context_len)
        runway_cap = max(0, int(self.server_args.num_reserved_decode_tokens))

        while self.pd_prealloc_queue:
            item = next(iter(self.pd_prealloc_queue.values()))
            if item.request_id in self.aborted_request_ids:
                self.pd_prealloc_queue.pop(item.transfer_id, None)
                self.reject_prealloc(
                    item, RuntimeError(f"request {item.request_id!r} was aborted")
                )
                continue
            else:
                pass

            seq_len = len(item.continuation.origin_input_ids)
            raw_max_new = item.continuation.sampling_params.get("max_new_tokens")
            try:
                max_new_tokens = 1 if raw_max_new is None else int(raw_max_new)
            except (TypeError, ValueError) as exc:
                self.pd_prealloc_queue.pop(item.transfer_id, None)
                self.reject_prealloc(
                    item,
                    (
                        ValueError(
                            f"invalid max_new_tokens in continuation: {raw_max_new!r}"
                        )
                        if not isinstance(exc, ValueError)
                        else exc
                    ),
                )
                continue
            candidate_remaining = max(
                0, max_new_tokens - len(item.continuation.output_ids)
            )
            candidate_min_tokens = seq_len + (1 if candidate_remaining > 0 else 0)
            if candidate_min_tokens > physical_limit:
                self.pd_prealloc_queue.pop(item.transfer_id, None)
                self.reject_prealloc(
                    item,
                    ValueError(
                        f"{DECODE_KV_OVERSIZE_ERROR_PREFIX} "
                        f"(need {candidate_min_tokens}, capacity {physical_limit})"
                    ),
                )
                continue
            else:
                pass

            if int(self.req_to_token_pool.available_size()) < 1:
                break
            else:
                pass

            active_reqs = [
                *(req for req in self.running_batch.reqs if not req.finished()),
                *self.waiting_queue,
                *(entry.req for entry in self.pd_inflight_transfers.values()),
            ]
            available_kv = int(self.token_to_kv_pool_allocator.available_size()) + int(
                self.tree_cache.evictable_size()
            )
            if not active_reqs:
                required_kv = candidate_min_tokens
            else:
                active_runway = sum(
                    min(
                        max(
                            0,
                            (
                                1
                                if req.sampling_params.max_new_tokens is None
                                else int(req.sampling_params.max_new_tokens)
                            )
                            - len(req.output_ids),
                        ),
                        runway_cap,
                    )
                    for req in active_reqs
                )
                candidate_runway = min(candidate_remaining, runway_cap)
                required_kv = seq_len + active_runway + candidate_runway

            if available_kv < required_kv:
                break
            else:
                pass

            raw_available = int(self.token_to_kv_pool_allocator.available_size())
            if raw_available < seq_len:
                self.tree_cache.evict(EvictParams(num_tokens=seq_len - raw_available))
            else:
                pass

            slots = self.token_to_kv_pool_allocator.alloc(seq_len)
            if slots is None:
                break
            else:
                pass

            try:
                req = req_from_continuation(
                    item.continuation,
                    slots,
                    req_to_token_pool=self.req_to_token_pool,
                    state_restorer=self.pd_state_restorer,
                )
            except Exception as exc:
                self.token_to_kv_pool_allocator.free(slots)
                self.pd_prealloc_queue.pop(item.transfer_id, None)
                self.reject_prealloc(item, exc)
                continue

            self.pd_prealloc_queue.pop(item.transfer_id, None)
            page_indices = tuple(int(slot) for slot in slots.tolist())
            self.pd_inflight_transfers[item.transfer_id] = InflightTransfer(
                req=req,
                replica_bindings=item.replica_bindings,
                page_indices=page_indices,
            )
            resolve_prealloc_future(
                item.future,
                destination=KVPageDestination(item.target_pool_id, page_indices),
            )

    def get_next_batch_to_run(self) -> ScheduleBatch | None:
        self.drain_pd_events()
        self.filter_running_batch()
        self.try_prealloc_pending()
        plan = UpstreamScheduler.get_next_disagg_decode_batch_to_run(
            self, self.running_batch
        )
        self.running_batch = plan.running_batch
        return plan.batch_to_run

    def sleep_during_idle(self) -> None:
        self.drain_pd_events()
        self.filter_running_batch()
        self.try_prealloc_pending()
        if self.waiting_queue or not self.running_batch.is_empty():
            return
        else:
            pass
        super().sleep_during_idle()

    def admin_pause_generation(self, payload: dict[str, object]) -> AdminActionResult:
        mode = str(payload.get("mode") or "abort")
        if mode == "retract":
            message = "PD decode does not support pause_generation with mode='retract'"
            return {
                "success": False,
                "message": message,
                "error": message,
            }
        else:
            pass
        result = super().admin_pause_generation(payload)
        if self._engine_paused:  # noqa: leading-underscore
            self.reject_all_queued_preallocs(
                QueueFullError(f"{QueueFullError.MESSAGE}: decode engine is paused")
            )
        else:
            pass
        return result

    def abort_all_requests(self) -> list[str]:
        self.drain_pd_events()
        queued_ids = [item.request_id for item in self.pd_prealloc_queue.values()]
        self.reject_all_queued_preallocs(AdminDroppedRequestError())
        inflight_ids: list[str] = []
        for entry in self.pd_inflight_transfers.values():
            entry.admin_dropped = True
            inflight_ids.append(entry.req.rid)
        dropped = super().abort_all_requests()
        return sorted({*dropped, *queued_ids, *inflight_ids})

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False) -> None:
        # Upstream retraction frees KV and expects its own rebootstrap queues.
        # This handoff has no re-prefill protocol; fail only the affected request.
        detail = (
            "PD decode cannot resume a retracted request"
            if is_retracted
            else "PD decode cannot requeue a request directly"
        )
        self.emit_request_error(req.rid, RuntimeError(detail))
        self.abort(req.rid)

    def process_input_requests(self, recv_reqs: list[StagePayload]) -> None:
        for payload in recv_reqs:
            self.emit_request_error(
                payload.request_id,
                TypeError("Decode stages accept committed KV transfers only"),
            )
            self.abort(payload.request_id)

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

    def on_pd_abort(self, request_id: str) -> None:
        matching_ids = [
            transfer_id
            for transfer_id, item in self.pd_prealloc_queue.items()
            if item.request_id == request_id
        ]
        for transfer_id in matching_ids:
            queued = self.pd_prealloc_queue.pop(transfer_id, None)
            if queued is not None:
                self.reject_prealloc(
                    queued, RuntimeError(f"request {request_id!r} was aborted")
                )
            else:
                pass

        # Release waiting_queue KV/rows synchronously on the scheduler thread;
        # never touch pd_inflight_transfers because GPU DMA may still write them.
        for req in self.waiting_queue:
            if req.rid == request_id:
                self.discard_decode_req(req)
                break
            else:
                pass

    def discard_pending_request_admissions(self) -> None:
        self.pd_closed = True
        super().discard_pending_request_admissions()
        self.drain_pd_events()
        self.reject_all_queued_preallocs(RuntimeError("decode KV receiver is closed"))
        for entry in list(self.pd_inflight_transfers.values()):
            self.discard_decode_req(entry.req)
        self.pd_inflight_transfers.clear()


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
    if scheduler.should_run_top_priority_stream:
        raise NotImplementedError("PD does not support top-priority scheduler streams")
    else:
        pass
