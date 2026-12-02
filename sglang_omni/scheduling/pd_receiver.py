# SPDX-License-Identifier: Apache-2.0
"""Async FIFO preallocation queue and dual-pool credit ledger for PD decode."""

from __future__ import annotations

import _thread
import asyncio
import dataclasses
import logging
import queue
import threading
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from typing import Protocol

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

from sglang_omni.admission import AdminDroppedRequestError, QueueFullError
from sglang_omni.comm.kv_transfer import KVPageDestination
from sglang_omni.proto import KVTransferPrepareMessage
from sglang_omni.scheduling.pd_utils import (
    DecodeAdmission,
    DecodeContinuation,
    ReservedKV,
)

logger = logging.getLogger(__name__)

TRANSFER_TOMBSTONE_LIMIT = 10000
DEFAULT_DECODE_RUNWAY_TOKENS = 256
DEFAULT_PREALLOC_TIMEOUT_SECONDS = 30.0
DECODE_KV_OVERSIZE_ERROR_MARKER = "exceeding decode KV pool capacity"
DECODE_REQUEST_POOL_EMPTY_ERROR_MARKER = "decode request pool has zero capacity"


class WakeupCallback(Protocol):
    """Notification callback invoked after committing a decode admission."""

    def __call__(self) -> None: ...


class ActiveRequestsCheck(Protocol):
    """Predicate reporting whether the decode scheduler owns any active request."""

    def __call__(self) -> bool: ...


@dataclasses.dataclass(kw_only=True)
class ReservationWaiter:
    """One queued KV prepare request waiting for decode KV and row capacity."""

    request: KVTransferPrepareMessage
    continuation: DecodeContinuation
    replica_bindings: dict[str, int]
    required_pages: int
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[KVPageDestination]


def resolve_future_destination(
    target_future: asyncio.Future[KVPageDestination],
    destination: KVPageDestination,
) -> None:
    if not target_future.done():
        target_future.set_result(destination)
    else:
        pass


def reject_future_with_error(
    target_future: asyncio.Future[KVPageDestination],
    error: BaseException,
) -> None:
    if not target_future.done():
        target_future.set_exception(error)
    else:
        pass


class DecodeKVReceiver:
    """Reserve destination KV pages and request-row credits in strict FIFO order."""

    def __init__(
        self,
        *,
        pool_id: str,
        allocator: BaseTokenToKVPoolAllocator,
        admissions: queue.SimpleQueue[DecodeAdmission],
        resume_schema: str,
        req_to_token_pool: ReqToTokenPool | None = None,
        lifecycle_lock: _thread.RLock | None = None,
        has_active_requests: ActiveRequestsCheck | None = None,
        on_admission_committed: WakeupCallback | None = None,
        decode_runway_tokens: int = DEFAULT_DECODE_RUNWAY_TOKENS,
        default_prealloc_timeout_seconds: float = DEFAULT_PREALLOC_TIMEOUT_SECONDS,
    ) -> None:
        if decode_runway_tokens < 0:
            raise ValueError(
                f"decode_runway_tokens must be non-negative, got {decode_runway_tokens}"
            )
        else:
            pass
        if default_prealloc_timeout_seconds <= 0:
            raise ValueError(
                "default_prealloc_timeout_seconds must be positive, "
                f"got {default_prealloc_timeout_seconds}"
            )
        else:
            pass
        self.pool_id = pool_id
        self.allocator = allocator
        self.req_to_token_pool = req_to_token_pool
        self.admissions = admissions
        self.resume_schema = resume_schema
        self.lock = lifecycle_lock or threading.RLock()
        self.has_active_requests = has_active_requests
        self.on_admission_committed = on_admission_committed
        self.decode_runway_tokens = decode_runway_tokens
        self.default_prealloc_timeout_seconds = default_prealloc_timeout_seconds
        self.reservations: dict[str, DecodeAdmission] = {}
        self.waiters: deque[ReservationWaiter] = deque()
        self.waiter_transfer_ids: set[str] = set()
        self.admin_dropped_transfers: set[str] = set()
        self.transfer_tombstones: dict[str, None] = {}
        self.reserved_request_rows = 0
        self.accepting_reservations = True
        self.closed = False

    def remember_finished_transfer(self, transfer_id: str) -> None:
        self.transfer_tombstones[transfer_id] = None
        if len(self.transfer_tombstones) > TRANSFER_TOMBSTONE_LIMIT:
            oldest_transfer_id = next(iter(self.transfer_tombstones))
            self.transfer_tombstones.pop(oldest_transfer_id, None)
        else:
            pass

    def effective_free_request_rows_locked(self) -> int | None:
        if self.req_to_token_pool is None:
            return None
        else:
            return (
                int(self.req_to_token_pool.available_size())
                - self.reserved_request_rows
            )

    def has_active_decode_work_locked(self) -> bool:
        if self.has_active_requests is not None:
            return self.has_active_requests()
        else:
            return bool(self.reservations) or not self.admissions.empty()

    def can_allocate_locked(self, required_pages: int) -> bool:
        free_rows = self.effective_free_request_rows_locked()
        if free_rows is not None and free_rows < 1:
            return False
        else:
            pass
        runway_tokens = (
            self.decode_runway_tokens if self.has_active_decode_work_locked() else 0
        )
        return int(self.allocator.available_size()) >= required_pages + runway_tokens

    def allocate_reservation_locked(
        self,
        request: KVTransferPrepareMessage,
        continuation: DecodeContinuation,
        replica_bindings: dict[str, int],
        required_pages: int,
    ) -> KVPageDestination:
        slots = self.allocator.alloc(required_pages)
        if slots is None:
            raise RuntimeError(
                f"decode KV allocator failed to allocate {required_pages}"
            )
        else:
            pass
        try:
            page_indices = tuple(int(slot) for slot in slots.tolist())
        except Exception:
            self.allocator.free(slots)
            raise
        row_credit_releaser = None
        if self.req_to_token_pool is not None:
            self.reserved_request_rows += 1
            row_credit_held = True

            def release_row_credit() -> None:
                nonlocal row_credit_held
                with self.lock:
                    if not row_credit_held:
                        return
                    else:
                        pass
                    row_credit_held = False
                    assert self.reserved_request_rows > 0
                    self.reserved_request_rows -= 1

            row_credit_releaser = release_row_credit
        else:
            pass
        allocation = ReservedKV(
            slots=slots,
            page_indices=page_indices,
            seq_len=required_pages,
            row_credit_releaser=row_credit_releaser,
        )
        self.reservations[request.transfer_id] = DecodeAdmission(
            continuation=continuation,
            allocation=allocation,
            replica_bindings=replica_bindings,
        )
        return KVPageDestination(self.pool_id, allocation.page_indices)

    def build_queue_full_error_locked(
        self,
        request_id: str,
        required_pages: int,
        timeout_seconds: float,
    ) -> QueueFullError:
        available_kv_pages = int(self.allocator.available_size())
        free_rows = self.effective_free_request_rows_locked()
        rows_detail = f", free_rows={free_rows}" if free_rows is not None else ""
        return QueueFullError(
            f"{QueueFullError.MESSAGE} Decode KV preallocation timed out after "
            f"{timeout_seconds:g}s for request {request_id!r} "
            f"(required_pages={required_pages}, "
            f"available_kv_pages={available_kv_pages}{rows_detail})"
        )

    def remove_waiter_locked(self, waiter: ReservationWaiter) -> bool:
        transfer_id = waiter.request.transfer_id
        if transfer_id not in self.waiter_transfer_ids:
            return False
        else:
            pass
        self.waiter_transfer_ids.discard(transfer_id)
        try:
            self.waiters.remove(waiter)
        except ValueError:
            return False
        return True

    def notify_waiter_destination_locked(
        self,
        waiter: ReservationWaiter,
        destination: KVPageDestination,
    ) -> None:
        try:
            waiter.loop.call_soon_threadsafe(
                resolve_future_destination,
                waiter.future,
                destination,
            )
        except RuntimeError:
            self.release_reservation_locked(waiter.request.transfer_id)

    def notify_waiter_error(
        self,
        waiter: ReservationWaiter,
        error: BaseException,
    ) -> None:
        try:
            waiter.loop.call_soon_threadsafe(
                reject_future_with_error,
                waiter.future,
                error,
            )
        except RuntimeError:
            pass

    def release_reservation_locked(self, transfer_id: str) -> bool:
        self.admin_dropped_transfers.discard(transfer_id)
        reservation = self.reservations.pop(transfer_id, None)
        if reservation is None:
            return False
        else:
            pass
        self.remember_finished_transfer(transfer_id)
        self.allocator.free(reservation.allocation.slots)
        reservation.allocation.release_row_credit()
        return True

    def try_satisfy_waiters_locked(self) -> None:
        while self.waiters:
            if self.closed or not self.accepting_reservations:
                break
            else:
                pass
            head = self.waiters[0]
            if head.future.done():
                self.waiters.popleft()
                self.waiter_transfer_ids.discard(head.request.transfer_id)
                continue
            else:
                pass
            if not self.can_allocate_locked(head.required_pages):
                break
            else:
                pass
            try:
                destination = self.allocate_reservation_locked(
                    head.request,
                    head.continuation,
                    head.replica_bindings,
                    head.required_pages,
                )
            except Exception as error:
                self.waiters.popleft()
                self.waiter_transfer_ids.discard(head.request.transfer_id)
                self.notify_waiter_error(head, error)
                continue
            self.waiters.popleft()
            self.waiter_transfer_ids.discard(head.request.transfer_id)
            self.notify_waiter_destination_locked(head, destination)

    def notify_capacity_released(self) -> None:
        with self.lock:
            if not self.waiters:
                return
            else:
                pass
            self.try_satisfy_waiters_locked()

    def cleanup_interrupted_waiter(self, waiter: ReservationWaiter) -> None:
        if not waiter.future.done():
            waiter.future.cancel()
        elif not waiter.future.cancelled():
            # Retrieve any concurrent rejection exception so asyncio does not warn.
            waiter.future.exception()
        else:
            pass
        with self.lock:
            removed_waiter = self.remove_waiter_locked(waiter)
            released_reservation = False
            if not removed_waiter:
                released_reservation = self.release_reservation_locked(
                    waiter.request.transfer_id
                )
            else:
                pass
            if removed_waiter or released_reservation:
                self.try_satisfy_waiters_locked()
            else:
                pass

    async def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_seconds: float | None = None,
    ) -> KVPageDestination:
        if request.target_pool_id != self.pool_id:
            raise ValueError(f"KV receiver for {self.pool_id!r} got another pool")
        else:
            pass
        raw = request.metadata.get("decode_continuation")
        if not isinstance(raw, (bytes, bytearray)):
            raise TypeError("KV transfer is missing decode continuation bytes")
        else:
            pass
        continuation = DecodeContinuation.decode(bytes(raw))
        if (
            continuation.request_id != request.request_id
            or continuation.transfer_id != request.transfer_id
        ):
            raise ValueError("KV transfer and decode continuation ids differ")
        else:
            pass
        resume = continuation.multimodal_resume
        if resume is not None and resume.get("schema") != self.resume_schema:
            raise ValueError(
                f"unsupported multimodal resume schema {resume.get('schema')!r}"
            )
        else:
            pass

        required_pages = len(request.source_page_indices)
        if required_pages <= 0:
            raise ValueError("KV transfer contains no pages")
        else:
            pass
        sequence_length = len(continuation.origin_input_ids)
        if sequence_length != required_pages:
            raise ValueError("PD requires one transferred page per prompt token")
        else:
            pass

        raw_bindings = request.metadata.get("replica_bindings")
        replica_bindings: dict[str, int] = {}
        if isinstance(raw_bindings, dict):
            replica_bindings = {
                str(stage_name): int(replica_index)
                for stage_name, replica_index in raw_bindings.items()
            }
        else:
            pass

        effective_timeout_seconds = (
            self.default_prealloc_timeout_seconds
            if timeout_seconds is None
            else float(timeout_seconds)
        )

        waiter: ReservationWaiter | None = None
        with self.lock:
            if self.closed:
                raise RuntimeError("decode KV receiver is closed")
            else:
                pass
            if not self.accepting_reservations:
                raise RuntimeError("decode KV receiver is not accepting reservations")
            else:
                pass
            if (
                request.transfer_id in self.reservations
                or request.transfer_id in self.waiter_transfer_ids
                or request.transfer_id in self.transfer_tombstones
            ):
                raise RuntimeError(f"duplicate KV transfer {request.transfer_id!r}")
            else:
                pass
            allocator_capacity = int(self.allocator.size)
            if required_pages > allocator_capacity:
                raise ValueError(
                    f"KV transfer requires {required_pages} pages, "
                    f"{DECODE_KV_OVERSIZE_ERROR_MARKER} {allocator_capacity}"
                )
            else:
                pass
            if (
                self.req_to_token_pool is not None
                and int(self.req_to_token_pool.size) < 1
            ):
                raise ValueError(
                    f"KV transfer cannot be served because "
                    f"{DECODE_REQUEST_POOL_EMPTY_ERROR_MARKER}"
                )
            else:
                pass

            if not self.waiters and self.can_allocate_locked(required_pages):
                return self.allocate_reservation_locked(
                    request,
                    continuation,
                    replica_bindings,
                    required_pages,
                )
            else:
                pass

            if effective_timeout_seconds <= 0:
                raise self.build_queue_full_error_locked(
                    request.request_id,
                    required_pages,
                    effective_timeout_seconds,
                )
            else:
                pass

            loop = asyncio.get_running_loop()
            future: asyncio.Future[KVPageDestination] = loop.create_future()
            waiter = ReservationWaiter(
                request=request,
                continuation=continuation,
                replica_bindings=replica_bindings,
                required_pages=required_pages,
                loop=loop,
                future=future,
            )
            self.waiters.append(waiter)
            self.waiter_transfer_ids.add(request.transfer_id)

        try:
            return await asyncio.wait_for(
                asyncio.shield(waiter.future),
                timeout=effective_timeout_seconds,
            )
        except TimeoutError as timeout_error:
            self.cleanup_interrupted_waiter(waiter)
            with self.lock:
                queue_full_error = self.build_queue_full_error_locked(
                    request.request_id,
                    required_pages,
                    effective_timeout_seconds,
                )
            raise queue_full_error from timeout_error
        except BaseException:
            self.cleanup_interrupted_waiter(waiter)
            raise

    def commit(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination,
    ) -> None:
        with self.lock:
            reservation = self.reservations.pop(request.transfer_id, None)
            if reservation is None:
                raise RuntimeError(
                    f"commit for unknown KV transfer {request.transfer_id!r}"
                )
            else:
                pass
            self.remember_finished_transfer(request.transfer_id)
            was_admin_dropped = request.transfer_id in self.admin_dropped_transfers
            self.admin_dropped_transfers.discard(request.transfer_id)
            if was_admin_dropped:
                self.allocator.free(reservation.allocation.slots)
                reservation.allocation.release_row_credit()
                self.try_satisfy_waiters_locked()
                raise AdminDroppedRequestError()
            else:
                pass
            if (
                self.closed
                or request.request_id != reservation.continuation.request_id
                or request.target_pool_id != self.pool_id
                or destination.pool_id != self.pool_id
                or reservation.allocation.page_indices != destination.page_indices
            ):
                self.allocator.free(reservation.allocation.slots)
                reservation.allocation.release_row_credit()
                self.try_satisfy_waiters_locked()
                raise RuntimeError("KV commit does not match a live reservation")
            else:
                pass
            self.admissions.put(reservation)
        if self.on_admission_committed is not None:
            self.on_admission_committed()
        else:
            pass

    def abort(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination | None,
        error: BaseException,
    ) -> None:
        # destination is required by the KVReceiver protocol; reservation state is keyed by transfer_id.
        with self.lock:
            released = self.release_reservation_locked(request.transfer_id)
            cancelled_waiter = False
            if not released and request.transfer_id in self.waiter_transfer_ids:
                for waiter in list(self.waiters):
                    if waiter.request.transfer_id == request.transfer_id:
                        self.remove_waiter_locked(waiter)
                        self.notify_waiter_error(waiter, error)
                        cancelled_waiter = True
                        break
                    else:
                        pass
            else:
                pass
            if released or cancelled_waiter:
                self.try_satisfy_waiters_locked()
            else:
                pass
        logger.warning(f"KV receive aborted for {request.request_id}: {error}")

    def has_reservations(self) -> bool:
        with self.lock:
            return bool(self.reservations)

    def has_waiters(self) -> bool:
        with self.lock:
            return bool(self.waiters)

    def active_waiter_request_ids(self) -> list[str]:
        with self.lock:
            return [waiter.request.request_id for waiter in self.waiters]

    def reject_waiters(self, error: BaseException) -> list[str]:
        with self.lock:
            pending_waiters = list(self.waiters)
            self.waiters.clear()
            self.waiter_transfer_ids.clear()
            rejected_request_ids = [
                waiter.request.request_id for waiter in pending_waiters
            ]
            for waiter in pending_waiters:
                self.notify_waiter_error(waiter, error)
            return rejected_request_ids

    def cancel_request_waiters(
        self,
        request_id: str,
        error: BaseException,
    ) -> bool:
        with self.lock:
            matched_waiters = [
                waiter
                for waiter in self.waiters
                if waiter.request.request_id == request_id
            ]
            if not matched_waiters:
                return False
            else:
                pass
            for waiter in matched_waiters:
                self.remove_waiter_locked(waiter)
                self.notify_waiter_error(waiter, error)
            self.try_satisfy_waiters_locked()
            return True

    def mark_reservations_admin_dropped(self) -> None:
        with self.lock:
            self.admin_dropped_transfers.update(self.reservations.keys())

    @contextmanager
    def suspend_reservations(self) -> Generator[None, None, None]:
        """Reject new reservations while a destructive scheduler operation runs."""

        with self.lock:
            was_accepting = self.accepting_reservations
            self.accepting_reservations = False
        try:
            yield
        finally:
            with self.lock:
                self.accepting_reservations = was_accepting and not self.closed
                if self.accepting_reservations:
                    self.try_satisfy_waiters_locked()
                else:
                    pass

    def close(self) -> None:
        # CommEngine must finish or abort an in-flight copy before its pages can
        # be freed. Closing gates new reservations and rejects queued waiters.
        close_error = RuntimeError("decode KV receiver is closed")
        with self.lock:
            self.accepting_reservations = False
            self.closed = True
            pending_waiters = list(self.waiters)
            self.waiters.clear()
            self.waiter_transfer_ids.clear()
            for waiter in pending_waiters:
                self.notify_waiter_error(waiter, close_error)
