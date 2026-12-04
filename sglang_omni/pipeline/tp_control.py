# SPDX-License-Identifier: Apache-2.0
"""Internal TP control helpers.

These helpers sit above the per-rank SGLang worker layer and below the
pipeline stage abstraction. They mirror stage-control messages and, for
non-SGLang schedulers (e.g. SimpleScheduler-based image encoders),
replicate work payloads from the leader to follower ranks so that NCCL
collectives in TP-parallel forward passes do not deadlock.
"""

from __future__ import annotations

import asyncio
import logging
import queue as queue_mod
import threading
import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.queues import Queue

from sglang_omni.proto.messages import (
    AbortMessage,
    AdminMessage,
    AdminResultMessage,
    FreezeGCMessage,
    ProfilerStartMessage,
    ProfilerStopMessage,
    ShutdownMessage,
)
from sglang_omni.proto.request import StagePayload

logger = logging.getLogger(__name__)

_WORK_POLL_SECONDS = 0.1

TPControlMessage = (
    ShutdownMessage
    | FreezeGCMessage
    | ProfilerStartMessage
    | ProfilerStopMessage
    | AdminMessage
)


@dataclass
class TPWorkMessage:
    """Payload replicated from the TP leader to follower schedulers."""

    request_id: str
    data: StagePayload


TPWorkQueueMessage = TPControlMessage | TPWorkMessage


class TPLeaderFanout:
    """Broadcast leader-owned stage events to TP followers."""

    def __init__(
        self,
        stage_name: str,
        *,
        follower_work_queues: list[Queue[TPWorkQueueMessage]],
        follower_abort_queues: list[Queue[AbortMessage]],
        follower_admin_result_queues: list[Queue[AdminResultMessage]] | None = None,
    ) -> None:
        self.stage_name = stage_name
        self.follower_work_queues = list(follower_work_queues)
        self.follower_abort_queues = list(follower_abort_queues)
        self.follower_admin_result_queues = list(follower_admin_result_queues or [])

    async def fanout_control(
        self,
        msg: TPControlMessage,
    ) -> None:
        for q in self.follower_work_queues:
            q.put_nowait(msg)

    def fanout_work(self, payload: StagePayload) -> None:
        msg = TPWorkMessage(request_id=getattr(payload, "request_id", ""), data=payload)
        for q in self.follower_work_queues:
            q.put_nowait(msg)

    async def fanout_abort(self, msg: AbortMessage) -> None:
        for q in self.follower_abort_queues:
            q.put_nowait(msg)

    def ensure_admin_drainers(self) -> None:
        if hasattr(self, "admin_drain_lock"):
            return
        else:
            pass
        self.admin_drain_lock = threading.Lock()
        self.admin_drain_stop = threading.Event()
        self.admin_waiters: list[dict[str, queue_mod.Queue[object]]] = [
            {} for _ in self.follower_admin_result_queues
        ]
        self.admin_recent: list[dict[str, object]] = [
            {} for _ in self.follower_admin_result_queues
        ]
        self.admin_recent_order: list[deque[str]] = [
            deque() for _ in self.follower_admin_result_queues
        ]
        self.admin_drainer_threads: list[threading.Thread] = []
        for idx, result_queue in enumerate(self.follower_admin_result_queues):
            thread = threading.Thread(
                target=self.drain_follower_admin_queue,
                args=(idx, result_queue),
                name=f"tp-admin-drain-{self.stage_name}-r{idx + 1}",
                daemon=True,
            )
            thread.start()
            self.admin_drainer_threads.append(thread)

    def drain_follower_admin_queue(self, idx: int, result_queue: mp.Queue) -> None:
        while not self.admin_drain_stop.is_set():
            try:
                msg = result_queue.get(timeout=0.05)
            except queue_mod.Empty:
                continue
            except (EOFError, OSError, ValueError):
                break
            if not isinstance(msg, AdminResultMessage):
                err = ValueError(
                    f"Unexpected TP follower admin result: {type(msg).__name__}"
                )
                with self.admin_drain_lock:
                    waiters = list(self.admin_waiters[idx].values())
                    self.admin_waiters[idx].clear()
                for waiter in waiters:
                    try:
                        waiter.put_nowait(err)
                    except queue_mod.Full:
                        pass
                continue
            else:
                pass
            op_id = msg.result.op_id
            with self.admin_drain_lock:
                waiter = self.admin_waiters[idx].pop(op_id, None)
                if waiter is None:
                    self.admin_recent[idx][op_id] = msg
                    self.admin_recent_order[idx].append(op_id)
                    while len(self.admin_recent_order[idx]) > 64:
                        evicted = self.admin_recent_order[idx].popleft()
                        self.admin_recent[idx].pop(evicted, None)
                else:
                    pass
            if waiter is not None:
                try:
                    waiter.put_nowait(msg)
                except queue_mod.Full:
                    pass
            else:
                pass

    def wait_for_follower_result(
        self,
        idx: int,
        result_queue: mp.Queue,
        op_id: str,
        deadline: float,
    ) -> AdminResultMessage:
        # Drain any immediately visible queued items first for zero-timeout semantics.
        while True:
            try:
                immediate = result_queue.get_nowait()
            except queue_mod.Empty:
                break
            if not isinstance(immediate, AdminResultMessage):
                raise ValueError(
                    f"Unexpected TP follower admin result: {type(immediate).__name__}"
                )
            elif immediate.result.op_id == op_id:
                return immediate
            else:
                logger.warning(
                    "Ignoring stale TP follower admin result: %s != %s",
                    immediate.result.op_id,
                    op_id,
                )

        waiter: queue_mod.Queue[object] = queue_mod.Queue(maxsize=1)
        with self.admin_drain_lock:
            cached = self.admin_recent[idx].pop(op_id, None)
            if cached is None:
                self.admin_waiters[idx][op_id] = waiter
            else:
                pass
        if cached is not None:
            if isinstance(cached, BaseException):
                raise cached
            else:
                assert isinstance(cached, AdminResultMessage)
                return cached
        else:
            pass

        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                try:
                    item = waiter.get_nowait()
                except queue_mod.Empty:
                    raise
            else:
                item = waiter.get(timeout=remaining)
            if isinstance(item, BaseException):
                raise item
            else:
                assert isinstance(item, AdminResultMessage)
                return item
        finally:
            with self.admin_drain_lock:
                self.admin_waiters[idx].pop(op_id, None)

    async def collect_admin_results(
        self, op_id: str, *, timeout_s: float = 60.0
    ) -> list[AdminResultMessage]:
        if not self.follower_admin_result_queues:
            return []
        else:
            pass
        self.ensure_admin_drainers()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(
                None, self.wait_for_follower_result, idx, q, op_id, deadline
            )
            for idx, q in enumerate(self.follower_admin_result_queues)
        ]
        return list(await asyncio.gather(*tasks))

    async def collect_admin_results_with_errors(
        self, op_id: str, *, timeout_s: float = 60.0
    ) -> list[AdminResultMessage | BaseException]:
        if not self.follower_admin_result_queues:
            return []
        else:
            pass
        self.ensure_admin_drainers()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(
                None, self.wait_for_follower_result, idx, q, op_id, deadline
            )
            for idx, q in enumerate(self.follower_admin_result_queues)
        ]
        return list(await asyncio.gather(*tasks, return_exceptions=True))

    def close(self) -> None:
        stop_event = getattr(self, "admin_drain_stop", None)
        if stop_event is not None:
            stop_event.set()
        else:
            pass
        self.follower_work_queues.clear()
        self.follower_abort_queues.clear()
        self.follower_admin_result_queues.clear()


class TPFollowerControlPlane:
    """Follower-side control plane backed by multiprocessing queues."""

    def __init__(
        self,
        *,
        stage_name: str,
        recv_endpoint: str = "",
        work_queue: Queue[TPWorkQueueMessage],
        abort_queue: Queue[AbortMessage],
        admin_result_queue: Queue[AdminResultMessage] | None = None,
    ) -> None:
        self.stage_name = stage_name
        self.recv_endpoint = recv_endpoint
        self.work_queue = work_queue
        self.abort_queue = abort_queue
        self.admin_result_queue = admin_result_queue
        self.closed = False

    async def start(self) -> None:
        logger.info("TP follower control plane started for stage %s", self.stage_name)

    async def recv(
        self,
    ) -> (
        AdminMessage
        | ShutdownMessage
        | FreezeGCMessage
        | ProfilerStartMessage
        | ProfilerStopMessage
        | TPWorkMessage
    ):
        msg = await self.recv_from_queue(self.work_queue)
        if isinstance(
            msg,
            (
                AdminMessage,
                ShutdownMessage,
                FreezeGCMessage,
                ProfilerStartMessage,
                ProfilerStopMessage,
                TPWorkMessage,
            ),
        ):
            return msg
        else:
            pass
        raise ValueError(f"Unexpected TP follower work message: {type(msg)}")

    async def recv_abort(self) -> AbortMessage:
        msg = await self.recv_from_queue(self.abort_queue)
        if isinstance(msg, AbortMessage):
            return msg
        else:
            pass
        raise ValueError(f"Unexpected TP follower abort message: {type(msg)}")

    async def send_admin_result(self, msg: AdminResultMessage) -> None:
        if self.admin_result_queue is None:
            raise RuntimeError(
                f"TP follower stage {self.stage_name} has no admin result queue"
            )
        else:
            pass
        self.admin_result_queue.put_nowait(msg)

    async def recv_from_queue(
        self, q: Queue[TPWorkQueueMessage] | Queue[AbortMessage]
    ) -> TPWorkQueueMessage | AbortMessage:
        loop = asyncio.get_running_loop()
        while True:
            if self.closed:
                raise RuntimeError(
                    f"TP follower control plane closed for stage {self.stage_name}"
                )
            else:
                pass
            try:
                return await loop.run_in_executor(
                    None,
                    lambda: q.get(timeout=_WORK_POLL_SECONDS),
                )
            except queue_mod.Empty:
                continue

    def close(self) -> None:
        self.closed = True
