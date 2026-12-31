# SPDX-License-Identifier: Apache-2.0
"""Priority plus earliest-deadline-first work queues and coroutine preemption."""

from __future__ import annotations

import asyncio
import heapq
from dataclasses import dataclass

from sglang_omni.agent.event import Priority
from sglang_omni.agent.modes import Mode


@dataclass(frozen=True, kw_only=True)
class ScheduledWork:
    work_id: str
    session_id: str
    mode: Mode
    priority: Priority
    deadline_monotonic_ns: int
    epoch: int


@dataclass(frozen=True, kw_only=True)
class TrackedTask:
    task_id: str
    session_id: str
    task: asyncio.Task[None]
    mode: Mode
    epoch: int
    priority: Priority


class ModeArbiter:
    """Per-session fair priority/EDF queues plus epoch-aware task preemption."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.heaps: dict[str, list[tuple[int, int, str]]] = {}
        self.work_by_id: dict[str, ScheduledWork] = {}
        self.tasks: dict[str, TrackedTask] = {}

    async def enqueue(self, work: ScheduledWork) -> None:
        async with self.lock:
            self.work_by_id[work.work_id] = work
            heap = self.heaps.setdefault(work.session_id, [])
            heapq.heappush(
                heap, (int(work.priority), work.deadline_monotonic_ns, work.work_id)
            )

    async def next_work(
        self, session_id: str, current_epoch: int | None = None
    ) -> ScheduledWork | None:
        """Pop the highest-priority earliest-deadline work, dropping stale epochs."""

        async with self.lock:
            heap = self.heaps.get(session_id, [])
            while heap:
                _, _, work_id = heapq.heappop(heap)
                work = self.work_by_id.pop(work_id, None)
                if work is None:
                    continue
                elif current_epoch is not None and work.epoch != current_epoch:
                    continue
                else:
                    return work
            return None

    async def clear_session_work(self, session_id: str) -> None:
        async with self.lock:
            heap = self.heaps.get(session_id, [])
            while heap:
                _, _, work_id = heapq.heappop(heap)
                self.work_by_id.pop(work_id, None)

    def queue_depth(self, session_id: str) -> int:
        return len(self.heaps.get(session_id, []))

    def register_task(
        self,
        session_id: str,
        task_id: str,
        task: asyncio.Task[None],
        mode: Mode,
        epoch: int,
        priority: Priority = Priority.P1,
    ) -> None:
        self.tasks[task_id] = TrackedTask(
            task_id=task_id,
            session_id=session_id,
            task=task,
            mode=mode,
            epoch=epoch,
            priority=priority,
        )

    def unregister_task(self, task_id: str) -> None:
        self.tasks.pop(task_id, None)

    async def cancel_tasks(
        self,
        session_id: str | None = None,
        task_id: str | None = None,
        older_than_epoch: int | None = None,
        include_modes: set[Mode] | None = None,
    ) -> list[str]:
        """Cancel matching running tasks and wait for their cancellation to finish."""

        async with self.lock:
            selected: list[TrackedTask] = []
            for tracked in list(self.tasks.values()):
                matches = (
                    (session_id is None or tracked.session_id == session_id)
                    and (task_id is None or tracked.task_id == task_id)
                    and (older_than_epoch is None or tracked.epoch < older_than_epoch)
                    and (include_modes is None or tracked.mode in include_modes)
                )
                if matches:
                    self.tasks.pop(tracked.task_id, None)
                    selected.append(tracked)
                else:
                    pass

        for tracked in selected:
            if not tracked.task.done():
                tracked.task.cancel()
            else:
                pass
        if selected:
            await asyncio.gather(
                *(tracked.task for tracked in selected), return_exceptions=True
            )
        else:
            pass
        return [tracked.task_id for tracked in selected]

    def active_task_count(self, session_id: str) -> int:
        return sum(
            1
            for tracked in self.tasks.values()
            if tracked.session_id == session_id and not tracked.task.done()
        )
