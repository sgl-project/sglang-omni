"""Serialize actions on one native process and reserve the whole desktop for HID."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class ActionScheduler:
    def __init__(self) -> None:
        self.changed = asyncio.Condition()
        self.waiting: deque[tuple[object, int | None]] = deque()
        self.active: set[int | None] = set()

    @asynccontextmanager
    async def acquire(self, pid: int | None) -> AsyncIterator[None]:
        """A foreground request has no PID. Do not overtake an earlier conflicting request."""
        ticket = (object(), pid)

        def available() -> bool:
            if (
                None in self.active
                or pid in self.active
                or (pid is None and self.active)
            ):
                return False
            for earlier, process in self.waiting:
                if earlier is ticket[0]:
                    return True
                if process is None or pid is None or process == pid:
                    return False
            return False

        async with self.changed:
            self.waiting.append(ticket)
            try:
                await self.changed.wait_for(available)
                self.active.add(pid)
            finally:
                self.waiting.remove(ticket)
                self.changed.notify_all()
        try:
            yield
        finally:
            async with self.changed:
                self.active.remove(pid)
                self.changed.notify_all()
