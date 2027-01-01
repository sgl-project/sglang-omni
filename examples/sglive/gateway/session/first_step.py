"""The first step of a request, planned while the router or the full-duplex model still decides what the words mean."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from gateway.config import settings
from gateway.executor.options import CLIENT, DESKTOP, STYLE
from gateway.executor.speculation import Speculation
from gateway.session.tts import CJK_CHARACTER
from playwright.async_api import Error as PlaywrightError

PLANS_AHEAD = settings.speculate and STYLE != "tick" and not CLIENT


class FirstStep:
    """Looks at the screen and plans, but does nothing until it is adopted: the executor tells of each action before it does it, and that waits."""

    def __init__(
        self,
        gateway,
        words: str,
        task: str,
        polished: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        """polished gives the task to run in place of this one, once its words are ready."""
        self.gateway, self.task = gateway, task
        # Read first: if the front window cannot be read, no run has been started that nothing would end.
        self.place = self.place_now()
        self.adopted = asyncio.Event()
        self.executor = gateway.make_executor(True, self.emit)
        self.executor.chinese = bool(CJK_CHARACTER.search(words))
        self.executor.speculation = Speculation(gateway.speculation)
        gateway.speculation["started"] += 1
        self.run = asyncio.create_task(self.plan(polished))
        self.run.add_done_callback(self.on_end)

    async def plan(self, polished: Callable[[], Awaitable[str]] | None) -> object:
        return await self.executor.run(await polished() if polished else self.task)

    def place_now(self) -> object:
        page = self.gateway.tabs.page
        return page.foreground() if DESKTOP else page

    async def emit(self, event: dict) -> None:
        # The screenshot of a run that is dropped later has been sent all the same.
        if event["type"] != "screen_upload":
            await self.adopted.wait()
        else:
            pass
        await self.gateway.on_executor_event(event)

    def fits(self, task: str) -> bool:
        """Whether it is the first step of this task. One that failed before it was adopted is planned again."""
        try:
            is_in_front = self.place_now() == self.place
        except PlaywrightError:
            # The front window cannot be read just now.
            is_in_front = False
        return is_in_front and task == self.task and not self.run.done()

    def adopt(self) -> asyncio.Task:
        self.executor.speculation.decide("adopted")
        self.adopted.set()
        return self.run

    def drop(self) -> None:
        """Ends it, unless it was adopted: then it is the task, which ends by itself."""
        if not self.adopted.is_set():
            self.end()
        else:
            pass

    def end(self) -> None:
        """Ends it, also when it was adopted. It counts as discarded only if it was not."""
        self.executor.speculation.decide("discarded")
        if not self.run.done():
            self.executor.stopped.set()
            self.run.cancel()
        else:
            pass

    def on_end(self, run: asyncio.Task) -> None:
        self.executor.speculation.task_done(run)
        if not run.cancelled():
            # A run that failed before it was adopted is nobody's error.
            run.exception()
        else:
            pass
