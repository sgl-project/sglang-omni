"""Platform-independent orchestration of native desktop observations."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gateway.executor.browser import NativeObservationInvalidated
from gateway.executor.requests import TURN
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

if TYPE_CHECKING:
    from gateway.desktop.accessibility import Control
    from gateway.desktop.macos import DesktopPage, Target
    from gateway.executor.screen import ScreenSample


@dataclass
class NativeCapture:
    """A post-dispatch observation owned by one target and permission generation."""

    page: DesktopPage
    target: Target
    permission: int
    is_current: Callable[[], bool]
    started_at: float = 0
    controls: list[Control] | None = None
    focus: object | None = None
    action_generation: int | None = None
    session_generation: int | None = None
    published_at: float = 0
    accessibility_ready: bool = True
    last_outcome: str = "invalidated"

    def __post_init__(self):
        self.session_generation = self.page.screen_stream.generation

    async def capture(
        self, deadline: float, *, required: bool = False
    ) -> ScreenSample | None:
        requested = time.monotonic_ns()
        self.last_outcome = "invalidated"
        self.controls = None
        if (
            time.monotonic() >= deadline
            or not self.is_current()
            or self.session_generation != self.page.screen_stream.generation
        ):
            return None
        generation = self.page.action_generation
        if self.page.dispatching:
            return None
        try:
            # Note (Jiaxin Deng): on a Mac, uvloop's clock also counts the time asleep, so timeout_at() of a monotonic time is past.
            async with asyncio.timeout(deadline - time.monotonic()):
                self.page.check(self.target)
                focus = self.page.focus(self.target)
                not_before = 0
                rebuilt_page = self.page.rebuilt_page
                for attempt in range(2):
                    if rebuilt_page is not None:
                        text = await self.page.page_text(rebuilt_page)
                        not_before = time.monotonic()
                    tasks = [
                        asyncio.create_task(
                            self.page.capture_sample(
                                self.target, deadline, not_before=not_before
                            )
                        ),
                        asyncio.create_task(
                            self.page.capture_controls(self.target, deadline)
                        ),
                    ]
                    try:
                        image, controls = await asyncio.gather(*tasks)
                    finally:
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                    if rebuilt_page is not None:
                        await self.page.keep_text(controls, rebuilt_page, text)
                    self.page.check(self.target)
                    after_focus = self.page.focus(self.target)
                    if after_focus == focus or attempt == 1:
                        break
                    focus = after_focus
                    not_before = time.monotonic()
        except NativeObservationInvalidated:
            return None
        except (TimeoutError, PlaywrightTimeoutError):
            self.last_outcome = "capture_timeout"
            if required:
                raise
            return None
        except PlaywrightError:
            if required:
                raise
            return None
        if (
            not self.is_current()
            or generation != self.page.action_generation
            or self.session_generation != self.page.screen_stream.generation
        ):
            return None
        if time.monotonic() >= deadline:
            if required:
                raise TimeoutError("Native observation timed out")
            return None
        self.started_at = image.acquired_at
        self.published_at = time.monotonic()
        self.action_generation = generation
        self.controls = controls
        self.focus = focus
        self.last_outcome = "released"
        turn = TURN.get()
        if turn:
            asyncio.create_task(
                turn.emit(
                    {
                        "type": "observation_timing",
                        "requested_ns": requested,
                        "frame_acquired_ns": (
                            int(image.acquired_at * 1e9)
                            if image.timestamp_kind == "screen_frame"
                            else None
                        ),
                        "capture_started_ns": (
                            int(image.acquired_at * 1e9)
                            if image.timestamp_kind != "screen_frame"
                            else None
                        ),
                        "ready_ns": time.monotonic_ns(),
                        "reused": False,
                    }
                )
            )
        return image

    def reuse_outcome(self, target: Target, permission: int) -> str:
        try:
            self.page.check(self.target)
        except PlaywrightError:
            return "invalidated"
        valid = (
            self.accessibility_ready
            and self.controls is not None
            and self.is_current()
            and self.session_generation == self.page.screen_stream.generation
            and not self.page.dispatching
            and self.action_generation == self.page.action_generation
            and target == self.target
            and permission == self.permission
            and self.started_at >= self.page.last_dispatch
        )
        if not valid:
            return "invalidated"
        return (
            "reused" if 0 <= time.monotonic() - self.published_at <= 0.1 else "expired"
        )

    def reusable(self, target: Target, permission: int) -> bool:
        return self.reuse_outcome(target, permission) == "reused"
