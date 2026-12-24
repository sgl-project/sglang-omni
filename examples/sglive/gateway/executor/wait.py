"""Adaptive pacing for an explicit WAIT, using only screenshots."""

from __future__ import annotations

from asyncio import sleep, timeout
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass
from time import monotonic

from gateway.executor.screen import ScreenSample, looks_same, small_change

WAIT_TIMEOUT_S = 1.5
WAIT_FIRST_WAKE_S = 0.12
WAIT_POLL_S = 0.2
MAX_WAIT_COMPENSATION_S = 0.5
MAX_WAIT_PRESSURE = 4


def changed(before: ScreenSample, after: ScreenSample) -> bool:
    return before.data != after.data and (
        not looks_same(before, after) or bool(small_change(before, after))
    )


@dataclass
class WaitPace:
    surface: Hashable | None = None
    baseline: ScreenSample | None = None
    pressure: int = 0
    saved_wait_s: float = 0.0

    def decision(
        self, surface: Hashable, sample: ScreenSample, *, after_action: bool
    ) -> None:
        if surface != self.surface or (
            after_action
            and self.baseline is not None
            and (self.pressure or self.saved_wait_s)
            and changed(self.baseline, sample)
        ):
            self.pressure = 0
            self.saved_wait_s = 0.0
        self.surface, self.baseline = surface, sample

    async def wait(
        self, capture: Callable[[float], Awaitable[ScreenSample | None]]
    ) -> ScreenSample | None:
        baseline = self.baseline
        assert baseline is not None
        entered = monotonic()
        ordinary_deadline = entered + WAIT_TIMEOUT_S
        deadline = ordinary_deadline + min(self.saved_wait_s, MAX_WAIT_COMPENSATION_S)
        next_poll = (
            deadline
            if self.pressure >= MAX_WAIT_PRESSURE
            else entered + WAIT_FIRST_WAKE_S * 2**self.pressure
        )
        released = None
        while True:
            await sleep(max(0, min(next_poll, deadline) - monotonic()))
            remaining = deadline - monotonic()
            if remaining <= 0 or next_poll >= deadline:
                break
            try:
                async with timeout(remaining):
                    sample = await capture(deadline)
            except TimeoutError:
                break
            if sample is not None and changed(baseline, sample):
                now = monotonic()
                if now < deadline:
                    if now < ordinary_deadline:
                        self.pressure += 1
                    released = sample
                break
            next_poll = monotonic() + WAIT_POLL_S

        # Only time spent in WAIT repays the time saved by earlier visual releases.
        elapsed = monotonic() - entered
        self.saved_wait_s = max(0.0, self.saved_wait_s + WAIT_TIMEOUT_S - elapsed)
        return released
