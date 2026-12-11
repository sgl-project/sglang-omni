from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import TYPE_CHECKING

from sglang_omni.proto.session import Cohort
from sglang_omni.serve.realtime.types import MS_PER_SECOND

if TYPE_CHECKING:
    from sglang_omni.serve.realtime.runtime import SessionRuntime
else:
    pass

logger = logging.getLogger(__name__)
NS_PER_SECOND = 1_000_000_000
# Note (Junnan Li): Headroom for the step-cost spread where the group count decides.
STEP_COST_MARGIN = 1.25
# Note (Junnan Li): Wider than STEP_COST_MARGIN, so a step cost near a count's limit
# does not move sessions between boundaries back and forth.
GROWTH_MARGIN = 1.5
# Note (Junnan Li): Units that arrive together leave together; the gap between them
# is the event loop's turn, far below a period.
ARRIVALS_QUIET_S = 0.002


class TickClock:
    """Boundary k is at epoch + k * period, so the grid does not drift."""

    def __init__(self, unit_ms: int, *, groups: int = 1) -> None:
        self.unit_ms = unit_ms
        self.max_groups = groups
        self.groups = groups
        self.opening_waiters: dict[SessionRuntime, asyncio.Future[Cohort]] = {}
        self.last_opening_s: float | None = None
        self.step_ms: float | None = None
        self.epoch_s = time.monotonic()
        self.releases = 0
        self.waiters: dict[SessionRuntime, asyncio.Future[Cohort]] = {}
        self.ticker: asyncio.Task[None] | None = None
        self.first_arrival_s: float | None = None
        self.last_arrival_s = 0.0
        self.last_release_s = -math.inf

    @property
    def period_s(self) -> float:
        return self.unit_ms / MS_PER_SECOND / self.groups

    def observe_step_ms(self, step_ms: float) -> None:
        self.step_ms = step_ms

    def session_count_changed(self) -> None:
        step_ms = self.step_ms
        if step_ms is None:
            return
        else:
            pass
        groups = self.groups
        while groups > 1 and step_ms * STEP_COST_MARGIN * groups > self.unit_ms:
            groups -= 1
        while (
            groups < self.max_groups
            and step_ms * GROWTH_MARGIN * (groups + 1) < self.unit_ms
        ):
            groups += 1
        if groups != self.groups:
            logger.info(
                f"Unit grid: {groups} phase groups for a step cost of {step_ms:.1f} ms"
            )
            self.groups = groups
        else:
            pass

    async def wait(self, waiter: SessionRuntime, is_opening: bool = False) -> Cohort:
        waiters = self.opening_waiters if is_opening else self.waiters
        if not is_opening:
            self.last_arrival_s = time.monotonic()
            if self.first_arrival_s is None:
                self.first_arrival_s = self.last_arrival_s
            else:
                pass
        else:
            pass
        future: asyncio.Future[Cohort] = asyncio.get_running_loop().create_future()
        waiters[waiter] = future
        if self.ticker is None or self.ticker.done():
            self.ticker = asyncio.create_task(self.tick())
        else:
            pass
        try:
            return await future
        finally:
            if waiters.get(waiter) is future:
                waiters.pop(waiter)
            else:
                pass

    async def wait_for_release(self) -> float:
        """Arrivals move the release, so the sleep is cut short."""
        boundary_index = (
            math.floor((time.monotonic() - self.epoch_s) / self.period_s) + 1
        )
        grid_s = self.epoch_s + boundary_index * self.period_s
        while True:
            now_s = time.monotonic()
            # Note (Junnan Li): Units leave once they stop arriving, within a period of
            # the oldest and a period after the last release; first units alone keep
            # the grid.
            if self.first_arrival_s is None:
                release_s = grid_s
            else:
                release_s = max(
                    min(
                        self.last_arrival_s + ARRIVALS_QUIET_S,
                        self.first_arrival_s + self.period_s,
                    ),
                    self.last_release_s + self.period_s,
                )
            if release_s <= now_s:
                return release_s
            else:
                await asyncio.sleep(min(release_s - now_s, ARRIVALS_QUIET_S))

    async def tick(self) -> None:
        while self.waiters or self.opening_waiters:
            tick_s = await self.wait_for_release()
            self.last_release_s = tick_s
            self.first_arrival_s = None
            released, self.waiters = self.waiters, {}
            self.releases += 1
            # Note (Junnan Li): A first unit leaves without the slot, so the slot's
            # size counts only the units that carry it.
            slot = Cohort(
                index=self.releases,
                size=len(released),
                due_ns=round((tick_s + self.period_s) * NS_PER_SECOND),
            )
            # Note (Junnan Li): First units leave together once a unit, so their
            # prompts prefill in one batch; half a period of slack keeps a boundary a
            # unit after the last one from being missed by rounding.
            if (
                self.last_opening_s is not None
                and tick_s - self.last_opening_s
                < self.unit_ms / MS_PER_SECOND - self.period_s / 2
            ):
                pass
            else:
                if self.opening_waiters:
                    self.last_opening_s = tick_s
                else:
                    pass
                released.update(self.opening_waiters)
                self.opening_waiters = {}
            for future in released.values():
                if not future.done():
                    future.set_result(slot)
                else:
                    pass


__all__ = ["TickClock"]
