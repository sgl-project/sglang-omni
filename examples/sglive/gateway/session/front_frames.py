"""Decides which screen frames the realtime voice gets when it is sent one after a change instead of on a timer."""

from __future__ import annotations

from collections import Counter, deque

from gateway.executor.screen import CHANGED_LEVELS, ScreenSample
from PIL import ImageChops

CELL_PIXELS = 40
# The mean of a cell in which about 12 of its 1600 pixels changed.
CHANGED_CELL_MEAN = 2
# A caret, a spinner or a clock changes the same cells again and again.
BUSY_WINDOW_S = 6.0
BUSY_CHANGES = 3
QUIET_S = 0.4
MAX_WAIT_S = 1.0
MIN_GAP_S = 1.0
# A screen that never rests, such as a video, gets no more frames than the timer sends.
RESTLESS_GAP_S = 4.0
# A frame can leave the context of the voice, so a still screen is sent again after a while.
REFRESH_S = 30.0


def changed_cells(before: ScreenSample, after: ScreenSample) -> frozenset[int] | None:
    """The numbers of the cells that differ, or None if the size of the screen changed."""
    if before.same_image(after):
        return frozenset()
    else:
        first, second = before.comparison_image, after.comparison_image
    if first.size != second.size:
        return None
    else:
        red, green, blue = ImageChops.difference(first, second).split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        marked = strongest.point(lambda level: 255 if level >= CHANGED_LEVELS else 0)
        return frozenset(
            cell
            for cell, mean in enumerate(marked.reduce(CELL_PIXELS).tobytes())
            if mean >= CHANGED_CELL_MEAN
        )


class ChangeGate:
    """Lets a frame through once the screen differs from the last one sent and has come to rest."""

    def __init__(self) -> None:
        self.sent: ScreenSample | None = None
        self.sent_at = 0.0
        self.previous: ScreenSample | None = None
        self.movements: deque[tuple[float, frozenset[int]]] = deque()
        self.changed_at: float | None = None
        self.moved_at = 0.0

    def busy_cells(self, now: float) -> set[int]:
        while self.movements and now - self.movements[0][0] > BUSY_WINDOW_S:
            self.movements.popleft()
        changes = Counter(cell for _, cells in self.movements for cell in cells)
        return {cell for cell, count in changes.items() if count >= BUSY_CHANGES}

    def should_send(self, screenshot: bytes, now: float) -> bool:
        """Whether the voice should get this frame, which then counts as sent."""
        sample = ScreenSample(screenshot)
        if self.sent is None or self.previous is None:
            moved = changed = None
        else:
            moved = changed_cells(self.previous, sample)
            changed = changed_cells(self.sent, sample)
        self.previous = sample
        if moved is None or changed is None or now - self.sent_at >= REFRESH_S:
            is_due = True
        else:
            is_due = self.has_settled(moved, changed, now)
        if is_due:
            self.sent, self.sent_at, self.changed_at = sample, now, None
        else:
            pass
        return is_due

    def has_settled(
        self, moved: frozenset[int], changed: frozenset[int], now: float
    ) -> bool:
        if moved:
            self.movements.append((now, moved))
        else:
            pass
        busy = self.busy_cells(now)
        if moved - busy:
            self.moved_at = now
        else:
            pass
        if not changed - busy:
            self.changed_at = None
            return False
        elif self.changed_at is None:
            self.changed_at = now
        else:
            pass
        if now - self.moved_at >= QUIET_S:
            return now - self.sent_at >= MIN_GAP_S
        else:
            return (
                now - self.changed_at >= MAX_WAIT_S
                and now - self.sent_at >= RESTLESS_GAP_S
            )
