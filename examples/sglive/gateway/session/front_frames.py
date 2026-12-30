"""Decides which screen frames the realtime voice gets when it is sent one after a change instead of on a timer."""

from __future__ import annotations

import io
from collections import deque
from statistics import median

from gateway.executor.screen import CHANGED_LEVELS, ScreenSample
from PIL import Image, ImageChops

CELL_PIXELS = 40
# The mean of a cell in which about 12 of its 1600 pixels changed.
CHANGED_CELL_MEAN = 2
# A caret, a spinner or a clock changes the same cells again and again, for longer than a message takes to fade in.
BUSY_WINDOW_S = 6.0
BUSY_CHANGES = 3
BUSY_SPAN_S = 1.5
# A cell that rests for this long is no longer busy; a clock changes once a second.
BUSY_REST_S = 1.5
# A message next to a caret differs from the last frame by more than the caret does.
BUSY_STRENGTH_RATIO = 2
# A caret, a spinner or a clock moves fewer cells at once than this; a video moves more and never lets the screen rest.
SMALL_AREA_CELLS = 12
QUIET_S = 0.4
MAX_WAIT_S = 1.0
MIN_GAP_S = 1.0
# A screen that never rests, such as a video, gets no more frames than the timer sends.
RESTLESS_GAP_S = 4.0
# A frame can leave the context of the voice, so a still screen is sent again after a while.
REFRESH_S = 30.0
CLOSE_UP_MARGIN_PIXELS = 20
# MiniCPM-o scales every image to about this many pixels, so a larger region would lose detail again.
CLOSE_UP_MAX_PIXELS = 448 * 448


def changed_cells(before: ScreenSample, after: ScreenSample) -> dict[int, int] | None:
    """How strongly each cell that differs has changed, or None if the size of the screen changed."""
    if before.same_image(after):
        return {}
    else:
        first, second = before.comparison_image, after.comparison_image
    if first.size != second.size:
        return None
    else:
        red, green, blue = ImageChops.difference(first, second).split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        marked = strongest.point(lambda level: 255 if level >= CHANGED_LEVELS else 0)
        return {
            cell: mean
            for cell, mean in enumerate(marked.reduce(CELL_PIXELS).tobytes())
            if mean >= CHANGED_CELL_MEAN
        }


def close_up(screenshot: bytes, cells: set[int]) -> bytes | None:
    """The region around these cells, or None if there is none or it is too large to show more than the whole frame."""
    if not cells:
        return None
    else:
        image = Image.open(io.BytesIO(screenshot))
    cells_across = -(-image.width // CELL_PIXELS)
    columns = [cell % cells_across for cell in cells]
    rows = [cell // cells_across for cell in cells]
    left = max(0, min(columns) * CELL_PIXELS - CLOSE_UP_MARGIN_PIXELS)
    top = max(0, min(rows) * CELL_PIXELS - CLOSE_UP_MARGIN_PIXELS)
    right = min(image.width, (max(columns) + 1) * CELL_PIXELS + CLOSE_UP_MARGIN_PIXELS)
    bottom = min(image.height, (max(rows) + 1) * CELL_PIXELS + CLOSE_UP_MARGIN_PIXELS)
    if (right - left) * (bottom - top) > CLOSE_UP_MAX_PIXELS:
        return None
    else:
        encoded = io.BytesIO()
        image.crop((left, top, right, bottom)).save(encoded, "JPEG", quality=85)
        return encoded.getvalue()


class ChangeGate:
    """Lets a frame through once the screen differs from the last one sent and has come to rest."""

    def __init__(self) -> None:
        self.sent: ScreenSample | None = None
        self.sent_at = 0.0
        self.previous: ScreenSample | None = None
        self.movements: deque[tuple[float, dict[int, int]]] = deque()
        self.changed_at: float | None = None
        self.moved_at = 0.0
        self.pending: set[int] = set()

    def busy_cells(self, now: float) -> dict[int, float]:
        """The usual strength of the changes in each cell that keeps changing."""
        while self.movements and now - self.movements[0][0] > BUSY_WINDOW_S:
            self.movements.popleft()
        changes: dict[int, list[tuple[float, int]]] = {}
        for moved_at, cells in self.movements:
            for cell, strength in cells.items():
                changes.setdefault(cell, []).append((moved_at, strength))
        return {
            cell: median(strength for _, strength in moves)
            for cell, moves in changes.items()
            if len(moves) >= BUSY_CHANGES
            and moves[-1][0] - moves[0][0] >= BUSY_SPAN_S
            and now - moves[-1][0] <= BUSY_REST_S
        }

    def frames_to_send(self, screenshot: bytes, now: float) -> list[bytes]:
        """The images the voice should get now: none, or this frame and a close-up of a small change. The time is that of the audio, so a paused microphone stops it."""
        sample = ScreenSample(screenshot)
        if self.sent is None or self.previous is None:
            moved = changed = None
        else:
            moved = changed_cells(self.previous, sample)
            changed = changed_cells(self.sent, sample)
        self.previous = sample
        if moved is None or changed is None or now - self.sent_at >= REFRESH_S:
            is_due = True
            self.pending = set()
        else:
            is_due = self.has_settled(moved, changed, now)
        if is_due:
            self.sent, self.sent_at, self.changed_at = sample, now, None
            detail = close_up(screenshot, self.pending)
            return [screenshot] if detail is None else [screenshot, detail]
        else:
            return []

    def has_settled(
        self, moved: dict[int, int], changed: dict[int, int], now: float
    ) -> bool:
        if moved:
            self.movements.append((now, moved))
        else:
            pass
        busy = self.busy_cells(now)
        if moved.keys() - busy.keys() or len(moved) > SMALL_AREA_CELLS:
            self.moved_at = now
        else:
            pass
        self.pending = {
            cell
            for cell, strength in changed.items()
            if strength > BUSY_STRENGTH_RATIO * busy.get(cell, 0)
        }
        if not self.pending:
            self.changed_at = None
            return False
        elif self.changed_at is None:
            self.changed_at = now
        else:
            pass
        if self.pending - busy.keys() and now - self.moved_at >= QUIET_S:
            return now - self.sent_at >= MIN_GAP_S
        else:
            return (
                now - self.changed_at >= MAX_WAIT_S
                and now - self.sent_at >= RESTLESS_GAP_S
            )
