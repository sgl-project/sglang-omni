"""The windows in a desktop screenshot, in words for the executor. A picture does not show which window belongs to which
application, nor what is under another window."""

from __future__ import annotations

from collections.abc import Iterable

Rectangle = tuple[float, float, float, float]

MAX_WINDOWS = 8
MAX_HIDDEN_APPS = 12
# Applications also keep windows of a few points that nobody sees.
MIN_SIDE = 40
SAMPLES = 10


def inside(
    x: float, y: float, width: float, height: float, display: Rectangle
) -> Rectangle | None:
    """The part of a window on the display, or None if there is too little of it to see."""
    left, top = max(x, display[0]), max(y, display[1])
    right, bottom = min(x + width, display[2]), min(y + height, display[3])
    if min(right - left, bottom - top) < MIN_SIDE:
        return None
    return left, top, right, bottom


def mostly_covered(bounds: Rectangle, above: list[Rectangle]) -> bool:
    left, top, right, bottom = bounds
    steps = [(i + 0.5) / SAMPLES for i in range(SAMPLES)]
    covered = sum(
        any(a[0] <= x < a[2] and a[1] <= y < a[3] for a in above)
        for x in (left + step * (right - left) for step in steps)
        for y in (top + step * (bottom - top) for step in steps)
    )
    return covered > SAMPLES * SAMPLES / 2


def describe_windows(
    windows: Iterable[dict],
    front: int,
    display: Rectangle,
    size: tuple[int, int],
    apps: dict[int, str],
) -> str:
    """The windows on the display from front to back, and the apps without one; empty for a single window.

    windows are those of every display, front to back. apps are the applications with a Dock icon. size is the range of
    the model's coordinates. Only names of applications are given, because a title can be private.
    """
    shown, with_window = [], set()
    for window in windows:
        pid = window["kCGWindowOwnerPID"]
        is_front = window["kCGWindowNumber"] == front
        if is_front or (
            pid in apps
            and window["kCGWindowLayer"] == 0
            and window.get("kCGWindowAlpha", 1) > 0
        ):
            rect = window["kCGWindowBounds"]
            x, y, width, height = (rect[k] for k in ("X", "Y", "Width", "Height"))
            if min(width, height) >= MIN_SIDE:
                with_window.add(pid)
            name = apps.get(pid) or window.get("kCGWindowOwnerName")
            if name and (bounds := inside(x, y, width, height, display)):
                shown.append((name, bounds, is_front))
    if len(shown) < 2:
        return ""
    left, top, right, bottom = display
    x_scale, y_scale = size[0] / (right - left), size[1] / (bottom - top)
    lines = []
    for index, (name, bounds, is_front) in enumerate(shown[:MAX_WINDOWS]):
        x1, y1, x2, y2 = bounds
        place = (
            f"{round((x1 - left) * x_scale)} {round((y1 - top) * y_scale)} "
            f"{round((x2 - left) * x_scale)} {round((y2 - top) * y_scale)}"
        )
        if is_front:
            note = " (active)"
        elif mostly_covered(bounds, [above for _, above, _ in shown[:index]]):
            note = " (mostly covered)"
        else:
            note = ""
        lines.append(f"{name}: {place}{note}")
    text = "\nWindows from front to back, as X1 Y1 X2 Y2:\n" + "\n".join(lines)
    hidden = dict.fromkeys(name for pid, name in apps.items() if pid not in with_window)
    if hidden:
        text += "\nOpen, but no window on screen: " + ", ".join(
            list(hidden)[:MAX_HIDDEN_APPS]
        )
    return text
