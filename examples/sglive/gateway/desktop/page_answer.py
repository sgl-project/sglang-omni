"""Asks a page of Chromium a question that only the page itself can answer, to see whether it hangs."""

from __future__ import annotations

import asyncio
import bisect
import itertools
import math
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import ApplicationServices as AX
from gateway.desktop import accessibility as ax

# Measured in headless Chromium: an answer took 10-35 ms on most pages, and 0.3 s on one that is always busy.
PAGE_ANSWER_S = 0.5
PAGE_ASK_S = 0.005
PAGE_ASKS = 6
# A page that is silent for longer may only be covered, as by a clear layer. Chromium itself asks the user after 15 s.
PAGE_HANG_S = 10
# Of the display, from the edge of a control.
EDGE_PX = 3
MAX_THINGS = 3
MAX_THINGS_TRIED = 60
MAX_CHILDREN = 10
CHROME_ROOT_ROLES = ("AXWindow", "AXApplication", "AXSheet", "AXMenuBar")

Point = tuple[float, float]
# A place in a thing, and one where the page should find something that is around the first place too.
Pair = tuple[Point, Point]
Find = Callable[[Point], AX.AXUIElementRef | None]


@dataclass
class ClickedPage:
    """What is known of the page in one browser window."""

    pressed_at: float = -math.inf
    # Whether the model has looked since the last click.
    seen: bool = True
    # The thing that told last that the page answers, and which pair of it.
    telling: tuple[AX.AXUIElementRef, int] | None = None
    # The last point that landed inside a web page, as an anchor when focus is absent.
    last_point: Point | None = None


def covers(element: AX.AXUIElementRef, place: Point) -> bool:
    rect = ax.bounds(element)
    return rect is not None and point_in_rectangle(place, rect)


def center_in(element: AX.AXUIElementRef, page: AX.AXUIElementRef) -> Point | None:
    rect = ax.bounds(element)
    if rect is None:
        return None
    else:
        center = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        return center if covers(page, center) else None


def point_in_rectangle(place: Point, rect: ax.Rectangle) -> bool:
    return rect[0] <= place[0] < rect[2] and rect[1] <= place[1] < rect[3]


def focus_web_pages(
    element: AX.AXUIElementRef,
) -> tuple[list[AX.AXUIElementRef], bool]:
    """Return enclosing web areas and whether a non-root element reached browser chrome."""
    pages: list[AX.AXUIElementRef] = []
    reached_chrome_root = False
    current: AX.AXUIElementRef | None = element
    for _ in range(ax.MAX_VISITS):
        if current is None:
            break
        else:
            role = ax.attribute(current, "AXRole")
        if role == "AXWebArea":
            pages.append(current)
        elif role in CHROME_ROOT_ROLES:
            if current == element:
                return [], False
            else:
                reached_chrome_root = True
        else:
            pass
        current = ax.attribute(current, "AXParent")
    return pages, reached_chrome_root


def web_area_in_window(
    window: AX.AXUIElementRef, known: AX.AXUIElementRef | None
) -> AX.AXUIElementRef | None:
    """Find an AXWebArea inside a Chromium window, preferring one that contains known."""
    queue: deque[AX.AXUIElementRef] = deque([window])
    first_page: AX.AXUIElementRef | None = None
    for _ in range(ax.MAX_VISITS):
        if not queue:
            break
        else:
            element = queue.popleft()
        if ax.attribute(element, "AXRole") == "AXWebArea":
            if known is None or ax.contains(element, known):
                return element
            elif first_page is None:
                first_page = element
            else:
                pass
        else:
            children = ax.visible_children(element)
            if children:
                queue.extend(children[: ax.MAX_VISITS - len(queue)])
            else:
                pass
    return first_page


def pairs_beside(
    thing: AX.AXUIElementRef, page: AX.AXUIElementRef, find: Find
) -> list[Pair]:
    left, top, right, bottom = ax.bounds(thing) or (0, 0, 0, 0)
    if min(right - left, bottom - top) <= 2 * EDGE_PX:
        return []
    x, y = start = left + EDGE_PX, (top + bottom) / 2
    # Note (Jiaxin Deng): not only the start, as Chromium drops the answer for the text in a toggle or a menu item.
    insides = [place for place in (start, (right - EDGE_PX, y)) if covers(page, place)]
    above, below = (x, top - EDGE_PX), (x, bottom + EDGE_PX)
    for beside in (above, below, (left - EDGE_PX, y), (right + EDGE_PX, y)):
        around = find(beside) if covers(page, beside) else None
        if around and around != thing and covers(around, start):
            return [(inside, beside) for inside in insides]
    return []


def telling_things(
    page: AX.AXUIElementRef,
    point: Point | None,
    telling: AX.AXUIElementRef | None,
    find: Find,
    *,
    focus: AX.AXUIElementRef | None = None,
) -> Iterator[tuple[AX.AXUIElementRef, list[Pair]]]:
    """Things on a page with their pairs, none for one that cannot tell: first what told before, then from the point on."""
    children = ax.visible_children(page)
    # Most of a long page is out of sight, above or below what the user sees.
    if point is not None:
        near = bisect.bisect(
            children, point[1], key=lambda child: (ax.bounds(child) or (0, 0))[1]
        )
    else:
        near = 0
    order = [
        telling,
        focus,
        find(point) if point is not None else None,
        *children[max(0, near - MAX_CHILDREN) : near + MAX_CHILDREN],
        *children[-MAX_CHILDREN:],
    ]
    waiting = order[::-1]
    tried = {None, page}
    without_room = []
    while waiting and len(tried) < MAX_THINGS_TRIED:
        thing = waiting.pop()
        if thing in tried:
            continue
        tried.add(thing)
        pairs = pairs_beside(thing, page, find)
        inner = ax.visible_children(thing)[:MAX_CHILDREN]
        if pairs:
            # Later, as around an open dialog Chromium drops the answer.
            waiting[:0] = inner
        elif inner:
            waiting += inner
        else:
            left, top, right, bottom = ax.bounds(thing) or (0, 0, 0, 0)
            middle = (left + right) / 2, (top + bottom) / 2
            if right - left > 4 * EDGE_PX and covers(page, middle):
                # Where buttons fill the page, the text in one is still something else than the button.
                text = [(middle, (left + EDGE_PX, middle[1]))]
                if thing == telling:
                    pairs = text
                else:
                    without_room.append((thing, text))
        yield thing, pairs
    yield from without_room


async def page_answers(
    pid: int,
    point: Point | None,
    clicked: ClickedPage,
    check_input: Callable[[], None],
    *,
    fallback_point: Point | None = None,
    focus: AX.AXUIElementRef | None = None,
    focus_pages: Sequence[AX.AXUIElementRef] | None = None,
    window_bounds: ax.Rectangle | None = None,
    for_keyboard: bool = False,
) -> bool | None:
    """Whether the page at a point or focus answers in PAGE_ANSWER_S. None where nothing on it is known to tell. True outside a page."""
    first: dict[Point, AX.AXUIElementRef] = {}
    answered = False

    # Note (Jiaxin Deng): Chromium answers for a page that hangs, from what it knew before. In headless Chromium its
    # answer for one place changed only after the page itself had answered.
    def find(place: Point) -> AX.AXUIElementRef | None:
        nonlocal answered
        element = ax.hit(*place)
        if not element or AX.AXUIElementGetPid(element, None)[1] != pid:
            return None
        answered = answered or first.setdefault(place, element) != element
        return element

    def web_area_at(place: Point) -> AX.AXUIElementRef | None:
        candidate = find(place)
        if candidate is None:
            return None
        else:
            pages = list(ax.web_pages(candidate))
            if not pages:
                return None
            else:
                return next(
                    (
                        area
                        for area in pages
                        if known is not None and ax.contains(area, known)
                    ),
                    pages[0],
                )

    async def pause(seconds: float) -> None:
        await asyncio.sleep(seconds)
        check_input()

    known, known_pair = clicked.telling or (None, 0)
    page: AX.AXUIElementRef | None = None
    anchor: Point | None = None
    focus_in_page: AX.AXUIElementRef | None = None
    if for_keyboard:
        if focus_pages is not None:
            pages = list(focus_pages)
        elif focus is not None:
            pages, is_chrome = focus_web_pages(focus)
            if not pages and is_chrome:
                return True
            else:
                pass
        else:
            pages = []
        if pages:
            page = next(
                (
                    candidate
                    for candidate in pages
                    if known is not None and ax.contains(candidate, known)
                ),
                pages[0],
            )
            focus_in_page = focus
        else:
            focused_window = ax.attribute(
                AX.AXUIElementCreateApplication(pid), "AXFocusedWindow"
            )
            if known is not None:
                telling_page = next(ax.web_pages(known), None)
                if telling_page is not None:
                    if focused_window is not None:
                        in_foreground = ax.contains(focused_window, telling_page)
                    elif window_bounds is not None:
                        telling_bounds = ax.bounds(telling_page)
                        in_foreground = (
                            telling_bounds is not None
                            and telling_bounds[0] < window_bounds[2]
                            and window_bounds[0] < telling_bounds[2]
                            and telling_bounds[1] < window_bounds[3]
                            and window_bounds[1] < telling_bounds[3]
                        )
                    else:
                        in_foreground = True
                    if in_foreground:
                        page = telling_page
                    else:
                        pass
                else:
                    pass
            else:
                pass
            if page is None and focused_window is not None:
                page = web_area_in_window(focused_window, known)
            else:
                pass
            if (
                page is None
                and clicked.last_point is not None
                and (
                    window_bounds is None
                    or point_in_rectangle(clicked.last_point, window_bounds)
                )
            ):
                page = web_area_at(clicked.last_point)
            else:
                pass
        if page is None:
            # Fail closed when keyboard focus is missing or unreadable and no web area could be resolved.
            return False if known is not None else None
        else:
            last_point = (
                clicked.last_point
                if clicked.last_point is not None and covers(page, clicked.last_point)
                else None
            )
            focus_center = (
                center_in(focus_in_page, page) if focus_in_page is not None else None
            )
            anchor = focus_center or last_point or center_in(page, page)
            if last_point is None and anchor is not None:
                clicked.last_point = anchor
            else:
                pass
    elif point is not None:
        page = web_area_at(point)
        if page is None and fallback_point is not None:
            point = fallback_point
            page = web_area_at(point)
        else:
            pass
        if page is None:
            return True
        else:
            clicked.last_point = point
            anchor = point
    else:
        return True
    if known is not None and not ax.contains(page, known):
        known = clicked.telling = None
    else:
        pass
    started = time.monotonic()
    deadline = started + PAGE_ANSWER_S
    more = telling_things(page, anchor, known, find, focus=focus_in_page)
    things: list[tuple[AX.AXUIElementRef, list[Pair]]] = []
    outers: set[AX.AXUIElementRef] = set()
    is_done = False
    # Note (Jiaxin Deng): several things in turn, as one that moves is not where Chromium says, so it tells nothing.
    for turn in itertools.count():
        while len(things) <= min(turn, MAX_THINGS - 1) and time.monotonic() < deadline:
            thing, pairs = next(more, (None, []))
            if thing is None:
                break
            if pairs:
                things.append((thing, pairs))
            await pause(0)
        if not things:
            break
        thing, pairs = things[turn % len(things)]
        number = turn // len(things) + (known_pair if thing == known else 0)
        number %= len(pairs)
        inside, beside = pairs[number]
        was_outer = False
        for _ in range(PAGE_ASKS * (turn + 1)):
            now = find(inside)
            is_outer = now is not None and covers(now, beside)
            if is_outer:
                outers.add(now)
            elif was_outer:
                # Only this way round can it be had again. What a new layer over the page changes, it changes once.
                clicked.telling = known, _ = thing, number
            was_outer = is_outer
            is_done = (answered and known is not None) or time.monotonic() >= deadline
            if is_done:
                break
            if not is_outer:
                # Only the last question counts on a page that is slow, so it has to be the one that brings a change.
                find(beside)
            await pause(PAGE_ASK_S)
        if is_done:
            break
    if not answered:
        if any(thing == known for thing, _ in things):
            return False
        else:
            clicked.telling = None
            return None
    else:
        pass
    # Note (Jiaxin Deng): late answers can still name a thing around another place that also covers the point, and the check
    # before the press would see a change that is none. They arrive within the time that the first one took.
    if for_keyboard or point is None or point not in first:
        return True
    else:
        target = first[point]
    if not any(
        covers(outer, point) and not ax.contains(outer, target)
        for outer in outers - {page, target}
    ):
        return True
    answer_s = time.monotonic() - started
    settled_at = time.monotonic()
    while time.monotonic() - settled_at < answer_s < deadline - time.monotonic():
        find(inside)
        if find(point) != target:
            settled_at = time.monotonic()
        await pause(PAGE_ASK_S)
    return True
