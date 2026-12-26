"""Asks a page of Chromium a question that only the page itself can answer, to see whether it hangs."""

from __future__ import annotations

import asyncio
import bisect
import itertools
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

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

Point = tuple[float, float]
# A place in a thing, and one where the page should find something that is around the first place too.
Pair = tuple[Point, Point]
Find = Callable[[Point], AX.AXUIElementRef | None]


class CheckInput(Protocol):
    def __call__(self) -> None: ...


@dataclass
class ClickedPage:
    """What is known of the page in one browser."""

    pressed_at: float = -math.inf
    # Whether the model has looked since the last click.
    seen: bool = True
    # The thing that told last that the page answers, and which pair of it.
    telling: tuple[AX.AXUIElementRef, int] | None = None
    point: Point | None = None
    window: int = 0
    web_area: AX.AXUIElementRef | None = None


def covers(element: AX.AXUIElementRef, place: Point) -> bool:
    left, top, right, bottom = ax.bounds(element) or (0, 0, 0, 0)
    return left <= place[0] < right and top <= place[1] < bottom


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
    point: Point,
    telling: AX.AXUIElementRef | None,
    find: Find,
) -> Iterator[tuple[AX.AXUIElementRef, list[Pair]]]:
    """Things on a page with their pairs, none for one that cannot tell: first what told before, then from the point on."""
    children = ax.visible_children(page)
    # Most of a long page is out of sight, above or below what the user sees.
    near = bisect.bisect(
        children, point[1], key=lambda child: (ax.bounds(child) or (0, 0))[1]
    )
    order = [
        telling,
        find(point),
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
    point: Point,
    clicked: ClickedPage,
    check_input: CheckInput,
    *,
    web_area: AX.AXUIElementRef | None = None,
) -> bool | None:
    """Whether the page at a point answers in PAGE_ANSWER_S. None where nothing on it is known to tell. True outside a page."""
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

    async def pause(seconds: float) -> None:
        await asyncio.sleep(seconds)
        check_input()

    page = find(point)
    while page is not None and ax.attribute(page, "AXRole") != "AXWebArea":
        page = ax.attribute(page, "AXParent")
    if web_area is not None and page != web_area:
        page = web_area
    else:
        pass
    if page is None:
        return True
    else:
        pass
    clicked.web_area = page
    if not covers(page, point):
        bounds = ax.bounds(page)
        if bounds is not None and bounds[2] > bounds[0] and bounds[3] > bounds[1]:
            point = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
            find(point)
        else:
            pass
    else:
        pass
    known, known_pair = clicked.telling or (None, 0)
    if known is not None and not ax.contains(page, known):
        known = None
    started = time.monotonic()
    deadline = started + PAGE_ANSWER_S
    more = telling_things(page, point, known, find)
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
        return False if any(thing == known for thing, _ in things) else None
    # Note (Jiaxin Deng): late answers can still name a thing around another place that also covers the point, and the check
    # before the press would see a change that is none. They arrive within the time that the first one took.
    target = first.get(point)
    if target is None or not any(
        covers(outer, point) and not ax.contains(outer, target)
        for outer in outers - {page, target}
    ):
        return True
    else:
        pass
    answer_s = time.monotonic() - started
    settled_at = time.monotonic()
    while time.monotonic() - settled_at < answer_s < deadline - time.monotonic():
        find(inside)
        if find(point) != target:
            settled_at = time.monotonic()
        await pause(PAGE_ASK_S)
    return True
