"""What the desktop status bar shows: a short state and the request in the capsule, a main caption with what the user should read, and a line with the current step."""

from __future__ import annotations

import asyncio
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import BinaryIO, Literal, Protocol

from gateway.bar.colors import COLORS

LINE_CHARACTERS = 120
# Why a task ended: the box shows it on several lines, and what to do comes last.
NOTICE_CHARACTERS = 300
# What the user is saying scrolls from this many lines on.
PREVIEW_LINES = 6
# The same for the request in the box under the capsule.
REQUEST_LINES = 6
# How long the capsule says that the last words were no request.
SKIPPED_SECONDS = 5
# Note (Jiaxin Deng): the readers of the screen cut a name at these lengths, even inside a word.
NAME_LIMITS = (40, 60, 100)
MAX_TEXT_CHARACTERS = 10_000
# Events the gateway may have waiting for the bar, and how long the bar gets to leave by itself.
QUEUED_LINES = 256
EXIT_SECONDS = 2.0
POINTER_ACK_SECONDS = 1.5
READY = "Ready"
VOICE_TITLE = "LIVE VOICE"
# The look both windows draw, in points: a card for the voice above a capsule for the agent.
WIDTH, CARD_HEIGHT, GAP, BAR_HEIGHT = 560, 54, 8, 48
# The screen shows through the boxes and the capsule.
BOX_HEIGHT, GLASS_OPACITY = 256, 0.8
# Of the accent, behind selected text.
SELECTION_OPACITY = 0.22
# A box is as high as its text, up to this height and this part of the screen, and then scrolls.
BOX_MOST_HEIGHT, BOX_SCREEN_SHARE = 640, 0.6
# A reply comes whole and is typed out at this pace.
TYPED_CHARACTERS_PER_SECOND = 100
BOX_MIN_HEIGHT = 120
# As wide and with the letters of the live text of Voxt, and the lines as far apart as in its long answers (Voxt/internal/overlay/layout).
BOX_WIDTH, BOX_MIN_WIDTH = 508, 330
PADDING, TEXT_SIZE, TITLE_SIZE, LINE_HEIGHT = 16, 14, 12, 24
# The text the user types gets this much room, first in width and then in lines, and then it scrolls.
INPUT_WIDTH, INPUT_LINES = 540, 8
# Under the title, over the hint at the lower end, and at the right of the text for the cross.
TITLE_GAP, HINT_GAP, CROSS_ROOM = 8, 4, 48
# The line beside the pointer is at most this wide.
STEP_WIDTH, STEP_HEIGHT = 320, 32
POINTER_GAP, SCREEN_MARGIN = 18, 8
# A caption beside the pointer leaves this room for the line with the step, also while there is none.
CAPTION_GAP = POINTER_GAP + STEP_HEIGHT + GAP
# How far from the place of its last action the pointer still counts as the one of the agent.
AGENT_REACH = 5
BOX_EDGE, BOX_CORNER = 6, 12
PILL_WIDTH, PILL_HEIGHT, CIRCLE = 112, 34, 28
WAVE_BAR_WIDTH, WAVE_BAR_GAP = 2.4, 2.2
WAVE_WEIGHTS = (0.55, 1.0, 0.82, 0.5)


Rectangle = tuple[float, float, float, float]
# A progress line starts with the name of its thing, so "甲：已提交" takes the place of "甲：检查中".
ROW_NAME = re.compile(r"(.{1,40}?)(?:：|: )")
# The two parts of an answer about the progress, in Chinese and in English.
PROGRESS_PARTS = (("已汇报：", "当前尝试："), ("Reported: ", "Current attempt: "))
FAILURE_ANSWERS = (
    "The model gave no usable step. Say it again, or choose another model.",
    "The model stopped without completing the task.",
    "The action limit was reached before the task was completed.",
)


class Phase(Enum):
    """Task and voice states for the desktop panel."""

    IDLE = "READY"
    HEARING = "HEARING"
    WORKING = "WORKING"
    CONFIRMING = "CONFIRM"
    FAILED = "ERROR"
    DICTATING = "DICTATION"
    STOPPED = "STOPPED"
    PAUSED = "PAUSED"


PHASE_COLORS = {
    Phase.IDLE: COLORS.accent,
    Phase.HEARING: COLORS.accent,
    Phase.WORKING: COLORS.accent,
    Phase.CONFIRMING: COLORS.warning,
    Phase.FAILED: COLORS.danger,
    Phase.DICTATING: COLORS.dictation,
    Phase.STOPPED: COLORS.secondary,
    Phase.PAUSED: COLORS.secondary,
}


@dataclass(kw_only=True, frozen=True)
class BarView:
    voice: str
    status: str
    phase: Phase
    # The state in a few fixed words, for the capsule.
    brief: str = ""
    # What the capsule says in place of that until this time, when the last words were no request.
    skipped: str = ""
    skipped_until: float = 0.0
    # What the user is saying, for as long as they say it.
    preview: str = ""
    confirming: bool = False
    confirmation_action: str = ""
    assistant_text: str = ""
    assistant_kind: Literal["progress", "question", "mic_check"] | None = None
    question_id: int | None = None
    assistant_revision: int = 0
    # What went wrong. It is no reply of the assistant.
    notice: str = ""
    box_task: str = ""
    # The last request that SGLive took, for the box under the capsule.
    request: str = ""
    # Grows when a new task takes the box over from an earlier one.
    box_id: int = 0
    rows: tuple[str, ...] = ()
    # The task of what the box shows has ended.
    is_box_over: bool = False
    interactive: bool = True
    connected: bool = False
    mic_active: bool = False
    mic_pending: bool = False
    mic_message: str = ""
    pointer_lock_id: int | None = None
    pointer_ack_id: int | None = None
    cursor_point: tuple[float, float] | None = None
    pointer_press_count: int = 0
    chinese: bool = False
    # Whether the button pauses the task that runs and does not end it, as inside Voxt.
    can_pause: bool = False
    is_paused: bool = False
    # The shortcut that stops a task, if it is not Esc.
    stop_keys: str = "Esc"
    # What the line beside the pointer says, and whether that is the pointer of the agent and not yet the one of the user.
    step: str = ""
    has_acted: bool = False
    # Whether the pointer is a pen on its way and not at the place of a click.
    is_drawing: bool = False
    # The pointer that the box is beside. Without one it is over the capsule.
    reply_point: tuple[float, float] | None = None
    annotations_json: str = ""
    annotate_revision: int = 0
    annotate_deadline: float | None = None


@dataclass(kw_only=True, frozen=True)
class BoxContent:
    title: str
    text: str
    # Where the reply or the failure begins in the text, or its end without one.
    reply_start: int
    needs: str


def brief_at(view: BarView, now_seconds: float) -> str:
    """What the capsule says at this time."""
    return view.skipped if now_seconds < view.skipped_until else view.brief


def box_content(view: BarView) -> BoxContent | None:
    """What the box over the capsule says. A confirmation has the place to itself, and beside the pointer it is another window."""
    parts = "\n".join(view.rows), view.assistant_text, view.notice
    if view.confirming or view.reply_point is not None or not any(parts):
        return None
    else:
        text = "\n\n".join(filter(None, parts))
        latest = view.notice or view.assistant_text
    return BoxContent(
        title=view.box_task,
        text=text,
        reply_start=len(text) - len(latest),
        needs=reply_hint(view) if view.question_id is not None else "",
    )


def reply_view(view: BarView) -> BarView | None:
    """The view of the box beside the pointer."""
    if view.reply_point is None or not view.connected:
        return None
    else:
        return replace(view, reply_point=None)


def held_view(
    view: BarView, is_bar_held: bool, caption_point: tuple[float, float] | None
) -> BarView:
    """The view with its caption in the window that the user drags. The point is that of a dragged caption beside the pointer."""
    if is_bar_held and view.reply_point is not None:
        return replace(view, reply_point=None)
    elif caption_point is not None and view.reply_point is None:
        return replace(view, reply_point=caption_point)
    else:
        return view


def is_at_caption(
    pointer: tuple[float, float],
    frame: Rectangle,
    agent: tuple[float, float] | None,
) -> bool:
    """Whether the user is at the caption. The agent takes the same pointer along when it clicks on what is under it."""
    return is_inside(pointer, frame) and (
        agent is None or math.dist(pointer, agent) > AGENT_REACH
    )


def news_in(answer: str, rows: tuple[str, ...]) -> str:
    """An answer about the progress without the lines that are on the screen already."""
    reported, attempt = answer, ""
    for start, middle in PROGRESS_PARTS:
        if answer.startswith(start) and middle in answer:
            reported, _, attempt = answer.removeprefix(start).rpartition(middle)
        else:
            pass
    for row in sorted(rows, key=len, reverse=True):
        reported = reported.replace(row.rstrip("。；.;"), "")
    return answer if re.search(r"\w", reported) else attempt


def overlap_area(first: Rectangle, second: Rectangle) -> float:
    width = min(first[0] + first[2], second[0] + second[2]) - max(first[0], second[0])
    height = min(first[1] + first[3], second[1] + second[3]) - max(first[1], second[1])
    return max(0, width) * max(0, height)


def inside_screen(
    origin: tuple[float, float], size: tuple[float, float], screen: Rectangle
) -> tuple[float, float]:
    x, y = (
        max(start, min(wanted, start + room - length))
        for wanted, length, start, room in zip(origin, size, screen[:2], screen[2:])
    )
    return x, y


def clear_of(
    box: Rectangle, screen: Rectangle, capsule: Rectangle
) -> tuple[float, float]:
    """The nearest place beside the capsule for a box that would cover it. The box stays where it is without such a place."""
    x, y, width, height = box
    left, start, capsule_width, capsule_height = capsule
    if not overlap_area(box, capsule):
        return x, y
    else:
        places = (
            (x, start - GAP - height),
            (x, start + capsule_height + GAP),
            (left - GAP - width, y),
            (left + capsule_width + GAP, y),
        )
    return min(
        (at for at in places if inside_screen(at, (width, height), screen) == at),
        key=lambda at: math.dist(at, (x, y)),
        default=(x, y),
    )


def clear_height(screen: Rectangle, capsule: Rectangle) -> float:
    """How high a box can be on the higher of the two parts of the screen over and under the capsule."""
    under = capsule[1] - screen[1]
    over = screen[1] + screen[3] - capsule[1] - capsule[3]
    return min(screen[3], max(under, over)) - 2 * SCREEN_MARGIN


def room_to_grow(
    box: Rectangle,
    screen: Rectangle,
    bar: Rectangle,
    bar_before: Rectangle,
    is_y_down: bool = False,
) -> Rectangle:
    """The part of the screen that a box can grow in. One over the bar stays over it when either gets higher, because only the request of the user is under the bar. The user can still move the bar away from it."""
    left, start, width, height = screen
    end, bar_end = start + height, bar[1] + bar[3]
    bar_end_before = bar_before[1] + bar_before[3]
    is_moved = bar[0] != bar_before[0] or (
        bar[1] != bar_before[1] and bar_end != bar_end_before
    )
    is_beside = box[0] >= bar[0] + bar[2] or box[0] + box[2] <= bar[0]
    if is_y_down:
        is_over = box[1] + box[3] <= bar_before[1]
        over = left, start, width, bar[1] - GAP - start
    else:
        is_over = box[1] >= bar_end_before
        over = left, bar_end + GAP, width, end - bar_end - GAP
    has_room = over[3] >= 2 * PADDING + LINE_HEIGHT
    return over if is_over and has_room and not is_beside and not is_moved else screen


def caption_area(
    point: tuple[float, float],
    screen: Rectangle,
    bar: Rectangle,
    is_y_down: bool = False,
) -> Rectangle | None:
    """The part of the screen for the caption of a point lower than the bar. It stays lower than the bar and the input box, and a long text scrolls. Without room for a few lines there it is over the bar from the start, so that it does not change sides under the reader."""
    left, start, width, height = screen
    before = left, start, width, bar[1] - start
    bar_end = bar[1] + bar[3]
    after = left, bar_end, width, start + height - bar_end
    under, over = (after, before) if is_y_down else (before, after)
    middle = bar[1] + bar[3] / 2
    is_lower = point[1] > middle if is_y_down else point[1] < middle
    least = 2 * (PADDING + SCREEN_MARGIN) + 3 * LINE_HEIGHT
    sides = (under, over) if is_lower else ()
    return next((side for side in sides if side[3] >= least), None)


def grown_box(
    placed: Rectangle,
    size: tuple[float, float],
    point: tuple[float, float],
    screen: Rectangle,
) -> tuple[float, float]:
    """Where a box that is open beside a point starts when its text gets longer: it grows away from the point and then moves, but never changes sides under the reader."""
    x, start, _, height = placed
    is_before = start + height / 2 < point[1]
    wanted = start + height - size[1] if is_before else start
    return inside_screen((x, wanted), size, screen)


def beside_pointer(
    point: tuple[float, float],
    size: tuple[float, float],
    screen: Rectangle,
    capsule: Rectangle | None,
    others: tuple[Rectangle, ...] = (),
    is_y_down: bool = False,
    gap: float = POINTER_GAP,
) -> tuple[float, float]:
    """Where a box starts: under the pointer, or on another side near an edge. It is never over the capsule, and only without room over the pointer or the other boxes."""
    x, y = point
    left, start, width, height = screen
    before = y - size[1] - gap
    after = y + gap
    ranked = []
    for rank, (wanted_x, wanted_y) in enumerate(
        (wanted_x, wanted_y)
        for wanted_y in ((after, before) if is_y_down else (before, after))
        for wanted_x in (x + POINTER_GAP, x - size[0] - POINTER_GAP)
    ):
        last_x = left + width - SCREEN_MARGIN - size[0]
        last_y = start + height - SCREEN_MARGIN - size[1]
        origin = (
            max(left + SCREEN_MARGIN, min(wanted_x, last_x)),
            max(start + SCREEN_MARGIN, min(wanted_y, last_y)),
        )
        box = *origin, *size
        score = (
            overlap_area(box, capsule) if capsule is not None else 0,
            overlap_area(box, (x - 5, y - 5, 10, 10)),
            sum(overlap_area(box, other) for other in others),
            math.dist(origin, (wanted_x, wanted_y)),
            rank,
        )
        ranked.append((score, origin))
    (covered, *_), origin = min(ranked)
    if covered:
        under = capsule[1] - start
        over_start = capsule[1] + capsule[3]
        over = start + height - over_start
        part = (left, start, width, under)
        part = part if under > over else (left, over_start, width, over)
        return beside_pointer(point, size, part, None, others, is_y_down, gap)
    else:
        return origin


def box_edges(
    point: tuple[float, float], size: tuple[float, float], far: int, scale: float = 1
) -> tuple[int, int] | None:
    """The sides of the box at this point of it, each as -1 or 1 for the way it faces. far is the side away from the capsule, whose own side stays where it is, or 0 for a box with four free sides."""
    x, y = point
    if not (0 <= x <= size[0] and 0 <= y <= size[1]):
        return None
    else:
        far = far or (1 if y > size[1] / 2 else -1)
    from_side = min(x, size[0] - x)
    from_far = size[1] - y if far > 0 else y
    is_corner = max(from_side, from_far) < BOX_CORNER * scale
    across = is_corner or from_side < BOX_EDGE * scale
    along = is_corner or from_far < BOX_EDGE * scale
    if across or along:
        side = 1 if x > size[0] / 2 else -1
        return side if across else 0, far if along else 0
    else:
        return None


@dataclass(kw_only=True, frozen=True)
class BoxDrag:
    """Edges of a box in the hand of the user: over a capsule with its middle at center, or free without one. Frames start at their lowest x and y, whichever way y goes."""

    # Note (Jiaxin Deng): the size chosen before, as the frame of a short text is lower than that.
    size: tuple[float, float]
    frame: tuple[float, float, float, float]
    edges: tuple[int, int]
    pointer: tuple[float, float]
    center: float | None
    screen: tuple[float, float, float, float]
    minimum_width: float

    def size_at(self, pointer: tuple[float, float]) -> tuple[float, float]:
        if pointer == self.pointer:
            return self.size
        else:
            width, height = self.size
        left, start, shown_width, shown_height = self.frame
        screen_left, screen_start, screen_width, screen_height = self.screen
        side, far = self.edges
        if side:
            limits = screen_left, screen_left + screen_width
            own, opposite = limits[::side][::-1]
            edge = left + shown_width if side > 0 else left
            step = pointer[0] - self.pointer[0]
            if self.center is None:
                moved = max(limits[0], min(edge + step, limits[1]))
                width = shown_width + side * (moved - edge)
            elif abs(edge - own) < 1:
                # Note (Jiaxin Deng): already at the edge of the screen, so only the other side can move.
                width = shown_width + side * step
            else:
                edge = max(limits[0], min(edge + step, limits[1]))
                width = min(2 * side * (edge - self.center), side * (edge - opposite))
            width = max(self.minimum_width, min(width, screen_width))
        else:
            pass
        if far:
            edge = start + shown_height if far > 0 else start
            moved = edge + pointer[1] - self.pointer[1]
            moved = max(screen_start, min(moved, screen_start + screen_height))
            wanted = max(BOX_MIN_HEIGHT, shown_height + far * (moved - edge))
            # Note (Jiaxin Deng): a short text leaves the box lower than the user allows, which is no wish for less.
            height = wanted if wanted < shown_height else max(height, wanted)
        else:
            pass
        return width, height

    def origin_at(
        self,
        pointer: tuple[float, float],
        size: tuple[float, float],
        is_y_down: bool = False,
    ) -> tuple[float, float]:
        """Where a free box of this size starts. Sides that are not in the hand stay, and without an edge in the hand the whole box moves."""
        left, start, width, height = self.frame
        side, far = self.edges
        if self.edges == (0, 0):
            left += pointer[0] - self.pointer[0]
            start += pointer[1] - self.pointer[1]
        else:
            left += width - size[0] if side < 0 else 0
            keeps_start = far > 0 or (not far and is_y_down)
            start += 0 if keeps_start else height - size[1]
        return left, start


def box_height_limit(chosen: float, screen_height: float) -> float:
    """How high a box gets for a long text: what the user chose, or without a choice (infinity) a share of the screen."""
    if math.isfinite(chosen):
        return chosen
    else:
        return min(BOX_MOST_HEIGHT, BOX_SCREEN_SHARE * screen_height)


def height_for_next_reply(chosen: float, before: float, screen_height: float) -> float:
    """A box that was made lower stays so for its text only. One that was made higher keeps its height."""
    return before if chosen <= box_height_limit(before, screen_height) else chosen


class ReplyTyping:
    """Types a reply out at a steady pace. A question shows at once, and so does an error, which is not in the typed text."""

    def __init__(self) -> None:
        self.text = ""
        self.characters = 0.0
        self.at_seconds = 0.0

    @property
    def is_typing(self) -> bool:
        return self.characters < len(self.text)

    def shown(self, view: BarView, now_seconds: float) -> BarView:
        text = view.assistant_text
        if text != self.text:
            # An answer before the reply, or more of the same reply, leaves the text that is there.
            kept = len(os.path.commonprefix((text, self.text)))
            self.characters = min(self.characters, kept)
            self.text, self.at_seconds = text, now_seconds
        else:
            pass
        elapsed = now_seconds - self.at_seconds
        self.at_seconds = now_seconds
        self.characters += elapsed * TYPED_CHARACTERS_PER_SECOND
        if view.question_id is not None:
            self.characters = len(text)
        else:
            self.characters = min(len(text), max(1, self.characters))
        # A line starts with its first letter.
        return replace(view, assistant_text=text[: int(self.characters)].rstrip("\n"))


class ReplyTimer:
    """Tells when a finished reply has been on the screen long enough. Without --reply-seconds it stays until the next one."""

    def __init__(self, arguments: list[str]) -> None:
        name = "--reply-seconds"
        self.seconds = (
            float(arguments[arguments.index(name) + 1]) if name in arguments else None
        )
        self.revision = -1
        self.since_seconds = 0.0

    def is_over(
        self, view: BarView, now_seconds: float, is_reading: Callable[[], bool]
    ) -> bool:
        """The time starts again after the user was at the reply or had something to answer."""
        if self.seconds is None:
            return False
        elif (
            view.assistant_revision != self.revision
            or not view.is_box_over
            or view.confirming
            or view.question_id is not None
            or is_reading()
        ):
            self.revision, self.since_seconds = view.assistant_revision, now_seconds
            return False
        else:
            return now_seconds - self.since_seconds >= self.seconds


def is_inside(point: tuple[float, float], frame: Rectangle) -> bool:
    return 0 <= point[0] - frame[0] < frame[2] and 0 <= point[1] - frame[1] < frame[3]


def reply_hint(view: BarView) -> str:
    if view.mic_active:
        return (
            "直接说出答案，或点击输入条回复"
            if view.chinese
            else "Say your answer, or click the bar to type it"
        )
    else:
        return "点击输入条回复" if view.chinese else "Click the bar to reply"


@dataclass(kw_only=True, frozen=True)
class CursorMotion:
    start_point: tuple[float, float]
    target_point: tuple[float, float]
    started_at_seconds: float

    @property
    def duration_seconds(self) -> float:
        distance_points = math.dist(self.start_point, self.target_point)
        return min(0.22, max(0.07, distance_points / 4500)) if distance_points else 0.0

    def sample(self, now_seconds: float) -> tuple[tuple[float, float], bool]:
        duration = self.duration_seconds
        if not duration or now_seconds >= self.started_at_seconds + duration:
            return self.target_point, True
        progress = max(0, (now_seconds - self.started_at_seconds) / duration)
        eased = progress * progress * (3 - 2 * progress)
        return (
            self.start_point[0] + (self.target_point[0] - self.start_point[0]) * eased,
            self.start_point[1] + (self.target_point[1] - self.start_point[1]) * eased,
        ), False


def wave_heights(phase: Phase, seconds: float) -> list[float]:
    """Heights of the four bars of the wave, from 4 to 16 points: at rest when idle, quick while hearing."""
    if phase in (Phase.IDLE, Phase.STOPPED, Phase.PAUSED):
        speed, swing = 0.0, 0.35
    elif phase is Phase.HEARING:
        speed, swing = 10.0, 1.0
    else:
        speed, swing = 3.2, 0.6
    return [
        4 + 12 * weight * swing * abs(math.cos(seconds * speed + index * 1.1))
        for index, weight in enumerate(WAVE_WEIGHTS)
    ]


def cut_short(text: str, limit: int) -> str:
    """The text in at most this many characters, with an ellipsis after its last whole word."""
    start = text[: limit - 1]
    boundary = start.rfind(" ")
    # Chinese has no spaces, so a text of it ends anywhere, as does a long address.
    if boundary > limit // 2 and max(start[boundary:]) < "\u2e80":
        start = start[:boundary]
    else:
        pass
    return start.rstrip(" ，、；：,;:·") + "…"


def one_line(text: str, limit: int = LINE_CHARACTERS) -> str:
    # Half of a character pair, which a recognizer can return, is nothing a window can draw.
    drawable = text.encode("utf-8", "ignore").decode()
    line = " ".join(drawable.split())
    return line if len(line) <= limit else cut_short(line, limit)


def describe(action: dict[str, object], chinese: bool = False) -> str:
    kind = action["action"]
    target = action.get("target") or action.get("element") or ""
    if "target" in action and len(target) in NAME_LIMITS:
        target = cut_short(target, len(target))
    else:
        pass
    if kind in ("click", "double_click", "drag", "draw", "long_press"):
        verb = (
            {
                "click": "点击",
                "double_click": "双击",
                "drag": "拖动",
                "draw": "绘制",
                "long_press": "长按",
            }[kind]
            if chinese
            else kind.replace("_", " ")
        )
        if held := action.get("modifiers"):
            verb = f"按住 {held} {verb}" if chinese else f"{held}-{verb}"
        description = f"{verb} {target or ('屏幕目标' if chinese else 'on screen')}"
    elif kind in ("type", "type_text"):
        description = f"{'输入' if chinese else 'type'} {action.get('text', '')}"
    elif kind == "append":
        description = f"{'追加' if chinese else 'append'} {action.get('text', '')}"
    elif kind == "goto":
        description = f"{'打开' if chinese else 'go to'} {action.get('url', '')}"
    elif kind in ("key", "press_key", "enter"):
        description = f"{'按下' if chinese else 'press'} {action.get('key', 'Enter')}"
    elif kind == "hold":
        description = (
            f"{'按住' if chinese else 'hold'} {action['key']} {action['ms']} ms"
        )
    elif kind == "open_app":
        description = (
            f"{'打开' if chinese else 'open'} {action.get('name', 'application')}"
        )
    elif kind == "set_system_volume":
        volume_percent = action["percent"]
        description = (
            f"将系统音量调到 {volume_percent}%"
            if chinese
            else f"set system volume to {volume_percent}%"
        )
    elif kind == "adjust_system_volume":
        signed_percent = f"{action['percent']:+d}"
        description = (
            f"调整系统音量 {signed_percent} 个百分点"
            if chinese
            else f"adjust system volume by {signed_percent} percentage points"
        )
    elif kind == "set_system_mute":
        muted = action["state"] == "muted"
        if chinese:
            description = "将系统静音" if muted else "取消系统静音"
        else:
            description = "mute system audio" if muted else "unmute system audio"
    elif kind in ("tab", "switch_tab"):
        description = f"{'切换到标签页' if chinese else 'switch to tab'} {action.get('index', '')}"
    elif kind == "scroll":
        down = action.get("dy", 0) > 0
        description = (
            ("向下滚动" if down else "向上滚动")
            if chinese
            else ("scroll down" if down else "scroll up")
        )
    elif kind == "select":
        description = f"{'选择' if chinese else 'select'} {action.get('option', action.get('value', target))}"
    elif kind == "annotate":
        if action.get("kind") == "clear":
            description = "清除屏幕标注" if chinese else "clear annotations"
        else:
            label = str(action.get("note") or action.get("text") or "").strip()
            if label:
                snippet = label[:24] + ("…" if len(label) > 24 else "")
                description = f"标注：{snippet}" if chinese else f"annotate: {snippet}"
            else:
                description = "在屏幕上标注" if chinese else "annotate screen"
    else:
        verb = "等待" if chinese and kind == "wait" else kind.replace("_", " ")
        description = f"{verb} {target}".strip()
    description = description.strip()
    if action.get("checkout"):
        description += "（结账页面）" if chinese else " on a checkout page"
    return (
        ("再次：" if chinese else "Again: ") if action.get("again") else ""
    ) + description


def join_sentences(sentences: list[str]) -> str:
    text = ""
    for sentence in sentences:
        gap = " " if text and text[-1] not in "。！？" else ""
        text += gap + sentence.strip()
    return text


def feedback_label(status: str, chinese: bool) -> str:
    return {
        "no_effect": "屏幕未发生变化" if chinese else "No visible change",
        "skipped": "已跳过操作" if chinese else "Action skipped",
        "failed": "操作失败" if chinese else "Action failed",
    }.get(status, "正在检查操作" if chinese else "Checking the action")


def room_beside_bar(
    screen_height: float, bar_height: float, line_height: float = LINE_HEIGHT
) -> float:
    """The height that is always free under the capsule, for the longest request, and as much over it, for a caption."""
    wanted = GAP + 2 * PADDING + REQUEST_LINES * line_height
    return min(wanted, max(0, (screen_height - bar_height) / 2))


def bar_height_over_edge(
    wanted: float, height: float, bar_height: float, screen_height: float, room: float
) -> float:
    """From the lower edge of the screen to the capsule, nearest to where the user puts it. Only a confirmation is higher than the room over the capsule, and pushes it down."""
    return max(room, min(wanted, screen_height - max(height, bar_height + room)))


def panel_origin(
    anchor: tuple[float, float],
    panel_size: tuple[float, float],
    visible_frame: tuple[float, float, float, float],
) -> tuple[float, float]:
    left, bottom, width, height = visible_frame
    return (
        left + anchor[0] * max(0, width - panel_size[0]),
        bottom + anchor[1] * max(0, height - panel_size[1]),
    )


def appkit_display_point(
    point: tuple[float, float],
    quartz_bounds: tuple[float, float, float, float],
    appkit_frame: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    """Map a Quartz point on one display to its AppKit frame (whose y axis goes up)."""
    x, y = point
    left, top, width, height = quartz_bounds
    if not (left <= x < left + width and top <= y < top + height):
        return None
    frame_x, frame_y, frame_width, frame_height = appkit_frame
    return (
        frame_x + (x - left) * frame_width / width,
        frame_y + frame_height - (y - top) * frame_height / height,
    )


def cursor_panel_geometry(
    point: tuple[float, float],
    display_frame: tuple[float, float, float, float],
    panel_size_points: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Keep the panel on the display, preserving the target as the local arrow tip."""
    x, y = point
    left, bottom, width, height = display_frame
    origin = (
        max(left, min(x - panel_size_points / 2, left + width - panel_size_points)),
        max(
            bottom, min(y - panel_size_points / 2, bottom + height - panel_size_points)
        ),
    )
    return origin, (x - origin[0], y - origin[1])


def desktop_action_point(point: object) -> tuple[float, float] | None:
    if (
        isinstance(point, (list, tuple))
        and len(point) == 2
        and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in point
        )
    ):
        return float(point[0]), float(point[1])
    return None


class Bar:
    def __init__(self, chinese: bool = False) -> None:
        self.chinese = chinese
        self.heard = ""
        self.pending_status = ""
        # The words of the speech that goes on, and whether the recognizer has read all of it.
        self.live = ""
        self.is_live_read = False
        # The user has stopped, and the recognizer has still to read the end of it.
        self.is_unread = False
        # Until when the capsule says that the last words were no request.
        self.skipped_until = 0.0
        self.request = ""
        # The one before, which comes back when the first look at the screen shows that this one is none.
        self.earlier_request = ""
        self.is_hearing = False
        self.status = "等待指令" if chinese else READY
        self.phase = Phase.IDLE
        self.confirmation_action = ""
        # What the user said to the open confirmation, until it is clear that it was the answer.
        self.confirmation_reply = ""
        self.assistant_text = ""
        self.side_answer = ""
        self.notice = ""
        # Whether the notice is about a task, or about words that never became one.
        self.is_task_notice = False
        # An answer about the progress is out of date with the next action.
        self.is_snapshot = False
        self.assistant_kind: Literal["progress", "question", "mic_check"] | None = None
        self.question_id: int | None = None
        self.assistant_revision = 0
        self.task = self.command = self.pending_command = ""
        self.box_task = ""
        self.box_id = 0
        self.rows: dict[str, str] = {}
        # What an ended task left in the box stays until there is something to put in its place.
        self.is_box_over = False
        # The line of the action the user was asked about, and whether that action has run.
        self.asked_row = ""
        self.is_asked_done = False
        # A screen task ends with an event of its own; any other request is over once its one action is shown.
        self.is_looking = False
        self.is_dictating = False
        self.connected = False
        self.mic_active = False
        self.mic_pending = False
        self.mic_message = ""
        # Whether the bar still says that SGLive has just started.
        self.is_new = False
        self.pointer_lock_id: int | None = None
        self.last_pointer_lock_id = -1
        self.cursor_point: tuple[float, float] | None = None
        # Whether the task has put the pointer anywhere, as it can have a place from before.
        self.has_acted = False
        # Whether the task has drawn; a reply at the pointer would then cover the drawing.
        self.has_drawn = False
        # The same for the step, from the first stroke until the next action that is not a drawing.
        self.is_drawing = False
        # Whether the task has done anything, also without the pointer.
        self.is_acting = False
        self.step = ""
        self.finished_steps = 0
        # How the last request ended, in a few words.
        self.outcome = ""
        self.reply_point: tuple[float, float] | None = None
        self.stop_keys = "Esc"
        self.can_pause = self.is_paused = False
        self.annotations_json = ""
        self.annotate_revision = 0
        self.annotate_deadline: float | None = None

    def open_box(self) -> None:
        """Called before anything goes into the box: the first thing of a task clears what an earlier one left."""
        if self.is_box_over:
            self.is_box_over = False
            self.rows, self.assistant_text, self.assistant_kind = {}, "", None
            self.reply_point = self.place_of_reply()
            self.box_id += 1
            self.assistant_revision += 1
        else:
            pass
        self.notice = ""
        self.box_task = self.task

    def place_of_reply(self) -> tuple[float, float] | None:
        """At the pointer, or without a point over the capsule."""
        return self.cursor_point if self.has_acted and not self.has_drawn else None

    def is_task_over(self) -> bool:
        return self.phase in (Phase.IDLE, Phase.FAILED, Phase.STOPPED)

    def is_thinking(self) -> bool:
        """New words are being read while the last request, if any, is over."""
        return bool(self.pending_status) and self.is_task_over()

    def is_running(self) -> bool:
        return bool(self.task) and not self.is_task_over()

    def report(self, was_running: bool) -> None:
        """Puts the status into the box, which has the room to say what went wrong."""
        text, before = one_line(self.status, NOTICE_CHARACTERS), self.notice
        if was_running or not self.is_box_over:
            self.open_box()
        else:
            # Words that were not understood take nothing away from the last result.
            pass
        if was_running and self.is_task_over() and self.assistant_kind == "progress":
            self.assistant_text, self.assistant_kind = "", None
        else:
            pass
        self.is_task_notice = was_running or bool(before and self.is_task_notice)
        self.notice = text
        if text != before:
            self.assistant_revision += 1
        else:
            pass
        self.is_box_over = self.is_task_over()

    def say(self, words: str) -> None:
        """Finished words that nobody has judged yet."""
        self.pending_command, self.is_unread = words, False
        self.pending_status = self.pending_status and self.understanding()
        self.skipped_until = 0.0

    def understanding(self) -> str:
        return "正在理解指令…" if self.chinese else "Understanding your request…"

    def skip(self) -> None:
        """Words for someone else change nothing but the capsule, and that only for a while."""
        self.skipped_until = time.monotonic() + SKIPPED_SECONDS

    def tell_step(self, number: int, text: str) -> None:
        name = "步骤" if self.chinese else "Step"
        self.step = f"{name} {max(1, number)} · {text}" if self.is_looking else text

    def tell_asked(self, text: str) -> None:
        if self.asked_row:
            self.rows[self.asked_row] = one_line(text + self.asked_row)
        else:
            pass

    def apply(self, event: dict[str, object]) -> BarView:
        kind = event["type"]
        chinese = self.chinese
        unclear = "结果待确认：" if chinese else "Result unclear: "
        press_count = 0
        was_running = self.is_running()
        # A key action waiting for permission also has a task and a Stop button.
        working = self.is_looking or was_running
        was_thinking = self.is_thinking()
        unjudged = self.pending_command
        if kind in (
            "task",
            "done",
            "stopped",
            "declined",
            "ignored",
            "error",
            "dictation",
        ) or (kind == "assistant_message" and event.get("requested")):
            self.pending_command = self.pending_status = ""
            self.is_unread = False
            if not self.is_hearing or kind == "assistant_message":
                self.live = ""
            else:
                pass
        else:
            pass
        if kind == "ignored" and event.get("reason") not in (
            "stale_progress",
            "stop_word",
        ):
            # The event has no words of another voice, but the bar may have shown them.
            if (
                str(event.get("text") or unjudged).strip()
                or event.get("reason") == "other_voice"
            ):
                self.skip()
            else:
                pass
        else:
            pass
        if kind == "vocode_command":
            self.pending_command = self.pending_status = ""
            return self.view()
        elif kind == "vocode_notice":
            # A background update cannot answer or replace a foreground question.
            if self.phase is Phase.CONFIRMING or self.question_id is not None:
                return self.view()
            else:
                self.is_task_notice = working
                self.notice = one_line(str(event["text"]), NOTICE_CHARACTERS)
                self.assistant_revision += 1
                if (
                    not working
                    and not self.is_hearing
                    and not self.is_dictating
                    and not self.pending_command
                ):
                    self.phase = Phase.IDLE
                    self.status = self.outcome = self.notice
                    self.is_box_over = True
                else:
                    pass
                return self.view()
        elif kind == "assistant_message":
            message_kind, text = event.get("kind"), event.get("text")
            question_id = event.get("id")
            side = message_kind == "progress" and event.get("side_answer") is True
            if side and (not self.task or self.phase is Phase.STOPPED):
                return self.view()
            elif (
                self.phase is not Phase.CONFIRMING
                and isinstance(text, str)
                and text.strip()
                and (
                    (
                        message_kind in ("progress", "mic_check")
                        and self.question_id is None
                    )
                    or (
                        message_kind == "question"
                        and type(question_id) is int
                        and question_id > 0
                    )
                )
            ):
                if message_kind == "mic_check" and not working:
                    self.is_hearing = False
                    self.phase, self.status = Phase.IDLE, text
                    self.outcome, self.pending_status = text, ""
                    return self.view()
                # A side answer and the task result may arrive in either order.
                if side and self.is_task_over():
                    self.box_task = self.task
                    self.is_box_over = True
                else:
                    self.open_box()
                if message_kind == "progress" and not event.get("requested"):
                    row = one_line(text)
                    name = ROW_NAME.match(row)
                    self.rows[name[1] if name else row] = row
                    if self.assistant_kind == "progress":
                        self.assistant_text = ""
                    else:
                        pass
                else:
                    reply = text.encode("utf-8", "ignore").decode()
                    self.is_snapshot = event.get("snapshot") is True
                    if self.is_snapshot:
                        reply = news_in(reply, tuple(self.rows.values()))
                    else:
                        pass
                    self.side_answer = reply if side else ""
                    if not side:
                        self.assistant_text = reply
                    elif not self.is_box_over:
                        self.assistant_text = ""
                    else:
                        pass
                    self.assistant_kind = message_kind
                    self.question_id = (
                        question_id if message_kind == "question" else None
                    )
                    self.assistant_revision += 1
                if message_kind == "question":
                    self.phase = Phase.WORKING
                    self.status = "等待回复" if chinese else "Waiting for your reply"
                elif event.get("requested"):
                    # Note (Zihao Wang): typing over microphone input ends the utterance without a silence event.
                    self.is_hearing = False
                else:
                    pass
        elif kind == "question_answered":
            if type(event.get("id")) is int and event["id"] == self.question_id:
                self.pending_command = ""
                answer = str(event.get("text") or "")
                answer = answer.encode("utf-8", "ignore").decode().strip()
                # It is the last thing the user said to SGLive.
                self.request = self.earlier_request = answer or self.request
                self.assistant_text, self.assistant_kind, self.question_id = (
                    "",
                    None,
                    None,
                )
                if self.phase is not Phase.CONFIRMING:
                    self.phase = Phase.WORKING
                    self.status = "继续执行…" if chinese else "Continuing…"
                    self.tell_step(self.finished_steps + 1, self.status)
        elif kind == "pointer":
            self.cursor_point = desktop_action_point(event.get("desktop_point"))
            self.has_acted = self.has_drawn = True
        elif kind == "pointer_lock":
            lock_id = int(event["id"])
            if lock_id == self.pointer_lock_id:
                return self.view(pointer_ack_id=lock_id)
            if lock_id > self.last_pointer_lock_id:
                self.last_pointer_lock_id = lock_id
                self.pointer_lock_id = lock_id
                return self.view(pointer_ack_id=lock_id)
        elif kind == "pointer_unlock":
            if event["id"] == self.pointer_lock_id:
                self.pointer_lock_id = None
        elif kind == "session_state":
            was_connected = self.connected
            self.connected = event["connected"]
            if self.connected and not was_connected:
                self.cursor_point = desktop_action_point(event.get("desktop_point"))
            if not self.connected:
                self.cursor_point = self.reply_point = None
                self.has_acted = self.has_drawn = self.is_acting = False
                self.is_drawing = False
                self.notice = self.outcome = ""
                self.box_id += 1
                self.pointer_lock_id = None
                self.mic_active = self.mic_pending = False
                self.mic_message = ""
                self.is_new = False
                self.heard = self.task = self.asked_row = ""
                self.live = self.request = self.earlier_request = ""
                self.is_unread = False
                self.skipped_until = 0.0
                self.command = self.pending_command = self.pending_status = ""
                self.rows = {}
                self.is_box_over = False
                self.assistant_revision += 1
                self.is_hearing = self.is_looking = self.is_dictating = False
                self.phase = Phase.IDLE
                self.status = "等待指令" if chinese else READY
        elif kind == "started":
            self.is_new = event["shown"]
        elif kind == "mic_state" and self.connected:
            self.mic_active = event["active"]
            self.mic_pending = event.get("pending", False)
            self.mic_message = event.get("message") or ""
            if not self.mic_active and not self.mic_pending:
                self.is_hearing = False
        elif kind == "speech_started":
            self.heard, self.is_hearing = "", True
            self.live, self.is_live_read = "", False
            self.is_unread = False
            if was_running:
                # The task still judges the words before these.
                pass
            else:
                self.pending_command = ""
        elif kind == "speech_preview":
            if (
                self.is_hearing
                and not self.is_dictating
                and self.phase is not Phase.CONFIRMING
            ):
                self.live = event["text"].encode("utf-8", "ignore").decode().strip()
                self.is_live_read = False
                self.skipped_until = 0.0
            else:
                pass
        elif kind == "user_text":
            self.heard = event["text"]
            # Until the router accepts a task these words can still be side talk or a progress question.
            words = self.heard.encode("utf-8", "ignore").decode().strip()
            if self.phase is Phase.CONFIRMING and not event.get("partial"):
                self.confirmation_reply = words
            elif self.is_dictating or self.phase is Phase.CONFIRMING:
                pass
            elif self.is_hearing and event.get("partial"):
                self.live, self.is_live_read = words, True
                self.skipped_until = 0.0
            else:
                self.say(words)
                self.live = self.live if self.is_hearing else ""
        elif kind == "speech_stopped":
            self.is_hearing = False
            # Muting cancels a partial transcript. Otherwise keep it until the router answers.
            if event.get("discarded"):
                self.pending_command = self.pending_status = ""
            elif self.is_live_read:
                self.say(self.live)
            else:
                self.is_unread = bool(self.live)
            self.live = ""
        elif kind == "request":
            # Words for SGLive that are no new task, such as a stop or a question to it.
            words = str(event["text"]).encode("utf-8", "ignore").decode().strip()
            self.request = self.earlier_request = words or self.request
            self.skipped_until = 0.0
        elif kind == "speech_verdict":
            accepted, dismissed = event["accepted"], event["dismissed"]
            if any(words in unjudged for words in (*accepted, *dismissed)):
                self.pending_command = ""
            else:
                # These are newer words, which the task has not seen yet.
                pass
            if not was_running:
                pass
            elif accepted:
                # The executor judges each sentence for itself.
                if event.get("is_cleaning"):
                    # The cleaned up words come with an event of their own.
                    pass
                else:
                    self.request = self.earlier_request = join_sentences(accepted)
                self.skipped_until = 0.0
                # The task thinks about it before it goes on.
                self.is_acting = False
            else:
                self.skip()
        elif kind == "task":
            self.command = (
                str(event.get("text") or "").encode("utf-8", "ignore").decode().strip()
            )
            self.earlier_request = self.request
            self.task = self.request = self.command
            self.skipped_until = 0.0
            self.has_acted = self.has_drawn = self.is_acting = False
            self.is_drawing = False
            self.finished_steps = 0
            if self.notice and self.is_box_over and not self.is_task_notice:
                self.notice = ""
                self.is_box_over = bool(
                    self.rows or self.assistant_text or self.side_answer
                )
            else:
                pass
            self.is_looking = event["route"] == "look"
            self.phase = Phase.WORKING
            self.status = (
                ("正在观察屏幕…" if chinese else "Looking at the screen…")
                if self.is_looking
                else ("正在准备任务…" if chinese else "Preparing your request…")
            )
            self.tell_step(1, self.status)
        elif kind == "stop_keys":
            self.stop_keys = event["keys"]
        elif kind == "can_pause":
            self.can_pause = True
        elif kind in ("paused", "resumed"):
            self.is_paused = kind == "paused"
            if kind == "resumed" and event.get("text") == unjudged:
                self.pending_command = ""
            else:
                pass
        elif kind == "annotate":
            items = event.get("items")
            if isinstance(items, list):
                now = time.monotonic()
                deadline = self.annotate_deadline
                is_expired = deadline is not None and now >= deadline
                if event.get("append") and self.annotations_json and not is_expired:
                    try:
                        existing = json.loads(self.annotations_json)
                    except ValueError:
                        existing = []
                    combined = (existing if isinstance(existing, list) else []) + items
                else:
                    combined = items
                self.annotations_json = json.dumps(combined, ensure_ascii=False)
                raw_seconds = event.get("seconds")
                seconds = (
                    float(raw_seconds)
                    if isinstance(raw_seconds, (int, float))
                    else 12.0
                )
                self.annotate_deadline = now + seconds if seconds > 0 else None
                self.annotate_revision += 1
            else:
                pass
        elif kind == "clear_annotations":
            if self.annotations_json:
                self.annotations_json = ""
                self.annotate_deadline = None
                self.annotate_revision += 1
            else:
                pass
        elif kind == "phase":
            phase = event.get("phase")
            label = {
                "recognizing": "正在转录…" if chinese else "Transcribing…",
                "routing": self.understanding(),
                "observing": "正在观察屏幕…" if chinese else "Looking at the screen…",
                "verifying": "正在检查结果…" if chinese else "Checking the result…",
            }.get(phase)
            if (
                label
                and self.phase is not Phase.CONFIRMING
                and self.question_id is None
                and (not working or phase in ("observing", "verifying"))
            ):
                is_over = self.is_task_over()
                if is_over:
                    self.task, self.is_acting = "", False
                else:
                    pass
                # These words may be no request, and then the result of the last one stays.
                if (
                    is_over
                    and not self.is_dictating
                    and phase in ("recognizing", "routing")
                ):
                    self.pending_status = label
                    return self.view()
                self.phase, self.status = Phase.WORKING, label
                if phase in ("observing", "verifying"):
                    # Looking begins the next step, and checking ends the last one.
                    is_next = phase == "observing"
                    self.tell_step(self.finished_steps + (1 if is_next else 0), label)
                else:
                    pass
        elif kind == "action_started":
            if self.is_asked_done:
                self.asked_row = ""
            else:
                pass
            self.phase = Phase.WORKING
            self.status = f"{'准备' if chinese else 'Preparing to'} {describe(event['action'], chinese)}"
            self.is_drawing = event["action"]["action"] == "draw"
            self.is_acting = True
            self.drop_snapshot()
            self.tell_step(event.get("step", self.finished_steps) + 1, self.status)
        elif kind == "action":
            action = event["action"]
            status = event.get("status", "succeeded")
            if (
                self.connected
                and status == "succeeded"
                and action["action"] in ("click", "double_click", "drag", "scroll")
            ):
                point = desktop_action_point(event.get("desktop_point"))
                if action["action"] == "drag":
                    point = (
                        desktop_action_point(event.get("desktop_end_point")) or point
                    )
                if point is not None:
                    self.cursor_point, self.has_acted = point, True
                    if action["action"] in ("click", "double_click"):
                        press_count = 2 if action["action"] == "double_click" else 1
            description = describe(action, chinese)
            self.is_asked_done = self.is_acting = True
            self.finished_steps = event.get("step", self.finished_steps) + 1
            self.drop_snapshot()
            if status == "uncertain":
                mark = unclear
            elif status == "failed":
                mark = "执行失败：" if chinese else "Failed: "
            else:
                mark = "✓ "
            self.tell_asked(mark)
            if action["action"] == "draw":
                self.is_drawing = status != "failed"
                self.has_drawn = self.has_drawn or self.is_drawing
            else:
                pass
            if status == "failed":
                self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
                self.status = (
                    f"{'执行失败：' if chinese else 'Failed to '}{description}"
                )
                if event.get("message"):
                    self.status += f" · {event['message']}"
                else:
                    pass
                if self.is_looking:
                    self.tell_step(self.finished_steps, self.status)
                else:
                    self.report(was_running)
            elif self.is_looking:
                self.phase = Phase.WORKING
                self.status = f"{'步骤' if chinese else 'Step'} {event['step'] + 1} · {mark}{description}"
                self.step = self.status
            else:
                self.phase, self.status = Phase.IDLE, f"{mark}{description}"
                if status == "uncertain":
                    self.outcome = "结果待确认" if chinese else "Result unclear"
                    self.report(was_running)
                else:
                    self.outcome = "已完成" if chinese else "Done"
        elif kind == "action_feedback":
            self.is_drawing = False
            self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
            label = feedback_label(str(event.get("status")), chinese)
            self.tell_asked(label + ("：" if chinese else ": "))
            # Note (Jiaxin Deng): the gateway writes these reasons in English only, most of them for the model.
            self.status = (
                f"{label} · {event['message']}"
                if event.get("message") and not chinese
                else label
            )
            if self.is_looking:
                self.tell_step(self.finished_steps, self.status)
            else:
                self.report(was_running)
        elif kind == "confirm_request":
            self.open_box()
            self.phase = Phase.CONFIRMING
            description = describe(event["action"], chinese)
            self.confirmation_action = description.encode("utf-8", "ignore").decode()
            self.asked_row, self.is_asked_done = one_line(description), False
            self.tell_asked("等待确认：" if chinese else "Waiting for you: ")
            prompt = "请说“确认”或“取消”" if chinese else 'Say "confirm" or "cancel"'
            self.status = f"{description} · {prompt}"
        elif kind == "declined":
            self.tell_asked("已取消：" if chinese else "Cancelled: ")
            self.asked_row = ""
            self.is_looking, self.phase = False, Phase.IDLE
            self.outcome = "已取消" if chinese else "Cancelled"
            self.status = f"{'已取消：' if chinese else 'Cancelled: '}{describe(event['action'], chinese)}"
        elif kind == "done":
            completed_by_action = not self.is_looking and self.status.startswith(
                ("✓ ", unclear)
            )
            self.is_looking, self.phase = False, Phase.IDLE
            answer = event.get("answer", "")
            outcome = event.get("status", "completed")
            if outcome == "completed" and (
                answer.startswith("Stuck:") or answer in FAILURE_ANSWERS
            ):
                outcome = "stuck"
            else:
                pass
            if outcome in ("failed", "stuck"):
                self.phase = Phase.FAILED
                label = (
                    ("任务失败" if chinese else "Task failed")
                    if outcome == "failed"
                    else ("任务遇到阻碍" if chinese else "Task stuck")
                )
                self.status = f"{label} · {answer}" if answer else label
                self.report(was_running)
            elif answer or not completed_by_action:
                self.outcome = "已完成" if chinese else "Done"
                self.status = f"✓ {answer or self.outcome}"
                if was_running and not self.is_box_over:
                    self.notice = ""
                else:
                    pass
            else:
                pass
        elif kind == "ignored" and event.get("reason") == "stale_progress":
            # Note (Zihao Wang): the task can finish while the progress question is being transcribed.
            self.is_hearing = False
            return self.view()
        elif kind == "ignored" and (
            (
                not self.is_looking
                and not (self.task and self.phase is Phase.WORKING)
                and self.phase is not Phase.CONFIRMING
                and self.question_id is None
                and (event.get("from_text") or not self.command)
            )
            or event.get("terminal")
        ):
            # Note (Yanchuan Tang): words the router ignores do not stop a screen task that is running, so they do not change what the bar says of it.
            self.is_looking = False
            # What the last task came to is said again after this.
            self.phase = self.phase if self.is_task_over() else Phase.IDLE
            self.status = "未识别为指令" if chinese else "Ignored: not a request"
            if event.get("terminal"):
                self.command = self.request = self.earlier_request
            else:
                pass
        elif kind == "stopped":
            if (
                self.phase not in (Phase.IDLE, Phase.STOPPED)
                or self.is_hearing
                or was_thinking
            ):
                self.is_looking = self.is_hearing = False
                self.phase = Phase.STOPPED
                if chinese:
                    self.status = "■ 任务已停止"
                elif event["reason"] == "bar":
                    self.status = "■ Stopped"
                else:
                    self.status = f"■ Stopped ({event['reason']})"
        elif kind == "dictation":
            self.is_dictating, self.is_looking = event["on"], False
            self.phase, self.task, self.command = Phase.IDLE, "", ""
            if event["on"]:
                self.status = (
                    "说“结束听写”退出" if chinese else 'Say "stop dictation" to leave'
                )
            else:
                self.status = "听写已结束" if chinese else "Dictation ended"
            self.outcome = self.status
        elif kind == "error" and (
            (self.phase is not Phase.CONFIRMING and self.question_id is None)
            or event.get("terminal")
        ):
            terminal = event.get("terminal")
            if terminal:
                self.is_looking = False
            # Non-terminal errors leave an active task running, so the bar keeps its working stop state until a terminal event ends it.
            self.phase = (
                Phase.WORKING
                if terminal is False
                and (self.is_looking or self.phase is Phase.WORKING)
                else Phase.FAILED
            )
            self.status = event["message"]
            self.report(was_running)
        if self.assistant_kind == "mic_check" and self.is_task_over():
            self.assistant_text, self.assistant_kind = "", None
        else:
            pass
        if self.phase is not Phase.CONFIRMING or kind == "confirm_request":
            # A stop by the button or a key is no answer, ignored words are none either, and a new task shows its own.
            if self.confirmation_reply and (
                event.get("reason") == "voice"
                or kind not in ("ignored", "stopped", "task", "session_state")
            ):
                self.request = self.earlier_request = self.confirmation_reply
            else:
                pass
            self.confirmation_reply = ""
        elif kind == "ignored":
            # The words were for someone else.
            self.confirmation_reply = ""
        else:
            pass
        # Note (Jinyan): Speech can mask a pending confirmation without resolving it.
        if self.phase is not Phase.CONFIRMING:
            self.confirmation_action = ""
        if (
            kind in ("task", "stopped", "done")
            or (kind == "session_state" and not self.connected)
            or (kind in ("error", "ignored") and event.get("terminal"))
        ):
            self.is_paused = False
            if (
                kind == "stopped" or (kind == "session_state" and not self.connected)
            ) and self.annotations_json:
                self.annotations_json = ""
                self.annotate_deadline = None
                self.annotate_revision += 1
            else:
                pass
            if self.asked_row and not self.is_asked_done:
                self.tell_asked("未完成：" if chinese else "Not finished: ")
            else:
                pass
            self.asked_row, self.question_id = "", None
            if not self.is_box_over or self.assistant_kind == "question":
                self.assistant_text, self.assistant_kind = "", None
            else:
                pass
            was_box_over = self.is_box_over
            if kind != "done":
                self.side_answer = ""
            else:
                pass
            self.is_box_over = bool(
                self.rows or self.assistant_text or self.side_answer or self.notice
            )
            answer = (
                event.get("answer")
                if kind == "done" and self.phase is not Phase.FAILED
                else None
            )
            if isinstance(answer, str) and answer.strip():
                if was_box_over:
                    self.open_box()
                else:
                    self.box_task = self.task
                self.assistant_text = answer.encode("utf-8", "ignore").decode()
                self.assistant_kind = "progress"
                self.assistant_revision += 1
                self.is_box_over = True
            elif not self.is_box_over:
                # Nothing is left, so the next caption has a place of its own.
                self.box_id += 1
            else:
                pass
        if not self.is_box_over or self.has_drawn:
            self.reply_point = self.place_of_reply()
        else:
            # What a task has left stays where it is while the next one moves the pointer.
            pass
        return self.view(pointer_press_count=press_count)

    def drop_snapshot(self) -> None:
        if (
            self.is_snapshot
            and self.assistant_kind == "progress"
            and not self.is_box_over
        ):
            self.assistant_text, self.is_snapshot = "", False
        else:
            pass

    def brief(self) -> str:
        """The state in a few fixed words."""
        chinese = self.chinese
        if self.phase is Phase.CONFIRMING:
            return "等待确认" if chinese else "Waiting for your confirmation"
        elif self.live:
            return "正在听" if chinese else "Listening to you"
        elif self.is_unread:
            return "正在转录…" if chinese else "Transcribing…"
        elif self.question_id is not None:
            return "等待回复" if chinese else "Waiting for your reply"
        elif self.is_hearing and not (
            self.phase is Phase.WORKING and self.is_running()
        ):
            # Note (Jiaxin Deng): sound no longer holds a task, so its bar goes on saying what the task does.
            return "正在听" if chinese else "Listening to you"
        elif self.pending_command or self.is_thinking():
            return self.pending_status or self.understanding()
        elif self.is_dictating:
            return "说“结束听写”退出" if chinese else 'Say "stop dictation" to leave'
        elif self.is_paused and self.is_running():
            return (
                # Note (Jiaxin Deng): Chenyang chose these words.
                "任务已暂停，等待恢复"
                if chinese
                else "Task paused, waiting to resume"
            )
        elif self.phase is Phase.WORKING and self.is_acting:
            # Note (Jiaxin Deng): it does not go back to thinking between two actions, which changed it every second.
            return "正在执行" if chinese else "Working"
        elif self.phase is Phase.WORKING:
            return "正在思考" if chinese else "Thinking"
        elif self.phase is Phase.STOPPED:
            return "已停止" if chinese else "Stopped"
        elif self.phase is Phase.FAILED:
            return "没有完成" if chinese else "Not finished"
        elif self.mic_message and not self.mic_active:
            return self.mic_message
        elif self.is_new:
            return "SGLive 启动成功" if chinese else "SGLive is ready"
        elif self.outcome:
            return self.outcome
        elif self.mic_active:
            return "正在监听" if chinese else "Listening"
        else:
            return "轻点开始输入" if chinese else "Click to type"

    def view(
        self, pointer_ack_id: int | None = None, pointer_press_count: int = 0
    ) -> BarView:
        # Note (Yanchuan Tang): speech holds the executor back, so hearing shows over the work it interrupts.
        if self.is_hearing:
            voice, phase = f"{one_line(self.heard)} …".lstrip(), Phase.HEARING
        elif self.is_dictating:
            voice, phase = one_line(self.heard), Phase.DICTATING
        else:
            voice = one_line(self.heard)
            phase = Phase.WORKING if self.is_thinking() else self.phase
            if phase is Phase.WORKING and self.is_paused:
                phase = Phase.PAUSED
            else:
                pass
        status = self.pending_status if self.is_thinking() else one_line(self.status)
        running = self.is_running()
        return BarView(
            voice=voice,
            status=status,
            phase=phase,
            brief=self.brief(),
            skipped=(
                "不是给 SGLive 的指令，跳过"
                if self.chinese
                else "Not a request for SGLive, skipped"
            ),
            skipped_until=self.skipped_until,
            preview=self.live,
            confirming=self.phase is Phase.CONFIRMING,
            confirmation_action=self.confirmation_action,
            assistant_text="\n\n".join(
                filter(None, (self.side_answer, self.assistant_text))
            ),
            assistant_kind=self.assistant_kind,
            question_id=self.question_id,
            assistant_revision=self.assistant_revision,
            notice=self.notice,
            is_box_over=self.is_box_over,
            box_task="" if self.box_task == self.request else one_line(self.box_task),
            request=self.request,
            box_id=self.box_id,
            rows=tuple(self.rows.values()),
            interactive=self.connected and self.pointer_lock_id is None,
            connected=self.connected,
            mic_active=self.mic_active,
            mic_pending=self.mic_pending,
            mic_message=self.mic_message,
            pointer_lock_id=self.pointer_lock_id,
            pointer_ack_id=pointer_ack_id,
            cursor_point=self.cursor_point,
            pointer_press_count=pointer_press_count,
            chinese=self.chinese,
            stop_keys=self.stop_keys,
            can_pause=self.can_pause and running,
            is_paused=self.is_paused and running,
            step=(
                one_line(self.step)
                if running
                and phase is Phase.WORKING
                and self.question_id is None
                and not self.is_drawing
                else ""
            ),
            has_acted=self.has_acted,
            is_drawing=self.is_drawing,
            reply_point=self.reply_point,
            annotations_json=self.annotations_json,
            annotate_revision=self.annotate_revision,
            annotate_deadline=self.annotate_deadline,
        )


def read_views(events: BinaryIO, views: queue.Queue[BarView | None]) -> None:
    """Turns the gateway's event lines into views. None at the end tells the window that the gateway is gone."""
    # note (Haoling Pu): both bars follow every event, so that a change of the language also reaches what is already shown.
    bars = {"en": Bar(), "zh": Bar(chinese=True)}
    language = "en"
    shown = bars[language].view()
    views.put(shown)
    for line in events:
        try:
            event = json.loads(line)
            if event["type"] == "language":
                language = event["language"]
                view = bars[language].view()
            else:
                view = {name: bar.apply(event) for name, bar in bars.items()}[language]
        except (ValueError, KeyError, TypeError):
            # Note (Yanchuan Tang): a line this bar cannot read must not end the thread that keeps the gateway's pipe empty.
            continue
        if view.pointer_ack_id is not None or view.pointer_press_count or view != shown:
            views.put(view)
            shown = bars[language].view()
    views.put(None)


def start_reading() -> queue.Queue[BarView | None]:
    """For a bar process: follows the gateway's events on standard input from a thread, so the main thread is the window's."""
    # Note (Yanchuan Tang): Ctrl+C in the gateway's terminal reaches this process too; it ends with the gateway instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    views: queue.Queue[BarView | None] = queue.Queue()
    threading.Thread(
        target=read_views, args=(sys.stdin.buffer, views), daemon=True
    ).start()
    return views


def button_command(view: BarView) -> str | None:
    """What the one button of the capsule sends now, or None while the microphone switches or nothing is connected."""
    active = view.question_id is not None or view.phase in (
        Phase.WORKING,
        Phase.CONFIRMING,
        Phase.HEARING,
        Phase.DICTATING,
        Phase.PAUSED,
    )
    if not view.connected:
        return None
    elif view.is_paused:
        return "resume"
    elif view.can_pause:
        return "pause"
    elif active:
        return "stop"
    elif view.mic_pending:
        return None
    else:
        return "toggle_mic"


class BarCommandHandler(Protocol):
    def __call__(self, command: str) -> None:
        pass


class BarExitHandler(Protocol):
    def __call__(self) -> None:
        pass


class BarReplyHandler(Protocol):
    def __call__(self, question_id: int, text: str) -> None:
        pass


class BarProcess:
    """Write events on a separate thread so a slow overlay cannot delay desktop actions."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        *,
        control_loop: asyncio.AbstractEventLoop | None = None,
        command: BarCommandHandler | None = None,
        text: BarCommandHandler | None = None,
        closed: BarExitHandler | None = None,
        reply: BarReplyHandler | None = None,
    ) -> None:
        self.process = process
        # In a virtual environment on Windows the started process is only a launcher, so the bar there sends the process that owns its windows.
        self.window_process_id = process.pid
        self.lines: queue.Queue[bytes | None] = queue.Queue(maxsize=QUEUED_LINES)
        self.is_open = True
        self.control_loop = control_loop
        self.command = command
        self.text = text
        self.closed = closed
        self.reply = reply
        self.pointer_id = 0
        self.pending_acks: dict[int, asyncio.Future[None]] = {}
        self.writer = threading.Thread(target=self.write_lines, daemon=True)
        self.writer.start()
        if control_loop is not None and (
            command is not None or closed is not None or reply is not None
        ):
            self.reader = threading.Thread(target=self.read_lines, daemon=True)
            self.reader.start()

    def read_lines(self) -> None:
        """Receive only the desktop bar control protocol, on a separate pipe."""
        try:
            with self.process.stdout as pipe:
                for line in pipe:
                    self.receive(line)
        except OSError:
            return
        finally:
            if self.closed is not None and self.control_loop is not None:
                self.is_open = False
                try:
                    self.control_loop.call_soon_threadsafe(self.closed)
                except RuntimeError:
                    # Note (Jinyan): the gateway may close its loop before the bar finishes leaving.
                    pass

    def receive(self, line: bytes) -> None:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            return
        if not isinstance(event, dict) or self.control_loop is None:
            return
        try:
            event_type = event.get("type")
            if event_type == "bar_process" and type(event.get("id")) is int:
                self.window_process_id = event["id"]
            elif event_type == "bar_ack" and type(event.get("id")) is int:
                self.control_loop.call_soon_threadsafe(self.acknowledge, event["id"])
            elif (
                event_type == "bar_command"
                and event.get("command")
                in (
                    "toggle_mic",
                    "stop",
                    "pause",
                    "resume",
                    "end",
                    "compose",
                    "cancel_compose",
                )
                and self.command is not None
            ):
                self.control_loop.call_soon_threadsafe(self.command, event["command"])
            elif event_type == "question_response":
                text = event.get("text")
                stripped_text = text.strip() if isinstance(text, str) else ""
                if (
                    type(event.get("id")) is int
                    and event["id"] > 0
                    and 0 < len(stripped_text) <= MAX_TEXT_CHARACTERS
                    and self.reply is not None
                ):
                    self.control_loop.call_soon_threadsafe(
                        self.reply, event["id"], stripped_text
                    )
                elif self.command is not None:
                    self.control_loop.call_soon_threadsafe(
                        self.command, "cancel_compose"
                    )
                else:
                    pass
            elif event_type == "bar_text":
                text = event.get("text")
                stripped_text = text.strip() if isinstance(text, str) else ""
                if (
                    0 < len(stripped_text) <= MAX_TEXT_CHARACTERS
                    and self.text is not None
                ):
                    self.control_loop.call_soon_threadsafe(self.text, stripped_text)
                elif self.command is not None:
                    self.control_loop.call_soon_threadsafe(
                        self.command, "cancel_compose"
                    )
                else:
                    pass
            else:
                pass
        except RuntimeError:
            # The gateway may have closed its loop before the bar finished leaving.
            return

    def acknowledge(self, pointer_id: int) -> None:
        pending = self.pending_acks.get(pointer_id)
        if pending is not None and not pending.done():
            pending.set_result(None)

    async def lock_pointer(self) -> int:
        """Wait for the panel to become click-through before a model pointer action."""
        if not self.is_open or self.control_loop is None:
            raise TimeoutError("Desktop control panel unavailable")
        self.pointer_id += 1
        pointer_id = self.pointer_id
        pending = asyncio.get_running_loop().create_future()
        self.pending_acks[pointer_id] = pending
        locked = False
        try:
            self.send({"type": "pointer_lock", "id": pointer_id})
            await asyncio.wait_for(pending, timeout=POINTER_ACK_SECONDS)
            locked = True
        finally:
            self.pending_acks.pop(pointer_id, None)
            if not locked:
                self.unlock_pointer(pointer_id)
        return pointer_id

    def unlock_pointer(self, pointer_id: int) -> None:
        self.send({"type": "pointer_unlock", "id": pointer_id})

    def write_lines(self) -> None:
        try:
            # Leaving this block closes the pipe: the end of its input is what tells the bar to leave, and a pipe left open raises once more when the gateway ends.
            with self.process.stdin as pipe:
                while (line := self.lines.get()) is not None:
                    pipe.write(line)
                    pipe.flush()
        except OSError:
            # Note (Yanchuan Tang): a bar that failed to start or was closed must not take the session down with it.
            self.is_open = False

    def send(self, event: dict[str, object]) -> None:
        """Hands the bar an event and returns at once."""
        if self.is_open:
            try:
                # The line is ASCII, so no text a recognizer or a model produced can fail to encode.
                self.lines.put_nowait(json.dumps(event, default=str).encode() + b"\n")
            except queue.Full:
                # Note (Yanchuan Tang): a bar this far behind has stopped reading, and one that shows a state long gone is worse than none.
                self.is_open = False
                self.process.terminate()

    def close(self) -> None:
        """Blocks until the bar is gone: it gets the end of its input first, and is ended if it stays."""
        self.is_open = False
        try:
            self.lines.put_nowait(None)
            self.process.wait(timeout=EXIT_SECONDS)
        except (queue.Full, subprocess.TimeoutExpired):
            # It has had its chance to leave, and a process can ignore being asked.
            self.process.kill()
            self.process.wait()
