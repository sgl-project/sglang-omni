"""What the desktop status bar shows: one line for what was heard and one for what the agent is doing."""

from __future__ import annotations

import asyncio
import json
import math
import queue
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import BinaryIO, Literal, Protocol

LINE_CHARACTERS = 120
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
# The box over the capsule scrolls instead of growing past this height until the user drags its edge, and the screen shows through both.
BOX_HEIGHT, GLASS_OPACITY = 240, 0.8
BOX_MIN_HEIGHT = 120
# The width of the box on macOS, and of the reply beside the pointer.
BOX_WIDTH = 340
# The line beside the pointer is at most this wide.
STEP_WIDTH, STEP_HEIGHT = 320, 32
POINTER_GAP, SCREEN_MARGIN = 18, 8
BOX_EDGE, BOX_CORNER = 6, 12
PILL_WIDTH, PILL_HEIGHT, CIRCLE = 112, 34, 28
WAVE_BAR_WIDTH, WAVE_BAR_GAP = 2.4, 2.2
WAVE_WEIGHTS = (0.55, 1.0, 0.82, 0.5)
GLASS, TEXT, MUTED, VOICE_COLOR = "#1c1c1e", "#f5f5f7", "#a1a1aa", "#22d3ee"


Rectangle = tuple[float, float, float, float]
# A progress line starts with the name of its thing, so "甲：已提交" takes the place of "甲：检查中".
ROW_NAME = re.compile(r"(.{1,40}?)(?:：|: )")


class Phase(Enum):
    """Task and voice states for the desktop panel."""

    IDLE = "READY"
    HEARING = "HEARING"
    WORKING = "WORKING"
    CONFIRMING = "CONFIRM"
    FAILED = "ERROR"
    DICTATING = "DICTATION"
    STOPPED = "STOPPED"


PHASE_COLORS = {
    Phase.IDLE: "#10b981",
    Phase.HEARING: VOICE_COLOR,
    Phase.WORKING: "#818cf8",
    Phase.CONFIRMING: "#f59e0b",
    Phase.FAILED: "#fb7185",
    Phase.DICTATING: "#c084fc",
    Phase.STOPPED: MUTED,
}


@dataclass(kw_only=True, frozen=True)
class BarView:
    voice: str
    status: str
    phase: Phase
    confirming: bool = False
    confirmation_action: str = ""
    assistant_text: str = ""
    assistant_kind: Literal["progress", "question"] | None = None
    question_id: int | None = None
    assistant_revision: int = 0
    task: str = ""
    command: str = ""
    interruption: str = ""
    box_task: str = ""
    rows: tuple[str, ...] = ()
    # The status is the reply itself, which the box shows in full.
    is_status_reply: bool = False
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
    # What the line beside the pointer says, and where the pointer was when the reply came.
    step: str = ""
    reply_point: tuple[float, float] | None = None


@dataclass(kw_only=True, frozen=True)
class BoxContent:
    title: str
    text: str
    # Where the reply begins in the text, after the lines of the task.
    reply_start: int
    needs: str


def box_content(view: BarView) -> BoxContent | None:
    """What the box over the capsule says. A confirmation has the place to itself, and a reply beside the pointer takes over from it."""
    reply = view.assistant_text
    if view.confirming or view.reply_point is not None or not (view.rows or reply):
        return None
    else:
        rows = "\n".join(view.rows)
    if view.rows and reply:
        rows += "\n\n"
    else:
        pass
    return BoxContent(
        title=view.box_task,
        text=rows + reply,
        reply_start=len(rows) if reply else 0,
        needs=reply_hint(view) if view.question_id is not None else "",
    )


def reply_view(view: BarView) -> BarView | None:
    """The view of the box beside the pointer, which has the reply alone."""
    if view.reply_point is None or not view.connected:
        return None
    else:
        return replace(view, rows=(), reply_point=None)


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


def clear_height(screen: Rectangle, capsule: Rectangle) -> float:
    """How high a box can be on the higher of the two parts of the screen over and under the capsule."""
    under = capsule[1] - screen[1]
    over = screen[1] + screen[3] - capsule[1] - capsule[3]
    return min(screen[3], max(under, over)) - 2 * SCREEN_MARGIN


def beside_pointer(
    point: tuple[float, float],
    size: tuple[float, float],
    screen: Rectangle,
    capsule: Rectangle | None,
    others: tuple[Rectangle, ...] = (),
    is_y_down: bool = False,
) -> tuple[float, float]:
    """Where a box starts: under the pointer, or on another side near an edge. It is never over the capsule, and only without room over the pointer or the other boxes."""
    x, y = point
    left, start, width, height = screen
    before = y - size[1] - POINTER_GAP
    after = y + POINTER_GAP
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
        return beside_pointer(point, size, part, None, others, is_y_down)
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


def idle_status(view: BarView) -> str:
    """How to begin, while there is nothing to report."""
    if view.mic_active:
        return "正在监听" if view.chinese else "Listening"
    else:
        return "轻点开始输入" if view.chinese else "Click to type"


def capsule_lines(view: BarView, status: str) -> tuple[str, str]:
    """The task and the step it is at, unless that is beside the pointer, or the status alone while there is no task."""
    if view.is_status_reply and status == view.status:
        status = "✓ 已完成" if view.chinese else "✓ Done"
    else:
        pass
    return (view.task, "" if view.step else status) if view.task else (status, "")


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
    if phase in (Phase.IDLE, Phase.STOPPED):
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


def one_line(text: str) -> str:
    # Half of a character pair, which a recognizer can return, is nothing a window can draw.
    drawable = text.encode("utf-8", "ignore").decode()
    line = " ".join(drawable.split())
    return line if len(line) <= LINE_CHARACTERS else cut_short(line, LINE_CHARACTERS)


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
    else:
        verb = "等待" if chinese and kind == "wait" else kind.replace("_", " ")
        description = f"{verb} {target}".strip()
    description = description.strip()
    if action.get("checkout"):
        description += "（结账页面）" if chinese else " on a checkout page"
    return (
        ("再次：" if chinese else "Again: ") if action.get("again") else ""
    ) + description


def feedback_label(status: str, chinese: bool) -> str:
    return {
        "no_effect": "屏幕未发生变化" if chinese else "No visible change",
        "skipped": "已跳过操作" if chinese else "Action skipped",
        "failed": "操作失败" if chinese else "Action failed",
    }.get(status, "正在检查操作" if chinese else "Checking the action")


def panel_anchor(
    origin: tuple[float, float],
    panel_size: tuple[float, float],
    visible_frame: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Remember a manually dragged position as a fraction of the available screen space."""
    left, bottom, width, height = visible_frame
    available_width = width - panel_size[0]
    available_height = height - panel_size[1]
    x = (origin[0] - left) / available_width if available_width > 0 else 0.5
    y = (origin[1] - bottom) / available_height if available_height > 0 else 0.5
    return max(0, min(1, x)), max(0, min(1, y))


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
        self.is_hearing = False
        self.status = "等待指令" if chinese else READY
        self.phase = Phase.IDLE
        self.confirmation_action = ""
        self.assistant_text = ""
        self.side_answer = ""
        self.assistant_kind: Literal["progress", "question"] | None = None
        self.question_id: int | None = None
        self.assistant_revision = 0
        self.task = self.command = self.pending_command = ""
        self.box_task = ""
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
        self.pointer_lock_id: int | None = None
        self.last_pointer_lock_id = -1
        self.cursor_point: tuple[float, float] | None = None
        # Whether the task has put the pointer anywhere, as it can have a place from before.
        self.has_acted = False
        self.reply_point: tuple[float, float] | None = None

    def open_box(self) -> None:
        """Called before anything goes into the box: the first thing of a task clears what an earlier one left."""
        if self.is_box_over:
            self.is_box_over = False
            self.rows, self.assistant_text, self.assistant_kind = {}, "", None
            self.reply_point = None
            self.assistant_revision += 1
        else:
            pass
        self.box_task = self.task

    def is_task_over(self) -> bool:
        return self.phase in (Phase.IDLE, Phase.FAILED, Phase.STOPPED)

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
        else:
            pass
        if kind == "assistant_message":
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
                    (message_kind == "progress" and self.question_id is None)
                    or (
                        message_kind == "question"
                        and type(question_id) is int
                        and question_id > 0
                    )
                )
            ):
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
                else:
                    reply = text.encode("utf-8", "ignore").decode()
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
                self.assistant_text, self.assistant_kind, self.question_id = (
                    "",
                    None,
                    None,
                )
                if self.phase is not Phase.CONFIRMING:
                    self.phase = Phase.WORKING
                    self.status = "继续执行…" if chinese else "Continuing…"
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
                self.has_acted = False
                self.pointer_lock_id = None
                self.mic_active = self.mic_pending = False
                self.mic_message = ""
                self.heard = self.task = self.asked_row = ""
                self.command = self.pending_command = self.pending_status = ""
                self.rows = {}
                self.is_box_over = False
                self.assistant_revision += 1
                self.is_hearing = self.is_looking = self.is_dictating = False
                self.phase = Phase.IDLE
                self.status = "等待指令" if chinese else READY
        elif kind == "mic_state" and self.connected:
            self.mic_active = event["active"]
            self.mic_pending = event.get("pending", False)
            self.mic_message = event.get("message") or ""
            if not self.mic_active and not self.mic_pending:
                self.is_hearing = False
        elif kind == "speech_started":
            self.heard, self.is_hearing = "", True
            self.pending_command = self.pending_status = ""
        elif kind == "user_text":
            self.heard = event["text"]
            # Until the router accepts a task these words can still be side talk or a progress question.
            if (
                not self.is_dictating
                and self.question_id is None
                and self.phase is not Phase.CONFIRMING
            ):
                self.pending_command = (
                    self.heard.encode("utf-8", "ignore").decode().strip()
                )
            else:
                pass
        elif kind == "speech_stopped":
            self.is_hearing = False
            # Muting cancels a partial transcript. Otherwise keep it until the router answers.
            if event.get("discarded"):
                self.pending_command = ""
            elif self.pending_status and self.is_task_over():
                self.task = ""
                self.phase, self.status = Phase.WORKING, self.pending_status
            else:
                pass
            self.pending_status = ""
        elif kind == "task":
            self.command = (
                str(event.get("text") or "").encode("utf-8", "ignore").decode().strip()
            )
            self.task = self.command
            self.has_acted = False
            self.is_looking = event["route"] == "look"
            self.phase = Phase.WORKING
            self.status = (
                ("正在观察屏幕…" if chinese else "Looking at the screen…")
                if self.is_looking
                else ("正在准备任务…" if chinese else "Preparing your request…")
            )
        elif kind == "phase":
            phase = event.get("phase")
            label = {
                "recognizing": "正在识别语音…" if chinese else "Recognizing speech…",
                "routing": (
                    "正在理解指令…" if chinese else "Understanding your request…"
                ),
                "observing": "正在观察屏幕…" if chinese else "Looking at the screen…",
                "verifying": "正在检查结果…" if chinese else "Checking the result…",
            }.get(phase)
            if (
                label
                and self.phase is not Phase.CONFIRMING
                and self.question_id is None
                and (not self.is_looking or phase in ("observing", "verifying"))
            ):
                # An unfinished utterance can be discarded without starting a request.
                if (
                    self.is_hearing
                    and self.is_task_over()
                    and not self.is_dictating
                    and phase in ("recognizing", "routing")
                ):
                    self.pending_status = label
                    return self.view()
                if self.is_task_over():
                    self.task = ""
                else:
                    pass
                self.phase, self.status = Phase.WORKING, label
        elif kind == "action_started":
            if self.is_asked_done:
                self.asked_row = ""
            else:
                pass
            self.phase = Phase.WORKING
            self.status = f"{'准备' if chinese else 'Preparing to'} {describe(event['action'], chinese)}"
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
            self.is_asked_done = True
            if status == "uncertain":
                mark = unclear
            elif status == "failed":
                mark = "执行失败：" if chinese else "Failed: "
            else:
                mark = "✓ "
            self.tell_asked(mark)
            if status == "failed":
                self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
                self.status = (
                    f"{'执行失败：' if chinese else 'Failed to '}{description}"
                )
                if event.get("message"):
                    self.status += f" · {event['message']}"
            elif self.is_looking:
                self.phase = Phase.WORKING
                self.status = f"{'步骤' if chinese else 'Step'} {event['step'] + 1} · {mark}{description}"
            else:
                self.phase, self.status = Phase.IDLE, f"{mark}{description}"
        elif kind == "action_feedback":
            self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
            label = feedback_label(str(event.get("status")), chinese)
            self.tell_asked(label + ("：" if chinese else ": "))
            self.status = (
                f"{label} · {event['message']}" if event.get("message") else label
            )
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
            self.status = f"{'已取消：' if chinese else 'Cancelled: '}{describe(event['action'], chinese)}"
        elif kind == "done":
            completed_by_action = not self.is_looking and self.status.startswith(
                ("✓ ", unclear)
            )
            self.is_looking, self.phase = False, Phase.IDLE
            answer = event.get("answer", "")
            outcome = event.get("status", "completed")
            if outcome in ("failed", "stuck"):
                self.phase = Phase.FAILED
                label = (
                    ("任务失败" if chinese else "Task failed")
                    if outcome == "failed"
                    else ("任务遇到阻碍" if chinese else "Task stuck")
                )
                self.status = f"{label} · {answer}" if answer else label
            elif answer or not completed_by_action:
                self.status = f"✓ {answer or ('已完成' if chinese else 'Done')}"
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
            )
            or event.get("terminal")
        ):
            # Note (Yanchuan Tang): words the router ignores do not stop a screen task that is running, so they do not change what the bar says of it.
            self.is_looking = False
            self.phase, self.status = (
                Phase.IDLE,
                "未识别为指令" if chinese else "Ignored: not a request",
            )
        elif kind == "stopped":
            if self.phase not in (Phase.IDLE, Phase.STOPPED) or self.is_hearing:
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
        # Note (Jinyan): Speech can mask a pending confirmation without resolving it.
        if self.phase is not Phase.CONFIRMING:
            self.confirmation_action = ""
        if (
            kind in ("task", "stopped", "done")
            or (kind == "session_state" and not self.connected)
            or (kind in ("error", "ignored") and event.get("terminal"))
        ):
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
                self.rows or self.assistant_text or self.side_answer
            )
            answer = (
                event.get("answer")
                if kind == "done" and event.get("status", "completed") == "completed"
                else None
            )
            if (
                isinstance(answer, str)
                and answer.strip()
                and not answer.startswith("Stuck:")
                and answer
                not in (
                    "The model wrote no command for this request.",
                    "The model stopped without completing the task.",
                    "The action limit was reached before the task was completed.",
                )
            ):
                if was_box_over:
                    self.open_box()
                else:
                    self.box_task = self.task
                self.assistant_text = answer.encode("utf-8", "ignore").decode()
                self.assistant_kind = "progress"
                self.reply_point = self.cursor_point if self.has_acted else None
                self.assistant_revision += 1
                self.is_box_over = True
        return self.view(pointer_press_count=press_count)

    def view(
        self, pointer_ack_id: int | None = None, pointer_press_count: int = 0
    ) -> BarView:
        # Note (Yanchuan Tang): speech holds the executor back, so hearing shows over the work it interrupts.
        if self.is_hearing:
            voice, phase = f"{one_line(self.heard)} …".lstrip(), Phase.HEARING
        elif self.is_dictating:
            voice, phase = one_line(self.heard), Phase.DICTATING
        else:
            voice, phase = one_line(self.heard), self.phase
        hide_task = self.is_hearing and self.is_task_over()
        status = (
            self.pending_status
            if hide_task and self.pending_status
            else one_line(self.status)
        )
        # While a task runs, changing the width of its command would move Stop under the pointer.
        running = bool(self.task) and not self.is_task_over()
        command = self.command if running else self.pending_command or self.command
        return BarView(
            voice=voice,
            status=status,
            phase=phase,
            confirming=self.phase is Phase.CONFIRMING,
            confirmation_action=self.confirmation_action,
            assistant_text="\n\n".join(
                filter(None, (self.side_answer, self.assistant_text))
            ),
            assistant_kind=self.assistant_kind,
            question_id=self.question_id,
            assistant_revision=self.assistant_revision,
            # The user may be asking for something new, but noise asks for nothing and brings the name back.
            task="" if hide_task else one_line(self.task),
            command="" if self.is_dictating else command,
            interruption=(
                one_line(self.pending_command)
                if running and self.phase is Phase.WORKING and self.question_id is None
                else ""
            ),
            is_status_reply=bool(self.assistant_text)
            and status == one_line(f"✓ {self.assistant_text}"),
            is_box_over=self.is_box_over,
            box_task="" if self.box_task == command else one_line(self.box_task),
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
            step=(
                status
                if self.task
                and self.has_acted
                and phase is Phase.WORKING
                and self.question_id is None
                else ""
            ),
            reply_point=self.reply_point,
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
    )
    if not view.connected:
        return None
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
                in ("toggle_mic", "stop", "end", "compose", "cancel_compose")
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
