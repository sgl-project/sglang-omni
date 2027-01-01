"""Beside the agent's pointer: one line with the current step, and then the reply, which stays where it opened."""

from __future__ import annotations

import asyncio
import io
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.bar import state
from gateway.bar.image import BarFonts, draw_step
from gateway.bar.state import (
    BOX_HEIGHT,
    BOX_WIDTH,
    LINE_HEIGHT,
    STEP_WIDTH,
    Bar,
    BarView,
    BoxDrag,
    beside_pointer,
    box_content,
    box_edges,
    clear_height,
    clear_of,
    overlap_area,
    reply_view,
)
from gateway.executor import browser
from gateway.executor.executor import Executor
from gateway.executor.options import VIEWPORT
from gateway.executor.tabs import Tabs
from patching import patch_all
from PIL import Image, ImageFont
from test_windows_bar import FakeWindows

FONTS = BarFonts(label=ImageFont.load_default(11), body=ImageFont.load_default(13.5))
SCREEN = (0, 0, 1280, 800)
CAPSULE = (360, 740, 560, 48)
TASK = {"type": "task", "text": "整理报告", "route": "look"}
PROGRESS = {"type": "assistant_message", "kind": "progress", "text": "甲：好了"}
QUESTION = {"type": "assistant_message", "kind": "question", "id": 1, "text": "哪份？"}
LONG = "这一句话很长，需要换行。" * 120


def click(x: float, y: float) -> dict[str, object]:
    action = {"action": "click", "element": "发送"}
    return {"type": "action", "step": 0, "action": action, "desktop_point": [x, y]}


def done(answer: str) -> dict[str, object]:
    return {"type": "done", "answer": answer}


class Session:
    def __init__(self, **connection: object) -> None:
        self.bar = Bar(chinese=True)
        self.view = self.bar.apply(
            {"type": "session_state", "connected": True, **connection}
        )

    def follow(self, *events: dict[str, object]) -> BarView:
        for event in events:
            self.view = self.bar.apply(event)
        return self.view


def test_the_step_is_beside_the_pointer_from_the_start_of_the_task() -> None:
    """It used to wait for the first action, and the pointer known from the connection can be an old place."""
    session = Session(desktop_point=[90, 90])
    view = session.follow(TASK)
    assert view.step == "步骤 1 · 正在观察屏幕…" and not view.has_acted
    started = {"type": "action_started", "step": 0, "action": {"action": "wait"}}
    assert session.follow(started).step == "步骤 1 · 准备 等待"
    view = session.follow(click(500, 300))
    assert view.step == "步骤 1 · ✓ 点击 发送" and view.has_acted
    assert view.cursor_point == (500, 300)
    view = session.follow({"type": "phase", "phase": "observing"})
    assert view.step == "步骤 2 · 正在观察屏幕…"
    # An error of the voice is no step.
    assert session.follow({"type": "error", "message": "E", "terminal": False}).step
    for event in (
        {"type": "speech_started"},
        {"type": "confirm_request", "action": {"action": "click", "target": "发送"}},
        QUESTION,
        done("好了。"),
        {"type": "stopped", "reason": "key"},
    ):
        session = Session()
        assert session.follow(TASK, click(500, 300), event).step == "", event


def test_speech_without_a_task_shows_no_step_beside_the_pointer() -> None:
    session = Session()
    session.follow(TASK, click(500, 300), done("好了。"))
    for event in (
        {"type": "speech_started"},
        {"type": "speech_stopped"},
        {"type": "phase", "phase": "recognizing"},
        {"type": "phase", "phase": "routing"},
        {"type": "ignored"},
    ):
        assert session.follow(event).step == "", event
    assert session.view.reply_point == (500, 300)


@pytest.mark.parametrize(
    "event, text",
    [
        ({**PROGRESS, "text": "乙：好了"}, "甲：好了\n乙：好了"),
        (
            {**PROGRESS, "text": "还要一会儿", "requested": True},
            "甲：好了\n\n还要一会儿",
        ),
        (QUESTION, "甲：好了\n\n哪份？"),
        (done("报告好了。"), "甲：好了\n\n报告好了。"),
        (
            {"type": "done", "status": "stuck", "answer": "E"},
            "甲：好了\n\n任务遇到阻碍 · E",
        ),
        ({"type": "error", "message": "E", "terminal": True}, "甲：好了\n\nE"),
        ({"type": "stopped", "reason": "key"}, "甲：好了"),
    ],
)
def test_all_that_the_user_should_read_is_in_one_caption_beside_the_pointer(
    event: dict[str, object], text: str
) -> None:
    session = Session()
    view = session.follow(TASK, PROGRESS)
    assert reply_view(view) is None and box_content(view).text == "甲：好了"
    view = session.follow(click(500, 300))
    assert view.reply_point == (500, 300) and box_content(view) is None
    assert session.follow(click(200, 100)).reply_point == (200, 100)
    view = session.follow(event)
    assert view.reply_point == (200, 100) and box_content(view) is None
    caption = box_content(reply_view(view))
    assert (caption.title, caption.text) == ("", text)
    assert bool(caption.needs) is (event is QUESTION)


def test_the_caption_stays_until_the_next_task_has_something_to_say() -> None:
    session = Session()
    before = session.follow(TASK, click(500, 300), done("报告好了。"))
    caption = box_content(reply_view(before))
    view = session.follow({**TASK, "text": "下一个"}, click(20, 20))
    assert view.reply_point == (500, 300) and view.box_id == before.box_id
    assert box_content(reply_view(view)) == replace(caption, title=TASK["text"])
    view = session.follow(PROGRESS)
    assert view.reply_point == (20, 20) and view.box_id > before.box_id
    assert box_content(reply_view(view)).text == "甲：好了"
    view = session.follow({"type": "session_state", "connected": False})
    assert reply_view(view) is None and view.step == ""


@pytest.mark.parametrize("connection", [{}, {"desktop_point": [90, 90]}])
def test_a_reply_without_an_action_opens_over_the_capsule(
    connection: dict[str, object],
) -> None:
    """macOS puts the pointer somewhere at the start, but nothing was done there."""
    session = Session(**connection)
    view = session.follow(TASK, done("今天晴。"))
    assert reply_view(view) is None and box_content(view).text == "今天晴。"
    # It does not jump to the pointer of the next task.
    view = session.follow(TASK, click(500, 300))
    assert reply_view(view) is None and box_content(view).text == "今天晴。"
    # An action of an earlier task is no place for this one.
    view = session.follow(done("好了。"), TASK, done("五点。"))
    assert reply_view(view) is None and box_content(view).text == "五点。"


@pytest.mark.parametrize("is_y_down", [True, False])
@pytest.mark.parametrize("size", [(340, 240), (900, 700), (120, 32)])
def test_what_opens_beside_the_pointer_is_on_the_screen_and_off_the_capsule(
    size: tuple[float, float], is_y_down: bool
) -> None:
    for capsule in (CAPSULE, (360, 12, 560, 48), (100, 376, 560, 48)):
        width = size[0]
        height = min(size[1], clear_height(SCREEN, capsule))
        for x in range(0, 1281, 80):
            for y in range(0, 801, 40):
                left, start = beside_pointer(
                    (x, y), (width, height), SCREEN, capsule, (), is_y_down
                )
                box = left, start, width, height
                assert 0 <= left <= 1280 - width and 0 <= start <= 800 - height
                assert not overlap_area(box, capsule), (x, y, capsule)
                if size != (900, 700):
                    assert not overlap_area(box, (x - 5, y - 5, 10, 10)), (x, y)
                else:
                    pass


def test_the_reply_changes_sides_near_an_edge_and_leaves_other_boxes_free() -> None:
    def place(x: float, y: float, *others: tuple[float, ...]) -> tuple[float, float]:
        return beside_pointer((x, y), (340, 240), SCREEN, CAPSULE, others, True)

    assert place(400, 300) == (418, 318)
    assert place(1200, 300) == (842, 318)
    assert place(400, 700) == (418, 442)
    assert place(1200, 700) == (842, 442)
    assert place(400, 300, (420, 400, 100, 100)) == (42, 318)
    # AppKit counts from the bottom, and there too the place under the pointer comes first.
    assert beside_pointer((400, 500), (340, 240), SCREEN, None) == (418, 242)


@pytest.mark.parametrize(
    "point, edges",
    [
        ((2, 100), (-1, 0)),
        ((338, 100), (1, 0)),
        ((170, 2), (0, -1)),
        ((170, 238), (0, 1)),
        ((335, 235), (1, 1)),
        ((170, 100), None),
    ],
)
def test_all_four_sides_of_the_reply_can_be_dragged(
    point: tuple[float, float], edges: tuple[int, int] | None
) -> None:
    assert box_edges(point, (340, 240), 0) == edges


@pytest.mark.parametrize(
    "edges, moved, size, down, up",
    [
        ((1, 0), (60, 9), (400, 240), (300, 200), (300, 200)),
        ((-1, 0), (-60, 9), (400, 240), (240, 200), (240, 200)),
        ((0, -1), (9, -40), (340, 280), (300, 160), (300, 160)),
        ((1, 1), (60, 40), (400, 280), (300, 200), (300, 200)),
        ((-1, -1), (900, 900), (340, 120), (300, 320), (300, 320)),
        ((1, 0), (9000, 0), (980, 240), (300, 200), (300, 200)),
        ((0, 0), (30, -20), (340, 240), (330, 180), (330, 180)),
    ],
)
def test_the_sides_of_the_reply_that_are_not_dragged_stay(
    edges: tuple[int, int],
    moved: tuple[float, float],
    size: tuple[float, float],
    down: tuple[float, float],
    up: tuple[float, float],
) -> None:
    drag = BoxDrag(
        size=(340, 240),
        frame=(300, 200, 340, 240),
        edges=edges,
        pointer=(500, 300),
        center=None,
        screen=SCREEN,
        minimum_width=340,
    )
    pointer = 500 + moved[0], 300 + moved[1]
    assert drag.size_at(pointer) == size
    assert drag.origin_at(pointer, size, True) == down
    assert drag.origin_at(pointer, size) == up
    if edges == (1, 0):
        # A wider text has fewer lines, and its first one stays where it is.
        assert drag.origin_at(pointer, (size[0], 200), True) == (300, 200)
        assert drag.origin_at(pointer, (size[0], 200)) == (300, 240)
    else:
        pass


def test_the_step_is_one_short_line() -> None:
    short = draw_step("点击 发送", 1.5, FONTS)
    long = draw_step("点击 " + "很长的名字" * 40, 1.5, FONTS)
    assert short.height == long.height
    assert short.width < long.width <= STEP_WIDTH * 1.5


def test_the_windows_caption_follows_the_agent_but_not_away_from_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption, step = windows.reply, windows.step
    pointer = windows.root.winfo_pointerxy

    def show(*events: dict[str, object]) -> tuple[int, int]:
        for event in events:
            windows.show(session.follow(event))
        return caption.frame[:2]

    def script() -> None:
        windows.show(session.view)
        # The line with the step is beside the pointer of the user until the agent acts.
        show(TASK)
        assert step.is_shown and step.frame[:2] == (23, 23)
        pointer.return_value = 600, 200
        windows.polls.pop()()
        assert step.frame[:2] == (618, 218)
        show(PROGRESS)
        assert not caption.is_shown
        assert show(click(400, 300)) == (418, 358) and caption.is_shown
        # The step has its place between the two.
        assert step.frame[:2] == (418, 318)
        assert show(click(200, 100)) == (218, 158)
        # The user reads it, and it goes on once they are done.
        pointer.return_value = 300, 170
        assert show(click(600, 300)) == (218, 158)
        pointer.return_value = 5, 5
        windows.polls.pop()()
        assert caption.frame[:2] == (618, 358)
        # A click of the agent under the caption takes the pointer there, and that is not the user.
        pointer.return_value = 660, 370
        assert show(click(660, 370)) == (678, 428)
        # Once moved by hand it stays for the rest of the task.
        pointer.return_value = 5, 5
        caption.pull((900, 440), (500, 240))
        assert show(click(300, 200), done("好了。")) == (278, 228)
        assert show(TASK, click(100, 100)) == (278, 228)
        assert show(PROGRESS) == (118, 158)
        # Only a question cannot be closed.
        before = windows.places[-1]
        show(QUESTION)
        # It is not over the capsule as well.
        assert windows.places[-1] == before
        left, top, width, _ = caption.frame
        caption.pull((left + width - 28, top + 28), (left + width - 28, top + 28))
        assert caption.is_shown
        show({"type": "question_answered", "id": 1})
        left, top, width, _ = caption.frame
        caption.pull((left + width - 28, top + 28), (left + width - 28, top + 28))
        assert not caption.is_shown
        show(click(500, 500))
        assert not caption.is_shown
        show({"type": "error", "message": "E", "terminal": True})
        assert caption.is_shown

    windows.run(script)


@pytest.mark.parametrize(
    "box, expected",
    [
        ((300, 100, 340, 200), (300, 100)),
        ((300, 500, 340, 200), (300, 392)),
        ((300, 630, 340, 200), (300, 652)),
        ((0, 520, 200, 380), (0, 520)),
        ((150, 100, 180, 700), (12, 100)),
        # No side has the room.
        ((190, 100, 200, 700), (190, 100)),
    ],
)
def test_a_caption_that_stays_makes_way_for_the_capsule(
    box: tuple[float, ...], expected: tuple[float, float]
) -> None:
    assert clear_of(box, (0, 0, 1000, 900), (200, 600, 700, 44)) == expected


def test_the_windows_caption_makes_way_for_long_live_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption = windows.reply

    def show(*events: dict[str, object]) -> None:
        for event in events:
            windows.show(session.follow(event))

    def script() -> None:
        windows.show(session.view)
        show(TASK, click(400, 300), done("好了。"))
        left, top, _, height = caption.frame
        capsule_top = windows.places[-1][1]
        near = capsule_top - height - 1
        caption.pull((left + 60, top + 14), (left + 60, top + 14 + near - top))
        assert caption.frame[1] == near
        words = {"type": "speech_preview", "text": "核对日期和编号，" * 24}
        show({"type": "speech_started"}, words)
        assert windows.places[-1][1] < near + height
        assert caption.frame[1] + caption.frame[3] == windows.places[-1][1] - 8

    windows.run(script)


@pytest.mark.parametrize("y", [300, 380, 430])
def test_a_windows_caption_that_grows_does_not_cover_the_capsule(
    monkeypatch: pytest.MonkeyPatch, y: float
) -> None:
    """The newest lines went over the bar, which was under the caption and could not be used."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption = windows.reply

    def script() -> None:
        windows.show(session.follow(TASK, click(640, y)))
        tops = []
        for lines in range(1, 12):
            text = "\n".join(["核对日期和编号"] * lines)
            windows.show(session.follow({**PROGRESS, "text": text}))
            left, top, width, height = caption.frame
            bar_left, bar_top = windows.places[-1]
            assert left < bar_left + windows.size[0] and bar_left < left + width
            assert top + height <= bar_top
            tops.append(top)
        assert tops[-1] < tops[0]

    windows.run(script)


@pytest.mark.parametrize("place", ["blank", "scroller", "beside the cross"])
@pytest.mark.parametrize(
    "events",
    [
        [done("好了。")],
        [done(LONG)],
        [PROGRESS],
        [done("好了。"), {**TASK, "text": "下一个"}],
        [QUESTION],
        [PROGRESS, {"type": "speech_started"}],
    ],
)
def test_the_windows_caption_is_dragged_at_any_empty_place(
    monkeypatch: pytest.MonkeyPatch, events: list[dict[str, object]], place: str
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption = windows.reply

    def script() -> None:
        for event in (TASK, click(400, 300), *events):
            windows.show(session.follow(event))
        left, top, width, height = caption.frame
        x, y = {
            "blank": (left + width // 2, top + height - 8),
            "scroller": (left + width - 7, top + height // 2),
            "beside the cross": (left + width - 48, top + 28),
        }[place]
        caption.pull((x, y), (x - 70, y + 30))
        assert caption.frame == (left - 70, top + 30, width, height)

    windows.run(script)


@pytest.mark.parametrize("ending", [[{"type": "stopped", "reason": "key"}], []])
def test_a_caption_that_left_nothing_does_not_hold_the_place_of_the_next(
    monkeypatch: pytest.MonkeyPatch, ending: list[dict[str, object]]
) -> None:
    """The answer of the next task opened where the user had dragged a question that was gone."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    windows.root.winfo_pointerxy.return_value = 5, 5
    session = Session()
    caption = windows.reply

    def show(*events: dict[str, object]) -> None:
        for event in events:
            windows.show(session.follow(event))

    def script() -> None:
        show(TASK, click(400, 300), QUESTION)
        left, top, *_ = caption.frame
        caption.pull((left + 60, top + 28), (left - 100, top - 100))
        show(*ending, {**TASK, "text": "下一个"})
        assert not caption.is_shown
        show(click(600, 200), done("好了。"))
        assert caption.frame[:2] == (618, 258)

    windows.run(script)


def test_the_caption_over_the_capsule_leaves_the_hand_of_the_user_at_the_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first click of the agent took the caption to the pointer while the user dragged it."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()

    def script() -> None:
        for event in (TASK, PROGRESS):
            windows.show(session.follow(event))
        left, top = windows.places[-1]
        press = SimpleNamespace(x=60, y=24, x_root=left + 60, y_root=top + 24)
        windows.handlers["<ButtonPress-1>"](press)
        moved = SimpleNamespace(x=60, y=24, x_root=left + 60, y_root=top - 16)
        windows.handlers["<B1-Motion>"](moved)
        windows.show(session.follow(click(400, 300)))
        assert not windows.reply.is_shown
        assert windows.places[-1] == (left, top - 40)
        windows.handlers["<B1-Motion>"](press)
        assert windows.places[-1] == (left, top)
        windows.handlers["<ButtonRelease-1>"](press)
        windows.polls.pop()()
        assert windows.reply.is_shown and windows.reply.frame[:2] == (418, 358)

    windows.run(script)


def test_the_caption_beside_the_pointer_leaves_the_hand_of_the_user_at_the_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption = windows.reply

    def script() -> None:
        for event in (TASK, click(400, 300), PROGRESS):
            windows.show(session.follow(event))
        height = windows.places[-1][1]
        left, top, *_ = caption.frame
        caption.mouse("<ButtonPress-1>", left + 60, top + 24)
        caption.mouse("<B1-Motion>", left + 50, top + 24)
        for event in ({**TASK, "text": "下一个"}, PROGRESS):
            windows.show(session.follow(event))
        assert session.follow(PROGRESS).reply_point is None
        assert caption.is_shown and windows.places[-1][1] == height
        caption.mouse("<B1-Motion>", left + 40, top + 34)
        assert caption.frame[:2] == (left - 20, top + 10)
        caption.mouse("<ButtonRelease-1>", left + 40, top + 34)
        windows.polls.pop()()
        assert not caption.is_shown and windows.places[-1][1] < height

    windows.run(script)


def test_the_caption_of_another_task_stays_in_the_hand_of_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    caption = windows.reply

    def script() -> None:
        for event in (TASK, click(400, 300), PROGRESS):
            windows.show(session.follow(event))
        left, top, *_ = caption.frame
        caption.mouse("<ButtonPress-1>", left + 60, top + 24)
        caption.mouse("<B1-Motion>", left + 50, top + 24)
        for event in (done("好了。"), TASK, click(600, 200), PROGRESS):
            windows.show(session.follow(event))
        assert caption.frame[:2] == (left - 10, top)
        caption.mouse("<B1-Motion>", left + 40, top + 34)
        caption.mouse("<ButtonRelease-1>", left + 40, top + 34)
        assert caption.frame[:2] == (left - 20, top + 10)

    windows.run(script)


def test_the_windows_reply_stays_where_it_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    # A low box leaves room to move it.
    monkeypatch.setattr(state, "BOX_MOST_HEIGHT", BOX_HEIGHT)
    session = Session()
    reply, step = windows.reply, windows.step
    through = windows.module.CLICK_THROUGH

    def show(*events: dict[str, object]) -> None:
        for event in events:
            windows.show(session.follow(event))

    def script() -> None:
        assert not reply.is_shown and not step.is_shown
        windows.show(session.view)
        show(TASK, click(400, 300))
        assert step.is_shown and step.frame[:2] == (418, 318)
        assert step.style & through
        show(click(200, 100))
        assert step.frame[:2] == (218, 118)
        # The pointer lock is for windows that take clicks, and the line never does.
        show({"type": "pointer_lock", "id": 1}, {"type": "pointer_unlock", "id": 1})
        assert step.is_shown and step.style & through
        show(done(LONG))
        assert not step.is_shown and reply.is_shown
        assert reply.frame[:3] == (218, 158, BOX_WIDTH)
        assert BOX_HEIGHT - 20 <= reply.frame[3] <= BOX_HEIGHT
        assert not reply.style & through
        first = reply.picture
        reply.handlers["<MouseWheel>"](type("Wheel", (), {"delta": 120}))
        assert reply.picture != first
        opened = reply.frame
        scrolled = reply.picture
        show({**TASK, "text": "下一个"}, click(900, 500))
        assert reply.picture != scrolled
        assert reply.frame == opened and step.is_shown
        show({"type": "pointer_lock", "id": 2})
        assert reply.style & through
        reply.pull((300, 200), (400, 300))
        assert reply.frame == opened
        show({"type": "pointer_unlock", "id": 2})
        assert not reply.style & through and reply.frame == opened

    windows.run(script)


@pytest.mark.parametrize("is_beside_pointer", [True, False])
def test_the_windows_reply_goes_after_the_chosen_seconds_unless_it_is_read(
    monkeypatch: pytest.MonkeyPatch, is_beside_pointer: bool
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["windows", "--controls", "--reply-seconds", "5"])
    clock = Mock(monotonic=Mock(return_value=100.0))
    monkeypatch.setattr(windows.module, "time", clock)
    drawn: list[bool] = []
    original = windows.module.draw_base

    def draw(*args: object, **options: object) -> Image.Image:
        drawn.append(options["box"] is not None)
        return original(*args, **options)

    monkeypatch.setattr(windows.module, "draw_base", draw)
    session = Session()
    windows.root.winfo_pointerxy.return_value = 5, 5

    def wait(seconds: float) -> bool:
        """Whether the reply is on the screen then."""
        clock.monotonic.return_value += seconds
        windows.polls.pop()()
        return windows.reply.is_shown if is_beside_pointer else drawn[-1]

    def script() -> None:
        actions = [click(300, 200)] if is_beside_pointer else []
        windows.show(session.follow(TASK, *actions, done("报告好了。")))
        assert wait(4.9)
        windows.root.winfo_pointerxy.return_value = (
            (330, 270) if is_beside_pointer else (640, 530)
        )
        assert wait(100)
        windows.root.winfo_pointerxy.return_value = 5, 5
        assert wait(4.9) and not wait(0.2) and not wait(100)
        windows.show(session.follow(TASK, *actions, done("又好了。")))
        assert wait(1)

    windows.run(script)


def test_the_windows_reply_is_moved_resized_and_closed_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    # A low box leaves room to move it.
    monkeypatch.setattr(state, "BOX_MOST_HEIGHT", BOX_HEIGHT)
    session = Session()
    reply = windows.reply

    def show(*events: dict[str, object]) -> None:
        for event in events:
            windows.show(session.follow(event))

    def script() -> None:
        windows.show(session.view)
        # The bar is out of the way at the lower left.
        windows.mouse("<ButtonPress-1>", 300, 90)
        windows.mouse("<B1-Motion>", -5000, 5000)
        windows.mouse("<ButtonRelease-1>", 300, 90)
        windows.field.close.reset_mock()
        show(TASK, click(1200, 300), done(LONG))
        left, top, width, height = reply.frame
        assert (left, top) == (674, 358)
        windows.sent()
        # Under the last line, as a drag of the text selects it.
        blank = top + height - 8
        reply.pull((left + 100, blank), (left, blank - 50))
        assert reply.frame == (left - 100, top - 50, width, height)
        reply.pull((left, blank - 50), (left + 9000, blank + 9000))
        assert reply.frame == (1280 - width, 800 - height, width, height)
        reply.pull((1100, 792), (700, 392))
        left, top, *_ = reply.frame
        reply.mouse("<Motion>", left + width - 2, top + height - 2)
        assert reply.tk.configure.call_args.kwargs == {"cursor": "size_nw_se"}
        reply.pull(
            (left + width - 2, top + height - 2), (left + width + 98, top + height + 58)
        )
        assert reply.frame == (left, top, width + 100, height + 60)
        reply.pull((left + 2, top + 100), (left - 58, top + 100))
        assert reply.frame == (left - 60, top, width + 160, height + 60)
        # Nothing done to the reply reaches the capsule or the gateway.
        assert windows.sent() == [] and not windows.field.close.called
        placed = reply.frame
        show({**TASK, "text": "下一个"})
        assert reply.frame == placed
        right = placed[0] + placed[2]
        reply.pull((right - 28, top + 28), (right - 28, top + 28))
        assert not reply.is_shown
        windows.root.winfo_pointerxy.return_value = 5, 5
        show(click(300, 200))
        assert not reply.is_shown
        # The next reply is beside the pointer again and has the chosen size.
        show(done(LONG))
        assert reply.is_shown
        assert reply.frame == (318, 8, width + 160, height + 60)
        # The caption of the next task goes over the capsule when the drag ends.
        reply.mouse("<ButtonPress-1>", 400, 300)
        show(TASK, PROGRESS)
        assert reply.is_shown
        reply.mouse("<ButtonRelease-1>", 400, 300)
        windows.polls.pop()()
        assert not reply.is_shown
        reply.mouse("<B1-Motion>", 500, 400)
        reply.mouse("<ButtonRelease-1>", 500, 400)
        assert not reply.is_shown

    windows.run(script)


@pytest.mark.parametrize("y", [60, 420, 640])
def test_a_reply_is_typed_out_beside_the_pointer_without_a_jump(
    monkeypatch: pytest.MonkeyPatch, y: float
) -> None:
    """The summary of 12 mails showed all at once, in a box of the height of an old error."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch, types_replies=True)
    clock = Mock(monotonic=Mock(return_value=100.0))
    monkeypatch.setattr(windows.module, "time", clock)
    session = Session()
    frames = []

    def script() -> None:
        windows.show(session.follow(TASK, click(600, y), done(LONG)))
        for _ in range(170):
            frames.append(windows.reply.frame)
            _, top, _, height = windows.reply.frame
            request = windows.request.frame
            assert (
                top + height <= windows.places[-1][1] or top >= request[1] + request[3]
            )
            clock.monotonic.return_value += 0.1
            windows.polls.pop()()

    windows.run(script)
    heights = [frame[3] for frame in frames]
    assert heights[0] < 100 and heights[-1] == pytest.approx(480, abs=LINE_HEIGHT)
    # One line at a time, and the box moves only as far as it has grown.
    hops = 0
    for (left, top, _, height), (next_left, next_top, _, next_height) in zip(
        frames, frames[1:]
    ):
        assert 0 <= next_height - height <= LINE_HEIGHT and next_left == left
        hops += abs(next_top - top) > LINE_HEIGHT
    # There is no room for it under the bar, so it goes over the bar once.
    assert hops == (y == 640)


@pytest.mark.parametrize("edge_offset", [-2, -60])
def test_a_drag_that_the_agent_interrupts_does_not_close_the_windows_reply(
    monkeypatch: pytest.MonkeyPatch, edge_offset: int
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    reply = windows.reply

    def script() -> None:
        windows.show(session.follow(TASK, click(300, 200), done(LONG)))
        left, top, width, _ = reply.frame
        right = left + width
        reply.mouse("<ButtonPress-1>", right + edge_offset, top + 18)
        reply.mouse("<B1-Motion>", right + edge_offset + 1, top + 18)
        for kind in ("pointer_lock", "pointer_unlock"):
            windows.show(session.follow({"type": kind, "id": 1}))
        left, top, width, _ = reply.frame
        cross = left + width - 28, top + 28
        reply.mouse("<ButtonRelease-1>", *cross)
        assert reply.is_shown
        # Nor does a press on the cross of the reply before.
        reply.mouse("<ButtonPress-1>", *cross)
        windows.show(session.follow(TASK, click(300, 200), done(LONG * 2)))
        left, top, width, _ = reply.frame
        cross = left + width - 28, top + 28
        reply.mouse("<ButtonRelease-1>", *cross)
        assert reply.is_shown
        reply.pull(cross, cross)
        assert not reply.is_shown

    windows.run(script)


def test_resizing_the_windows_reply_wraps_its_text_once_for_each_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    layouts = Mock(side_effect=windows.module.box_layout)
    monkeypatch.setattr(windows.module, "box_layout", layouts)

    def script() -> None:
        windows.show(session.follow(TASK, click(300, 200), done(LONG)))
        left, top, width, height = windows.reply.frame
        layouts.reset_mock()
        corner = left + width - 2, top + height - 2
        windows.reply.pull(corner, (corner[0] + 40, corner[1]), (corner[0] + 80, 500))
        assert windows.reply.frame[2] == width + 80
        assert layouts.call_count == 2

    windows.run(script)


def test_a_capsule_in_the_middle_makes_only_the_first_reply_lower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()

    def script() -> None:
        windows.show(session.view)
        windows.mouse("<ButtonPress-1>", 300, 90)
        windows.mouse("<B1-Motion>", 300, 900)
        windows.mouse("<ButtonRelease-1>", 300, 90)
        windows.show(session.follow(TASK, click(300, 200), done(LONG * 4)))
        left, top, width, height = windows.reply.frame
        windows.reply.pull((left + 100, top + height - 1), (left + 100, top + 519))
        tall = windows.reply.frame[3]
        assert tall > 500
        x, y = windows.places[-1]
        windows.mouse("<ButtonPress-1>", 300, 90)
        windows.mouse("<B1-Motion>", 300, 90 - 160)
        windows.mouse("<ButtonRelease-1>", 300, 90)
        windows.show(session.follow(TASK, click(300, 200), done(LONG * 5)))
        assert windows.reply.frame[3] < 420
        windows.mouse("<ButtonPress-1>", 300, 90)
        windows.mouse("<B1-Motion>", 300, 90 + 160)
        windows.mouse("<ButtonRelease-1>", 300, 90)
        assert windows.places[-1] == (x, y)
        windows.show(session.follow(TASK, click(300, 200), done(LONG * 6)))
        assert windows.reply.frame[3] == tall

    windows.run(script)


def test_the_windows_box_leaves_the_reply_to_the_window_beside_the_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    session = Session()
    texts: list[str] = []
    original = windows.module.box_layout

    def lay_out(view: BarView, *args: object) -> object:
        content = box_content(view)
        texts.append(content.text if content is not None else "")
        return original(view, *args)

    monkeypatch.setattr(windows.module, "box_layout", lay_out)

    def script() -> None:
        windows.show(session.follow(TASK, PROGRESS, click(300, 200)))
        assert texts[0] == "" and set(texts[1:]) == {"甲：好了"}
        texts.clear()
        windows.show(session.follow(done("报告好了。")))
        assert texts[0] == "" and set(texts[1:]) == {"甲：好了\n\n报告好了。"}
        # Before the first action a question is over the capsule only.
        windows.show(session.follow(TASK, QUESTION))
        assert not windows.reply.is_shown and texts[-1] == "哪份？"
        windows.show(replace(session.view, connected=False))
        assert not windows.reply.is_shown

    windows.run(script)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_the_bar_hears_where_the_agent_puts_the_windows_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.desktop import windows as desktop

    controller = Mock()
    monkeypatch.setattr(desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(desktop.ImageGrab, "grab", lambda: Mock(size=(2560, 1600)))
    for name, value in (("DESKTOP", True), ("MACOS", False), ("CLIENT", False)):
        patch_all(monkeypatch, "executor", name, value)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    shot = io.BytesIO()
    Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), "white").save(
        shot, "JPEG"
    )
    page = Mock(
        mouse=desktop.DesktopMouse(),
        foreground=Mock(return_value=1),
        screenshot=AsyncMock(return_value=shot.getvalue()),
        page_ready=AsyncMock(return_value=False),
        elements=AsyncMock(return_value=[]),
    )
    emit = AsyncMock()
    agent = Executor("", "test", Tabs([page]), emit, AsyncMock(return_value=True))
    agent.allowed = AsyncMock(return_value=True)
    agent.screen_note = AsyncMock(return_value="")
    agent.execute = AsyncMock(return_value=None)
    actions = iter(
        [
            {"action": "drag", "x": 100, "y": 200, "to_x": 800, "to_y": 900},
            {"action": "scroll", "dy": 30},
            {"action": "done", "answer": "finished"},
        ]
    )

    async def ask_model(*args: object):
        action = next(actions)
        yield action, action["action"]

    monkeypatch.setattr(agent, "ask_model", ask_model)
    agent.may_act.set()
    asyncio.run(agent.run("Drag and scroll"))
    points = [
        (event["desktop_point"], event["desktop_end_point"])
        for event in (call.args[0] for call in emit.await_args_list)
        if event["type"] == "action"
    ]
    assert points == [((256, 320), (2048, 1440)), (None, None)]
    page.mouse.move(VIEWPORT["width"] / 10, VIEWPORT["height"] / 5)
    assert controller.position == points[0][0]
