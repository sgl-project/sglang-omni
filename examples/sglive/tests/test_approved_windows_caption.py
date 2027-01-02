"""The captions on Windows, which are the same as on a Mac (test_approved_caption.py).

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission. test_windows_copy.py
has those of selecting and copying, and it is locked in the same way.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from gateway.bar.state import GAP, Bar, overlap_area
from test_beside_pointer import TASK, click
from test_windows_bar import FakeWindows

CONNECTED = {"type": "session_state", "connected": True}
MAILS = [f"{number}. 第{number}封邮件需要你处理" for number in range(1, 14)]
REPLY = "\n".join(MAILS)
LONG = "\n".join(f"{number}. 促销邮件，可以不看" for number in range(1, 60))
# 60% of a screen of 800.
MOST_HEIGHT = 480


def without_breaks(text: str) -> str:
    return text.replace("\n", "")


class Desktop:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, is_over: bool) -> None:
        pytest.importorskip("tkinter")
        self.is_over = is_over
        self.windows = FakeWindows(monkeypatch, types_replies=True)
        self.bar = Bar(chinese=True)
        self.now = 1000.0
        self.drawn: dict[str, object] = {}
        monkeypatch.setattr(self.windows.module.time, "monotonic", lambda: self.now)
        original = self.windows.module.draw_base

        def draw(view, scale, fonts, **options):
            if options.get("box") is not None:
                self.drawn = options
            else:
                pass
            return original(view, scale, fonts, **options)

        monkeypatch.setattr(self.windows.module, "draw_base", draw)

    def start(self) -> None:
        self.event(CONNECTED, TASK)
        if self.is_over:
            pass
        else:
            self.event(click(400, 300))

    def event(self, *events: dict[str, object]) -> None:
        for event in events:
            self.windows.show(self.bar.apply(event))

    def say(self, text: str) -> None:
        event = {"type": "assistant_message", "kind": "progress", "text": text}
        self.event(event | {"requested": True})

    def tick(self, seconds: float) -> None:
        self.now += seconds
        self.windows.polls.pop()()

    @property
    def text(self) -> str:
        return self.drawn["box"].text

    @property
    def height(self) -> int:
        return round(self.drawn["box"].height)

    @property
    def shown(self) -> str:
        box, first = self.drawn["box"], self.drawn["first_line"]
        return without_breaks("".join(box.lines[first : first + box.visible_lines]))

    def wheel(self, delta: int) -> None:
        window = self.windows if self.is_over else self.windows.reply
        for _ in range(60):
            window.handlers["<MouseWheel>"](SimpleNamespace(delta=delta, x=100, y=60))


@pytest.fixture(params=[False, True], ids=["beside the pointer", "over the bar"])
def desktop(monkeypatch: pytest.MonkeyPatch, request) -> Desktop:
    return Desktop(monkeypatch, request.param)


def test_the_caption_is_as_high_as_its_text(desktop: Desktop) -> None:
    def script() -> None:
        desktop.start()
        for lines in (1, 4, 13):
            text = "\n".join(MAILS[:lines])
            desktop.say(text)
            desktop.tick(60)
            assert desktop.text == text
            assert desktop.height == 32 + 24 * lines
            assert desktop.drawn["box"].last_first_line == 0

    desktop.windows.run(script)


def test_a_reply_is_typed_at_a_steady_pace_and_grows_line_by_line(
    desktop: Desktop,
) -> None:
    def script() -> None:
        desktop.start()
        bottom = desktop.windows.places[-1][1] + desktop.windows.size[1]
        desktop.say(REPLY)
        began, heights = desktop.now, [desktop.height]
        while desktop.text != REPLY:
            desktop.tick(0.05)
            typed = len(desktop.text)
            assert abs(typed - min(len(REPLY), 100 * (desktop.now - began))) <= 2
            assert REPLY.startswith(desktop.text)
            assert desktop.height == 32 + 24 * (desktop.text.count("\n") + 1)
            heights.append(desktop.height)
            # The bar stays where it is while the caption grows.
            assert desktop.windows.places[-1][1] + desktop.windows.size[1] == bottom
        assert heights == sorted(heights) and len(set(heights)) == len(MAILS)
        assert desktop.now - began == pytest.approx(len(REPLY) / 100, abs=0.1)

    desktop.windows.run(script)


@pytest.mark.parametrize("kind", ["question", "error"])
def test_a_question_and_an_error_show_at_once(desktop: Desktop, kind: str) -> None:
    def script() -> None:
        desktop.start()
        if kind == "question":
            event = {"type": "assistant_message", "kind": "question", "id": 1}
            desktop.event(event | {"text": LONG})
            assert desktop.text == LONG
        else:
            desktop.say(REPLY)
            reason = "日历打不开，它一直停在登录页面，请先登录再试一次。"
            desktop.event({"type": "done", "status": "stuck", "answer": reason})
            assert desktop.text == f"任务遇到阻碍 · {reason}"

    desktop.windows.run(script)


def test_a_very_long_reply_shows_its_end_and_scrolls(desktop: Desktop) -> None:
    def script() -> None:
        desktop.start()
        desktop.say(LONG)
        while desktop.text != LONG:
            desktop.tick(0.5)
            assert without_breaks(desktop.text).endswith(desktop.shown)
            assert desktop.height <= MOST_HEIGHT
        assert desktop.height == MOST_HEIGHT
        desktop.wheel(120)
        assert without_breaks(LONG).startswith(desktop.shown)
        # The work goes on, and the user stays at the start.
        desktop.event({"type": "phase", "phase": "observing"})
        desktop.tick(1)
        assert without_breaks(LONG).startswith(desktop.shown)
        desktop.wheel(-120)
        assert without_breaks(LONG).endswith(desktop.shown)

    desktop.windows.run(script)


def test_a_reply_is_never_in_the_input_box_or_under_the_bar(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[str] = []
    original = desktop.windows.module.request_layout

    def lay_out(request: str, *arguments: object) -> object:
        requests.append(request)
        return original(request, *arguments)

    monkeypatch.setattr(desktop.windows.module, "request_layout", lay_out)

    def script() -> None:
        desktop.start()
        for text in (MAILS[0], REPLY, LONG):
            desktop.say(text)
            desktop.tick(60)
            assert set(requests) - {""} == {TASK["text"]}
            left, top = desktop.windows.places[-1]
            bottom = top + desktop.windows.size[1]
            if desktop.is_over:
                # It is in the window of the bar, over the capsule.
                assert desktop.windows.size[1] == desktop.height + GAP + 48
            else:
                reply = desktop.windows.reply.frame
                is_over = reply[1] + reply[3] <= bottom - 48
                width = desktop.windows.size[0]
                is_beside = reply[0] + reply[2] <= left or left + width <= reply[0]
                assert is_over or is_beside

    desktop.windows.run(script)


@pytest.mark.parametrize("bar_top", [200, 350, 500])
def test_a_caption_over_the_bar_never_goes_under_it(
    monkeypatch: pytest.MonkeyPatch, bar_top: int
) -> None:
    """It grows up to the edge of the screen and then scrolls, and it makes room for the words of the user."""
    desktop = Desktop(monkeypatch, is_over=False)
    windows = desktop.windows

    def script() -> None:
        desktop.event(CONNECTED, TASK)
        left, top = windows.places[-1]
        windows.mouse("<ButtonPress-1>", 30, 20)
        windows.mouse("<B1-Motion>", 30, 20 + bar_top - top)
        windows.mouse("<ButtonRelease-1>", 30, 20)
        assert windows.places[-1] == (left, bar_top)
        desktop.event(click(left + 40, bar_top - 40))
        desktop.say(LONG)
        heights = []
        while desktop.text != LONG:
            desktop.tick(0.05)
            _, caption_top, _, height = windows.reply.frame
            assert caption_top >= 0
            assert caption_top + height <= windows.places[-1][1] - GAP
            heights.append(height)
        assert heights == sorted(heights)
        assert heights[-1] > min(MOST_HEIGHT, bar_top - GAP) - 24 - 12
        words = "还有一件事，" * 40
        desktop.event({"type": "speech_started"})
        desktop.event({"type": "speech_preview", "text": words})
        desktop.tick(0.1)
        assert windows.size[1] > 100
        _, caption_top, _, height = windows.reply.frame
        assert caption_top >= 0
        assert caption_top + height <= windows.places[-1][1] - GAP
        desktop.event({"type": "speech_stopped"}, {"type": "ignored", "text": words})
        desktop.tick(10)
        assert windows.reply.frame[3] == heights[-1]

    windows.run(script)


@pytest.mark.parametrize("bar_top", [200, 300, 400, 480])
@pytest.mark.parametrize("below", [60, 150, 260])
def test_the_caption_of_a_pointer_lower_than_the_bar_stays_lower_than_the_bar(
    monkeypatch: pytest.MonkeyPatch, below: int, bar_top: int
) -> None:
    """Chenyang confirmed this. It covers neither the bar nor the input box while it grows. A text without room there scrolls."""
    desktop = Desktop(monkeypatch, is_over=False)
    windows = desktop.windows

    def script() -> None:
        desktop.event(CONNECTED, TASK)
        left, top = windows.places[-1]
        windows.mouse("<ButtonPress-1>", 30, 20)
        windows.mouse("<B1-Motion>", 30, 20 + bar_top - top)
        windows.mouse("<ButtonRelease-1>", 30, 20)
        bar_end = windows.places[-1][1] + windows.size[1]
        desktop.event(click(left + 40, bar_end + below))
        desktop.say(LONG)
        heights = []
        while desktop.text != LONG:
            desktop.tick(0.05)
            caption = windows.reply.frame
            # The window of the bar holds the bar and the input box.
            window = *windows.places[-1], *windows.size
            assert caption[1] >= bar_top
            assert not overlap_area(caption, window)
            heights.append(caption[3])
        assert heights == sorted(heights) and heights[-1] > heights[0]

    windows.run(script)
