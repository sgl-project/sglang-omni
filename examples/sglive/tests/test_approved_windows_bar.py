"""The place of the Windows bar and what is in its input box, which are the same as on a Mac.

Chenyang Zhao asked for each of these behaviours. Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from gateway.bar.image import BUTTON_LEFT
from gateway.bar.state import BAR_HEIGHT, GAP, WIDTH, Bar, brief_at
from PIL import ImageDraw
from test_windows_bar import FakeWindows

CONNECTED = {"type": "session_state", "connected": True}
FIRST = {"type": "task", "text": "整理前两份报告", "route": "look"}
LONG = FIRST | {"text": "把猫咪看病的发票都找出来，按日期排好。" * 30}
# The usable part of the screen is 1280 by 800, and a box of six lines has this room.
SCREEN_HEIGHT, ROOM = 800, 184
LOWEST, HIGHEST = SCREEN_HEIGHT - ROOM, ROOM + BAR_HEIGHT
SEND = {"action": "click", "target": "发送"}
# What the user says to a confirmation, what it comes to, and what the input box shows then.
CONFIRMATION_REPLIES = [
    (["确认"], {"type": "action", "step": 0, "action": SEND}, "确认"),
    (["取消。"], {"type": "declined", "action": SEND}, "取消。"),
    (["停下"], {"type": "stopped", "reason": "voice"}, "停下"),
    (
        ["你几点下班？", None, "确认"],
        {"type": "action", "step": 0, "action": SEND},
        "确认",
    ),
    # Words for someone else, and a click or a key, are no input of the user.
    (["你几点下班？", None], {"type": "declined", "action": SEND}, None),
    ([], {"type": "action", "step": 0, "action": SEND}, None),
    (["你几点"], {"type": "stopped", "reason": "button"}, None),
]


class Desktop:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("tkinter")
        self.windows = FakeWindows(monkeypatch)
        self.bar = Bar(chinese=True)
        self.boxes = []
        original = self.windows.module.draw_base

        def draw(view, scale, fonts, **options):
            self.view, box = view, options["box"]
            self.boxes.append(box)
            self.capsule_height = options["capsule_size"][1]
            return original(view, scale, fonts, **options)

        monkeypatch.setattr(self.windows.module, "draw_base", draw)

    def event(self, *events: dict[str, object]) -> None:
        for event in events:
            self.windows.show(self.bar.apply(event))

    def record_requests(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """What the input box shows, one after the other."""
        requests: list[str] = []
        original = self.windows.module.request_layout

        def lay_out(request: str, *arguments: object) -> object:
            requests.append(request)
            return original(request, *arguments)

        monkeypatch.setattr(self.windows.module, "request_layout", lay_out)
        return requests

    @property
    def caption(self) -> str:
        return "".join(self.boxes[-1].lines) if self.boxes[-1] is not None else ""

    @property
    def top(self) -> int:
        """Of the window of the bar, with a caption or a card over the capsule."""
        return self.windows.places[-1][1]

    @property
    def place(self) -> tuple[int, int]:
        """The left and the lower end of the capsule."""
        return self.windows.places[-1][0], self.top + self.windows.size[1]

    def drag(self, *ends: int) -> None:
        """Takes the capsule and moves it until its lower end would be there."""
        handlers = self.windows.handlers
        (left, bottom), x = self.place, self.place[0] + 200
        start = bottom - 20

        def mouse(name: str, y: int) -> None:
            at = SimpleNamespace(x=x - left, y=y - self.top, x_root=x, y_root=y)
            handlers[name](at)

        mouse("<ButtonPress-1>", start)
        for end in ends:
            mouse("<B1-Motion>", end - 20)
        mouse("<ButtonRelease-1>", ends[-1] - 20)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    return Desktop(monkeypatch)


@pytest.mark.parametrize("bottom", [0, HIGHEST, 400, LOWEST, 5000])
def test_nothing_but_the_user_moves_the_bar(desktop: Desktop, bottom: int) -> None:
    def script() -> None:
        desktop.event(CONNECTED)
        assert desktop.place == ((1280 - WIDTH) // 2, LOWEST - 12)
        desktop.drag(bottom)
        place = desktop.place
        assert place[1] == max(HIGHEST, min(bottom, LOWEST))
        reply = "\n".join(f"{number}. 第 {number} 封邮件" for number in range(1, 20))
        words = {"type": "speech_preview", "text": "还有一件事，" * 60}
        for event in (
            LONG,
            {"type": "assistant_message", "kind": "progress", "text": "先看一下"},
            {"type": "done", "answer": reply},
            {"type": "speech_started"},
            words,
            {"type": "speech_stopped", "discarded": True},
            FIRST,
            {"type": "stopped", "reason": "bar"},
            {"type": "mic_state", "active": True},
        ):
            desktop.event(event)
            assert desktop.place == place, event
            box = desktop.windows.request
            # Both boxes are always on the screen, with the input box right under the bar.
            assert desktop.top >= 0
            if box.is_shown:
                assert box.frame[:2] == (place[0], place[1] + GAP)
                assert box.frame[1] + box.frame[3] <= SCREEN_HEIGHT
            else:
                pass
            if event is words:
                assert desktop.capsule_height > 2 * BAR_HEIGHT and desktop.caption
            else:
                pass

    desktop.windows.run(script)


def test_the_input_box_goes_with_the_bar_and_no_drag_ends_with_a_jump(
    desktop: Desktop,
) -> None:
    def script() -> None:
        desktop.event(CONNECTED, LONG)
        desktop.event({"type": "done", "answer": "很长的回复。" * 400})
        for end in (400, 300, 20, 300, 5000):
            desktop.drag(end)
            place = desktop.place
            assert place[1] == max(HIGHEST, min(end, LOWEST)) and desktop.top >= 0
            assert desktop.windows.request.frame[:2] == (place[0], place[1] + GAP)
            desktop.windows.polls.pop()()
            assert desktop.place == place

    desktop.windows.run(script)


@pytest.mark.parametrize("target", ["提交", "核对每一项的日期和编号，" * 60])
def test_the_bar_stays_where_a_confirmation_has_pushed_it(
    desktop: Desktop, target: str
) -> None:
    """Chenyang: it may go down for the confirmation, but it must not jump back up afterwards."""
    action = {"action": "click", "target": target}

    def script() -> None:
        desktop.event(CONNECTED, LONG)
        desktop.drag(0)
        before = desktop.place
        desktop.event({"type": "confirm_request", "action": action})
        pushed = desktop.place
        assert pushed[0] == before[0] and (pushed[1] > before[1]) == (target != "提交")
        assert 0 <= desktop.top and pushed[1] <= LOWEST
        assert desktop.windows.request.frame[:2] == (pushed[0], pushed[1] + GAP)
        desktop.event({"type": "declined", "action": action})
        assert desktop.place == pushed
        desktop.event({"type": "done", "answer": "好了。"}, FIRST)
        assert desktop.place == pushed

    desktop.windows.run(script)


def test_a_question_is_a_caption_and_its_answer_goes_through_the_bar_to_the_input_box(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chenyang: the input box has only what the user says, and SGLive asks in a caption."""
    requests = desktop.record_requests(monkeypatch)
    heard, polished = "嗯，那个，发给设计组的小林", "发给设计组的小林。"

    def script() -> None:
        desktop.event(CONNECTED, FIRST)
        question = {"type": "assistant_message", "kind": "question", "id": 1}
        desktop.event(question | {"text": "发给哪一位小林？"})
        place = desktop.place
        assert "发给哪一位小林？" in desktop.caption
        desktop.event(
            {"type": "speech_started"}, {"type": "speech_preview", "text": heard}
        )
        # The answer is first live words in the bar, as any request is.
        assert desktop.view.preview == heard
        desktop.event({"type": "speech_stopped"})
        for words in (heard, polished):
            desktop.event({"type": "user_text", "text": words, "partial": False})
        assert set(requests) == {FIRST["text"]}
        desktop.event({"type": "question_answered", "id": 1, "text": polished})
        assert requests[-1] == polished and desktop.place == place

    desktop.windows.run(script)


@pytest.mark.parametrize(("heard", "outcome", "expected"), CONFIRMATION_REPLIES)
def test_what_the_user_says_to_a_confirmation_goes_to_the_input_box(
    desktop: Desktop,
    monkeypatch: pytest.MonkeyPatch,
    heard: list[str | None],
    outcome: dict[str, object],
    expected: str | None,
) -> None:
    """Chenyang: "确认" and "取消" are input of the user too, and the box always has the last one."""
    requests = desktop.record_requests(monkeypatch)

    def script() -> None:
        desktop.event(CONNECTED, FIRST, {"type": "confirm_request", "action": SEND})
        for words in heard:
            if words is None:
                desktop.event({"type": "ignored", "text": "你几点下班？"})
            else:
                desktop.event({"type": "user_text", "text": words, "partial": False})
        assert set(requests) == {FIRST["text"]}
        desktop.event(outcome)
        assert requests[-1] == (expected or FIRST["text"])

    desktop.windows.run(script)


@pytest.mark.parametrize("words", ["取消吧", "现在到哪一步了？"])
def test_any_words_for_sglive_go_through_the_bar_to_the_input_box(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """Chenyang: whatever the user says to SGLive goes there, also a question or words that call it off while a task goes on."""
    requests = desktop.record_requests(monkeypatch)

    def script() -> None:
        desktop.event(CONNECTED, FIRST)
        desktop.event({"type": "action_started", "step": 0, "action": SEND})
        before, place = desktop.view.brief, desktop.place
        desktop.event(
            {"type": "speech_started"}, {"type": "speech_preview", "text": words}
        )
        assert desktop.view.preview == words
        desktop.event({"type": "speech_stopped"})
        assert set(requests) == {FIRST["text"]}
        desktop.event({"type": "ignored", "text": words, "reason": "stop_word"})
        # The task goes on, and it is not said that the words were for someone else.
        assert brief_at(desktop.view, time.monotonic()) == before
        desktop.event({"type": "request", "text": words})
        assert requests[-1] == words and desktop.place == place
        assert brief_at(desktop.view, time.monotonic()) == before
        desktop.event({"type": "ignored", "text": "你几点下班？"})
        assert requests[-1] == words
        assert brief_at(desktop.view, time.monotonic()) == "不是给 SGLive 的指令，跳过"

    desktop.windows.run(script)


def test_the_bar_shows_the_words_while_the_user_speaks(desktop: Desktop) -> None:
    """One line at first, then line by line up to six, and it grows upward and nowhere else."""

    def script() -> None:
        desktop.event(CONNECTED)
        place, heights = desktop.place, []
        desktop.event({"type": "speech_started"})
        for count in range(1, 25):
            words = "帮我把上个月猫咪看病的发票都找出来" * count
            desktop.event({"type": "speech_preview", "text": words})
            assert desktop.view.preview == words and desktop.view.brief == "正在听"
            assert desktop.place == place
            heights.append(desktop.capsule_height)
        assert heights == sorted(heights)
        steps = sorted(set(heights))
        assert len(steps) == 6
        assert len({after - before for before, after in zip(steps, steps[1:])}) == 1

    desktop.windows.run(script)


def test_the_bar_is_one_line_with_the_state_after_the_user_has_spoken(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = desktop.record_requests(monkeypatch)
    words = LONG["text"]

    def script() -> None:
        desktop.event(CONNECTED)
        desktop.event(
            {"type": "speech_started"}, {"type": "speech_preview", "text": words}
        )
        for event, status in (
            ({"type": "speech_stopped"}, "正在转录…"),
            ({"type": "phase", "phase": "recognizing"}, "正在转录…"),
            ({"type": "user_text", "text": words, "partial": False}, "正在理解指令…"),
            ({"type": "phase", "phase": "routing"}, "正在理解指令…"),
        ):
            desktop.event(event)
            assert desktop.view.brief == status
            assert desktop.capsule_height == BAR_HEIGHT and not desktop.view.preview
            # Nobody knows yet whether the words are for SGLive.
            assert set(requests) <= {""}
        desktop.event(LONG)
        assert desktop.view.brief == "正在思考" and requests[-1] == words

    desktop.windows.run(script)


@pytest.mark.parametrize("is_running", [True, False])
def test_words_for_someone_else_are_told_on_the_bar_only(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, is_running: bool
) -> None:
    requests = desktop.record_requests(monkeypatch)
    now = 1000.0
    monkeypatch.setattr(desktop.windows.module.time, "monotonic", lambda: now)

    def script() -> None:
        nonlocal now
        desktop.event(CONNECTED, FIRST)
        if not is_running:
            desktop.event({"type": "done", "answer": "整理好了。"})
        else:
            pass
        before, place, words = desktop.view.brief, desktop.place, "你几点下班？"
        desktop.event(
            {"type": "speech_started"},
            {"type": "speech_preview", "text": words},
            {"type": "speech_stopped"},
            {"type": "user_text", "text": words, "partial": False},
            {"type": "ignored", "text": words},
        )
        for _ in range(9):
            assert desktop.view.brief == "不是给 SGLive 的指令，跳过"
            now += 0.5
            desktop.windows.polls.pop()()
        # It goes by itself, also when nothing happens.
        now += 1
        desktop.windows.polls.pop()()
        assert desktop.view.brief == before
        assert set(requests) == {FIRST["text"]} and desktop.place == place

    desktop.windows.run(script)


def test_the_state_is_on_the_left_and_the_words_are_between_it_and_the_buttons(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chenyang: Windows is like the Mac as far as possible, and may differ where that is reasonable. This is one of its differences."""
    written: dict[str, tuple[float, float]] = {}
    original = ImageDraw.ImageDraw.text

    def write(pen, position, text, *arguments, font, **options) -> None:
        written[text] = position[0], position[0] + font.getlength(text)
        original(pen, position, text, *arguments, font=font, **options)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", write)

    def script() -> None:
        desktop.event(CONNECTED, {"type": "speech_started"})
        written.clear()
        desktop.event({"type": "speech_preview", "text": "帮我找猫咪的发票，" * 12})
        label_left, label_right = written["HEARING"]
        lines = [line for line in written if "发票" in line]
        assert label_left < 60 and len(lines) > 2
        for text in ("正在听", *lines):
            left, right = written[text]
            assert left == written["正在听"][0] > label_right
            assert right <= BUTTON_LEFT

    desktop.windows.run(script)


def test_both_boxes_go_on_while_the_user_drags_the_bar(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As on a Mac. Only a selection of text holds them, until the user lets go of the mouse."""
    requests = desktop.record_requests(monkeypatch)

    def script() -> None:
        desktop.event(CONNECTED, FIRST)
        (left, bottom), handlers = desktop.place, desktop.windows.handlers

        def mouse(name: str, moved: int) -> None:
            x, y = left + 200, bottom - 20 + moved
            at = SimpleNamespace(x=200, y=y - desktop.top, x_root=x, y_root=y)
            handlers[name](at)

        mouse("<ButtonPress-1>", 0)
        mouse("<B1-Motion>", -100)
        desktop.event(LONG, {"type": "done", "answer": "整理好了。"})
        assert requests[-1] == LONG["text"] and "整理好了。" in desktop.caption
        assert desktop.place == (left, bottom - 100)
        mouse("<B1-Motion>", -150)
        mouse("<ButtonRelease-1>", -150)
        assert desktop.place == (left, bottom - 150)

    desktop.windows.run(script)
