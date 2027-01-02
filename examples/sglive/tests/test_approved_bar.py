"""The floating bar and the input box under it, as approved in the design image.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import sys
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")

if sys.platform == "darwin":
    import AppKit
    from approved_desktop import CONNECTED, MIC, Desktop
    from gateway.bar import macos as bar_macos

FIRST = "帮我把前两份报告整理一下"
# The executor judges each of the two sentences for itself.
SECOND = "先不整理了。把第一份报告发给小林。"
NOT_FOR_SGLIVE = "不是给 SGLive 的指令，跳过"
LONG = "帮我把上个月猫咪看病的发票都找出来，按日期排好。" * 12 + "千万不要替我点提交"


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


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    return Desktop(monkeypatch)


def start(desktop: Desktop) -> None:
    desktop.event(CONNECTED)
    desktop.event(MIC)


def test_the_bar_shows_the_words_while_the_user_speaks(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        left, bottom, width, height = desktop.bar_frame
        assert (width, height) == (508, 48)
        line = "帮我把上个月猫咪看病的发票都找出来"
        heights = []
        for count in range(1, 15):
            desktop.speak(line * count)
            assert desktop.status == "正在听"
            assert desktop.preview.documentView().string() == line * count
            assert not desktop.preview.isHidden()
            # It grows upward and nowhere else.
            assert desktop.bar_frame[:3] == (left, bottom, 508)
            heights.append(desktop.bar_frame[3])
            assert desktop.input_box is None
        # One line at first, then line by line up to six.
        assert sorted(set(heights)) == [80, 100, 120, 140, 160, 180]
        assert heights == sorted(heights)
        scroll = desktop.preview
        seen = scroll.contentView().bounds()
        end = scroll.documentView().frame().size.height
        assert end > seen.size.height == 120
        # The newest words show, and the wheel reaches the scroller and nothing over it.
        assert seen.origin.y + seen.size.height == end
        frame = scroll.frame()
        middle = desktop.capsule.convertPoint_toView_(
            (AppKit.NSMidX(frame), AppKit.NSMidY(frame)), desktop.capsule.superview()
        )
        hit = desktop.capsule.hitTest_(middle)
        assert hit == scroll or hit.isDescendantOf_(scroll)
        # The words that follow do not pull the user away from the first ones.
        scroll.contentView().scrollToPoint_((0, 0))
        desktop.event({"type": "speech_preview", "text": line * 15})
        assert desktop.preview.contentView().bounds().origin.y == 0

    desktop.run(scenario)


def test_the_bar_is_one_line_with_the_state_after_the_user_has_spoken(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.speak(LONG)
        steps = [
            ({"type": "speech_stopped"}, "正在转录…"),
            ({"type": "phase", "phase": "recognizing"}, "正在转录…"),
            ({"type": "user_text", "text": LONG, "partial": False}, "正在理解指令…"),
            ({"type": "phase", "phase": "routing"}, "正在理解指令…"),
        ]
        for event, status in steps:
            desktop.event(event)
            assert desktop.status == status
            assert desktop.bar_frame[2:] == (508, 48) and desktop.preview.isHidden()
            # Nobody knows yet whether the words are for SGLive.
            assert desktop.windows() == []
        desktop.event({"type": "task", "text": LONG, "route": "look"})
        assert desktop.status == "正在思考"
        assert desktop.input_box.text == LONG
        desktop.act()
        assert desktop.status == "正在执行"
        assert desktop.input_box.text == LONG

    desktop.run(scenario)


def test_the_input_box_is_right_under_the_bar_and_as_wide(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        for words in (FIRST, LONG, SECOND):
            desktop.ask(words)
            desktop.tick()
            left, bottom, width, _ = desktop.bar_frame
            box = desktop.input_box
            assert (box.left, box.width, box.top) == (left, width, bottom - 8)
            assert box.bottom >= 0
            # It belongs to the bar: there is nothing to close or to resize.
            assert not [
                view
                for view in box.box.panel.contentView().subviews()
                if isinstance(view, AppKit.NSButton)
            ]
        # It goes where the user drags the bar.
        desktop.move((200, 400))
        desktop.tick()
        box = desktop.input_box
        assert (box.left, box.top) == (200, 392)

    desktop.run(scenario)


@pytest.mark.parametrize("is_running", [True, False])
def test_only_an_accepted_request_replaces_the_one_in_the_input_box(
    desktop: Desktop, is_running: bool
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.act()
        if not is_running:
            desktop.event({"type": "done", "answer": "整理好了。"})
            assert desktop.input_box.text == FIRST
        else:
            pass
        desktop.speak(SECOND)
        assert desktop.status == "正在听"
        assert desktop.input_box.text == FIRST
        desktop.finish_speaking(SECOND)
        assert desktop.status == "正在理解指令…"
        assert desktop.input_box.text == FIRST
        if is_running:
            desktop.event(
                {
                    "type": "speech_verdict",
                    "accepted": ["先不整理了。", "把第一份报告发给小林。"],
                    "dismissed": [],
                }
            )
        else:
            desktop.event({"type": "task", "text": SECOND, "route": "look"})
        assert desktop.status == "正在思考"
        assert desktop.input_box.text == SECOND

    desktop.run(scenario)


def test_a_request_that_turns_out_to_be_none_leaves_the_input_box(
    desktop: Desktop,
) -> None:
    """The first look at the screen can still show that the words were for someone else."""

    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.event({"type": "done", "answer": "整理好了。"})
        desktop.ask("你几点下班？")
        desktop.event({"type": "ignored", "text": "你几点下班？", "terminal": True})
        assert desktop.status == NOT_FOR_SGLIVE
        assert desktop.input_box.text == FIRST

    desktop.run(scenario)


def test_a_long_request_shows_its_end_in_six_lines_and_scrolls(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        assert (desktop.input_box.line_count, desktop.input_box.height) == (1, 56)
        desktop.ask(LONG)
        box = desktop.input_box
        assert (box.line_count, box.height) == (6, 176)
        assert box.text == LONG
        assert box.view.frame().size.width == 508 - 16 - 48
        # The scroller is at the edge of the box.
        assert box.scroll.frame().origin.x + box.scroll.frame().size.width == 508 - 4
        assert box.scroll.hasVerticalScroller()
        assert LONG.endswith(box.shown_text) and len(box.shown_text) < len(LONG)
        # The work goes on, and the user stays at the start.
        box.scroll_up(100)
        for event in (
            {"type": "phase", "phase": "observing"},
            {"type": "assistant_message", "kind": "progress", "text": "发票一：已上传"},
        ):
            desktop.event(event)
            assert LONG.startswith(desktop.input_box.shown_text)
            assert desktop.status == "正在思考"

    desktop.run(scenario)


@pytest.mark.parametrize("is_running", [True, False])
def test_words_for_someone_else_are_told_on_the_bar_only(
    desktop: Desktop, is_running: bool
) -> None:
    words = "今晚我们去吃火锅吧，你几点下班？"

    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.say("报告一：已整理")
        desktop.act()
        if not is_running:
            desktop.event({"type": "done", "answer": "整理好了。"})
        else:
            pass
        desktop.settle()
        before = desktop.status
        assert before == ("正在执行" if is_running else "已完成")
        caption = desktop.caption.text
        desktop.speak(words)
        assert (desktop.status, desktop.input_box.text) == ("正在听", FIRST)
        desktop.finish_speaking(words)
        if is_running:
            verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        else:
            verdict = {"type": "ignored", "text": words}
        desktop.event(verdict)
        skipped_at = desktop.now
        # News of the task does not take the message away early.
        while desktop.now < skipped_at + 4.5:
            assert desktop.status == NOT_FOR_SGLIVE
            assert desktop.bar_frame[3] == 48
            assert desktop.input_box.text == FIRST
            assert desktop.caption.text == caption
            desktop.tick(0.5)
        # It goes by itself, also when nothing happens.
        desktop.tick(1)
        assert desktop.status == before
        assert desktop.input_box.text == FIRST

    desktop.run(scenario)


@pytest.mark.parametrize("has_acted", [False, True])
def test_a_question_is_a_caption_and_its_answer_goes_through_the_bar_to_the_input_box(
    desktop: Desktop, has_acted: bool
) -> None:
    """Chenyang: the input box has only what the user says, and SGLive asks in a caption."""
    question = "发给哪一位小林？"
    heard, polished = "嗯，那个，发给设计组的小林", "发给设计组的小林。"

    def scenario() -> None:
        start(desktop)
        desktop.ask(SECOND)
        if has_acted:
            desktop.act()
        else:
            pass
        place = desktop.bar_frame[:2]
        event = {"type": "assistant_message", "kind": "question", "id": 1}
        desktop.event(event | {"text": question})
        desktop.settle()
        assert question in desktop.caption.text
        assert desktop.input_box.text == SECOND
        # The answer is first live words in the bar, as any request is.
        desktop.speak(heard)
        assert str(desktop.preview.documentView().string()) == heard
        assert desktop.input_box.text == SECOND
        desktop.event({"type": "speech_stopped"})
        for words in (heard, polished):
            desktop.event({"type": "user_text", "text": words, "partial": False})
            assert desktop.input_box.text == SECOND
        desktop.event({"type": "question_answered", "id": 1, "text": polished})
        desktop.tick()
        assert desktop.input_box.text == polished
        assert desktop.bar_frame[:2] == place

    desktop.run(scenario)


@pytest.mark.parametrize(("heard", "outcome", "expected"), CONFIRMATION_REPLIES)
def test_what_the_user_says_to_a_confirmation_goes_to_the_input_box(
    desktop: Desktop,
    heard: list[str | None],
    outcome: dict[str, object],
    expected: str | None,
) -> None:
    """Chenyang: "确认" and "取消" are input of the user too, and the box always has the last one."""

    def scenario() -> None:
        start(desktop)
        desktop.ask(SECOND)
        desktop.event({"type": "confirm_request", "action": SEND})
        for words in heard:
            if words is None:
                desktop.event({"type": "ignored", "text": "你几点下班？"})
            else:
                desktop.event({"type": "speech_started"})
                desktop.event({"type": "speech_stopped"})
                desktop.event({"type": "user_text", "text": words, "partial": False})
            # The confirmation is still open.
            assert desktop.input_box.text == SECOND
        desktop.event(outcome)
        desktop.tick()
        assert desktop.input_box.text == (expected or SECOND)
        # The next request takes its place, as always.
        desktop.ask(FIRST)
        assert desktop.input_box.text == FIRST

    desktop.run(scenario)


@pytest.mark.parametrize("is_running", [True, False])
@pytest.mark.parametrize("words", ["停下", "现在到哪一步了？"])
def test_any_words_for_sglive_go_through_the_bar_to_the_input_box(
    desktop: Desktop, words: str, is_running: bool
) -> None:
    """Chenyang: whatever the user says to SGLive goes there, also a stop or a question while a task goes on."""

    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.act()
        if not is_running:
            desktop.event({"type": "done", "answer": "整理好了。"})
        else:
            pass
        desktop.settle()
        before, place = desktop.status, desktop.bar_frame
        desktop.speak(words)
        assert str(desktop.preview.documentView().string()) == words
        assert desktop.input_box.text == FIRST
        desktop.event({"type": "speech_stopped"})
        # The task goes on, and it is not said that the words were for someone else.
        for event in (
            {"type": "ignored", "text": words, "reason": "stop_word"},
            {"type": "request", "text": words},
        ):
            desktop.event(event)
            assert desktop.status == before
        desktop.tick()
        assert desktop.input_box.text == words
        assert desktop.bar_frame == place
        # Words for someone else still change nothing in it.
        desktop.speak("你几点下班？")
        desktop.finish_speaking("你几点下班？")
        desktop.event({"type": "ignored", "text": "你几点下班？"})
        assert desktop.status == NOT_FOR_SGLIVE
        assert desktop.input_box.text == words

    desktop.run(scenario)


def test_a_reply_is_never_in_the_input_box(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.say("我先看一下这两份报告的内容")
        desktop.settle()
        # Before the first action it is over the bar.
        bar = desktop.bar_frame
        assert desktop.caption.text == "我先看一下这两份报告的内容"
        assert desktop.caption.bottom == bar[1] + bar[3] + 8
        assert desktop.input_box.text == FIRST
        # Then it is beside the pointer of the agent.
        desktop.act((400, 600))
        desktop.settle()
        caption = desktop.caption
        assert abs(caption.left - 400) < 40 and 400 < caption.top < 600
        assert desktop.input_box.text == FIRST
        desktop.event({"type": "done", "answer": "两份报告都整理好了。"})
        desktop.settle()
        assert desktop.caption.text.endswith("两份报告都整理好了。")
        assert desktop.input_box.text == FIRST

    desktop.run(scenario)


@pytest.mark.parametrize("bottom", [0, 184, 400, 668, 852])
def test_only_the_input_box_is_ever_under_the_bar(
    desktop: Desktop, bottom: int
) -> None:
    """The bar always has room for both, and nothing that happens moves it."""
    reply = "\n".join(f"{number}. 第 {number} 封邮件" for number in range(1, 9))

    def scenario() -> None:
        start(desktop)
        desktop.drag((300, bottom))
        place = desktop.bar_frame[:2]
        # As near to the edges of the screen as the boxes leave it.
        assert place == (300, max(184, min(bottom, 668)))
        desktop.ask(LONG)
        desktop.say(reply)
        desktop.settle()
        x, y, width, height = desktop.bar_frame
        assert (x, y) == place
        assert desktop.input_box.text == LONG
        assert desktop.input_box.top == y - 8 and desktop.input_box.bottom >= 0
        assert desktop.caption.text == reply
        assert desktop.caption.bottom == y + height + 8
        assert desktop.caption.top <= 900
        desktop.speak("还有一件事，" * 40)
        assert desktop.bar_frame[:2] == place and desktop.bar_frame[3] > 100
        assert desktop.caption.bottom == place[1] + desktop.bar_frame[3] + 8
        assert desktop.caption.top <= 900

    desktop.run(scenario)


@pytest.mark.parametrize("target", ["提交", "核对每一项的日期和编号，" * 60])
def test_the_bar_stays_where_a_confirmation_has_pushed_it(
    desktop: Desktop, target: str
) -> None:
    """Chenyang: it may go down for the confirmation, but it must not jump back up afterwards."""
    action = {"action": "click", "target": target}

    def scenario() -> None:
        start(desktop)
        desktop.drag((300, 852))
        desktop.ask(LONG)
        desktop.say("好的，我先看一下。")
        desktop.settle()
        before = desktop.bar_frame
        desktop.event({"type": "confirm_request", "action": action})
        desktop.tick()
        card = desktop.content.subviews()[0]
        assert not card.isHidden()
        assert card.frame().origin.y > desktop.capsule.frame().origin.y
        pushed = desktop.bar_frame
        assert pushed[1] + 48 + 8 + card.frame().size.height <= 900
        assert pushed[0] == before[0] and (pushed[1] < before[1]) == (target != "提交")
        assert desktop.input_box.top == pushed[1] - 8
        assert desktop.input_box.bottom >= 0
        assert desktop.input_box.text == LONG and desktop.caption is None
        desktop.event({"type": "declined", "action": action})
        desktop.tick()
        desktop.event({"type": "done", "answer": "好了。"})
        desktop.settle()
        assert desktop.bar_frame == pushed

    desktop.run(scenario)


def test_the_bar_starts_with_room_for_the_longest_request(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        x, y, _, _ = place = desktop.bar_frame
        assert y == 184 + 12
        for request in (FIRST, LONG, SECOND):
            desktop.ask(request)
            desktop.tick()
            assert desktop.bar_frame == place
            assert desktop.input_box.top == y - 8 and desktop.input_box.bottom >= 12

    desktop.run(scenario)


# Where the user drags the bar, with its origin there: one display, the other one, and over the edge between them.
@pytest.mark.parametrize("place", [None, (100, 400), (1900, 300), (1200, 300)])
def test_the_bar_stays_where_the_user_put_it_and_follows_no_application(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, place: tuple[int, int] | None
) -> None:
    """Chenyang: it does not go along to the display of the front application, and stays where it was dragged to."""
    other = Mock()
    for name in ("frame", "visibleFrame"):
        getattr(other, name).return_value = AppKit.NSMakeRect(1440, 350, 1920, 1080)
    other.deviceDescription.return_value = {"NSScreenNumber": 2}
    main = desktop.screen
    screens = Mock(screens=lambda: [main, other], mainScreen=lambda: main)
    monkeypatch.setattr(bar_macos.AppKit, "NSScreen", screens)

    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.tick()
        if place is not None:
            grip = desktop.input_box.box.grip
            x, y = desktop.bar_frame[:2]
            desktop.pointer = AppKit.NSMakePoint(x + 50, y - 20)
            grip.take()
            desktop.pointer = AppKit.NSMakePoint(place[0] + 50, place[1] - 20)
            grip.follow(AppKit.NSEventTypeLeftMouseDragged)
            desktop.tick()
            grip.follow(AppKit.NSEventTypeLeftMouseUp)
            desktop.tick()
            assert desktop.bar_frame[:2] == place
        else:
            pass
        shown = desktop.bar_frame
        for front in (other, main, other):
            monkeypatch.setattr(bar_macos, "screen_in_use", lambda front=front: front)
            desktop.ask(SECOND)
            desktop.tick(1)
            desktop.say("好的")
            desktop.settle()
            assert desktop.bar_frame == shown
            left, top = shown[:2]
            box = desktop.input_box
            assert (box.left, box.top) == (left, top - 8)

    desktop.run(scenario)


def test_everything_fits_on_a_small_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    desktop = Desktop(monkeypatch, (0, 0, 800, 460))

    def scenario() -> None:
        start(desktop)
        desktop.ask(LONG)
        desktop.say("很长的回复。" * 400)
        desktop.settle()
        _, bottom, _, height = desktop.bar_frame
        assert desktop.input_box.bottom >= 0
        assert desktop.input_box.top == bottom - 8
        assert desktop.caption.bottom == bottom + height + 8
        assert desktop.caption.top <= 460

    desktop.run(scenario)


def test_the_input_box_goes_with_the_bar_and_no_drag_ends_with_a_jump(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.tick()
        grip = desktop.input_box.box.grip
        x, y = desktop.bar_frame[:2]
        desktop.pointer = AppKit.NSMakePoint(x + 50, y - 20)
        grip.take()
        for step, expected in ((60, y + 60), (-900, 184), (-400, 184), (900, 668)):
            desktop.pointer = AppKit.NSMakePoint(x + 50, y - 20 + step)
            grip.follow(AppKit.NSEventTypeLeftMouseDragged)
            desktop.tick()
            assert desktop.bar_frame[:2] == (x, expected)
            assert desktop.input_box.top == expected - 8
        grip.follow(AppKit.NSEventTypeLeftMouseUp)
        desktop.tick(1)
        assert desktop.bar_frame[:2] == (x, 668)

    desktop.run(scenario)
