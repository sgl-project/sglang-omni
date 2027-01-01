"""The floating bar and the input box under it, as approved in the design image.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")

if sys.platform == "darwin":
    import AppKit
    from approved_desktop import CONNECTED, MIC, Desktop

FIRST = "帮我把前两份报告整理一下"
SECOND = "先不整理了，把第一份报告发给小林"
NOT_FOR_SGLIVE = "不是给 SGLive 的指令，跳过"
LONG = "帮我把上个月猫咪看病的发票都找出来，按日期排好。" * 12 + "千万不要替我点提交"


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
                {"type": "speech_verdict", "accepted": [SECOND], "dismissed": []}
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


@pytest.mark.parametrize("bottom", [0, 400, 852])
def test_only_the_input_box_is_ever_under_the_bar(
    desktop: Desktop, bottom: int
) -> None:
    """Also at the edges of the screen, where the bar makes room for both."""
    reply = "\n".join(f"{number}. 第 {number} 封邮件" for number in range(1, 9))

    def scenario() -> None:
        start(desktop)
        desktop.move((300, bottom))
        desktop.tick()
        desktop.ask(LONG)
        desktop.say(reply)
        # Not even for a moment does one of them cover another.
        assert desktop.caption.bottom == desktop.bar_frame[1] + 56
        desktop.settle()
        x, y, width, height = desktop.bar_frame
        assert desktop.input_box.text == LONG
        assert desktop.input_box.top == y - 8 and desktop.input_box.bottom >= 0
        assert desktop.caption.text == reply
        assert desktop.caption.bottom == y + height + 8
        assert desktop.caption.top <= 900
        action = {"action": "click", "target": "提交"}
        desktop.event({"type": "confirm_request", "action": action})
        desktop.tick()
        card = desktop.content.subviews()[0]
        assert not card.isHidden()
        assert card.frame().origin.y > desktop.capsule.frame().origin.y
        assert desktop.input_box.text == LONG and desktop.caption is None
        desktop.event({"type": "declined", "action": action})
        desktop.tick()
        # With nothing over or under it the bar is back where the user put it.
        desktop.event({"type": "session_state", "connected": False})
        desktop.event(CONNECTED)
        desktop.tick()
        assert desktop.bar_frame[1] == min(bottom, 900 - 55)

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


def test_the_bar_makes_room_only_after_the_user_lets_go_of_it(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.ask(FIRST)
        desktop.tick()
        box = desktop.input_box
        box.box.grip.take()
        desktop.move((300, 10))
        desktop.tick(1)
        assert desktop.bar_frame[:2] == (300, 10)
        box.box.grip.offset = None
        desktop.tick(1)
        assert desktop.bar_frame[0] == 300 and desktop.input_box.bottom >= 0

    desktop.run(scenario)
