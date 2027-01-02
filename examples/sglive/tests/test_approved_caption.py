"""The caption with what SGLive says, as approved in the design image.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")

if sys.platform == "darwin":
    import AppKit
    from approved_desktop import CONNECTED, MIC, Desktop, Window
    from gateway.bar import box as bar_box

ASK = "总结一下今天的 12 封邮件"
MAILS = [
    "12 封邮件都看完了，有 4 封需要你处理：账单、航班、评审和车险。",
    "1. 银行：12 月账单已出，应还 3,284 元，1 月 8 日前还清",
    "2. 房东：1 月 3 日上午来检查暖气，需要有人在家",
    "3. GitHub：你关注的仓库发布了 0.9 版本",
    "4. 航空公司：1 月 15 日的航班提前 40 分钟，改为 9:20 起飞",
    "5. 图书馆：两本书 1 月 6 日到期，可以在线续借一次",
    "6. 同事小林：周五的评审改到下午 3 点，材料周四前发出",
    "7. 快递：包裹已放在门口的快递柜，取件码在邮件里",
    "8. 保险公司：车险 2 月 1 日到期，附有续保报价",
    "9. 牙医诊所：确认 1 月 9 日下午 2 点的预约",
    "10. 云服务：上月用量比平时高 30%，建议检查备份任务",
    "11. 健身房：1 月 1 日休息，2 日恢复正常时间",
    "12. 订阅的周刊：本周主题是城市里的冬季植物",
]
REPLY = "\n".join(MAILS)
LONG = "\n".join(f"{number}. 促销邮件，已跳过" for number in range(1, 101))
PICKED = "应还 3,284 元，1 月 8 日前还清"
DOWN, DRAGGED, UP = (1, 6, 2)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    return Desktop(monkeypatch)


@pytest.fixture
def clipboard(monkeypatch: pytest.MonkeyPatch) -> AppKit.NSPasteboard:
    """A pasteboard of its own, so that a test leaves the one of the user alone."""
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    monkeypatch.setattr(
        bar_box.AppKit, "NSPasteboard", SimpleNamespace(generalPasteboard=lambda: board)
    )
    return board


def start(desktop: Desktop, *, is_over: bool = False) -> None:
    desktop.event(CONNECTED)
    desktop.event(MIC)
    desktop.ask(ASK)
    if is_over:
        desktop.act((700, 800))
    else:
        pass


def mouse(desktop: Desktop, kind: int, x: float, y: float) -> bool:
    """A mouse event for the caption at this place on the screen. Returns whether the caption took it."""
    window = desktop.caption
    desktop.pointer = AppKit.NSMakePoint(x, y)
    place = x - window.left, y - window.bottom
    event = SimpleNamespace(type=lambda: kind, locationInWindow=lambda: place)
    return window.box.resize(event)


def drag(desktop: Desktop, *points: tuple[float, float]) -> None:
    assert mouse(desktop, DOWN, *points[0])
    for point in points[1:]:
        assert mouse(desktop, DRAGGED, *point)
        desktop.tick()
    assert mouse(desktop, UP, *points[-1])
    desktop.tick()


def place_of(window: Window, words: str, is_end: bool = False) -> tuple[float, float]:
    """The middle of the first or the last letter of these words, on the screen."""
    index = window.text.index(words) + (len(words) - 1 if is_end else 0)
    # AppKit counts UTF-16 units.
    index = len(window.text[:index].encode("utf-16-le")) // 2
    manager, container = window.view.layoutManager(), window.view.textContainer()
    glyphs = manager.glyphRangeForCharacterRange_actualCharacterRange_((index, 1), None)
    if isinstance(glyphs, tuple):
        glyphs = glyphs[0]
    else:
        pass
    letter = manager.boundingRectForGlyphRange_inTextContainer_(glyphs, container)
    x, y = AppKit.NSMidX(letter), AppKit.NSMidY(letter)
    shown = window.view.convertPoint_toView_((x, y), window.box.panel.contentView())
    return window.left + shown.x, window.bottom + shown.y


def copy_button(desktop: Desktop) -> AppKit.NSButton | None:
    shown = [
        view
        for view in desktop.caption.box.panel.contentView().subviews()
        if isinstance(view, AppKit.NSButton) and view.title() in ("复制", "已复制")
    ]
    return shown[0] if shown and not shown[0].isHidden() else None


@pytest.mark.parametrize("is_over", [False, True])
def test_the_caption_is_as_high_as_its_text(desktop: Desktop, is_over: bool) -> None:
    def scenario() -> None:
        start(desktop, is_over=is_over)
        for lines in (1, 4, 13):
            desktop.say("\n".join(MAILS[:lines]))
            desktop.settle()
            caption = desktop.caption
            assert caption.height == 32 + 24 * lines
            assert caption.shown_text == caption.text
            assert not caption.scroll.hasVerticalScroller()

    desktop.run(scenario)


def test_a_reply_is_typed_at_a_steady_pace_and_grows_line_by_line(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.say(REPLY)
        began = desktop.now
        heights = [desktop.caption.height]
        while desktop.caption.text != REPLY:
            desktop.tick(0.05)
            caption = desktop.caption
            typed = len(caption.text)
            assert abs(typed - min(len(REPLY), 100 * (desktop.now - began))) <= 2
            assert REPLY.startswith(caption.text)
            lines = caption.text.count("\n") + 1
            assert caption.height == 32 + 24 * lines
            # The newest line is at the bar, and the first ones go up.
            assert caption.bottom == desktop.bar_frame[1] + 56
            heights.append(caption.height)
        assert heights == sorted(heights) and len(set(heights)) == len(MAILS)
        assert desktop.now - began == pytest.approx(len(REPLY) / 100, abs=0.1)

    desktop.run(scenario)


@pytest.mark.parametrize("kind", ["question", "error"])
def test_a_question_and_an_error_show_at_once(desktop: Desktop, kind: str) -> None:
    def scenario() -> None:
        start(desktop)
        if kind == "question":
            event = {"type": "assistant_message", "kind": "question", "id": 1}
            desktop.event(event | {"text": LONG})
            caption = desktop.caption
            assert caption.text == LONG and LONG.endswith(caption.shown_text)
        else:
            desktop.say(REPLY)
            reason = "日历打不开，它一直停在登录页面，请先登录再试一次。"
            desktop.event({"type": "done", "status": "stuck", "answer": reason})
            assert desktop.caption.text == f"任务遇到阻碍 · {reason}"
            message = (
                "这个应用没有回应，任务停在第三步。请看一下它的窗口，然后再说一次。"
            )
            desktop.event({"type": "error", "message": message, "terminal": True})
            assert desktop.caption.text == message

    desktop.run(scenario)


@pytest.mark.parametrize("screen_height, limit", [(900, 540), (1400, 640)])
@pytest.mark.parametrize("is_over", [False, True])
def test_a_very_long_reply_shows_its_end_and_scrolls(
    monkeypatch: pytest.MonkeyPatch, screen_height: int, limit: int, is_over: bool
) -> None:
    desktop = Desktop(monkeypatch, (0, 0, 1440, screen_height))

    def scenario() -> None:
        start(desktop, is_over=is_over)
        desktop.say(LONG)
        while desktop.caption.text != LONG:
            desktop.tick(0.5)
            # The end shows also while it is typed.
            caption = desktop.caption
            assert caption.text.endswith(caption.shown_text)
            assert caption.height <= limit
        caption = desktop.caption
        assert caption.height == limit
        assert caption.scroll.hasVerticalScroller()
        # The scroller is at the edge of the caption.
        assert AppKit.NSMaxX(caption.scroll.frame()) == 508 - 4
        # The user reads the start, and the work goes on.
        desktop.pointer = AppKit.NSMakePoint(caption.left + 200, caption.bottom + 50)
        caption.scroll_up(1000)
        for event in (
            {"type": "phase", "phase": "observing"},
            {"type": "phase", "phase": "verifying"},
        ):
            desktop.event(event)
            assert LONG.startswith(desktop.caption.shown_text)
            assert desktop.status == ("正在执行" if is_over else "正在思考")

    desktop.run(scenario)


def test_a_caption_made_lower_shows_its_end_and_the_next_one_is_as_high_as_its_text(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.say(REPLY)
        desktop.settle()
        caption = desktop.caption
        assert caption.height == 344
        middle = caption.left + 200
        drag(desktop, (middle, caption.top - 2), (middle, caption.bottom + 110))
        caption = desktop.caption
        assert caption.height == 120
        assert caption.shown_text.strip("\n") == "\n".join(MAILS[-3:])
        desktop.pointer = AppKit.NSMakePoint(5, 890)
        desktop.say("\n".join(MAILS[:5]))
        desktop.settle()
        assert desktop.caption.height == 32 + 24 * 5
        desktop.say(REPLY)
        desktop.settle()
        assert desktop.caption.height == 344

    desktop.run(scenario)


@pytest.mark.parametrize("is_over", [False, True])
def test_a_drag_over_the_words_selects_them_and_the_button_copies_them(
    desktop: Desktop, clipboard: AppKit.NSPasteboard, is_over: bool
) -> None:
    def scenario() -> None:
        start(desktop, is_over=is_over)
        desktop.say(REPLY)
        desktop.settle()
        caption = desktop.caption
        bar = desktop.bar_frame
        assert copy_button(desktop) is None
        first, last = place_of(caption, PICKED), place_of(caption, PICKED, True)
        for begin, end in ((first, last), (last, first)):
            # From the start of the first letter to the end of the last one.
            begin = begin[0] - 3 if begin is first else begin[0] + 3, begin[1]
            end = end[0] + 3 if end is last else end[0] - 3, end[1]
            drag(desktop, begin, end)
            assert caption.box.selected_text() == PICKED
            button = copy_button(desktop)
            assert button.title() == "复制"
            # Nothing has moved, and the work goes on.
            assert (desktop.caption.left, desktop.caption.top) == (
                caption.left,
                caption.top,
            )
            assert desktop.bar_frame == bar
            assert desktop.status == ("正在执行" if is_over else "正在思考")
        frame = button.frame()
        cross = caption.box.close_button.frame()
        # Beside the words, under the cross.
        assert frame.origin.x >= 508 - 52
        assert frame.origin.x + frame.size.width <= 508
        assert frame.origin.y + frame.size.height <= cross.origin.y
        button.performClick_(None)
        copied_at = desktop.now
        assert clipboard.stringForType_(AppKit.NSPasteboardTypeString) == PICKED
        while desktop.now - copied_at < 1.8:
            desktop.tick(0.1)
            assert copy_button(desktop).title() == "已复制"
        desktop.tick(0.3)
        assert copy_button(desktop) is None
        # The next selection can be copied too.
        drag(desktop, place_of(caption, "GitHub"), place_of(caption, "GitHub", True))
        assert copy_button(desktop).title() == "复制"
        # A click on the words ends the selection.
        drag(desktop, place_of(caption, "房东"))
        assert copy_button(desktop) is None

    desktop.run(scenario)


def test_a_drag_of_an_empty_place_moves_the_caption(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.say("\n".join(MAILS[:4]))
        desktop.settle()
        caption, bar = desktop.caption, desktop.bar_frame
        _, y = place_of(caption, "GitHub")
        # Behind the last word of a short line.
        empty = caption.left + 400, y
        drag(desktop, empty, (empty[0] - 30, empty[1] + 100))
        assert desktop.bar_frame[:2] == (bar[0] - 30, bar[1] + 100)
        assert (desktop.caption.left, desktop.caption.bottom) == (
            caption.left - 30,
            caption.bottom + 100,
        )
        assert copy_button(desktop) is None

    desktop.run(scenario)


def test_a_drag_of_an_edge_still_changes_the_size(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop, is_over=True)
        desktop.say(REPLY)
        desktop.settle()
        caption = desktop.caption
        right, middle = caption.left + caption.width, caption.bottom + 100
        drag(desktop, (right - 2, middle), (right - 102, middle))
        assert desktop.caption.width == caption.width - 100
        assert desktop.caption.left == caption.left

    desktop.run(scenario)


def test_a_selection_goes_on_past_the_edge_and_stays_while_the_reply_is_typed(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.say(LONG)
        desktop.tick(8)
        caption = desktop.caption
        caption.scroll_up(1000)
        x, y = place_of(caption, "1. 促销邮件")
        assert mouse(desktop, DOWN, x - 3, y)
        seen = {caption.shown_text}
        for _ in range(4):
            # The pointer stays under the text, which comes up line by line.
            assert mouse(desktop, DRAGGED, x + 400, caption.bottom + 2)
            desktop.tick()
            seen.add(caption.shown_text)
        assert len(seen) > 2
        assert mouse(desktop, UP, x + 400, caption.bottom + 2)
        picked = caption.box.selected_text()
        assert LONG.startswith(picked) and picked.count("\n") > 22
        desktop.settle()
        assert desktop.caption.text == LONG
        assert caption.box.selected_text() == picked
        assert copy_button(desktop).title() == "复制"

    desktop.run(scenario)


def test_the_caption_stays_where_the_user_selects_in_it(desktop: Desktop) -> None:
    def scenario() -> None:
        start(desktop, is_over=True)
        desktop.say(REPLY)
        desktop.settle()
        caption = desktop.caption
        x, y = place_of(caption, "银行")
        assert mouse(desktop, DOWN, x, y)
        # The button is held, and the pointer has left the caption.
        assert mouse(desktop, DRAGGED, 5, 890)
        desktop.act((200, 300))
        desktop.tick()
        assert (desktop.caption.left, desktop.caption.bottom) == (
            caption.left,
            caption.bottom,
        )

    desktop.run(scenario)


def test_an_emoji_is_copied_whole(
    desktop: Desktop, clipboard: AppKit.NSPasteboard
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.say("都好了👨‍👩‍👧，明天见。")
        desktop.settle()
        caption = desktop.caption
        x, y = place_of(caption, "了")
        drag(desktop, (x + 4, y), (place_of(caption, "，")[0] - 8, y))
        copy_button(desktop).performClick_(None)
        copied = clipboard.stringForType_(AppKit.NSPasteboardTypeString)
        assert copied == "👨‍👩‍👧"

    desktop.run(scenario)


@pytest.mark.parametrize("next_text", ["reply", "after the cross", "question"])
def test_another_reply_has_nothing_selected(desktop: Desktop, next_text: str) -> None:
    def scenario() -> None:
        start(desktop)
        question = {"type": "assistant_message", "kind": "question"}
        if next_text == "question":
            desktop.event(question | {"id": 1, "text": "GitHub 还是邮件？"})
        else:
            desktop.say(REPLY)
        desktop.settle()
        caption = desktop.caption
        drag(desktop, place_of(caption, "GitHub"), place_of(caption, "GitHub", True))
        assert copy_button(desktop) is not None
        if next_text == "question":
            # Its window is as large.
            desktop.event({"type": "question_answered", "id": 1})
            desktop.event(question | {"id": 2, "text": "今天还是明天？"})
        elif next_text == "after the cross":
            desktop.controls.dismiss_box()
            desktop.tick()
            # The next one starts with the same words.
            desktop.say(REPLY + "就这些。")
        else:
            desktop.say("明天上午九点有一个会，地点在三楼的会议室，请带上材料。")
        desktop.settle()
        assert copy_button(desktop) is None
        assert desktop.caption.box.selected_text() == ""

    desktop.run(scenario)


def test_the_bar_stays_while_the_user_selects_in_a_reply_that_is_typed(
    desktop: Desktop,
) -> None:
    def scenario() -> None:
        start(desktop)
        desktop.move((400, 820))
        desktop.tick()
        desktop.say(REPLY)
        desktop.tick(1)
        bar = desktop.bar_frame
        assert mouse(desktop, DOWN, *place_of(desktop.caption, "封邮件"))
        for _ in range(3):
            desktop.tick(1)
            assert desktop.bar_frame == bar
        assert mouse(desktop, UP, *place_of(desktop.caption, "封邮件"))
        desktop.settle()
        # The reply scrolls in the room over the bar, which never moves by itself.
        assert desktop.bar_frame == bar
        assert desktop.caption.top <= 900

    desktop.run(scenario)


@pytest.mark.parametrize("bottom", [300, 500, 668])
def test_a_caption_over_the_bar_never_goes_under_it(
    desktop: Desktop, bottom: int
) -> None:
    """It grows up to the edge of the screen and then scrolls, and it makes room for the words of the user."""

    def scenario() -> None:
        start(desktop)
        desktop.drag((466, bottom))
        desktop.act((520, bottom + 100))
        desktop.say(LONG)
        heights = []
        for _ in range(400):
            desktop.tick(0.05)
            assert desktop.caption.bottom >= bottom + 48 + 8
            assert desktop.caption.top <= 900
            heights.append(desktop.caption.top - desktop.caption.bottom)
        assert heights == sorted(heights)
        assert desktop.caption.text == LONG
        # Nearly all of the room, but no half line.
        assert heights[-1] > min(540, 900 - bottom - 56) - 24 - 12
        desktop.speak("还有一件事，" * 40)
        desktop.tick()
        _, _, _, bar_height = desktop.bar_frame
        assert bar_height > 100
        assert desktop.caption.bottom >= bottom + bar_height + 8
        assert desktop.caption.top <= 900
        desktop.event({"type": "speech_stopped"})
        desktop.event({"type": "ignored", "text": "还有一件事"})
        desktop.tick(10)
        assert desktop.caption.bottom >= bottom + 48 + 8
        assert desktop.caption.top - desktop.caption.bottom == heights[-1]

    desktop.run(scenario)


@pytest.mark.parametrize("bar_bottom", [668, 500, 400, 330])
@pytest.mark.parametrize("point", [(700, 300), (700, 200), (250, 200), (1300, 250)])
def test_the_caption_of_a_pointer_lower_than_the_bar_stays_lower_than_the_bar(
    desktop: Desktop, point: tuple[int, int], bar_bottom: int
) -> None:
    """Chenyang confirmed this. It covers neither the bar nor the input box while it grows. A text without room there scrolls."""

    def scenario() -> None:
        start(desktop)
        desktop.drag((466, bar_bottom))
        desktop.act(point)
        desktop.say(LONG)
        bar = desktop.bar_frame
        request = next(
            Window(box) for box in desktop.boxes if isinstance(box, bar_box.RequestBox)
        )
        assert point[1] < bar[1] and request.top == bar[1] - 8
        heights = []
        while True:
            desktop.tick(0.05)
            (caption,) = (
                window
                for window in desktop.windows()
                if isinstance(window.box, bar_box.TaskBox)
            )
            assert 0 <= caption.bottom and caption.top <= bar[1]
            is_under = caption.top <= request.bottom
            is_beside = (
                caption.left + caption.width <= request.left
                or request.left + request.width <= caption.left
            )
            assert is_under or is_beside
            heights.append(caption.height)
            if caption.text == LONG:
                break
            else:
                pass
        assert heights == sorted(heights) and heights[-1] > heights[0]
        assert desktop.bar_frame == bar

    desktop.run(scenario)
