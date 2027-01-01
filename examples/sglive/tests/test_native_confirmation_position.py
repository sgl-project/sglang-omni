"""Drive the native refresh loop without displaying windows or sending input."""

from __future__ import annotations

import math
import queue
import re
import sys
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gateway.bar.state import (
    BOX_HEIGHT,
    BOX_WIDTH,
    CROSS_ROOM,
    LINE_HEIGHT,
    MAX_TEXT_CHARACTERS,
    PADDING,
    Bar,
    BoxContent,
)

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import box as bar_box
    from gateway.bar import fonts
    from gateway.bar import macos as bar_macos
    from gateway.bar import pointer as bar_pointer
    from gateway.bar.box import RequestBox, TaskBox, box_origin
    from gateway.bar.confirmation import ConfirmationContent

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")


class NativeAppKit(SimpleNamespace):
    def __getattr__(self, name: str) -> object:
        return getattr(AppKit, name)


class NativePanelSession:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        screen_frame: tuple[float, float, float, float],
        backing_scale: int,
    ) -> None:
        self.frame = AppKit.NSMakeRect(0, 0, 1, 1)
        self.screen_frame = screen_frame
        self.backing_scale = backing_scale
        self.now = 0.0
        self.views = queue.Queue()
        self.bar = Bar(chinese=True)
        self.panel = Mock(editing=False)
        self.box, self.reply = Mock(is_shown=False), Mock(is_shown=False)
        self.box.placed = (0, 0), (508, 100)
        self.request = Mock()
        self.request.lay_out.return_value = 56
        self.request.is_in_hand.return_value = False
        self.box.is_in_hand.return_value = self.reply.is_in_hand.return_value = False
        self.step = Mock()
        self.panel.frame.side_effect = lambda: self.frame
        self.panel.isVisible.return_value = False
        self.content = AppKit.NSView.alloc().initWithFrame_(self.frame)
        self.panel.contentView.return_value = self.content
        self.screen = Mock()
        self.screen.visibleFrame.side_effect = lambda: AppKit.NSMakeRect(
            *self.screen_frame
        )
        self.screen.frame.side_effect = self.screen.visibleFrame
        self.screen.deviceDescription.return_value = {"NSScreenNumber": 1}
        self.panel.screen.return_value = self.screen
        self.panel.setFrame_display_.side_effect = self.place
        self.panel.setFrameOrigin_.side_effect = lambda origin: self.place(
            (origin, (self.frame.size.width, self.frame.size.height)), True
        )
        self.panel.setDelegate_.side_effect = self.set_controls
        self.factory = Mock()
        self.factory.alloc.return_value.initWithContentRect_styleMask_backing_defer_.side_effect = (
            self.initialize
        )
        self.application = Mock()
        self.timer = Mock()
        self.timer.scheduledTimerWithTimeInterval_repeats_block_.side_effect = (
            self.set_refresh
        )
        replacements = {
            "NSApplication": Mock(
                sharedApplication=Mock(return_value=self.application)
            ),
            "NSTimer": self.timer,
            "NSScreen": Mock(
                screens=lambda: [self.screen], mainScreen=lambda: self.screen
            ),
        }
        appkit = NativeAppKit(**replacements)
        monkeypatch.setattr(bar_macos, "AppKit", appkit)
        monkeypatch.setattr(bar_macos, "FloatingPanel", self.factory)
        monkeypatch.setattr(
            bar_macos, "TaskBox", Mock(side_effect=(self.box, self.reply))
        )
        monkeypatch.setattr(bar_macos, "RequestBox", Mock(return_value=self.request))
        monkeypatch.setattr(bar_macos, "StepLine", Mock(return_value=self.step))
        monkeypatch.setattr(
            bar_macos,
            "marker_location",
            lambda point, is_usable: (
                (point, self.screen_frame) if point[0] < 1440 else None
            ),
        )
        monkeypatch.setattr(bar_macos, "user_pointer", lambda: (700, 600))
        monkeypatch.setattr(bar_macos, "screen_in_use", lambda: self.screen)
        monkeypatch.setattr(bar_macos, "start_reading", lambda **kwargs: self.views)
        monkeypatch.setattr(
            bar_macos, "time", SimpleNamespace(monotonic=lambda: self.now)
        )
        monkeypatch.setattr(bar_macos, "send_message", Mock())
        monkeypatch.setattr(sys, "argv", ["bar_macos", "--controls"])

    def initialize(self, frame: tuple, *arguments: object) -> Mock:
        self.place(frame, False)
        return self.panel

    def place(self, frame: tuple, display: bool) -> None:
        origin, size = frame
        scale = self.backing_scale
        self.frame = AppKit.NSMakeRect(
            math.floor(origin[0] * scale) / scale,
            math.floor(origin[1] * scale) / scale,
            size[0],
            size[1],
        )
        self.content.setFrameSize_(size)

    def set_controls(self, controls: bar_macos.BarControls) -> None:
        self.controls = controls

    def set_refresh(
        self, interval: float, repeats: bool, refresh: Callable[[object], None]
    ) -> None:
        self.refresh = refresh

    def event(self, event: dict[str, object]) -> None:
        self.views.put(self.bar.apply(event))
        self.tick()

    def tick(self) -> None:
        self.now += bar_macos.SCREEN_POLL_SECONDS + 0.01
        self.refresh(None)

    def move(self, origin: tuple[float, float]) -> None:
        self.frame = AppKit.NSMakeRect(
            origin[0], origin[1], self.frame.size.width, self.frame.size.height
        )

    def origin(self) -> tuple[float, float]:
        return self.frame.origin.x, self.frame.origin.y

    def run(self, scenario: Callable[[], None]) -> None:
        self.application.run.side_effect = scenario
        bar_macos.main()


def input_of(capsule: AppKit.NSView) -> AppKit.NSTextView:
    return next(
        view.documentView()
        for view in capsule.subviews()
        if isinstance(view, AppKit.NSScrollView)
    )


def test_every_text_of_the_capsule_has_both_languages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    click = {"action": "click", "target": "Send", "again": True, "checkout": True}
    question = {"type": "assistant_message", "kind": "question", "text": "Which one?"}
    events = [
        {"type": "session_state", "connected": True},
        {"type": "mic_state", "active": False, "pending": True},
        {"type": "mic_state", "active": True},
        {"type": "speech_started"},
        {"type": "speech_stopped"},
        {"type": "phase", "phase": "routing"},
        {"type": "task", "text": "Send it", "route": "look"},
        {"type": "action_started", "action": click},
        {"type": "confirm_request", "action": click},
        {"type": "declined", "action": click},
        question | {"id": 1},
        {"type": "mic_state", "active": False},
        {"type": "question_answered", "id": 1},
        {"type": "stopped", "reason": "bar"},
        {"type": "dictation", "on": True},
        {"type": "dictation", "on": False},
        {"type": "ignored", "text": "hm"},
        {"type": "done", "status": "failed", "answer": ""},
    ]
    chinese_character = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

    def texts(session: NativePanelSession) -> list[str]:
        found = []
        views = [session.content]
        while views:
            view = views.pop()
            views.extend(view.subviews())
            found += [view.toolTip(), view.accessibilityLabel()]
            if isinstance(view, bar_macos.StatusButton):
                found.append(view.title())
                room = view.cell().titleRectForBounds_(view.bounds()).size.width
                fits = view.attributedTitle().size().width <= room
                assert fits or "Send" in view.title(), view.title()
            elif isinstance(view, AppKit.NSButton):
                found.append(view.title())
            elif isinstance(view, AppKit.NSTextField):
                found += [view.stringValue(), view.placeholderString()]
            else:
                pass
        if session.box.show.called:
            shown = session.box.show.call_args.args[0]
            found += [shown.title, shown.text, shown.needs]
        else:
            pass
        return [str(text or "") for text in found]

    def record(chinese: bool) -> list[list[str]]:
        session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
        session.bar = Bar(chinese=chinese)
        steps = []

        def scenario() -> None:
            for event in events:
                session.event(event)
                steps.append(texts(session))
                session.controls.begin_editing()
                session.panel.editing = True
                steps.append(texts(session))
                session.controls.cancel_editing()

        session.run(scenario)
        return steps

    seen = set()
    for chinese, english in zip(record(True), record(False), strict=True):
        assert [text for text in english if chinese_character.search(text)] == []
        for one, other in zip(chinese, english, strict=True):
            assert one == other or chinese_character.search(one), (one, other)
            seen.add((one, other))
    assert ("正在监听", "Listening") in seen
    assert ("轻点开始输入", "Click to type") in seen
    assert len({one for one, other in seen if one != other}) > 30


def test_ordinary_refresh_does_not_pull_a_dragged_capsule_back_onscreen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mic and status updates previously moved a deliberately offscreen capsule."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.move((-60, 200))
        for event in (
            {"type": "mic_state", "active": True},
            {"type": "speech_started"},
            {"type": "user_text", "text": "继续"},
            {"type": "speech_stopped"},
        ):
            session.event(event)
            assert session.origin() == (-60, 200)

    session.run(scenario)


def test_only_a_display_that_is_gone_or_changed_moves_the_capsule_sideways(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar lies over the edge between two displays when the user drags it across."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    right_frame = [1440, 0, 1440, 900]
    right = Mock()
    right.visibleFrame.side_effect = lambda: AppKit.NSMakeRect(*right_frame)
    right.deviceDescription.return_value = {"NSScreenNumber": 2}
    displays = [session.screen, right]
    screens = Mock(screens=lambda: displays, mainScreen=lambda: session.screen)
    monkeypatch.setattr(bar_macos.AppKit, "NSScreen", screens, raising=False)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        for is_held in (True, False):
            for display, x in ((right, 1300), (session.screen, 1100), (right, 1250)):
                session.panel.grip.offset = (0, 0) if is_held else None
                session.panel.screen.return_value = display
                session.move((x, 300))
                session.event({"type": "mic_state", "active": is_held})
                session.tick()
                assert session.origin() == (x, 300)
        # The display it is on gets smaller, and then goes away.
        right_frame[2] = 1024
        session.move((2400, 300))
        session.tick()
        assert session.origin()[0] + session.frame.size.width == 1440 + 1024
        displays.remove(right)
        session.panel.screen.return_value = session.screen
        session.tick()
        assert session.origin()[0] + session.frame.size.width == 1440

    monkeypatch.setattr(
        bar_macos.AppKit, "NSEvent", Mock(pressedMouseButtons=lambda: 1), raising=False
    )
    bar_macos.AppKit.NSEvent.mouseLocation.return_value = AppKit.NSMakePoint(5, 890)
    session.run(scenario)


@pytest.mark.parametrize("backing_scale", [1, 2])
def test_native_frame_rounding_does_not_drift_confirmation_anchor(
    monkeypatch: pytest.MonkeyPatch, backing_scale: int
) -> None:
    """Rounded programmatic frames must not look like a new user drag on refresh."""
    session = NativePanelSession(
        monkeypatch, (-1920.25, -180.5, 1920, 1080), backing_scale
    )

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.move((-1644.0 if backing_scale == 1 else -1644.5, 844.0))
        session.tick()
        original = session.origin()
        for cycle in range(3):
            session.event(
                {
                    "type": "confirm_request",
                    "action": {"action": "click", "target": "发送报告"},
                }
            )
            session.tick()
            session.event({"type": "speech_started"})
            session.controls.begin_editing()
            session.tick()
            session.controls.cancel_editing()
            session.event({"type": "speech_stopped"})
            # Equal-height replacement text still has to reach the actual card.
            session.event(
                {
                    "type": "confirm_request",
                    "action": {"action": "click", "target": "取消报告"},
                }
            )
            card = session.content.subviews()[0]
            scroll = next(
                part
                for part in card.subviews()
                if isinstance(part, AppKit.NSScrollView)
            )
            assert scroll.documentView().string() == "点击 取消报告"
            session.event(
                {
                    "type": "declined",
                    "action": {"action": "click", "target": "取消报告"},
                }
            )
            # The capsule makes room for the caption until it is closed.
            session.controls.dismiss_box()
            session.tick()
            assert session.origin() == original, cycle
            assert session.frame.size.width == 515
        # A real subsequent drag still becomes the position restored after a card.
        session.move((original[0] + 12, original[1] - 8))
        session.tick()
        dragged = session.origin()
        session.event(
            {
                "type": "confirm_request",
                "action": {"action": "click", "target": "发送报告"},
            }
        )
        session.event({"type": "stopped", "reason": "key"})
        assert session.origin() == dragged

    session.run(scenario)


def test_same_display_visible_frame_change_repositions_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached card layout must still fit after its display's usable bounds change."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.move((1150, 800))
        session.tick()
        session.event(
            {
                "type": "confirm_request",
                "action": {"action": "click", "target": "发送报告"},
            }
        )
        previous_origin = session.origin()
        previous_size = session.frame.size
        session.screen_frame = (0, 0, 1024, 480)
        session.tick()
        # The screen ID and text height stay the same; only the usable bounds changed.
        assert session.screen.deviceDescription()["NSScreenNumber"] == 1
        assert session.frame.size == previous_size
        assert session.origin() != previous_origin
        assert 0 <= session.frame.origin.x <= 1024 - session.frame.size.width
        assert 0 <= session.frame.origin.y <= 480 - session.frame.size.height

    session.run(scenario)


def test_native_draft_keeps_question_id_captured_when_editing_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event(
            {
                "type": "assistant_message",
                "kind": "question",
                "id": 1,
                "text": "Question A",
            }
        )
        session.controls.begin_editing()
        capsule = session.content.subviews()[1]
        field = input_of(capsule)
        assert field.accessibilityLabel() == "输入回复…"
        field.setString_("answer A")
        session.event(
            {"type": "question_answered", "id": 1, "text": "other client answered"}
        )
        session.event(
            {
                "type": "assistant_message",
                "kind": "question",
                "id": 2,
                "text": "Question B",
            }
        )
        session.controls.finish_editing()
        bar_macos.send_message.assert_called_with(
            {"type": "question_response", "id": 1, "text": "answer A"}
        )
        session.controls.begin_editing()
        field.setString_("answer B")
        session.controls.finish_editing()
        bar_macos.send_message.assert_called_with(
            {"type": "question_response", "id": 2, "text": "answer B"}
        )
        session.event({"type": "question_answered", "id": 2, "text": "answer B"})
        session.controls.begin_editing()
        assert field.accessibilityLabel() == "输入指令…"
        field.setString_("ordinary command")
        session.controls.finish_editing()
        bar_macos.send_message.assert_called_with(
            {"type": "bar_text", "text": "ordinary command"}
        )

    session.run(scenario)


@pytest.mark.parametrize(
    "chinese, expected_notice, expected_idle_status, expected_reply_status",
    [
        (True, f"输入不能超过 {MAX_TEXT_CHARACTERS} 字", "轻点开始输入", "等待回复"),
        (
            False,
            f"Max {MAX_TEXT_CHARACTERS:,} characters",
            "Click to type",
            "Waiting for your reply",
        ),
    ],
)
def test_native_overlong_submit_cancels_compose_preserves_draft_and_shows_notice(
    monkeypatch: pytest.MonkeyPatch,
    chinese: bool,
    expected_notice: str,
    expected_idle_status: str,
    expected_reply_status: str,
) -> None:
    """Over-limit bar submissions must cancel composing, keep the draft, and show a clear notice."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    session.bar = Bar(chinese=chinese)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        capsule = session.content.subviews()[1]
        field = input_of(capsule)
        status_button = next(
            view
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )
        overlong_text = "a" * (MAX_TEXT_CHARACTERS + 1)

        # Over-limit command submission exits editing, cancels compose, preserves draft, and shows notice.
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert session.panel.editing is False
        assert str(field.string()) == overlong_text
        assert str(status_button.attributedTitle().string()) == expected_notice
        room = (
            status_button.cell().titleRectForBounds_(status_button.bounds()).size.width
        )
        assert status_button.attributedTitle().size().width <= room
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "bar_command", "command": "cancel_compose"},
        ]

        # Re-entering editing and cancelling restores the normal idle status.
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        session.controls.cancel_editing()
        assert str(status_button.attributedTitle().string()) == expected_idle_status

        # Exact limit command (with surrounding spaces) submits normally and clears the draft.
        exact_command = "c" * MAX_TEXT_CHARACTERS
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setString_(f"  {exact_command}  ")
        session.controls.finish_editing()
        assert str(field.string()) == ""
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "bar_text", "text": exact_command},
        ]

        # Over-limit question reply cancels compose and preserves draft until shortened.
        session.event(
            {
                "type": "assistant_message",
                "kind": "question",
                "id": 7,
                "text": "Which file?",
            }
        )
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert session.panel.editing is False
        assert str(field.string()) == overlong_text
        assert str(status_button.attributedTitle().string()) == expected_notice
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "bar_command", "command": "cancel_compose"},
        ]

        exact_reply = "r" * MAX_TEXT_CHARACTERS
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setString_(exact_reply)
        session.controls.finish_editing()
        assert str(field.string()) == ""
        assert str(status_button.attributedTitle().string()) == expected_reply_status
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "question_response", "id": 7, "text": exact_reply},
        ]

    session.run(scenario)


@pytest.mark.parametrize(
    "chinese, expected_notice, expected_work_status, expected_confirm_status, expected_declined_status, expected_idle_status",
    [
        (
            True,
            f"输入不能超过 {MAX_TEXT_CHARACTERS} 字",
            "正在执行",
            "等待确认",
            "已取消",
            "轻点开始输入",
        ),
        (
            False,
            f"Max {MAX_TEXT_CHARACTERS:,} characters",
            "Working",
            "Waiting for your confirmation",
            "Cancelled",
            "Click to type",
        ),
    ],
)
def test_limit_notice_survives_running_task_updates_until_expiry_or_preemption(
    monkeypatch: pytest.MonkeyPatch,
    chinese: bool,
    expected_notice: str,
    expected_work_status: str,
    expected_confirm_status: str,
    expected_declined_status: str,
    expected_idle_status: str,
) -> None:
    """Running task status updates must not hide the length notice immediately, while expiry, confirm, and disconnect clear it."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    session.bar = Bar(chinese=chinese)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "Open notes", "route": "look"})
        capsule = session.content.subviews()[1]
        field = input_of(capsule)
        (status_button,) = (
            view
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )

        def status() -> str:
            return str(status_button.attributedTitle().string())

        overlong_text = "a" * (MAX_TEXT_CHARACTERS + 1)

        # Over-limit submission during a running task keeps the notice visible across subsequent task updates.
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert status() == expected_notice

        session.event(
            {
                "type": "action_started",
                "action": {"action": "click", "target": "Notes"},
            }
        )
        assert status() == expected_notice

        session.event(
            {
                "type": "action",
                "step": 0,
                "status": "succeeded",
                "action": {"action": "click", "target": "Notes"},
            }
        )
        assert status() == expected_notice

        # Once LIMIT_NOTICE_SECONDS elapses, the next refresh restores the latest task status with no new event.
        session.now += bar_macos.LIMIT_NOTICE_SECONDS
        session.tick()
        assert status() == expected_work_status

        # A safety confirmation request preempts the notice immediately.
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert status() == expected_notice

        session.event(
            {
                "type": "confirm_request",
                "action": {"action": "click", "target": "Delete"},
            }
        )
        assert status() == expected_confirm_status

        # Over-limit submission during an active confirmation never obscures the confirmation prompt.
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert status() == expected_confirm_status

        # Clearing limit_notice_until during confirmation ensures no stale notice resurfaces once declined.
        session.event(
            {"type": "declined", "action": {"action": "click", "target": "Delete"}}
        )
        assert status() == expected_declined_status

        # Disconnect clears the notice even when reconnect arrives in the same refresh batch.
        session.controls.begin_editing()
        field.setString_(overlong_text)
        session.controls.finish_editing()
        assert status() == expected_notice

        session.views.put(
            session.bar.apply({"type": "session_state", "connected": False})
        )
        session.views.put(
            session.bar.apply({"type": "session_state", "connected": True})
        )
        session.tick()
        assert status() == expected_idle_status

    session.run(scenario)


def test_the_native_box_stays_until_it_is_closed_and_the_next_reply_reopens_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "整理报告", "route": "look"})
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "甲：检查中"}
        )
        assert session.box.show.call_args.args[0].text == "甲：检查中"
        assert session.frame.size.width == 515 and session.frame.size.height == 55
        session.box.hide.reset_mock()
        session.now += 1000
        session.tick()
        session.box.hide.assert_not_called()
        session.controls.dismiss_box()
        session.box.show.reset_mock()
        session.tick()
        session.box.hide.assert_called()
        session.box.show.assert_not_called()
        session.event({"type": "done", "answer": "报告好了。"})
        # The reply is typed out.
        assert session.box.show.call_args.args[0].text == "甲：检查中\n\n报"
        session.tick()
        assert session.box.show.call_args.args[0].text == "甲：检查中\n\n报告好了。"

    session.run(scenario)


def test_the_native_reply_and_step_are_beside_the_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def act(x: float) -> dict[str, object]:
        action = {"action": "click", "target": "发送"}
        return {"type": "action", "step": 0, "action": action, "desktop_point": [x, 9]}

    question = {"type": "assistant_message", "kind": "question", "id": 1}
    question["text"] = "哪份？"

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "整理报告", "route": "look"})
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "甲：好了"}
        )
        # Until the agent acts, the line is beside the pointer of the user and the caption over the capsule.
        assert session.step.show.call_args.args[:2] == (
            "步骤 1 · 正在观察屏幕…",
            (700, 600),
        )
        session.reply.show.assert_not_called()
        session.event(act(500))
        text, point, capsule, others = session.step.show.call_args.args
        assert (text, point) == ("步骤 1 · ✓ 点击 发送", (500, 9))
        # The request under the capsule is kept clear too.
        x, y = session.origin()
        assert capsule == (x, y - 64, 508, 112) and others == ()
        assert session.request.lay_out.call_args.args[0] == "整理报告"
        content, _, can_close, _, screen, point, _, box_id = (
            session.reply.show.call_args.args
        )
        assert (content.title, content.text) == ("", "甲：好了")
        assert can_close and point == (500, 9) and screen == (0, 0, 1440, 900)
        session.reply.box_id = box_id
        session.event(question)
        content, _, can_close = session.reply.show.call_args.args[:3]
        assert content.text == "甲：好了\n\n哪份？" and content.needs and not can_close
        preview = preview_of(session.content.subviews()[1])
        session.event({"type": "speech_started"})
        for words in ("第二", "第二份"):
            session.event({"type": "speech_preview", "text": words})
            assert not preview.isHidden() and preview.documentView().string() == words
        session.event({"type": "speech_stopped"})
        session.event({"type": "user_text", "text": "第二份", "partial": False})
        assert preview.isHidden()
        session.event({"type": "question_answered", "id": 2})
        session.event({"type": "question_answered", "id": 1})
        # An answer is no request.
        assert session.request.lay_out.call_args.args[0] == "整理报告"
        session.event({"type": "done", "answer": "报告好了。"})
        assert session.step.show.call_args.args[0] == ""
        session.tick()
        assert session.reply.show.call_args.args[0].text == "甲：好了\n\n报告好了。"
        assert session.reply.show.call_args.args[7] == box_id
        # The user has moved it to the other display, where it stays.
        displays = [Mock(), Mock()]
        for display, left in zip(displays, (0, 1440)):
            display.frame.return_value = AppKit.NSMakeRect(left, 0, 1440, 900)
            display.visibleFrame.return_value = AppKit.NSMakeRect(left, 0, 1440, 875)
            display.deviceDescription.return_value = {"NSScreenNumber": left}
        monkeypatch.setattr(
            bar_macos.AppKit,
            "NSScreen",
            Mock(screens=lambda: displays, mainScreen=lambda: session.screen),
        )
        session.reply.display_mark.return_value = 1300, 100, 340, 240
        session.reply.follows.return_value = False
        # The pointer lock takes it away, and it comes back.
        for kind, method in (("lock", "hide"), ("unlock", "show")):
            getattr(session.reply, method).reset_mock()
            session.event({"type": f"pointer_{kind}", "id": 1})
            getattr(session.reply, method).assert_called()
        assert session.reply.show.call_args.args[4] == (1440, 0, 1440, 875)
        assert session.reply.show.call_args.args[5] is None
        # The display it opened on is gone.
        with monkeypatch.context() as patch:
            patch.setattr(bar_macos, "marker_location", lambda *_: None)
            session.reply.hide.reset_mock()
            session.tick()
            session.reply.hide.assert_not_called()
        session.controls.dismiss_box()
        session.reply.show.reset_mock()
        session.box.show.reset_mock()
        session.tick()
        session.reply.show.assert_not_called()
        session.box.show.assert_not_called()
        # A pointer on a display that is gone has nothing beside it.
        session.reply.follows.return_value = True
        session.event({"type": "task", "text": "查天气", "route": "look"})
        session.event(act(5000))
        session.event({"type": "done", "answer": "今天晴。"})
        session.tick()
        session.reply.show.assert_not_called()
        assert session.box.show.call_args.args[0].text == "今天晴。"

    session.run(scenario)


def test_the_native_caption_changes_its_window_at_the_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first click of the agent hid the window that the user dragged."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    task = {"type": "task", "text": "整理报告", "route": "look"}
    progress = {"type": "assistant_message", "kind": "progress", "text": "甲：好了"}
    action = {"action": "click", "target": "发送"}
    act = {"type": "action", "step": 0, "action": action, "desktop_point": [500, 9]}

    def show(*events: dict[str, object]) -> None:
        for shown in (session.box, session.reply):
            shown.reset_mock()
        for event in events:
            session.event(event)

    def check(shown: Mock, other: Mock) -> None:
        shown.hide.assert_not_called()
        assert "甲：好了" in shown.show.call_args.args[0].text
        # The words of the user stay over the capsule.
        for call in other.show.call_args_list:
            assert other is session.box and "甲：好了" not in call.args[0].text

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        show(task, progress)
        session.box.is_in_hand.return_value = True
        show(act)
        check(session.box, session.reply)
        session.box.is_in_hand.return_value = False
        show()
        session.tick()
        check(session.reply, session.box)
        # The next task has not acted yet, so its caption belongs over the capsule.
        session.reply.is_in_hand.return_value = True
        session.reply.follows.return_value = False
        session.reply.placed = (518, 9), (340, 100)
        session.reply.display_mark.return_value = 518, 9, 340, 100
        show(task | {"text": "下一个"}, progress)
        check(session.reply, session.box)
        session.reply.is_in_hand.return_value = False
        show()
        session.tick()
        check(session.box, session.reply)

    session.run(scenario)


@pytest.mark.parametrize("has_acted", [False, True])
def test_a_native_failure_can_be_read_in_the_caption(
    monkeypatch: pytest.MonkeyPatch, has_acted: bool
) -> None:
    """The capsule has only a short state now, so the reason needs another place."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    click = {"action": "click", "target": "发送"}

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "整理报告", "route": "look"})
        if has_acted:
            session.event(
                {"type": "action", "step": 0, "action": click, "desktop_point": [9, 9]}
            )
        else:
            pass
        session.event({"type": "done", "status": "stuck", "answer": "Stuck: no way"})
        shown = session.reply if has_acted else session.box
        assert shown.show.call_args.args[0].text == "任务遇到阻碍 · Stuck: no way"
        capsule = session.content.subviews()[1]
        titles = [
            str(view.attributedTitle().string())
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        ]
        assert titles == ["没有完成"]

    session.run(scenario)


def test_the_native_box_is_placed_by_the_capsule_the_user_sees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window is wider and higher than the capsule, with room for the button that ends the session."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "甲：好了"}
        )
        x, y = session.origin()
        assert session.box.show.call_args.args[3] == (x, y, 508, 48)

    session.run(scenario)


def preview_of(capsule: AppKit.NSView) -> AppKit.NSScrollView:
    return next(
        view
        for view in capsule.subviews()
        if isinstance(view, AppKit.NSScrollView)
        and not view.documentView().isEditable()
    )


@pytest.mark.parametrize("backing_scale", [1, 2])
def test_long_mac_command_wraps_and_keeps_the_controls_on_screen(
    monkeypatch: pytest.MonkeyPatch, backing_scale: int
) -> None:
    """The capsule changed width and cut off speech in the selected font."""
    monkeypatch.setattr(fonts, "FONT_NAME", "mono")
    monkeypatch.setattr(bar_macos, "panel_is_on_screen", lambda: False)
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), backing_scale)
    text = "核对每一项合成记录的日期和编号" * 14 + "\n最后保留纸鸢"

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.move((100, 200))
        card, capsule, close = session.content.subviews()
        scroll = preview_of(capsule)
        document = scroll.documentView()
        session.event({"type": "speech_started"})
        for words in ("打开列表", "第一行\n第二行", text):
            session.event({"type": "user_text", "text": words, "partial": True})
            assert not scroll.isHidden() and card.isHidden()
            assert document.string() == document.accessibilityLabel() == words
            assert session.origin() == (100, 200)
            assert capsule.frame().size.width == 508
            assert AppKit.NSContainsRect(session.content.bounds(), close.frame())
            if words == text:
                assert capsule.frame().size.height > 68
            else:
                assert capsule.frame().size.height == (100 if "\n" in words else 80)
        session.event({"type": "pointer_lock", "id": 1})
        session.panel.orderOut_.assert_called()
        session.event({"type": "pointer_unlock", "id": 1})
        assert document.string() == text
        session.event({"type": "speech_stopped"})
        assert scroll.isHidden() and card.isHidden()
        session.request.lay_out.assert_not_called()
        session.event({"type": "task", "text": text, "route": "look"})
        assert capsule.frame().size == (508, 48)
        assert session.origin() == (100, 200)
        assert session.request.lay_out.call_args.args[0] == text
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "甲：已核对"}
        )
        progress, _, _, occupied = session.box.show.call_args.args[:4]
        assert progress.text == "甲：已核对"
        assert occupied[3] == AppKit.NSMaxY(capsule.frame())

    session.run(scenario)


@pytest.mark.parametrize("text", ["打开列表", "核对每一项的日期和编号，" * 48])
def test_words_during_a_task_appear_below_the_status_line(monkeypatch, text):
    session = NativePanelSession(monkeypatch, (-1440, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": text, "route": "look"})
        session.event(
            {
                "type": "action",
                "step": 0,
                "action": {"action": "click", "x": 10, "y": 12},
                "desktop_point": (10, 12),
            }
        )
        card, capsule, _ = session.content.subviews()
        (status,) = (
            v for v in capsule.subviews() if isinstance(v, bar_macos.StatusButton)
        )

        def layout():
            stop = capsule.subviews()[-1].frame()
            x, y = session.origin()
            return (
                x + stop.origin.x,
                y + capsule.frame().origin.y + stop.origin.y,
                capsule.frame().size.width,
            )

        before = layout()
        session.event({"type": "speech_started"})
        for words, partial in [("进度", True), ("进度怎么样", False)]:
            session.event({"type": "user_text", "text": words, "partial": partial})
            assert card.isHidden()
            if partial:
                assert layout() == (before[0], before[1] + 32, before[2])
                assert preview_of(capsule).documentView().string() == words
            else:
                assert layout() == before
                assert session.request.lay_out.call_args.args[0] == text
            assert status.attributedTitle().string() not in ("", words)
            if partial:
                session.event({"type": "speech_stopped"})
            else:
                pass
        session.event(
            {
                "type": "assistant_message",
                "kind": "progress",
                "requested": True,
                "text": "已核对第一项。",
            }
        )
        assert layout() == before
        assert "进度怎么样" not in status.accessibilityLabel()
        session.event({"type": "done", "answer": "完成"})
        session.event({"type": "speech_started"})
        session.event({"type": "user_text", "text": "下一句", "partial": True})
        assert preview_of(capsule).documentView().string() == "下一句"

    session.run(scenario)


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("top", [True, False])
def test_confirming_keeps_the_stop_button_in_place(monkeypatch, scale, top):
    session = NativePanelSession(monkeypatch, (-1440, 0, 1440, 900), scale)
    text = "核对每一项的日期和编号，" * 48 + "保留最后一条"
    action = {"action": "click", "target": "提交报告"}

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": text, "route": "look"})
        session.move((-1270, 900 - session.frame.size.height if top else 0))
        session.tick()
        card, capsule, close = session.content.subviews()

        def positions():
            stop = capsule.subviews()[-1].frame()
            assert not AppKit.NSIntersectsRect(
                capsule.convertRect_toView_(stop, session.content), close.frame()
            )
            x, y = session.origin()
            y += capsule.frame().origin.y
            return (
                x,
                y,
                capsule.frame().size.width,
                x + stop.origin.x,
                y + stop.origin.y,
            )

        original = positions()
        for target in ["提交报告", "请核对这份报告的全部内容。" * 600]:
            session.event(
                {"type": "confirm_request", "action": action | {"target": target}}
            )
            session.tick()
            if top:
                # Only the request goes under the capsule, which comes down for a card that does not fit over it.
                assert positions()[1] <= original[1]
            else:
                assert positions() == original
            shown = positions()
            assert card.frame().origin.y == AppKit.NSMaxY(capsule.frame()) + 8
            assert AppKit.NSContainsRect(
                AppKit.NSMakeRect(*session.screen_frame), session.frame
            )
            scroll = next(
                v for v in card.subviews() if isinstance(v, AppKit.NSScrollView)
            )
            assert target in scroll.documentView().string()
            assert scroll.hasVerticalScroller() == (len(target) > 100)
            session.event({"type": "declined", "action": action})
            session.controls.dismiss_box()
            session.tick()
            # It does not go back up after the card.
            assert positions() == shown
            assert card.isHidden()
        assert (shown[1] < original[1]) == top

    session.run(scenario)


def test_dragging_during_a_confirmation_moves_the_stop_button_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "route": "look", "text": "核对报告" * 120})
        action = {"action": "click", "target": "提交报告"}
        session.event({"type": "confirm_request", "action": action})
        capsule = session.content.subviews()[1]
        session.move((250, 350))
        session.tick()
        bottom = session.origin()[1] + capsule.frame().origin.y
        session.event({"type": "declined", "action": action})
        assert session.origin()[1] + capsule.frame().origin.y == bottom

    session.run(scenario)


def test_mac_transcription_survives_the_line_limit_and_display_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long transcribed command needs a readable tail even on a small display."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    text = "TestIdentifier" * 100 + "Final"

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "speech_started"})
        session.event({"type": "speech_preview", "text": text})
        card, capsule, close = session.content.subviews()
        scroll = preview_of(capsule)
        assert card.isHidden() and not scroll.isHidden()
        assert scroll.documentView().string() == text
        session.screen_frame = (0, 0, 320, 260)
        session.tick()
        assert AppKit.NSContainsRect(
            AppKit.NSMakeRect(*session.screen_frame), session.frame
        )
        assert AppKit.NSContainsRect(session.content.bounds(), close.frame())
        assert scroll.hasVerticalScroller()
        center = AppKit.NSMidX(scroll.frame()), AppKit.NSMidY(scroll.frame())
        hit = capsule.hitTest_(
            capsule.convertPoint_toView_(center, capsule.superview())
        )
        assert hit == scroll or hit.isDescendantOf_(scroll)
        visible = scroll.contentView().bounds()
        assert AppKit.NSMaxY(visible) >= scroll.documentView().frame().size.height - 1
        session.controls.begin_editing()
        assert scroll.isHidden()
        session.controls.cancel_editing()
        assert not scroll.isHidden() and scroll.documentView().string() == text
        session.event({"type": "speech_stopped"})
        session.event({"type": "task", "text": text, "route": "look"})
        assert scroll.isHidden() and card.isHidden()
        assert capsule.frame().size.height == 48
        session.event({"type": "dictation", "on": True})
        session.event({"type": "user_text", "text": text})
        assert card.isHidden()

    session.run(scenario)


def test_a_long_native_status_is_cut_with_an_ellipsis_in_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The title wrapped after the comma of the name, and its second line was not drawn."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    message = "麦克风打不开，请到系统设置里检查这个应用的权限，然后再试一次"

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "mic_state", "active": False, "message": message})
        button = next(
            view
            for view in session.content.subviews()[1].subviews()
            if isinstance(view, bar_macos.StatusButton)
        )
        title = button.attributedTitle()
        assert str(title.string()).startswith("麦克风打不开，请到")
        paragraph, _ = title.attribute_atIndex_effectiveRange_(
            AppKit.NSParagraphStyleAttributeName, 0, None
        )
        truncating = AppKit.NSLineBreakByTruncatingTail
        assert paragraph.lineBreakMode() == button.cell().lineBreakMode() == truncating
        session.event({"type": "speech_started"})
        room = button.cell().titleRectForBounds_(button.bounds()).size.width
        assert button.attributedTitle().size().width <= room

    session.run(scenario)


def test_the_native_reply_goes_after_the_chosen_seconds_unless_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    monkeypatch.setattr(sys, "argv", ["bar", "--controls", "--reply-seconds", "5"])
    pointer = Mock(return_value=AppKit.NSMakePoint(5, 5))
    monkeypatch.setattr(bar_macos.AppKit, "NSEvent", Mock(mouseLocation=pointer))
    session.box.drag = session.reply.drag = None
    session.box.is_shown, session.reply.is_shown = True, False
    session.box.placed = (540, 64), (340, 100)

    def is_shown_after(seconds: float) -> bool:
        session.box.show.reset_mock()
        session.now += seconds
        session.tick()
        return session.box.show.called

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "done", "answer": "报告好了。"})
        assert is_shown_after(3)
        pointer.return_value = AppKit.NSMakePoint(600, 100)
        assert is_shown_after(100)
        pointer.return_value = AppKit.NSMakePoint(5, 5)
        assert is_shown_after(3) and not is_shown_after(3)
        session.event({"type": "done", "answer": "又好了。"})
        assert is_shown_after(1)

    session.run(scenario)


def test_the_native_capsule_shows_no_old_reply_after_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def lines() -> list[str]:
        return [
            str(view.attributedTitle().string())
            for view in session.content.subviews()[1].subviews()
            if isinstance(view, bar_macos.StatusButton) and not view.isHidden()
        ]

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "整理报告", "route": "look"})
        session.event({"type": "done", "answer": "都整理好了。"})
        assert lines() == ["已完成"]
        session.event({"type": "speech_started"})
        assert lines() == ["正在听"]
        session.event({"type": "user_text", "text": "进度怎么样", "partial": True})
        assert (
            preview_of(session.content.subviews()[1]).documentView().string()
            == "进度怎么样"
        )
        session.event({"type": "speech_stopped"})
        session.event({"type": "ignored", "reason": "stale_progress"})
        assert lines() == ["已完成"]
        step = session.content.subviews()[1].subviews()
        step = [view for view in step if isinstance(view, bar_macos.StatusButton)][0]
        assert step.layer().cornerRadius() == 0

    session.run(scenario)


def test_the_native_box_makes_room_for_a_confirmation_and_the_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    question = {"type": "assistant_message", "kind": "question", "id": 1}

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event(question | {"text": "发给谁？"})
        content, _, can_close = session.box.show.call_args.args[:3]
        assert (content.text, content.needs) == ("发给谁？", "点击输入条回复")
        assert not can_close
        session.box.hide.reset_mock()
        session.event({"type": "pointer_lock", "id": 1})
        session.box.hide.assert_called()
        session.event({"type": "pointer_unlock", "id": 1})
        session.box.show.reset_mock()
        session.event(
            {"type": "confirm_request", "action": {"action": "click", "target": "发送"}}
        )
        card = session.content.subviews()[0]
        assert not card.isHidden()
        session.box.show.assert_not_called()

    session.run(scenario)


@pytest.mark.parametrize(
    "capsule, screen, origin",
    [
        ((600, 12, 220, 44), (0, 0, 1440, 900), (540, 64)),
        # It is never under the capsule, which comes down for it.
        ((600, 849, 220, 44), (0, 0, 1440, 900), (540, 901)),
        ((0, 12, 220, 44), (0, 0, 1440, 900), (0, 64)),
        ((-300, 12, 220, 44), (-1920, 0, 1920, 1080), (-360, 64)),
    ],
)
def test_the_box_is_next_to_the_capsule_and_on_the_screen(
    capsule: tuple[float, ...], screen: tuple[float, ...], origin: tuple[float, float]
) -> None:
    assert box_origin((340, 200), capsule, screen) == origin


def test_the_native_box_scrolls_to_a_reply_and_keeps_the_place_of_the_reader() -> None:
    AppKit.NSApplication.sharedApplication()
    view = AppKit.NSView.alloc().initWithFrame_(((0, 0), (340, 240)))
    white = AppKit.NSColor.whiteColor()
    content = ConfirmationContent(
        view, AppKit.NSFont.systemFontOfSize_(13.5), white, white
    )

    def offset() -> float:
        return content.scroll_view.contentView().bounds().origin.y

    rows = "🙂 一行\n" * 20
    reply = "回复\n" * 40
    height = content.layout(rows + reply, 340, 240, "任务", footer="点击输入条回复")
    assert height == 240 and offset() == 0
    content.layout(rows + reply + "。", 340, 240, "任务", first_character=len(rows))
    start = offset()
    assert start > 0
    content.layout(rows + reply + "！", 340, 240, "任务", first_character=None)
    assert offset() == start


# The size that the user has given the box in these tests.
WIDTH, HEIGHT = 340, 240


class NativeBox:
    """The box on real views, in a window that is never shown."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsule: tuple[float, ...],
        is_free: bool = False,
    ) -> None:
        AppKit.NSApplication.sharedApplication()
        self.capsule = capsule
        self.pointer = AppKit.NSMakePoint(0, 0)
        self.cursor = Mock()
        factory = Mock()
        panel = factory.alloc.return_value
        self.panel = panel.initWithContentRect_styleMask_backing_defer_.return_value
        self.panel.frame.side_effect = lambda: AppKit.NSMakeRect(
            *(value for pair in self.frame for value in pair)
        )
        self.panel.setFrame_display_.side_effect = lambda frame, display: setattr(
            self, "frame", frame
        )
        appkit = NativeAppKit(
            NSEvent=Mock(mouseLocation=lambda: self.pointer),
            NSCursor=self.cursor,
            NSTrackingArea=AppKit.NSTrackingArea,
        )
        monkeypatch.setattr(bar_box, "AppKit", appkit)
        monkeypatch.setattr(bar_box, "BoxPanel", factory)
        white = AppKit.NSColor.whiteColor()
        glass = Mock(wraps=AppKit.NSView.alloc().initWithFrame_(((0, 0), (1, 1))))
        view = AppKit.NSView.alloc().initWithFrame_(((0, 0), (1, 1)))
        button = AppKit.NSButton.alloc().initWithFrame_(((0, 0), (18, 18)))
        self.content = ConfirmationContent(
            view, AppKit.NSFont.systemFontOfSize_(13.5), white, white
        )
        self.bar = Mock(
            frame=lambda: AppKit.NSMakeRect(*self.capsule),
            setFrameOrigin_=lambda origin: setattr(
                self, "capsule", (*origin, *self.capsule[2:])
            ),
            nearest_place=lambda place: place,
        )
        bar = None if is_free else self.bar
        self.box = TaskBox(0, glass, button, self.content, bar)
        self.box.size = WIDTH, HEIGHT

    def show(
        self,
        text: str,
        revision: int = 1,
        point: tuple[float, float] | None = None,
        screen: tuple[float, float, float, float] = (0, 0, 1440, 900),
        title: str = "任务",
        box_id: int = 1,
    ) -> tuple[float, float, float, float]:
        content = BoxContent(title=title, text=text, reply_start=0, needs="")
        self.box.show(
            content, revision, True, self.capsule, screen, point, box_id=box_id
        )
        origin, size = self.frame
        return *origin, *size

    def mouse(self, kind: int, x: float, y: float) -> bool:
        self.pointer = AppKit.NSMakePoint(x, y)
        event = SimpleNamespace(type=lambda: kind, locationInWindow=lambda: (x, y))
        return self.box.resize(event)

    def pull(self, *points: tuple[float, float]) -> None:
        assert self.mouse(AppKit.NSEventTypeLeftMouseDown, *points[0])
        for point in points[1:]:
            assert self.mouse(AppKit.NSEventTypeLeftMouseDragged, *point)
        assert self.mouse(AppKit.NSEventTypeLeftMouseUp, *points[-1])


def test_dragging_an_edge_of_the_native_box_resizes_it_for_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44))
    long_text = "很长的回复 " * 600
    assert box.show(long_text) == (550, 64, WIDTH, HEIGHT)
    box.pull((552, 200), (502, 220))
    assert box.show(long_text) == (500, 64, 440, HEIGHT)
    assert box.content.action_view.frame().size.width == 440 - PADDING - CROSS_ROOM
    box.pull((720, 302), (720, 402))
    assert box.show(long_text) == (500, 64, 440, 340)
    # A short text leaves no empty space, and the next reply gets the chosen size.
    assert box.show("好了。", 2)[2:] < (440, 120)
    assert box.show(long_text, 3) == (500, 64, 440, 340)
    box.box.hide()
    assert not box.mouse(AppKit.NSEventTypeLeftMouseDown, 502, 200)
    assert box.show(long_text, 4) == (500, 64, 440, 340)
    # Lower only for the text it was made lower on.
    box.pull((720, 402), (720, 202))
    assert box.show(long_text, 4) == (500, 64, 440, 140)
    assert box.show(long_text, 5) == (500, 64, 440, 340)


def test_the_native_box_is_as_high_as_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44))
    box.box.size = BOX_WIDTH, math.inf
    error, summary = "模型服务出错", "一封邮件的一行总结\n" * 18
    assert box.show(error)[3] < 100
    assert box.show(summary, 2)[3] > 18 * LINE_HEIGHT
    assert not box.content.scroll_view.hasVerticalScroller()
    # The rest of an even longer one scrolls.
    assert box.show(summary * 5, 3)[3] == 540
    assert box.content.scroll_view.hasVerticalScroller()


def test_a_drag_of_the_native_box_over_the_capsule_moves_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only its edges could be dragged, and a press on its text did nothing."""
    box = NativeBox(monkeypatch, (610, 12, 220, 44))
    text = "很长的回复 " * 600
    for point in ((720, 200), (720, 65), (850, 200)):
        box.capsule = 610, 12, 220, 44
        assert box.show(text) == (550, 64, WIDTH, HEIGHT)
        box.pull(point, (point[0] - 100, point[1] + 200))
        assert box.capsule == (510, 212, 220, 44)
        assert box.show(text) == (450, 264, WIDTH, HEIGHT)
    # The press ends with the box, and the cross drags nothing.
    assert not box.box.is_in_hand()
    assert box.mouse(AppKit.NSEventTypeLeftMouseDown, 600, 400)
    assert box.box.is_in_hand()
    box.box.hide()
    assert not box.box.is_in_hand()
    assert not box.mouse(AppKit.NSEventTypeLeftMouseDragged, 0, 0)
    box.show(text)
    box.panel.contentView.return_value.hitTest_.return_value = box.box.close_button
    assert not box.mouse(AppKit.NSEventTypeLeftMouseDown, 765, 480)
    assert box.capsule == (510, 212, 220, 44)


def test_a_drag_of_the_request_moves_the_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    box = NativeBox(monkeypatch, (610, 112, 220, 44))
    view = AppKit.NSView.alloc().initWithFrame_(((0, 0), (1, 1)))
    request = RequestBox(0, view, box.content, box.bar)
    request.lay_out("整理报告", 220, 176)
    request.show(box.capsule)
    down, dragged, up = (
        AppKit.NSEventTypeLeftMouseDown,
        AppKit.NSEventTypeLeftMouseDragged,
        AppKit.NSEventTypeLeftMouseUp,
    )
    for kind, x, y, is_held in (
        (down, 700, 90, True),
        (dragged, 650, 190, True),
        (up, 650, 190, False),
    ):
        box.pointer = AppKit.NSMakePoint(x, y)
        event = SimpleNamespace(type=lambda: kind, locationInWindow=lambda: (x, y))
        assert request.resize(event)
        assert request.is_in_hand() == is_held
    assert box.capsule == (560, 212, 220, 44)


def press_at(window: AppKit.NSWindow, x: float, y: float) -> AppKit.NSEvent:
    return AppKit.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_(
        AppKit.NSEventTypeLeftMouseDown,
        (x, y),
        0,
        0,
        window.windowNumber(),
        None,
        0,
        1,
        1,
    )


def native_window(is_panel_of_bar: bool) -> AppKit.NSPanel:
    AppKit.NSApplication.sharedApplication()
    kind = bar_macos.FloatingPanel if is_panel_of_bar else AppKit.NSPanel
    window = kind.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (508, 256)),
        AppKit.NSWindowStyleMaskBorderless,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    window.setReleasedWhenClosed_(False)
    return window


@pytest.mark.parametrize("text", ["好了。", "很长的回复 " * 600])
def test_the_real_views_are_dragged_at_any_text_or_empty_place(text: str) -> None:
    window = native_window(False)
    glass = bar_macos.glass(((0, 0), (BOX_WIDTH, BOX_HEIGHT)), 16)
    white = AppKit.NSColor.whiteColor()
    content = ConfirmationContent(
        glass, AppKit.NSFont.systemFontOfSize_(14), white, white
    )
    cross = AppKit.NSButton.alloc().initWithFrame_(((0, 0), (18, 18)))
    root = window.contentView()
    root.addSubview_(glass)
    root.addSubview_(cross)
    try:
        height = content.layout(
            text, BOX_WIDTH, BOX_HEIGHT, "任务", corner_points=CROSS_ROOM
        )
        cross.setFrameOrigin_((BOX_WIDTH - 37, height - 37))
        for x, y in (
            (20, height - 28),
            (20, height - 60),
            (BOX_WIDTH - 60, height - 60),
            (BOX_WIDTH / 2, 8),
            (BOX_WIDTH - 8, 20),
        ):
            assert bar_box.is_draggable(root, press_at(window, x, y)), (x, y)
        on_cross = press_at(window, BOX_WIDTH - 28, height - 28)
        assert not bar_box.is_draggable(root, on_cross)
    finally:
        window.close()


@pytest.mark.parametrize("text", ["永久删除这个仓库", "永久删除这个仓库 " * 200])
def test_the_confirmation_card_is_dragged_at_its_text(text: str) -> None:
    window = native_window(True)
    glass = bar_macos.glass(((0, 0), (340, 180)), 16)
    white = AppKit.NSColor.whiteColor()
    content = ConfirmationContent(
        glass, AppKit.NSFont.systemFontOfSize_(14), white, white
    )
    window.contentView().addSubview_(glass)
    window.card = glass
    try:
        height = content.layout(text, 340, 180, "请说“确认”或“取消”")
        for x, y in ((20, height - 28), (20, height - 60), (170, 6)):
            assert window.is_text_press(press_at(window, x, y)), (x, y)
        glass.setHidden_(True)
        assert not window.is_text_press(press_at(window, 20, height - 60))
    finally:
        window.close()


def test_the_native_reader_keeps_the_place_when_the_title_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 340, 44))
    text = "检查样本，核对编号。" * 200
    box.show(text, title="")
    box.content.scroll_view.contentView().scrollToPoint_((0, 600))
    first = box.content.first_shown_character()
    box.show(text, title="上一条指令")
    assert box.content.first_shown_character() == first > 0


def test_a_native_reply_ends_its_lines_before_the_cross(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 340, 44))
    for revision, text in enumerate(("很长的回复，" * 5, "很长的回复，" * 200), 1):
        box.show(text, revision, title="")
        shown = box.content.scroll_view.frame()
        cross = box.box.close_button.frame()
        lines = PADDING + box.content.action_view.frame().size.width
        assert lines < cross.origin.x and shown.origin.y > 0
        # A title above them does not change the lines.
        width = box.content.action_view.frame().size.width
        box.show(text, revision, title="任务")
        assert box.content.action_view.frame().size.width == width


def test_restoring_the_request_above_a_reply_keeps_the_reader_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 340, 44))
    text = "检查样本，核对编号。" * 200
    box.show(text, title="")
    box.content.scroll_view.contentView().scrollToPoint_((0, 600))
    first = box.content.first_shown_character()
    box.show(text, title="上一条指令")
    document = box.content.action_view
    manager = document.layoutManager()
    glyph = manager.glyphIndexForCharacterAtIndex_(first)
    line = manager.boundingRectForGlyphRange_inTextContainer_(
        (glyph, 1), document.textContainer()
    )
    assert first > 0 and document.visibleRect().origin.y == line.origin.y


def test_the_native_reply_stays_and_is_moved_and_resized_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44), is_free=True)
    text = "很长的回复 " * 600
    assert box.show(text, 1, (500, 600)) == (518, 302, WIDTH, HEIGHT)
    assert box.show(text) == (518, 302, WIDTH, HEIGHT)
    box.pull((600, 400), (650, 380), (700, 300))
    assert box.show(text) == (618, 202, WIDTH, HEIGHT)
    # Hidden for a click of the agent, it comes back where the user put it.
    box.box.hide()
    assert box.show(text) == (618, 202, WIDTH, HEIGHT)
    # The lower left corner: the right side and the top stay.
    box.pull((620, 204), (560, 164))
    assert box.show(text) == (558, 162, 400, 280)
    box.pull((956, 300), (986, 300))
    assert box.show(text) == (558, 162, 430, 280)
    # The cross closes and drags nothing.
    box.panel.contentView.return_value.hitTest_.return_value = box.box.close_button
    assert not box.mouse(AppKit.NSEventTypeLeftMouseDown, 970, 425)
    assert box.show(text, 2, (1400, 600), box_id=2) == (952, 262, 430, 280)
    assert box.show(text, 3, (720, 20), box_id=3)[1] >= 56


def test_the_native_caption_follows_the_agent_but_not_away_from_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44), is_free=True)
    text = "很长的回复 " * 600
    assert box.box.follows(1, (500, 600))
    box.show(text, 1, (500, 600))
    assert box.box.follows(1, (300, 500))
    assert box.show(text, 1, (300, 500)) == (318, 202, WIDTH, HEIGHT)
    # The user is at it, and the agent, which moves the same pointer, is not the user.
    box.pointer = AppKit.NSMakePoint(400, 300)
    assert not box.box.follows(1, (900, 500))
    assert box.box.follows(1, (400, 300))
    box.pointer = AppKit.NSMakePoint(0, 0)
    # A line more in a caption under the pointer goes on below.
    short = box.show("好了。", 1, (300, 500))
    longer = box.show("好了。\n又好了。", 1, (300, 500))
    assert longer[3] > short[3]
    assert longer[1] + longer[3] == short[1] + short[3] == 442
    longest = box.show("好了。\n又好了。\n都好了。")
    assert longest[1] + longest[3] == 442
    # Moved by hand it stays until another task takes it.
    middle = longest[0] + 100, longest[1] + 20
    box.pull(middle, (middle[0] + 50, middle[1] + 50))
    assert not box.box.follows(1, (900, 500))
    assert box.box.follows(2, (900, 500))
    assert box.show(text, 2, (900, 500), box_id=2)[:2] == (918, 202)
    assert box.box.follows(2, (300, 500))


def test_the_native_caption_makes_way_for_a_capsule_that_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44), is_free=True)
    text = "很长的回复 " * 600
    box.show(text, 1, (500, 600))
    box.pull((600, 400), (600, 200))
    assert box.show(text)[:2] == (518, 102)
    box.capsule = (450, 12, 540, 150)
    assert box.show(text)[:2] == (518, 170)
    box.capsule = (610, 12, 220, 44)
    assert box.show(text)[:2] == (518, 170)


def test_the_native_reply_stays_whole_on_the_display_it_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44), is_free=True)
    text = "很长的回复 " * 600
    box.show(text, 1, (500, 600))
    box.pull((530, 360), (1439, 850))
    assert box.box.display_mark() == (1438.5, 849.5, 1, 1)
    assert box.show(text) == (1100, 660, WIDTH, HEIGHT)
    # The pointer takes it to the next display.
    box.pull((1112, 700), (2000, 300))
    assert box.show(text, screen=(1440, 0, 1440, 900))[:2] == (1988, 260)
    assert box.box.display_mark() == (1988, 260, WIDTH, HEIGHT)
    # That display goes away, and macOS has moved the window by itself.
    box.frame = (900, 700), (WIDTH, HEIGHT)
    assert box.show(text) == (900, 660, WIDTH, HEIGHT)
    assert box.box.placed == box.frame
    # Otherwise it is brought back here, and is no larger than this display.
    box.frame = (1988, 260), (WIDTH, HEIGHT)
    assert box.show(text, screen=(0, 0, 1440, 200)) == (1100, 0, WIDTH, 200)


def test_the_native_step_lets_clicks_through_and_is_no_window_of_the_pointer_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AppKit.NSApplication.sharedApplication()
    line = bar_pointer.StepLine(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces)
    monkeypatch.setattr(
        bar_pointer,
        "marker_location",
        lambda point, is_usable: (point, (0, 0, 1440, 900)),
    )
    monkeypatch.setattr(line.panel, "orderFrontRegardless", Mock())
    monkeypatch.setattr(line.panel, "orderOut_", Mock())
    capsule = 610, 12, 220, 44
    try:
        assert line.panel.ignoresMouseEvents() and not line.panel.canBecomeKeyWindow()
        # window_frames and panel_is_on_screen leave out windows of this name.
        assert line.panel.title() == bar_macos.OVERLAY_WINDOW_NAME
        line.show("点击 发送", (500, 600), capsule, ())
        short = line.panel.frame()
        assert (short.origin.x, short.origin.y) == (518, 550)
        line.show("点击 " + "很长的名字" * 40, (700, 600), capsule, ())
        long = line.panel.frame()
        assert long.origin.x == 718 and short.size.width < long.size.width <= 320
        line.panel.orderFrontRegardless.assert_called_once()
        line.show("", (700, 600), capsule, ())
        line.show("点击", None, capsule, ())
        line.panel.orderOut_.assert_called_once_with(None)
    finally:
        line.panel.close()


def test_the_cursor_shows_which_edge_of_the_native_box_can_be_dragged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44))
    box.show("很长的回复 " * 600)
    box.pointer = AppKit.NSMakePoint(552, 200)
    box.box.show_cursor()
    box.cursor.resizeLeftRightCursor.return_value.set.assert_called_once()
    box.pointer = AppKit.NSMakePoint(720, 302)
    box.box.show_cursor()
    box.cursor.resizeUpDownCursor.return_value.set.assert_called_once()
    for _ in range(2):
        box.pointer = AppKit.NSMakePoint(720, 200)
        box.box.show_cursor()
    # Set once only, as the application under the box has a cursor of its own.
    box.cursor.arrowCursor.return_value.set.assert_called_once()


def test_the_reader_keeps_the_place_while_the_native_box_is_resized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = NativeBox(monkeypatch, (610, 12, 220, 44))
    text = "".join(f"🙂第{number}句话在这里说完了。" for number in range(300))
    box.show(text)
    box.content.scroll_view.contentView().scrollToPoint_((0, 1200))
    start = box.content.first_shown_character()
    assert start > 100
    assert box.mouse(AppKit.NSEventTypeLeftMouseDown, 552, 200)
    for left in (500, 420, 330, 420, 500):
        assert box.mouse(AppKit.NSEventTypeLeftMouseDragged, left, 200)
        box.show(text)
        assert box.content.first_shown_character() <= start
        assert box.content.first_shown_character() > start - 80


@pytest.mark.parametrize("chinese", [True, False])
def test_listening_and_stopped_share_the_same_compact_frame(
    monkeypatch: pytest.MonkeyPatch, chinese: bool
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    session.bar = Bar(chinese=chinese)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "mic_state", "active": True})
        capsule = session.content.subviews()[1]
        close = session.content.subviews()[2]

        def check_action_clearance() -> None:
            action = capsule.subviews()[-1]
            assert not AppKit.NSIntersectsRect(
                capsule.convertRect_toView_(action.frame(), session.content),
                close.frame(),
            )

        check_action_clearance()
        compact = capsule.frame()
        assert compact.size == (508, 48)
        session.event({"type": "speech_started"})
        assert capsule.frame().size == (508, 48)
        check_action_clearance()
        assert AppKit.NSMidY(capsule.frame()) == AppKit.NSMidY(compact)
        session.event({"type": "stopped", "reason": "bar"})
        assert capsule.frame() == compact
        session.controls.begin_editing()
        assert capsule.frame().size.width == bar_macos.WIDTH
        session.controls.cancel_editing()
        assert capsule.frame() == compact

    session.run(scenario)


@pytest.mark.parametrize("left", [-60, 460, 1300])
def test_a_drag_to_the_top_leaves_the_bar_where_it_is_let_go(
    monkeypatch: pytest.MonkeyPatch, left: int
) -> None:
    """It jumped to the nearest corner or to the middle of the edge."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "mic_state", "active": True})
        session.move(session.panel.nearest_place((left, 830), session.screen))
        place = session.origin()
        assert place == (left, 900 - 48 - 184)
        for event in (
            {"type": "speech_started"},
            {"type": "user_text", "text": "first", "partial": True},
            {"type": "user_text", "text": "many lines\n" * 80, "partial": True},
            {"type": "stopped", "reason": "bar"},
        ):
            session.event(event)
            assert session.origin() == place
            assert AppKit.NSMaxY(session.frame) <= 900 - 64

    session.run(scenario)


def test_the_bar_is_dragged_by_its_own_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """A drag by the system went on past the lowest place, and the bar jumped back at the release."""
    window = native_window(True)
    pointer = AppKit.NSMakePoint(100, 20)
    events = Mock(mouseLocation=lambda: pointer)
    monkeypatch.setattr(bar_box, "AppKit", NativeAppKit(NSEvent=events))
    window.grip = bar_box.BarGrip(window)
    window.nearest_place = lambda place: (place[0], max(184, place[1]))
    capsule = bar_macos.CapsuleView.alloc().initWithFrame_(((0, 0), (508, 48)))
    window.contentView().addSubview_(capsule)

    def send(kind: int) -> None:
        make = (
            AppKit.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_
        )
        window.sendEvent_(
            make(kind, (100, 20), 0, 0, window.windowNumber(), None, 0, 1, 1)
        )

    try:
        window.setFrameOrigin_((0, 200))
        capsule.mouseDown_(press_at(window, 100, 20))
        for x, y, place in ((150, 90, (50, 270)), (150, -500, (50, 184))):
            pointer = AppKit.NSMakePoint(x, y)
            send(AppKit.NSEventTypeLeftMouseDragged)
            assert tuple(window.frame().origin) == place
        send(AppKit.NSEventTypeLeftMouseUp)
        pointer = AppKit.NSMakePoint(600, 600)
        send(AppKit.NSEventTypeLeftMouseDragged)
        assert tuple(window.frame().origin) == (50, 184)
    finally:
        window.close()


def test_live_words_scroll_after_six_lines_and_stay_where_the_user_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def say(count: int) -> None:
        text = "\n".join(f"第 {number} 行" for number in range(count))
        session.event({"type": "speech_preview", "text": text})

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "speech_started"})
        scroll = preview_of(session.content.subviews()[1])
        say(6)
        height = scroll.frame().size.height
        assert not scroll.hasVerticalScroller()
        say(12)
        assert scroll.hasVerticalScroller() and scroll.frame().size.height == height
        # The newest words are in sight, until the user goes back to the first ones.
        assert scroll.contentView().bounds().origin.y == height
        scroll.documentView().scrollPoint_((0, 0))
        say(13)
        assert scroll.contentView().bounds().origin.y == 0

    session.run(scenario)
