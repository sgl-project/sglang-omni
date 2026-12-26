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
from gateway.bar.state import BOX_HEIGHT, MAX_TEXT_CHARACTERS, Bar, BoxContent

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import box as bar_box
    from gateway.bar import macos as bar_macos
    from gateway.bar.box import BOX_WIDTH, TaskBox, box_origin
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
        self.box = Mock()
        self.panel.frame.side_effect = lambda: self.frame
        self.panel.isVisible.return_value = False
        self.content = AppKit.NSView.alloc().initWithFrame_(self.frame)
        self.panel.contentView.return_value = self.content
        self.screen = Mock()
        self.screen.visibleFrame.side_effect = lambda: AppKit.NSMakeRect(
            *self.screen_frame
        )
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
        }
        appkit = NativeAppKit(**replacements)
        monkeypatch.setattr(bar_macos, "AppKit", appkit)
        monkeypatch.setattr(bar_macos, "FloatingPanel", self.factory)
        monkeypatch.setattr(bar_macos, "TaskBox", Mock(return_value=self.box))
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
        session.move((-1644.0 if backing_scale == 1 else -1644.5, 848.0))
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
            session.tick()
            assert session.origin() == original, cycle
            assert session.frame.size.width == 227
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
        field = next(
            view
            for view in capsule.subviews()
            if isinstance(view, AppKit.NSTextField) and view.isEditable()
        )
        assert field.placeholderString() == "输入回复…"
        field.setStringValue_("answer A")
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
        field.setStringValue_("answer B")
        session.controls.finish_editing()
        bar_macos.send_message.assert_called_with(
            {"type": "question_response", "id": 2, "text": "answer B"}
        )
        session.event({"type": "question_answered", "id": 2, "text": "answer B"})
        session.controls.begin_editing()
        assert field.placeholderString() == "输入指令…"
        field.setStringValue_("ordinary command")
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
        field = next(
            view
            for view in capsule.subviews()
            if isinstance(view, AppKit.NSTextField) and view.isEditable()
        )
        status_button = next(
            view
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )
        overlong_text = "a" * (MAX_TEXT_CHARACTERS + 1)

        # Over-limit command submission exits editing, cancels compose, preserves draft, and shows notice.
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert session.panel.editing is False
        assert str(field.stringValue()) == overlong_text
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
        field.setStringValue_(f"  {exact_command}  ")
        session.controls.finish_editing()
        assert str(field.stringValue()) == ""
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
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert session.panel.editing is False
        assert str(field.stringValue()) == overlong_text
        assert str(status_button.attributedTitle().string()) == expected_notice
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "bar_command", "command": "cancel_compose"},
        ]

        exact_reply = "r" * MAX_TEXT_CHARACTERS
        bar_macos.send_message.reset_mock()
        session.controls.begin_editing()
        field.setStringValue_(exact_reply)
        session.controls.finish_editing()
        assert str(field.stringValue()) == ""
        assert str(status_button.attributedTitle().string()) == expected_reply_status
        assert [call.args[0] for call in bar_macos.send_message.call_args_list] == [
            {"type": "bar_command", "command": "compose"},
            {"type": "question_response", "id": 7, "text": exact_reply},
        ]

    session.run(scenario)


@pytest.mark.parametrize(
    "chinese, expected_notice, expected_step_status, expected_confirm_status, expected_declined_status, expected_idle_status",
    [
        (
            True,
            f"输入不能超过 {MAX_TEXT_CHARACTERS} 字",
            "步骤 1 · ✓ 点击 Notes",
            "等待确认",
            "已取消： 点击 Delete",
            "轻点开始输入",
        ),
        (
            False,
            f"Max {MAX_TEXT_CHARACTERS:,} characters",
            "Step 1 · ✓ click Notes",
            "Waiting for your confirmation",
            "Cancelled: click Delete",
            "Click to type",
        ),
    ],
)
def test_limit_notice_survives_running_task_updates_until_expiry_or_preemption(
    monkeypatch: pytest.MonkeyPatch,
    chinese: bool,
    expected_notice: str,
    expected_step_status: str,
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
        field = next(
            view
            for view in capsule.subviews()
            if isinstance(view, AppKit.NSTextField) and view.isEditable()
        )
        status_button, step_button = (
            view
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )

        def status() -> str:
            line = status_button if step_button.isHidden() else step_button
            return str(line.attributedTitle().string())

        overlong_text = "a" * (MAX_TEXT_CHARACTERS + 1)

        # Over-limit submission during a running task keeps the notice visible across subsequent task updates.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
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
        assert status() == expected_step_status

        # A safety confirmation request preempts the notice immediately.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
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
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert status() == expected_confirm_status

        # Clearing limit_notice_until during confirmation ensures no stale notice resurfaces once declined.
        session.event(
            {"type": "declined", "action": {"action": "click", "target": "Delete"}}
        )
        assert status() == expected_declined_status

        # Disconnect clears the notice even when reconnect arrives in the same refresh batch.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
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
        assert session.frame.size.width == 227 and session.frame.size.height == 51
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
        assert session.box.show.call_args.args[0].text == "甲：检查中\n\n报告好了。"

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
        assert session.box.show.call_args.args[3] == (x, y, 220, 44)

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
        assert lines() == ["整理报告", "✓ 已完成"]
        session.event({"type": "speech_started"})
        assert lines() == ["正在听取指令…"]
        session.event({"type": "speech_stopped"})
        assert lines() == ["整理报告", "✓ 已完成"]
        step = session.content.subviews()[1].subviews()
        step = [view for view in step if isinstance(view, bar_macos.StatusButton)][1]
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
        ((600, 849, 220, 44), (0, 0, 1440, 900), (540, 641)),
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


class NativeBox:
    """The box on real views, in a window that is never shown."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, capsule: tuple[float, ...]
    ) -> None:
        AppKit.NSApplication.sharedApplication()
        self.capsule = capsule
        self.pointer = AppKit.NSMakePoint(0, 0)
        self.cursor = Mock()
        factory = Mock()
        panel = factory.alloc.return_value
        self.panel = panel.initWithContentRect_styleMask_backing_defer_.return_value
        appkit = NativeAppKit(
            NSEvent=Mock(mouseLocation=lambda: self.pointer),
            NSCursor=self.cursor,
            NSTrackingArea=Mock(),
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
        self.box = TaskBox(0, glass, button, self.content)

    def show(self, text: str, revision: int = 1) -> tuple[float, float, float, float]:
        content = BoxContent(title="任务", text=text, reply_start=0, needs="")
        self.box.show(content, revision, True, self.capsule, (0, 0, 1440, 900))
        origin, size = self.panel.setFrame_display_.call_args.args[0]
        return *origin, *size

    def mouse(self, kind: int, x: float, y: float) -> bool:
        self.pointer = AppKit.NSMakePoint(x, y)
        return self.box.resize(SimpleNamespace(type=lambda: kind))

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
    assert box.show(long_text) == (550, 64, BOX_WIDTH, BOX_HEIGHT)
    # The middle of the text, the edge at the capsule and the cross are no edges.
    for point in ((720, 200), (720, 65), (875, 290)):
        assert not box.mouse(AppKit.NSEventTypeLeftMouseDown, *point)
        assert not box.mouse(AppKit.NSEventTypeLeftMouseDragged, 0, 0)
    box.pull((552, 200), (502, 220))
    assert box.show(long_text) == (500, 64, 440, BOX_HEIGHT)
    assert box.content.action_view.frame().size.width == 440 - 28
    box.pull((720, 302), (720, 402))
    assert box.show(long_text) == (500, 64, 440, 340)
    # A short text leaves no empty space, and the next reply gets the chosen size.
    assert box.show("好了。", 2)[2:] < (440, 120)
    assert box.show(long_text, 3) == (500, 64, 440, 340)
    box.box.hide()
    assert not box.mouse(AppKit.NSEventTypeLeftMouseDown, 502, 200)
    assert box.show(long_text, 4) == (500, 64, 440, 340)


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


def test_a_native_box_under_its_capsule_stays_there_while_it_is_resized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There its lower edge is the free one, and a lower box would fit over the capsule again."""
    box = NativeBox(monkeypatch, (610, 700, 220, 44))
    text = "很长的回复 " * 600
    assert box.show(text) == (550, 452, BOX_WIDTH, BOX_HEIGHT)
    box.pull((720, 453), (720, 353))
    assert box.show(text) == (550, 352, BOX_WIDTH, 340)
    box.pull((720, 353), (720, 573))
    assert box.show(text) == (550, 572, BOX_WIDTH, 120)
    box.pull((720, 573), (720, -500))
    # However high the user makes it, it ends at the screen and not on the capsule.
    assert box.show(text) == (550, 0, BOX_WIDTH, 692)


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
