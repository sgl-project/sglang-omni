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
from gateway.bar.state import MAX_TEXT_CHARACTERS, Bar

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import macos as bar_macos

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
        self.subtitle = Mock()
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
        monkeypatch.setattr(
            bar_macos, "AgentSubtitleOverlay", Mock(return_value=self.subtitle)
        )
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
        self.settle()

    def settle(self) -> None:
        self.now += bar_macos.WIDTH_SECONDS
        self.refresh(None)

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
        if session.subtitle.show.called:
            shown = session.subtitle.show.call_args
            found += [*shown.args[:2], shown.kwargs["overflow_hint"]]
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
            session.now += bar_macos.PROGRESS_SECONDS
            session.tick()
            session.settle()
            assert session.origin() == original, cycle
            assert session.frame.size.width == bar_macos.WIDTH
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


def test_native_progress_expires_without_events_and_question_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "正在处理"}
        )
        card = session.content.subviews()[0]
        assert card.isHidden()
        assert session.subtitle.show.call_args.args[:2] == ("正在处理", "")
        assert session.frame.size.width == bar_macos.WIDTH
        assert session.frame.size.height == bar_macos.BAR_HEIGHT
        session.subtitle.hide.reset_mock()
        session.now += bar_macos.PROGRESS_SECONDS + 1
        session.tick()
        assert card.isHidden() and session.frame.size.width == bar_macos.WIDTH
        session.subtitle.hide.assert_called()
        session.subtitle.show.reset_mock()
        session.tick()
        session.subtitle.show.assert_not_called()
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "正在处理"}
        )
        assert session.subtitle.show.call_args.args[0] == "正在处理"
        question = "请给出完整目标 🙂 " * 80 + "末尾"
        session.event(
            {"type": "assistant_message", "kind": "question", "id": 1, "text": question}
        )
        session.now += 100
        session.tick()
        assert card.isHidden()
        assert session.subtitle.show.call_args.args[:2] == (question, "点击输入条回复")
        assert session.frame.size.width == bar_macos.WIDE_WIDTH
        assert session.frame.size.height == bar_macos.BAR_HEIGHT
        session.event({"type": "mic_state", "active": True})
        assert (
            session.subtitle.show.call_args.args[1] == "直接说出答案，或点击输入条回复"
        )
        session.event({"type": "speech_started"})
        session.controls.begin_editing()
        session.tick()
        assert session.subtitle.show.call_args.args[0] == question
        session.controls.cancel_editing()
        session.controls.primary_action()
        bar_macos.send_message.assert_called_with(
            {"type": "bar_command", "command": "stop"}
        )
        session.subtitle.show.reset_mock()
        session.subtitle.hide.reset_mock()
        session.event(
            {"type": "confirm_request", "action": {"action": "click", "target": "发送"}}
        )
        assert not card.isHidden()
        session.subtitle.hide.assert_called()
        session.subtitle.show.assert_not_called()
        scroll = next(
            view for view in card.subviews() if isinstance(view, AppKit.NSScrollView)
        )
        assert scroll.documentView().string() == "点击 发送"
        labels = [
            view.stringValue()
            for view in card.subviews()
            if isinstance(view, AppKit.NSTextField)
        ]
        assert "请说“确认”或“取消”" in labels
        session.event({"type": "question_answered", "id": 1, "text": "old answer"})
        assert scroll.documentView().string() == "点击 发送"
        assert session.bar.view().confirming

    session.run(scenario)


def test_failed_task_hides_subtitle_without_resizing_capsule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A no-command result used to replace progress with a raw error beside the pointer."""
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.event({"type": "task", "text": "整理报告", "route": "look"})
        session.event(
            {"type": "assistant_message", "kind": "progress", "text": "正在检查报告。"}
        )
        session.subtitle.show.assert_called()
        size = session.frame.size
        session.subtitle.show.reset_mock()
        session.subtitle.hide.reset_mock()
        session.event(
            {
                "type": "done",
                "status": "failed",
                "answer": "The model wrote no command for this request.",
            }
        )
        session.tick()
        session.subtitle.show.assert_not_called()
        session.subtitle.hide.assert_called()
        assert session.frame.size == size

    session.run(scenario)


def test_subtitle_tracks_the_displayed_pointer_after_each_animation_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    pointer = Mock(shown_cursor_point=(100, 100))
    monkeypatch.setattr(bar_macos, "AgentPointerOverlay", Mock(return_value=pointer))
    monkeypatch.setattr(sys, "argv", ["bar_macos", "--controls", "--cursor"])

    def scenario() -> None:
        session.event(
            {"type": "session_state", "connected": True, "desktop_point": (900, 700)}
        )
        pointer.shown_cursor_point = (300, 250)
        session.event(
            {
                "type": "assistant_message",
                "kind": "question",
                "id": 1,
                "text": "要继续吗？",
            }
        )
        assert session.subtitle.show.call_args.args[2] == (300, 250)

        def animate() -> None:
            pointer.shown_cursor_point = (360, 280)

        pointer.refresh.side_effect = animate
        session.tick()
        assert session.subtitle.show.call_args.args[2] == (360, 280)
        assert session.bar.view().cursor_point == (900, 700)
        assert session.frame.size.width == bar_macos.WIDE_WIDTH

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
        (True, f"输入不能超过 {MAX_TEXT_CHARACTERS} 字", "麦克风已关闭", "等待回复"),
        (
            False,
            f"Max {MAX_TEXT_CHARACTERS:,} characters",
            "Mic is off",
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
        session.settle()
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
            "麦克风已关闭",
        ),
        (
            False,
            f"Max {MAX_TEXT_CHARACTERS:,} characters",
            "Step 1 · ✓ click Notes",
            "Waiting for your confirmation",
            "Cancelled: click Delete",
            "Mic is off",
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
        status_button = next(
            view
            for view in capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )
        overlong_text = "a" * (MAX_TEXT_CHARACTERS + 1)

        # Over-limit submission during a running task keeps the notice visible across subsequent task updates.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert str(status_button.attributedTitle().string()) == expected_notice

        session.event(
            {
                "type": "action_started",
                "action": {"action": "click", "target": "Notes"},
            }
        )
        assert str(status_button.attributedTitle().string()) == expected_notice

        session.event(
            {
                "type": "action",
                "step": 0,
                "status": "succeeded",
                "action": {"action": "click", "target": "Notes"},
            }
        )
        assert str(status_button.attributedTitle().string()) == expected_notice

        # Once LIMIT_NOTICE_SECONDS elapses, the next refresh restores the latest task status with no new event.
        session.now += bar_macos.LIMIT_NOTICE_SECONDS
        session.tick()
        assert str(status_button.attributedTitle().string()) == expected_step_status

        # A safety confirmation request preempts the notice immediately.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert str(status_button.attributedTitle().string()) == expected_notice

        session.event(
            {
                "type": "confirm_request",
                "action": {"action": "click", "target": "Delete"},
            }
        )
        assert str(status_button.attributedTitle().string()) == expected_confirm_status

        # Over-limit submission during an active confirmation never obscures the confirmation prompt.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert str(status_button.attributedTitle().string()) == expected_confirm_status

        # Clearing limit_notice_until during confirmation ensures no stale notice resurfaces once declined.
        session.event(
            {"type": "declined", "action": {"action": "click", "target": "Delete"}}
        )
        assert str(status_button.attributedTitle().string()) == expected_declined_status

        # Disconnect clears the notice even when reconnect arrives in the same refresh batch.
        session.controls.begin_editing()
        field.setStringValue_(overlong_text)
        session.controls.finish_editing()
        assert str(status_button.attributedTitle().string()) == expected_notice

        session.views.put(
            session.bar.apply({"type": "session_state", "connected": False})
        )
        session.views.put(
            session.bar.apply({"type": "session_state", "connected": True})
        )
        session.tick()
        assert str(status_button.attributedTitle().string()) == expected_idle_status

    session.run(scenario)


def test_the_microphone_button_mutes_and_leads_back_from_typing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    session.bar = Bar()
    task = [
        {"type": "task", "route": "look"},
        {"type": "action", "step": 0, "action": {"action": "click", "target": "Send"}},
    ]

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        capsule = session.content.subviews()[1]
        parts = capsule.subviews()
        field = next(
            part
            for part in parts
            if isinstance(part, AppKit.NSTextField) and part.isEditable()
        )
        text, microphone, action, end = (
            part for part in parts if isinstance(part, bar_macos.ControlButton)
        )

        def shown() -> str:
            return str(text.attributedTitle().string())

        def sent() -> list[str]:
            commands = [
                call.args[0].get("command")
                for call in bar_macos.send_message.call_args_list
            ]
            bar_macos.send_message.reset_mock()
            return commands

        assert shown() == "Mic is off"
        session.event({"type": "mic_state", "active": False, "pending": True})
        assert shown() == "Starting mic…" and not microphone.isEnabled()
        session.event({"type": "mic_state", "active": True})
        assert shown() == "Listening" and action.isHidden() and not end.isHidden()

        # Speech alone is nothing to stop; muting drops it.
        session.event({"type": "speech_started"})
        assert action.isHidden()
        session.event({"type": "speech_stopped"})

        # While a task runs, the microphone and the stop button are two buttons.
        for event in (*task, {"type": "speech_started"}):
            session.event(event)
            assert not action.isHidden()
        stop_end = action.frame().origin.x + action.frame().size.width
        assert end.frame().origin.x - stop_end == bar_macos.END_GAP
        session.controls.useMicrophone_(microphone)
        assert sent() == ["toggle_mic"]
        session.controls.performAction_(action)
        assert sent() == ["stop"]
        session.event({"type": "stopped", "reason": "bar"})
        assert shown() == "Stopped" and action.isHidden()
        session.now += bar_macos.STOPPED_SECONDS
        session.tick()
        assert shown() == "Listening"

        # From typing it leads back to speech, and turns a muted microphone on.
        for active, commands in (
            (True, ["compose", "cancel_compose"]),
            (False, ["compose", "cancel_compose", "toggle_mic"]),
        ):
            session.event({"type": "mic_state", "active": active})
            session.controls.begin_editing()
            assert end.isHidden() and not action.isHidden()
            frame = field.frame()
            assert frame.size.height == field.cell().cellSize().height
            assert frame.origin.y + frame.size.height / 2 == bar_macos.BAR_HEIGHT / 2
            session.controls.useMicrophone_(microphone)
            assert not session.panel.editing and field.isHidden()
            assert sent() == commands

    session.run(scenario)


def test_the_width_changes_step_by_step_around_the_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    narrow, wide = bar_macos.WIDTH, bar_macos.WIDE_WIDTH

    def play() -> list[float]:
        widths = [session.frame.size.width]
        for _ in range(16):
            session.now += 1 / 60
            session.refresh(None)
            widths.append(session.frame.size.width)
            middle = session.frame.origin.x + session.frame.size.width / 2
            assert middle == 720
            capsule = session.content.subviews()[1]
            assert capsule.frame().size.width == session.frame.size.width
        return widths

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.tick()
        session.controls.begin_editing()
        growing = play()
        assert growing[0] == narrow and growing[-1] == wide
        assert growing == sorted(growing) and len(set(growing)) > 8
        session.controls.cancel_editing()
        shrinking = play()
        assert shrinking[0] == wide and shrinking[-1] == narrow
        assert shrinking == sorted(shrinking, reverse=True)

        # Turning back halfway starts from the width it has, without a jump.
        session.controls.begin_editing()
        session.now += bar_macos.WIDTH_SECONDS / 4
        session.refresh(None)
        halfway = session.frame.size.width
        session.controls.cancel_editing()
        assert narrow < halfway < wide and play()[0] == halfway

        # A drag during the change stays where the user put it.
        session.controls.begin_editing()
        session.now += bar_macos.WIDTH_SECONDS / 4
        session.refresh(None)
        session.move((0, 300))
        session.settle()
        assert session.origin() == (0, 300) and session.frame.size.width == wide

    session.run(scenario)


def test_a_microphone_error_is_shown_whole_above_the_capsule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)
    session.bar = Bar()
    message = (
        "The microphone took too long to start. "
        "Check its permission in System Settings and try again."
    )
    failed = {"type": "mic_state", "active": False, "message": message}

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        card, capsule = session.content.subviews()
        scroll = next(
            part for part in card.subviews() if isinstance(part, AppKit.NSScrollView)
        )
        text = next(
            part
            for part in capsule.subviews()
            if isinstance(part, bar_macos.StatusButton)
        )
        session.event(failed)
        assert not card.isHidden()
        assert scroll.documentView().string() == message
        assert not scroll.hasVerticalScroller()
        assert str(text.attributedTitle().string()) == "Mic is off"
        # A confirmation takes its place.
        session.event(
            {"type": "confirm_request", "action": {"action": "click", "target": "Send"}}
        )
        assert scroll.documentView().string() == "click Send"
        session.event({"type": "stopped", "reason": "bar"})
        assert scroll.documentView().string() == message
        session.now += bar_macos.MIC_ERROR_SECONDS
        session.tick()
        session.settle()
        assert card.isHidden() and session.frame.size.height == bar_macos.BAR_HEIGHT

        # Trying again takes it away at once.
        for event, hidden in (
            ({"type": "mic_state", "active": False, "pending": True}, True),
            (failed, False),
            ({"type": "mic_state", "active": True}, True),
        ):
            session.event(event)
            assert card.isHidden() is hidden

    session.run(scenario)


def test_a_long_command_stays_on_one_line_while_typing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.controls.begin_editing()
        field = next(
            part
            for part in session.content.subviews()[1].subviews()
            if isinstance(part, AppKit.NSTextField) and part.isEditable()
        )
        assert field.cell().isScrollable() and not field.cell().wraps()

    session.run(scenario)
