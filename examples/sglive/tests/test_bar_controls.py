"""Desktop panel command messages and click-through safety."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import server
from gateway.bar import state as bar
from gateway.bar.state import MAX_TEXT_CHARACTERS, BarProcess
from gateway.executor.executor import ActionPermission, Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.session.progress import TaskProgress
from gateway.supervised import SupervisedServer
from patching import patch_all
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.bar import fonts
    from gateway.bar import macos as bar_macos
    from gateway.desktop import macos, macos_input

    class IsolatedPasteboardTextView(bar_macos.AppKit.NSTextView):
        pasteboard: bar_macos.AppKit.NSPasteboard | None = None

        def copy_(self, sender: bar_macos.AppKit.NSObject | None) -> None:
            assert self.pasteboard is not None
            self.pasteboard.clearContents()
            self.writeSelectionToPasteboard_types_(
                self.pasteboard, self.writablePasteboardTypes()
            )

        def cut_(self, sender: bar_macos.AppKit.NSObject | None) -> None:
            assert self.pasteboard is not None
            self.pasteboard.clearContents()
            if self.writeSelectionToPasteboard_types_(
                self.pasteboard, self.writablePasteboardTypes()
            ):
                self.delete_(sender)
            else:
                pass

        def paste_(self, sender: bar_macos.AppKit.NSObject | None) -> None:
            assert self.pasteboard is not None
            self.readSelectionFromPasteboard_type_(
                self.pasteboard, bar_macos.AppKit.NSPasteboardTypeString
            )

    class FieldEditorDelegate(bar_macos.AppKit.NSObject):
        field_editor: IsolatedPasteboardTextView | None = None

        def windowWillReturnFieldEditor_toObject_(
            self,
            window: bar_macos.AppKit.NSWindow,
            client: bar_macos.AppKit.NSObject,
        ) -> IsolatedPasteboardTextView | None:
            return self.field_editor


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS controls")
@pytest.mark.parametrize(
    "movement, expected_clicks, expected_drags",
    [([], 1, 0), ([(1, 1)], 1, 0), ([(12, 8)], 0, 1)],
)
def test_status_click_opens_input_but_drag_only_moves_window(
    movement: list[tuple[int, int]], expected_clicks: int, expected_drags: int
) -> None:
    """The status previously consumed every mouse drag as an edit click."""

    def event(kind: int, point: tuple[int, int]) -> Mock:
        result = Mock()
        result.type.return_value = kind
        result.locationInWindow.return_value = SimpleNamespace(x=point[0], y=point[1])
        return result

    down = event(bar_macos.AppKit.NSEventTypeLeftMouseDown, (0, 0))
    events = [
        event(bar_macos.AppKit.NSEventTypeLeftMouseDragged, point) for point in movement
    ]
    events.append(
        event(
            bar_macos.AppKit.NSEventTypeLeftMouseUp,
            movement[-1] if movement else (0, 0),
        )
    )
    window = Mock()
    window.nextEventMatchingMask_.side_effect = events
    control = Mock()
    control.isEnabled.return_value = True
    control.window.return_value = window
    bar_macos.StatusButton.mouseDown_.callable(control, down)
    assert control.sendAction_to_.call_count == expected_clicks
    assert window.performWindowDragWithEvent_.call_count == expected_drags
    if expected_drags:
        window.performWindowDragWithEvent_.assert_called_once_with(down)


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS controls")
@pytest.mark.parametrize("scale", [1, 1.25])
def test_flow_bar_text_follows_the_reading_font_setting(
    monkeypatch: pytest.MonkeyPatch, scale: float
) -> None:
    """The flow bar and the captions resolve one font, including after a switch."""
    monkeypatch.setattr(fonts, "BAR_SCALE", scale)
    monkeypatch.setattr(bar_macos, "BAR_SCALE", scale)
    control = bar_macos.ControlButton.alloc().initWithFrame_(((0, 0), (200, 28)))
    control.setWantsLayer_(True)
    for name in ("system", "serif", "mono"):
        monkeypatch.setattr(fonts, "FONT_NAME", name)
        bar_macos.style_button(control, "Thinking", None, 12 * scale)
        shown, _ = control.attributedTitle().attribute_atIndex_effectiveRange_(
            bar_macos.AppKit.NSFontAttributeName, 0, None
        )
        expected = fonts.bar_font(12, True)
        assert shown.fontName() == expected.fontName(), name
        assert shown.pointSize() == expected.pointSize(), name


def controller(command: Mock) -> BarProcess:
    process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
    result = BarProcess(
        process, control_loop=asyncio.get_running_loop(), command=command
    )
    result.send = Mock()
    return result


def test_bar_control_commands_and_matching_pointer_ack() -> None:
    async def run() -> None:
        command = Mock()
        panel = controller(command)
        try:
            panel.receive(b'{"type":"bar_command","command":"toggle_mic"}')
            panel.receive(b'{"type":"bar_command","command":"something_else"}')
            panel.receive(b"not json")
            await asyncio.sleep(0)
            command.assert_called_once_with("toggle_mic")
            panel.text = Mock()
            panel.receive(b'{"type":"bar_text","text":"  open notes  "}')
            panel.receive(b'{"type":"bar_text","text":42}')
            panel.receive(b'{"type":"bar_text","text":" "}')
            await asyncio.sleep(0)
            panel.text.assert_called_once_with("open notes")
            request = asyncio.create_task(panel.lock_pointer())
            await asyncio.sleep(0)
            lock = panel.send.call_args.args[0]
            assert lock["type"] == "pointer_lock"
            panel.receive(
                json.dumps({"type": "bar_ack", "id": lock["id"] + 1}).encode()
            )
            await asyncio.sleep(0)
            assert not request.done()
            panel.receive(json.dumps({"type": "bar_ack", "id": lock["id"]}).encode())
            assert await request == lock["id"]
            panel.unlock_pointer(lock["id"])
            panel.send.assert_called_with({"type": "pointer_unlock", "id": lock["id"]})
        finally:
            panel.close()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_unfinished_lock_releases_matching_id(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    monkeypatch.setattr(bar, "POINTER_ACK_SECONDS", 0.01 if not cancel else 1.5)

    async def run() -> None:
        panel = controller(Mock())
        try:
            request = asyncio.create_task(panel.lock_pointer())
            await asyncio.sleep(0)
            if cancel:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                with pytest.raises(TimeoutError):
                    await request
            assert [call.args[0] for call in panel.send.call_args_list] == [
                {"type": "pointer_lock", "id": 1},
                {"type": "pointer_unlock", "id": 1},
            ]
            assert not panel.pending_acks
        finally:
            panel.close()

    asyncio.run(run())


def test_native_mic_reports_browser_state_and_end_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        socket = AsyncMock()
        gateway.clients.add(socket)
        gateway.desktop_connected = True
        gateway.stop = AsyncMock()
        try:
            await gateway.handle_bar_command("toggle_mic")
            assert gateway.mic_pending and not gateway.mic_active
            assert [
                json.loads(call.args[0]) for call in socket.send_text.await_args_list
            ] == [
                {"type": "mic_state", "active": False, "pending": True},
                {"type": "mic_control", "active": True},
            ]
            await gateway.receive_mic_state({"active": True, "pending": False})
            assert gateway.mic_active and not gateway.mic_pending
            await gateway.handle_bar_command("toggle_mic")
            assert json.loads(socket.send_text.await_args.args[0]) == {
                "type": "mic_control",
                "active": False,
            }
            await gateway.receive_mic_state({"active": False})
            assert not gateway.mic_active and not gateway.mic_pending
            await gateway.handle_bar_command("stop")
            gateway.stop.assert_awaited_once_with("bar")
            await gateway.handle_bar_command("end")
            socket.close.assert_awaited_once_with(code=1000)
            assert gateway.desktop_ending
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("finished", [False, True])
def test_muting_discards_only_unfinished_speech_without_canceling_active_task(
    monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        panel = bar.Bar()
        panel.apply({"type": "session_state", "connected": True})
        panel.apply({"type": "task", "route": "press_key", "text": "Press Enter"})
        panel.apply({"type": "speech_started"})
        panel.apply({"type": "user_text", "text": "how far", "partial": True})
        gateway.broadcast = AsyncMock(side_effect=panel.apply)
        final = asyncio.Event()
        if finished:
            final.set()
        else:
            pass
        pending = asyncio.create_task(asyncio.Event().wait())
        active = asyncio.create_task(asyncio.Event().wait())
        gateway.speech = [b"partial"]
        gateway.carried = b"previous utterance"
        gateway.pending_audio = b"still transcribing"
        gateway.carried_bytes = len(gateway.carried)
        gateway.preroll.append(b"earlier")
        gateway.pending = pending
        gateway.utterance_final = final
        gateway.task = active
        gateway.executor = Mock(may_act=ActionPermission())
        try:
            await gateway.receive_mic_state({"active": False, "pending": False})
            assert pending.cancelled() == (not finished)
            assert gateway.pending is (pending if finished else None)
            assert panel.view().command == "Press Enter"
            assert panel.view().brief == ("how far" if finished else "Thinking")
            assert panel.view().phase is bar.Phase.WORKING
            assert not active.done()
            assert not gateway.speech and not gateway.preroll
            assert gateway.carried == gateway.pending_audio == b""
            assert gateway.carried_bytes == 0
            assert gateway.executor.may_act.is_set() == (not finished)
            assert "speech_stopped" in [
                call.args[0]["type"] for call in gateway.broadcast.await_args_list
            ]
        finally:
            pending.cancel()
            active.cancel()
            await asyncio.gather(pending, active, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
def test_pointer_waits_for_ack_and_rechecks_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        order = []
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.clicked = {}
        page.monitor = Mock(generation=1)
        page.pointer_bar = Mock(lock_pointer=AsyncMock(return_value=7))
        page.panel_overlaps = Mock(
            side_effect=lambda *args, **kwargs: not kwargs.get("on_screen_only", False)
        )
        monkeypatch.setattr(macos, "window_frames", lambda *args, **kwargs: [])
        page.pointer_bar.lock_pointer.side_effect = lambda: order.append("locked") or 7
        page.pointer_bar.unlock_pointer.side_effect = lambda _: order.append("unlocked")
        page.check = Mock(side_effect=lambda _: order.append("checked"))
        page.focus = Mock(return_value=9)
        page.hit = Mock(return_value=(10, "Search"))
        target = Mock(generation=1, point=Mock(return_value=(50, 60)))
        click = AsyncMock(side_effect=lambda *args: order.append("clicked"))
        monkeypatch.setattr(macos, "click", click)
        action = {"action": "click", "x": 500, "y": 600}
        await page.act(target, action)
        assert order == [
            "checked",
            "locked",
            "checked",
            "checked",
            "checked",
            "clicked",
            "unlocked",
        ]
        page.pointer_bar.lock_pointer.assert_awaited_once_with()
        order.clear()
        page.pointer_bar.lock_pointer.side_effect = TimeoutError()
        with pytest.raises(PlaywrightError, match="pointer control"):
            await page.act(target, action)
        assert order == ["checked"]
        assert click.call_count == 1
        order.clear()
        page.pointer_bar.lock_pointer.side_effect = None
        page.check.side_effect = [None, PlaywrightError("Window changed")]
        with pytest.raises(PlaywrightError, match="Window changed"):
            await page.act(target, action)
        assert order == ["unlocked"]
        assert click.call_count == 1
        order.clear()
        page.check.side_effect = None
        page.focus.side_effect = [9, 11]
        with pytest.raises(PlaywrightError, match="Focused control"):
            await page.act(target, action)
        assert order == ["unlocked"]
        assert click.call_count == 1

    asyncio.run(run())


def test_child_exit_restores_web_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", True)

    async def run() -> None:
        gateway = Gateway()
        socket = AsyncMock()
        gateway.clients.add(socket)
        gateway.desktop_connected = True
        gateway.native_controls_active = True
        failed_bar = Mock(is_open=True, process=Mock(poll=Mock(return_value=1)))
        gateway.bar = failed_bar
        gateway.tabs = Mock(page=Mock(pointer_bar=failed_bar))
        try:
            await gateway.broadcast({"type": "frame"})
            await gateway.broadcast({"type": "frame"})
            assert gateway.bar_cleanup is not None
            await gateway.bar_cleanup
            events = [
                json.loads(call.args[0]) for call in socket.send_text.await_args_list
            ]
            assert events == [
                {"type": "session_state", "connected": True, "native_controls": False},
                {"type": "frame"},
                {"type": "frame"},
            ]
            assert not gateway.native_controls_active
            assert gateway.bar is None and gateway.tabs.page.pointer_bar is None
            failed_bar.close.assert_called_once()
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_the_stop_shortcut_reaches_the_monitor_and_the_bar() -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.set_stop_keys("F6")
        monitor = SimpleNamespace(escape_stops=True)
        gateway.tabs = Mock(page=SimpleNamespace(monitor=monitor))
        gateway.bar = Mock()
        view = bar.Bar()
        for keys in ("F6", ""):
            gateway.set_stop_keys(keys)
            assert monitor.escape_stops is (keys == "")
            event = gateway.bar.send.call_args.args[0]
            assert view.apply(event).stop_keys == keys
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "work", ["", "pending", "dictating", "question", "confirmation", "task"]
)
def test_one_shortcut_stops_what_runs_or_sets_the_microphone(
    monkeypatch: pytest.MonkeyPatch, work: str
) -> None:
    """The microphone stays as it is when the shortcut stops something."""

    async def run() -> None:
        gateway = Gateway()
        waits = asyncio.get_running_loop().create_future()
        monkeypatch.setattr(gateway, "on_input", Mock())
        if work == "pending":
            gateway.pending = "open notes"
        elif work == "dictating":
            gateway.dictating = True
        elif work == "question":
            gateway.pending_question = waits
        elif work == "confirmation":
            gateway.pending_confirm = waits
        elif work == "task":
            gateway.task = waits
        else:
            gateway.task = asyncio.get_running_loop().create_future()
            gateway.task.set_result(None)
        server = SimpleNamespace(
            gateway=gateway, commands=asyncio.Queue(), report_mic=Mock()
        )
        SupervisedServer.stop_or_set_mic(server, True)
        if work:
            gateway.on_input.assert_called_once_with(True)
            server.report_mic.assert_called_once_with(False)
            assert server.commands.empty()
        else:
            gateway.on_input.assert_not_called()
            assert server.commands.get_nowait().mic is True
        await gateway.http.aclose()

    asyncio.run(run())


def test_native_typed_commands_and_control_clicks_preserve_pending_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        gateway.desktop_connected = True
        gateway.clients.add(AsyncMock())
        gateway.executor = Mock(may_act=ActionPermission())
        gateway.executor.may_act.set()
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.pending_confirm = asyncio.get_running_loop().create_future()
        gateway.stop = AsyncMock()
        gateway.start_text = Mock()
        try:
            gateway.on_input(False, True)
            await asyncio.sleep(0)
            gateway.stop.assert_not_called()
            assert not gateway.pending_confirm.done()
            gateway.schedule_bar_command("compose")
            assert not gateway.executor.may_act.is_set()
            gateway.schedule_bar_command("cancel_compose")
            assert gateway.executor.may_act.is_set()
            gateway.schedule_bar_command("compose")
            gateway.submit_bar_text("confirm")
            gateway.start_text.assert_called_once()
            assert gateway.start_text.call_args.args[0] == "confirm"
            gateway.on_input(False)
            await asyncio.sleep(0)
            gateway.stop.assert_awaited_once()
            gateway.stop.reset_mock()
            gateway.on_input(True, True)
            await asyncio.sleep(0)
            assert gateway.stop.await_args.args[0] == "key"
        finally:
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input and panel")
def test_panel_mouse_events_do_not_invalidate_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.stop = AsyncMock()
        monitor = macos.InputMonitor.__new__(macos.InputMonitor)
        monitor.callback = gateway.on_input
        monitor.ignored_process_id = 42
        monitor.client_process_id = None
        monitor.generation = 1
        monitor.composing = False
        field = Mock(return_value=0)
        monkeypatch.setattr(macos_input.Q, "CGEventGetIntegerValueField", field)
        windows = [
            {
                "kCGWindowOwnerPID": 42,
                "kCGWindowName": "Controls",
                "kCGWindowBounds": {"X": 10, "Y": 10, "Width": 100, "Height": 40},
            },
            {
                "kCGWindowOwnerPID": 42,
                "kCGWindowName": "SGLive Agent Pointer",
                "kCGWindowBounds": {"X": 500, "Y": 10, "Width": 44, "Height": 44},
            },
            {
                "kCGWindowOwnerPID": 42,
                "kCGWindowName": "SGLive Task Box",
                "kCGWindowBounds": {"X": 150, "Y": 10, "Width": 200, "Height": 80},
            },
        ]
        monkeypatch.setattr(
            macos_input.Q, "CGWindowListCopyWindowInfo", lambda *args: windows
        )
        for on_screen_only in (True, False):
            assert macos_input.window_frames(42, on_screen_only=on_screen_only) == [
                (10, 10, 110, 50),
                (150, 10, 350, 90),
            ]
        location = Mock(return_value=Mock(x=20, y=30))
        monkeypatch.setattr(macos_input.Q, "CGEventGetLocation", location)
        try:
            monitor.receive(None, macos_input.Q.kCGEventLeftMouseDown, None, None)
            await asyncio.sleep(0)
            gateway.stop.assert_not_awaited()
            assert monitor.generation == 1
            location.return_value = Mock(x=200, y=30)
            monitor.receive(None, macos_input.Q.kCGEventLeftMouseDown, None, None)
            await asyncio.sleep(0)
            gateway.stop.assert_not_awaited()
            location.return_value = Mock(x=400, y=30)
            monitor.receive(None, macos_input.Q.kCGEventLeftMouseDown, None, None)
            await asyncio.sleep(0)
            assert monitor.generation == 2
            assert gateway.stop.await_args.args[0] == "user input"
        finally:
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input and panel")
def test_a_press_where_the_lock_just_hid_the_bar_does_not_stop_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar vanishes for each click near it, also while the user reaches for it."""

    async def run() -> None:
        gateway = Gateway()
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.stop = AsyncMock()
        monitor = macos.InputMonitor.__new__(macos.InputMonitor)
        monitor.callback = gateway.on_input
        monitor.ignored_process_id = 42
        monitor.client_process_id = None
        monitor.generation = 1
        monitor.composing = False
        quartz = macos_input.Q
        windows = [
            {
                "kCGWindowOwnerPID": 42,
                "kCGWindowBounds": {"X": 10, "Y": 10, "Width": 100, "Height": 40},
            }
        ]
        hidden = False

        async def lock() -> int:
            nonlocal hidden
            hidden = True
            return 7

        def unlock(pointer_id: int) -> None:
            nonlocal hidden
            hidden = False

        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.monitor = monitor
        page.pointer_bar = Mock(
            lock_pointer=lock, unlock_pointer=unlock, process=Mock(pid=42)
        )
        page.check = Mock()
        page.focus = Mock(return_value=9)
        target = Mock(generation=1, point=Mock(return_value=(50, 30)))
        monkeypatch.setattr(
            quartz,
            "CGWindowListCopyWindowInfo",
            lambda options, window: (
                []
                if hidden and options == quartz.kCGWindowListOptionOnScreenOnly
                else windows
            ),
        )
        monkeypatch.setattr(quartz, "CGEventGetIntegerValueField", Mock(return_value=0))

        async def press(x: float, y: float) -> None:
            monkeypatch.setattr(quartz, "CGEventGetLocation", lambda _: Mock(x=x, y=y))
            monitor.receive(None, quartz.kCGEventLeftMouseDown, None, None)
            await asyncio.sleep(0)

        try:
            async with page.pointer_guard(
                target, {"action": "click", "x": 500, "y": 500}
            ):
                await press(20, 30)
                gateway.stop.assert_not_awaited()
                # The app below got the press, so the click that was planned looks again.
                assert monitor.generation == 2
                await press(400, 30)
                assert gateway.stop.await_args.args[0] == "user input"
            gateway.stop.reset_mock()
            windows.clear()
            await press(20, 30)
            gateway.stop.assert_awaited_once()
        finally:
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
def test_hit_inspection_waits_only_for_overlapping_panel_and_rechecks_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.clicked = {}
        page.monitor = Mock(generation=1)
        panel = Mock(lock_pointer=AsyncMock(return_value=7), process=Mock(pid=42))
        page.pointer_bar = panel
        page.check = Mock()
        page.focus = Mock(return_value=9)
        target = Mock(generation=1, point=Mock(return_value=(50, 60)))
        action = {"action": "click", "x": 500, "y": 600}
        hidden = False

        def frames(
            pid: int, *, on_screen_only: bool = True
        ) -> list[tuple[int, int, int, int]]:
            return [] if on_screen_only and hidden else [(10, 10, 100, 100)]

        def hit(*args) -> tuple[int, str]:
            return (1, "Delete") if hidden else (2, "Mute")

        async def lock() -> int:
            nonlocal hidden
            hidden = True
            return 7

        def unlock(pointer_id: int) -> None:
            nonlocal hidden
            hidden = False

        panel.lock_pointer.side_effect = lock
        panel.unlock_pointer.side_effect = unlock
        page.hit = Mock(side_effect=hit)
        monkeypatch.setattr(macos, "window_frames", frames)
        monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
        monkeypatch.setattr(macos, "is_electron", lambda pid: False)
        assert await page.action_hits(target, action) == ((1, "Delete"),)
        assert not hidden
        click = AsyncMock()
        monkeypatch.setattr(macos, "click", click)
        may_act = asyncio.Event()
        with pytest.raises(PlaywrightError, match="interrupted"):
            await page.act(
                target, action, may_act=may_act, expected_hits=((1, "Delete"),)
            )
        click.assert_not_called()
        target.point.return_value = (500, 600)
        panel.lock_pointer.reset_mock()
        may_act.set()
        await page.act(target, action, may_act=may_act)
        panel.lock_pointer.assert_not_awaited()
        assert click.await_count == 1
        assert click.call_args.args[:3] == (500, 600, False)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
@pytest.mark.parametrize("with_panel", [False, True])
@pytest.mark.parametrize(
    "action, expected_hits",
    [
        ({"action": "click", "x": 1200, "y": 500}, (None,)),
        ({"action": "double_click", "x": 500, "y": -5}, (None,)),
        (
            {"action": "drag", "x": 500, "y": 500, "to_x": 1200, "to_y": 500},
            (None, None),
        ),
        (
            {"action": "drag", "x": 500, "y": 500, "to_x": 500, "to_y": 1001},
            (None, None),
        ),
        (
            {"action": "drag", "x": 1200, "y": 500, "to_x": 500, "to_y": 500},
            (None, None),
        ),
        (
            {"action": "drag", "x": -10, "y": 500, "to_x": 1200, "to_y": 500},
            (None, None),
        ),
    ],
)
def test_off_grid_actions_skip_panel_lock_and_hit_tests_until_act(
    monkeypatch: pytest.MonkeyPatch,
    with_panel: bool,
    action: dict,
    expected_hits: tuple[None, ...],
) -> None:
    async def run() -> None:
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.clicked = {}
        page.monitor = Mock(generation=1)
        panel = Mock(lock_pointer=AsyncMock(return_value=7), process=Mock(pid=42))
        page.pointer_bar = panel if with_panel else None
        page.check = Mock()
        page.focus = Mock(return_value=9)
        target = macos.Target(7, 9, (0, 0, 1470, 956), 1, (0, 0, 1470, 956), 1)
        ax_hit = Mock(return_value="Delete")
        click = AsyncMock()
        drag = AsyncMock()
        monkeypatch.setattr(macos.ax, "hit", ax_hit)
        monkeypatch.setattr(macos.ax, "pressed_labels", lambda element: [element])
        monkeypatch.setattr(
            macos, "window_frames", lambda *args, **kwargs: [(0, 0, 1470, 956)]
        )
        monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
        monkeypatch.setattr(macos, "click", click)
        monkeypatch.setattr(macos, "drag", drag)

        hits = await page.action_hits(target, action)
        assert hits == expected_hits
        panel.lock_pointer.assert_not_awaited()
        ax_hit.assert_not_called()

        with pytest.raises(PlaywrightError, match="Click outside the captured display"):
            await page.act(target, action, expected_hits=hits)
        panel.lock_pointer.assert_not_awaited()
        ax_hit.assert_not_called()
        click.assert_not_awaited()
        drag.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
def test_scroll_panel_overlap_checks_pointer_location_and_missing_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.clicked = {}
    page.pointer_bar = Mock(process=Mock(pid=42))
    target = macos.Target(7, 9, (0, 0, 1470, 956), 1, (0, 0, 1470, 956), 1)
    monkeypatch.setattr(
        macos, "window_frames", lambda *args, **kwargs: [(0, 0, 200, 100)]
    )
    monkeypatch.setattr(macos.Q, "CGEventCreate", lambda _: None)
    assert page.panel_overlaps(target, {"action": "scroll", "dy": 120}) is False

    monkeypatch.setattr(macos.Q, "CGEventCreate", lambda _: object())
    monkeypatch.setattr(macos.Q, "CGEventGetLocation", lambda _: (50.0, 50.0))
    assert page.panel_overlaps(target, {"action": "scroll", "dy": 120}) is True
    monkeypatch.setattr(macos.Q, "CGEventGetLocation", lambda _: (500.0, 500.0))
    assert page.panel_overlaps(target, {"action": "scroll", "dy": 120}) is False


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
def test_click_with_extra_off_grid_drag_keys_still_guards_panel_and_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.clicked = {}
        page.monitor = Mock(generation=1)
        hidden = False

        async def lock() -> int:
            nonlocal hidden
            hidden = True
            return 7

        def unlock(pointer_id: int) -> None:
            nonlocal hidden
            hidden = False

        def frames(
            pid: int, *, on_screen_only: bool = True
        ) -> list[tuple[int, int, int, int]]:
            return [] if on_screen_only and hidden else [(0, 0, 1470, 956)]

        panel = Mock(
            lock_pointer=AsyncMock(side_effect=lock),
            unlock_pointer=Mock(side_effect=unlock),
            process=Mock(pid=42),
        )
        page.pointer_bar = panel
        page.check = Mock()
        page.focus = Mock(return_value=9)
        target = macos.Target(7, 9, (0, 0, 1470, 956), 1, (0, 0, 1470, 956), 1)
        action = {"action": "click", "x": 500, "y": 500, "to_x": 1200, "to_y": -10}
        ax_hit = Mock(return_value="Delete")
        monkeypatch.setattr(macos.ax, "hit", ax_hit)
        monkeypatch.setattr(macos.ax, "pressed_labels", lambda element: [element])
        monkeypatch.setattr(macos, "window_frames", frames)
        monkeypatch.setattr(macos, "is_chromium", lambda pid: False)

        assert page.panel_overlaps(target, action) is True
        hits = await page.action_hits(target, action)
        assert hits == (("Delete", "Delete"),)
        panel.lock_pointer.assert_awaited_once()
        ax_hit.assert_called_once()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
@pytest.mark.parametrize(
    "action, rect",
    [
        ({"action": "click", "x": 1150, "y": 500}, (1000.0, 400.0, 1800.0, 600.0)),
        ({"action": "click", "x": -50, "y": 500}, (-200.0, 400.0, 400.0, 600.0)),
        ({"action": "click", "x": 500, "y": 1050}, (600.0, 700.0, 900.0, 1200.0)),
        ({"action": "click", "x": 500, "y": -50}, (600.0, -200.0, 900.0, 300.0)),
    ],
)
def test_listed_place_ignores_off_grid_point_over_edge_straddling_control(
    action: dict, rect: tuple[float, float, float, float]
) -> None:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.clicked = {}
    target = macos.Target(7, 9, (0, 0, 1470, 956), 1, (0, 0, 1470, 956), 1)
    runner = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock())
    # Control centered inside the display whose bounds extend past the display edge.
    runner.table = [{"name": "Wide", "rect": rect}]
    assert runner.listed_place(action, target) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS controls")
def test_escape_in_macos_input_field_cancels_editing_and_sends_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = bar_macos.AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(bar_macos.AppKit.NSApplicationActivationPolicyAccessory)
    panel = (
        bar_macos.FloatingPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((-1000.0, -1000.0), (340.0, 44.0)),
            bar_macos.AppKit.NSWindowStyleMaskBorderless
            | bar_macos.AppKit.NSWindowStyleMaskNonactivatingPanel,
            bar_macos.AppKit.NSBackingStoreBuffered,
            False,
        )
    )
    events: list[str] = []
    monkeypatch.setattr(
        bar_macos,
        "send_command",
        lambda command: events.append(f"command:{command}"),
    )
    try:
        controls = bar_macos.BarControls.alloc().init()
        controls.cancel_editing = lambda: events.append("cancel_editing")
        controls.finish_editing = lambda: events.append("finish_editing")
        font = bar_macos.AppKit.NSFont.systemFontOfSize_(14)
        ink = bar_macos.AppKit.NSColor.blackColor()
        text_input = bar_macos.TextInput(font, ink, controls, lambda: None)
        editor = text_input.view
        text_input.open("")
        panel.contentView().addSubview_(text_input.scroll_view)
        panel.editing = True
        panel.makeKeyWindow()
        assert panel.makeFirstResponder_(editor)

        editor.doCommandBySelector_("cancelOperation:")
        assert events == ["command:stop", "cancel_editing"]

        editor.doCommandBySelector_("moveLeft:")
        assert events == ["command:stop", "cancel_editing"]

        assert (
            controls.textView_doCommandBySelector_(editor, b"cancelOperation:") is True
        )
        assert events == [
            "command:stop",
            "cancel_editing",
            "command:stop",
            "cancel_editing",
        ]

        controls.escape_stops = False
        editor.doCommandBySelector_("cancelOperation:")
        assert events[4:] == ["cancel_editing"]

        # Return sends the text and adds no line to it.
        editor.doCommandBySelector_("insertNewline:")
        assert events[5:] == ["finish_editing"]
        assert editor.string() == ""
    finally:
        panel.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS controls")
def test_macos_input_panel_handles_standard_edit_shortcuts() -> None:
    app = bar_macos.AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(bar_macos.AppKit.NSApplicationActivationPolicyAccessory)
    panel = (
        bar_macos.FloatingPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((-1000.0, -1000.0), (340.0, 44.0)),
            bar_macos.AppKit.NSWindowStyleMaskBorderless
            | bar_macos.AppKit.NSWindowStyleMaskNonactivatingPanel,
            bar_macos.AppKit.NSBackingStoreBuffered,
            False,
        )
    )

    def key_event(chars: str, flags: int) -> bar_macos.AppKit.NSEvent:
        return bar_macos.AppKit.NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_(
            bar_macos.AppKit.NSEventTypeKeyDown,
            (0.0, 0.0),
            flags,
            0.0,
            panel.windowNumber(),
            None,
            chars,
            chars,
            False,
            0,
        )

    pasteboard = bar_macos.AppKit.NSPasteboard.pasteboardWithUniqueName()
    custom_editor = IsolatedPasteboardTextView.alloc().initWithFrame_(
        ((0.0, 0.0), (300.0, 24.0))
    )
    custom_editor.setFieldEditor_(True)
    custom_editor.setAllowsUndo_(True)
    custom_editor.pasteboard = pasteboard
    delegate = FieldEditorDelegate.alloc().init()
    delegate.field_editor = custom_editor

    try:
        panel.setDelegate_(delegate)
        field = bar_macos.AppKit.NSTextField.alloc().initWithFrame_(
            ((0.0, 0.0), (300.0, 24.0))
        )
        panel.contentView().addSubview_(field)
        panel.editing = True
        panel.makeKeyWindow()
        panel.makeFirstResponder_(field)
        editor = field.currentEditor()
        assert editor is custom_editor

        command = bar_macos.AppKit.NSEventModifierFlagCommand
        command_shift = command | bar_macos.AppKit.NSEventModifierFlagShift

        assert panel.performKeyEquivalent_(key_event("z", command)) is False

        editor.insertText_("hello world")
        assert panel.performKeyEquivalent_(key_event("a", command)) is True
        assert (editor.selectedRange().location, editor.selectedRange().length) == (
            0,
            11,
        )

        assert panel.performKeyEquivalent_(key_event("c", command)) is True
        assert (
            pasteboard.stringForType_(bar_macos.AppKit.NSPasteboardTypeString)
            == "hello world"
        )

        pasteboard.clearContents()
        assert panel.performKeyEquivalent_(key_event("x", command)) is True
        assert str(field.stringValue()) == ""
        assert (
            pasteboard.stringForType_(bar_macos.AppKit.NSPasteboardTypeString)
            == "hello world"
        )

        assert panel.performKeyEquivalent_(key_event("v", command)) is True
        assert str(field.stringValue()) == "hello world"

        assert panel.performKeyEquivalent_(key_event("z", command)) is True
        assert str(field.stringValue()) == ""

        assert panel.performKeyEquivalent_(key_event("Z", command_shift)) is True
        assert str(field.stringValue()) == "hello world"

        editor.setSelectedRange_((0, 0))
        assert (
            panel.performKeyEquivalent_(
                key_event("A", command | bar_macos.AppKit.NSEventModifierFlagCapsLock)
            )
            is True
        )
        assert (editor.selectedRange().location, editor.selectedRange().length) == (
            0,
            11,
        )

        editor.setSelectedRange_((0, 0))
        assert (
            panel.performKeyEquivalent_(
                key_event("a", command | bar_macos.AppKit.NSEventModifierFlagOption)
            )
            is False
        )
        assert (editor.selectedRange().location, editor.selectedRange().length) == (
            0,
            0,
        )

        panel.editing = False
        assert panel.performKeyEquivalent_(key_event("a", command)) is False
        assert (editor.selectedRange().location, editor.selectedRange().length) == (
            0,
            0,
        )
    finally:
        panel.setDelegate_(None)
        custom_editor.pasteboard = None
        delegate.field_editor = None
        panel.close()
        pasteboard.releaseGlobally()


def test_rejected_bar_submissions_release_composing_and_executor_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized or invalid bar_text and question_response events must cancel composing so tasks do not stall."""
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", True)

    async def run() -> None:
        gateway = Gateway()
        gateway.desktop_connected = True
        gateway.clients.add(AsyncMock())
        gateway.executor = Mock(may_act=ActionPermission())
        gateway.executor.may_act.set()
        monitor = SimpleNamespace(composing=False)
        gateway.tabs = Tabs([SimpleNamespace(monitor=monitor)])
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.track_progress = True
        gateway.task_progress = TaskProgress(desktop=True)
        gateway.start_text = Mock()
        gateway.answer_question = AsyncMock()
        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
        panel = BarProcess(
            process,
            control_loop=asyncio.get_running_loop(),
            command=gateway.schedule_bar_command,
            text=gateway.submit_bar_text,
            reply=gateway.submit_bar_reply,
        )
        panel.send = Mock()
        rejected_events: list[dict[str, object]] = [
            {"type": "bar_text", "text": "a" * (MAX_TEXT_CHARACTERS + 1)},
            {
                "type": "question_response",
                "id": 1,
                "text": "b" * (MAX_TEXT_CHARACTERS + 1),
            },
            {"type": "bar_text", "text": "   "},
            {"type": "bar_text", "text": 42},
            {"type": "question_response", "id": 0, "text": "ok"},
            {"type": "question_response", "id": True, "text": "ok"},
            {"type": "question_response", "id": 2, "text": "   "},
        ]
        try:
            for rejected_event in rejected_events:
                panel.receive(b'{"type":"bar_command","command":"compose"}')
                await asyncio.sleep(0)
                assert gateway.composing is True
                assert monitor.composing is True
                assert gateway.bar_progress is gateway.task_progress
                assert not gateway.executor.may_act.is_set()

                panel.receive(json.dumps(rejected_event).encode())
                await asyncio.sleep(0)
                assert gateway.composing is False
                assert monitor.composing is False
                assert gateway.bar_progress is None
                assert gateway.executor.may_act.is_set()
                gateway.start_text.assert_not_called()
                gateway.answer_question.assert_not_called()

            # Missing text or reply callbacks must also release composing instead of wedging the gateway.
            original_text_handler = panel.text
            panel.text = None
            panel.receive(b'{"type":"bar_command","command":"compose"}')
            await asyncio.sleep(0)
            assert gateway.composing is True
            panel.receive(b'{"type":"bar_text","text":"valid command"}')
            await asyncio.sleep(0)
            assert gateway.composing is False
            assert gateway.executor.may_act.is_set()
            panel.text = original_text_handler

            original_reply_handler = panel.reply
            panel.reply = None
            panel.receive(b'{"type":"bar_command","command":"compose"}')
            await asyncio.sleep(0)
            assert gateway.composing is True
            panel.receive(b'{"type":"question_response","id":5,"text":"valid reply"}')
            await asyncio.sleep(0)
            assert gateway.composing is False
            assert gateway.executor.may_act.is_set()
            panel.reply = original_reply_handler

            # Submissions at the exact character limit are accepted and clear composing.
            boundary_text = "x" * MAX_TEXT_CHARACTERS
            panel.receive(b'{"type":"bar_command","command":"compose"}')
            await asyncio.sleep(0)
            panel.receive(
                json.dumps(
                    {"type": "bar_text", "text": f"  {boundary_text}  "}
                ).encode()
            )
            await asyncio.sleep(0)
            assert gateway.composing is False
            assert gateway.executor.may_act.is_set()
            gateway.start_text.assert_called_once()
            assert gateway.start_text.call_args.args[0] == boundary_text

            boundary_reply = "y" * MAX_TEXT_CHARACTERS
            panel.receive(b'{"type":"bar_command","command":"compose"}')
            await asyncio.sleep(0)
            panel.receive(
                json.dumps(
                    {
                        "type": "question_response",
                        "id": 3,
                        "text": f" {boundary_reply} ",
                    }
                ).encode()
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert gateway.composing is False
            assert gateway.executor.may_act.is_set()
            gateway.answer_question.assert_awaited_once_with(3, boundary_reply)
        finally:
            panel.close()
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


class BarStub:
    """A bar that is running and keeps what it is sent."""

    def __init__(self) -> None:
        self.process = SimpleNamespace(poll=lambda: None)
        self.is_open = True
        self.sent: list[dict] = []

    def send(self, event: dict) -> None:
        self.sent.append(event)

    def close(self) -> None:
        self.is_open = False


def browser_socket(inbox: asyncio.Queue, host: str, is_script: bool) -> Mock:
    name = "localhost" if host == "127.0.0.1" else host
    headers = {} if is_script else {"origin": f"http://{name}:8930"}
    url = Mock(hostname=name, port=8930)
    socket = Mock(client=Mock(host=host), headers=headers, url=url)
    socket.accept, socket.send_text = AsyncMock(), AsyncMock()
    socket.receive = AsyncMock(side_effect=inbox.get)

    async def close(code: int = 1000) -> None:
        inbox.put_nowait(GONE)

    socket.close = AsyncMock(side_effect=close)
    return socket


GONE = {"type": "websocket.disconnect"}
SHOWN = {"type": "session_state", "connected": True}


class BrowserPage:
    def __init__(self, host: str, is_script: bool) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.socket = browser_socket(self.inbox, host, is_script)
        self.task = asyncio.create_task(server.client_socket(self.socket))

    def tell(self, **event: object) -> None:
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(event)})

    async def leave(self) -> None:
        self.inbox.put_nowait(GONE)
        await self.task

    def received(self, kind: str) -> list[dict]:
        events = [
            json.loads(call.args[0]) for call in self.socket.send_text.call_args_list
        ]
        return [event for event in events if event["type"] == kind]


def on_browser_gateway(monkeypatch: pytest.MonkeyPatch, check) -> None:
    async def run() -> None:
        gateway = Gateway()
        monkeypatch.setattr(server, "gateway", gateway)
        monkeypatch.setattr(server, "DESKTOP", False)
        patch_all(monkeypatch, "session", "DESKTOP", False)
        monkeypatch.setattr(gateway, "start_front", Mock())
        gateway.tabs, gateway.bar = Mock(), BarStub()
        try:
            async with asyncio.timeout(5):
                await check(gateway)
        finally:
            others = asyncio.all_tasks() - {asyncio.current_task()}
            for task in others:
                task.cancel()
            await asyncio.gather(*others, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


async def until(is_true) -> None:
    while not is_true():
        await asyncio.sleep(0.01)


async def connected_page(
    gateway: Gateway, host: str = "127.0.0.1", is_script: bool = False
) -> BrowserPage:
    count = len(gateway.clients)
    page = BrowserPage(host, is_script)
    await until(lambda: len(gateway.clients) > count and SHOWN in gateway.bar.sent)
    return page


def test_the_bar_of_a_browser_shows_while_a_page_is_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway)
        assert gateway.native_controls_active
        await page.leave()
        assert gateway.bar.sent[-1] == {"type": "session_state", "connected": False}
        assert not gateway.native_controls_active and not gateway.desktop_connected
        # The page keeps its own buttons, as Confirm is only there and it can be on another computer.
        assert not page.received("session_state")

    on_browser_gateway(monkeypatch, check)


def test_the_bar_of_a_browser_takes_typed_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        await connected_page(gateway)
        gateway.start_text = Mock()
        gateway.submit_bar_text("Draw a cat")
        assert gateway.start_text.call_args.args[0] == "Draw a cat"

    on_browser_gateway(monkeypatch, check)


def test_the_microphone_button_of_the_bar_opens_one_microphone_and_closes_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        first = await connected_page(gateway)
        second = await connected_page(gateway)
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: first.received("mic_control"))
        first.tell(type="mic_state", active=True)
        await until(lambda: gateway.mic_active)
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: second.received("mic_control"))
        assert [event["active"] for event in first.received("mic_control")] == [
            True,
            False,
        ]
        assert [event["active"] for event in second.received("mic_control")] == [False]
        first.tell(type="mic_state", active=False)
        await first.leave()
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: len(second.received("mic_control")) == 2)
        assert second.received("mic_control")[-1]["active"]

    on_browser_gateway(monkeypatch, check)


@pytest.mark.parametrize("opening", ["active", "pending", "bar"])
@pytest.mark.parametrize("disconnect", [False, True])
def test_only_one_browser_microphone_advances_the_audio_clock(
    monkeypatch: pytest.MonkeyPatch, opening: str, disconnect: bool
) -> None:
    """Silence from a second page made one short pause end a dictated sentence."""

    async def check(gateway: Gateway) -> None:
        first = await connected_page(gateway)
        second = await connected_page(gateway)
        gateway.on_mic = AsyncMock()
        if opening == "bar":
            await gateway.handle_bar_command("toggle_mic")
            await until(lambda: first.received("mic_control"))
        else:
            first.tell(
                type="mic_state",
                active=opening == "active",
                pending=opening == "pending",
            )
            await until(lambda: gateway.mic_active or gateway.mic_pending)
        second.tell(type="mic_state", active=False, pending=True)
        second.tell(type="mic_state", active=True)
        second.inbox.put_nowait({"type": "websocket.receive", "bytes": b"silent"})
        second.tell(type="hello", frames=False)
        await until(lambda: second.socket in gateway.without_frames)
        gateway.on_mic.assert_not_awaited()
        await until(lambda: second.received("mic_control"))
        assert second.received("mic_control") == [
            {"type": "mic_control", "active": False, "reason": "microphone_in_use"}
        ]
        assert [event["active"] for event in first.received("mic_control")] == (
            [True] if opening == "bar" else []
        )
        first.tell(type="mic_state", active=True)
        first.inbox.put_nowait({"type": "websocket.receive", "bytes": b"first"})
        if disconnect:
            await first.leave()
        else:
            first.tell(type="mic_state", active=False)
            await until(lambda: not gateway.mic_active and not gateway.mic_pending)
        second.inbox.put_nowait({"type": "websocket.receive", "bytes": b"late"})
        second.tell(type="mic_state", active=False)
        second.tell(type="mic_state", active=True)
        second.inbox.put_nowait({"type": "websocket.receive", "bytes": b"second"})
        await second.leave()
        assert [call.args[0] for call in gateway.on_mic.await_args_list] == [
            b"first",
            b"second",
        ]

    on_browser_gateway(monkeypatch, check)


def test_the_bar_does_not_open_the_microphone_of_another_computer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway, "192.168.1.9")
        await gateway.handle_bar_command("toggle_mic")
        await asyncio.sleep(0.05)
        assert not page.received("mic_control") and not gateway.mic_pending

    on_browser_gateway(monkeypatch, check)


def test_the_bar_knows_the_running_task_again_after_a_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway)
        event = {"type": "task", "text": "Draw a cat", "route": "look"}
        await gateway.broadcast(event)
        gateway.task = asyncio.create_task(asyncio.sleep(60))
        await page.leave()
        assert not gateway.task.done()
        gateway.bar.sent.clear()
        page = await connected_page(gateway)
        assert gateway.bar.sent[:2] == [SHOWN, event]
        gateway.task.cancel()
        await asyncio.gather(gateway.task, return_exceptions=True)
        await page.leave()
        gateway.bar.sent.clear()
        await connected_page(gateway)
        assert event not in gateway.bar.sent

    on_browser_gateway(monkeypatch, check)


def test_a_task_goes_on_when_the_page_leaves_while_the_user_types_in_the_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway)
        gateway.executor = gateway.make_executor(True, AsyncMock())
        gateway.executor.may_act.set()
        gateway.schedule_bar_command("compose")
        assert not gateway.executor.may_act.is_set()
        await page.leave()
        assert gateway.executor.may_act.is_set() and not gateway.composing

    on_browser_gateway(monkeypatch, check)


@pytest.mark.parametrize("does_bar_leave_first", [False, True])
def test_the_end_button_of_a_browser_closes_the_session_and_the_next_page_can_connect(
    monkeypatch: pytest.MonkeyPatch, does_bar_leave_first: bool
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway)
        if does_bar_leave_first:
            stop = gateway.stop

            async def stop_without_bar(*arguments) -> None:
                await stop(*arguments)
                await gateway.close_bar()

            gateway.stop = stop_without_bar
        else:
            pass
        gateway.schedule_bar_command("end")
        await page.task
        page.socket.close.assert_awaited_once_with(code=1000)
        assert not gateway.desktop_ending and not gateway.clients
        assert not gateway.desktop_connected

    on_browser_gateway(monkeypatch, check)


def test_a_silent_page_that_leaves_does_not_end_the_speech_of_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        speaking = await connected_page(gateway)
        silent = await connected_page(gateway)
        speaking.tell(type="mic_state", active=True)
        await until(lambda: gateway.mic_active)
        gateway.dictating = True
        silent.tell(type="mic_state", active=False)
        await silent.leave()
        assert gateway.mic_active and gateway.dictating
        await connected_page(gateway)
        await speaking.leave()
        assert not gateway.mic_active

    on_browser_gateway(monkeypatch, check)


def test_the_microphone_button_asks_a_page_and_works_again_when_that_page_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        script = await connected_page(gateway, is_script=True)
        first = await connected_page(gateway)
        second = await connected_page(gateway)
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: first.received("mic_control"))
        assert gateway.mic_pending and not script.received("mic_control")
        await first.leave()
        assert not gateway.mic_pending
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: second.received("mic_control"))

    on_browser_gateway(monkeypatch, check)


def test_a_page_that_may_not_use_the_microphone_answers_the_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(gateway) -> None:
        page = await connected_page(gateway)
        gateway.schedule_bar_command("toggle_mic")
        await until(lambda: page.received("mic_control"))
        page.tell(type="mic_state", active=False, message="No microphone")
        await until(lambda: not gateway.mic_pending)
        [answer] = [event for event in gateway.bar.sent if event.get("message")]
        assert answer["message"] == "No microphone" and not answer["active"]

    on_browser_gateway(monkeypatch, check)


@pytest.mark.skipif(sys.platform != "darwin", reason="the pointer of the Mac bar")
def test_the_pointer_is_at_the_pen_and_does_not_trail_it() -> None:
    from gateway.bar.pointer import AgentPointerOverlay

    overlay = Mock(last_view_cursor_point=(0, 0), motion=object())
    state = bar.Bar()
    state.apply({"type": "session_state", "connected": True})
    state.apply({"type": "task", "text": "Draw", "route": "look"})
    drawing = {"action": "draw", "element": "a cat"}
    state.apply({"type": "action_started", "step": 0, "action": drawing})
    view = state.apply({"type": "pointer", "desktop_point": (300, 200)})
    AgentPointerOverlay.apply(overlay, view)
    overlay.place_cursor.assert_called_once_with((300, 200))
    overlay.approach.assert_not_called()
    assert overlay.motion is None
