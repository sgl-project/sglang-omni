"""The clickable status bar and the microphone of Windows, on stand-ins for the Windows libraries."""

from __future__ import annotations

import ctypes
import importlib.util
import io
import json
import queue
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from gateway import server
from gateway.bar.image import (
    BUTTON_LEFT,
    CLOSE_LEFT,
    STATUS_LEFT,
    BarFonts,
    Control,
    control_at,
    draw_base,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    GAP,
    Bar,
    BarProcess,
    BarView,
    Phase,
    button_command,
)
from gateway.native_mic_windows import (
    BUFFER_COUNT,
    FRAME_BYTES,
    STARTUP_TIMEOUT_MILLISECONDS,
    WHDR_DONE,
    record,
)
from gateway.session import bar_control
from gateway.session.gateway import Gateway
from patching import patch_all
from PIL import ImageFont

FONTS = BarFonts(label=ImageFont.load_default(11), body=ImageFont.load_default(13.5))
READY = BarView(
    voice="", status="等待指令", phase=Phase.IDLE, connected=True, chinese=True
)
HEIGHT = CARD_HEIGHT + GAP + BAR_HEIGHT
LINE = HEIGHT - BAR_HEIGHT / 2


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, "toggle_mic"),
        ({"mic_active": True}, "toggle_mic"),
        ({"mic_pending": True}, None),
        ({"connected": False}, None),
        ({"phase": Phase.WORKING}, "stop"),
        # Stopping a task does not wait for the microphone.
        ({"phase": Phase.WORKING, "mic_pending": True}, "stop"),
        ({"phase": Phase.IDLE, "question_id": 3}, "stop"),
    ],
)
def test_the_button_stops_a_task_before_it_mutes(
    changes: dict[str, bool | int | Phase], expected: str | None
) -> None:
    assert button_command(replace(READY, **changes)) == expected


def test_a_click_reaches_the_button_that_is_drawn_under_it() -> None:
    """The picture and the clicks must agree on where the buttons are, at every scaling."""
    for scale in (1.0, 1.5):
        plain = draw_base(READY, scale, FONTS)
        controls = draw_base(READY, scale, FONTS, controls=True)
        assert plain.size == controls.size
        for left, control in (
            (BUTTON_LEFT, Control.BUTTON),
            (CLOSE_LEFT, Control.CLOSE),
        ):
            # Just inside the round button, and clear of its icon.
            x, y = left + 3, LINE
            pixel = round(x * scale), round(y * scale)
            assert controls.getpixel(pixel) != plain.getpixel(pixel)
            assert control_at(x, y, HEIGHT) is control
            assert control_at(left + CIRCLE - 3, y, HEIGHT) is control
    assert control_at(STATUS_LEFT, LINE, HEIGHT) is Control.COMPOSE
    # The card above the capsule is only text.
    assert control_at(BUTTON_LEFT + 3, 5, HEIGHT) is None


class FakeWindow:
    """One of the windows beside the capsule."""

    def __init__(self, handle: int) -> None:
        self.tk = MagicMock(winfo_id=lambda: handle)
        self.handlers: dict[str, Callable[[SimpleNamespace], None]] = {}
        self.tk.bind.side_effect = self.handlers.__setitem__
        self.style = 0
        self.is_shown = True
        self.frame = 0, 0, 0, 0
        self.picture = b""

    def mouse(self, name: str, x: float, y: float) -> None:
        """At a point of the screen."""
        left, top, *_ = self.frame
        self.handlers[name](SimpleNamespace(x=x - left, y=y - top, x_root=x, y_root=y))

    def pull(self, *points: tuple[float, float]) -> None:
        self.mouse("<ButtonPress-1>", *points[0])
        for point in points[1:]:
            self.mouse("<B1-Motion>", *point)
        self.mouse("<ButtonRelease-1>", *points[-1])


class FakeWindows:
    """The bar's program on a Tk without a window: the test sends views and mouse events, and reads what the bar writes."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        has_field: bool = False,
        types_replies: bool = False,
    ) -> None:
        self.user = MagicMock()
        gdi, shcore = MagicMock(), MagicMock()
        monkeypatch.setattr(
            ctypes,
            "windll",
            SimpleNamespace(user32=self.user, gdi32=gdi, shcore=shcore),
            raising=False,
        )
        specification = importlib.util.spec_from_file_location(
            "windows_bar_with_controls",
            Path(server.__file__).parent / "bar" / "windows.py",
        )
        self.module: ModuleType = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(self.module)
        self.style = 0
        self.places: list[tuple[int, int]] = []
        self.size = 0, 0
        self.picture = b""
        self.handlers: dict[str, Callable[[SimpleNamespace], None]] = {}
        # The windows beside the capsule, made in this order.
        self.reply, self.step, self.request = map(FakeWindow, (2, 3, 4))
        self.toplevels = [self.reply, self.step, self.request]
        self.user.ShowWindow.side_effect = self.show_window
        self.polls: list[Callable[[], None]] = []
        self.views: queue.Queue[BarView | None] = queue.Queue()
        self.output = io.StringIO()
        self.buffers: list[ctypes.Array[ctypes.c_char]] = []
        # A window keeps its bitmap until its picture has another size.
        self.bitmaps: dict[int, ctypes.Array[ctypes.c_char]] = {}
        self.new_bitmap: ctypes.Array[ctypes.c_char] | None = None
        self.user.GetWindowLongW.side_effect = lambda window, index: (
            self.window(window) or self
        ).style
        self.user.SetWindowLongW.side_effect = self.set_style
        self.user.SystemParametersInfoW.side_effect = self.set_work_area
        self.user.GetWindowDisplayAffinity.side_effect = lambda window, affinity: (
            setattr(affinity._obj, "value", self.module.WDA_EXCLUDEFROMCAPTURE)
        )
        self.user.UpdateLayeredWindow.side_effect = self.place
        shcore.GetDpiForMonitor.side_effect = lambda monitor, kind, x, y: setattr(
            x._obj, "value", 96
        )
        gdi.CreateDIBSection.side_effect = self.create_bitmap
        self.root = MagicMock(winfo_id=lambda: 1)
        self.root.winfo_pointerxy.return_value = 5, 5
        self.root.bind.side_effect = self.handlers.__setitem__
        self.root.after.side_effect = lambda delay, poll: self.polls.append(poll)
        self.field = MagicMock(is_open=False)
        monkeypatch.setattr(self.module.tkinter, "Tk", lambda: self.root)
        if not has_field:
            monkeypatch.setattr(
                self.module, "TextField", lambda root, scale: self.field
            )
            monkeypatch.setattr(
                self.module.tkinter, "Toplevel", lambda root: self.toplevels.pop(0).tk
            )
        else:
            pass
        monkeypatch.setattr(self.module, "load_font", lambda names, size: FONTS.body)
        monkeypatch.setattr(self.module, "start_reading", lambda: self.views)
        if not types_replies:
            monkeypatch.setattr(self.module.ReplyTyping, "shown", lambda _, view, now: view)  # fmt: skip
        else:
            pass
        monkeypatch.setattr(sys, "argv", ["windows", "--controls"])
        monkeypatch.setattr(sys, "stdout", self.output)

    def window(self, handle: int) -> FakeWindow | None:
        return {2: self.reply, 3: self.step, 4: self.request}.get(handle)

    def set_style(self, window: int, index: int, style: int) -> None:
        shown = self.window(window)
        if shown is None:
            self.style = style
        else:
            shown.style = style

    def show_window(self, window: int, command: int) -> None:
        shown = self.window(window)
        if shown is not None:
            shown.is_shown = command != 0
        else:
            pass

    def set_work_area(
        self, action: int, unused: int, area: ctypes.c_void_p, flags: int
    ) -> None:
        area._obj.right, area._obj.bottom = 1280, 800

    def place(self, window: int, screen: int, corner, size, *_: int) -> None:
        if self.new_bitmap is not None:
            self.bitmaps[window], self.new_bitmap = self.new_bitmap, None
        else:
            pass
        picture = self.bitmaps[window].raw
        shown = self.window(window)
        if shown is None:
            self.places.append((corner._obj.x, corner._obj.y))
            self.size = size._obj.cx, size._obj.cy
            self.picture = picture
        else:
            shown.frame = corner._obj.x, corner._obj.y, size._obj.cx, size._obj.cy
            shown.picture = picture

    def create_bitmap(
        self, memory: int, header: ctypes.c_void_p, kind: int, pixels, *_: int | None
    ) -> int:
        size = header._obj.biWidth * -header._obj.biHeight * 4
        self.new_bitmap = ctypes.create_string_buffer(size)
        self.buffers.append(self.new_bitmap)
        pixels._obj.value = ctypes.addressof(self.buffers[-1])
        return 100 + len(self.buffers)

    def run(self, script: Callable[[], None]) -> None:
        self.user.GetAncestor.side_effect = lambda window, kind: window

        def mainloop() -> None:
            script()
            self.views.put(None)
            self.polls.pop()()

        self.root.mainloop.side_effect = mainloop
        self.module.main()

    def show(self, view: BarView) -> None:
        self.views.put(view)
        self.polls.pop()()

    def mouse(self, name: str, x: float, y: float) -> None:
        left, top = self.places[-1]
        self.handlers[name](SimpleNamespace(x=x, y=y, x_root=left + x, y_root=top + y))

    def mouse_wheel(self, delta: int) -> None:
        self.handlers["<MouseWheel>"](SimpleNamespace(delta=delta))

    def click(self, x: float) -> None:
        self.mouse("<ButtonPress-1>", x, LINE)
        self.mouse("<ButtonRelease-1>", x, LINE)

    def sent(self) -> list[dict[str, str | int]]:
        messages = [json.loads(line) for line in self.output.getvalue().splitlines()]
        self.output.seek(0)
        self.output.truncate()
        return messages


def test_the_windows_bar_sends_what_was_clicked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)

    def script() -> None:
        # The gateway cannot know this number when a launcher starts the bar.
        assert bar.sent() == [{"type": "bar_process", "id": bar.module.os.getpid()}]
        bar.show(READY)
        bar.click(BUTTON_LEFT + 5)
        bar.show(replace(READY, phase=Phase.WORKING))
        bar.click(BUTTON_LEFT + 5)
        bar.click(CLOSE_LEFT + 5)
        assert [message["command"] for message in bar.sent()] == [
            "toggle_mic",
            "stop",
            "end",
        ]
        bar.show(replace(READY, question_id=7))
        bar.click(STATUS_LEFT + 5)
        assert bar.field.open.call_args.args[0] == 7
        # A confirmation is not an answer to the question before it.
        bar.show(replace(READY, question_id=7, confirming=True))
        bar.click(STATUS_LEFT + 5)
        assert bar.field.open.call_args.args[0] is None

    bar.run(script)


def test_the_windows_bar_lets_a_click_of_the_agent_through_before_it_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)
    write = bar.output.write
    styles: list[bool] = []

    def record_style(text: str) -> int:
        if "bar_ack" in text:
            styles.append(bool(bar.style & bar.module.CLICK_THROUGH))
        else:
            pass
        return write(text)

    bar.output.write = record_style

    def script() -> None:
        bar.show(READY)
        assert not bar.style & bar.module.CLICK_THROUGH
        bar.sent()
        # Both views wait when the bar looks, and the first of them carries the request.
        bar.views.put(replace(READY, interactive=False, pointer_ack_id=5))
        bar.show(replace(READY, interactive=False, status="点击"))
        assert bar.sent() == [{"type": "bar_ack", "id": 5}] and styles == [True]
        bar.click(BUTTON_LEFT + 5)
        assert bar.sent() == []
        bar.show(READY)
        assert not bar.style & bar.module.CLICK_THROUGH

    bar.run(script)


def test_windows_bar_closes_text_field_and_sets_all_panels_click_through_before_bar_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)
    write = bar.output.write
    snapshots: list[tuple[bool, bool, bool, bool]] = []
    order: list[str] = []

    def close_field(*, submit: bool = False) -> None:
        bar.field.is_open = False
        order.append(f"close:{submit}")

    bar.field.close.side_effect = close_field

    def record_write(text: str) -> int:
        if "bar_ack" in text:
            order.append("bar_ack")
            snapshots.append(
                (
                    bool(bar.style & bar.module.CLICK_THROUGH),
                    bool(bar.reply.style & bar.module.CLICK_THROUGH),
                    bool(bar.request.style & bar.module.CLICK_THROUGH),
                    bar.field.is_open,
                )
            )
        else:
            pass
        return write(text)

    bar.output.write = record_write

    def script() -> None:
        bar.show(READY)
        bar.sent()
        bar.field.is_open = True
        bar.show(replace(READY, interactive=False, pointer_lock_id=9, pointer_ack_id=9))
        assert bar.sent() == [{"type": "bar_ack", "id": 9}]
        assert order == ["close:False", "bar_ack"]
        assert snapshots == [(True, True, True, False)]

    bar.run(script)


def test_windows_bar_drops_stale_pointer_acks_when_unlocked_or_disconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)

    def script() -> None:
        bar.sent()
        # Startup wait_for_bar locks pointer before connected becomes True.
        bar.show(
            replace(
                READY,
                connected=False,
                interactive=False,
                pointer_lock_id=1,
                pointer_ack_id=1,
            )
        )
        assert bar.sent() == [{"type": "bar_ack", "id": 1}]

        # Lock then unlock before connected must not emit a stale ack.
        bar.views.put(
            replace(
                READY,
                connected=False,
                interactive=False,
                pointer_lock_id=2,
                pointer_ack_id=2,
            )
        )
        bar.show(replace(READY, connected=False, interactive=False))
        assert bar.sent() == []

        # Lock then unlock in the same poll while connected leaves the bar opaque with no ack.
        bar.show(READY)
        bar.sent()
        bar.views.put(
            replace(READY, interactive=False, pointer_lock_id=5, pointer_ack_id=5)
        )
        bar.show(READY)
        assert bar.sent() == []
        assert not bar.style & bar.module.CLICK_THROUGH

        # Lock, unlock, then a newer lock in one batch only acknowledges the active lock.
        bar.views.put(
            replace(READY, interactive=False, pointer_lock_id=6, pointer_ack_id=6)
        )
        bar.views.put(READY)
        bar.show(replace(READY, interactive=False, pointer_lock_id=7, pointer_ack_id=7))
        assert bar.sent() == [{"type": "bar_ack", "id": 7}]
        assert bar.style & bar.module.CLICK_THROUGH

        # Lock followed by disconnect in the same batch drops the stale ack.
        bar.views.put(
            replace(READY, interactive=False, pointer_lock_id=8, pointer_ack_id=8)
        )
        bar.show(replace(READY, connected=False, interactive=False))
        assert bar.sent() == []

    bar.run(script)


def test_windows_bar_disconnect_with_open_text_field_does_not_flash_request_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch, has_field=True)
    entry = MagicMock(
        get=Mock(return_value="draft"),
        count=Mock(return_value=(1,)),
    )
    field_window = MagicMock(winfo_id=lambda: 600)
    toplevels = [field_window, bar.reply.tk, bar.step.tk, bar.request.tk]
    fake_font = MagicMock(
        measure=Mock(return_value=40),
        metrics=Mock(return_value=16),
    )
    monkeypatch.setattr(bar.module.tkinter, "Toplevel", lambda root: toplevels.pop(0))
    monkeypatch.setattr(
        bar.module, "tkinter_font", SimpleNamespace(Font=Mock(return_value=fake_font))
    )
    monkeypatch.setattr(bar.module, "ttk", MagicMock())
    monkeypatch.setattr(bar.module.tkinter, "Text", Mock(return_value=entry))
    bar.user.GetForegroundWindow.return_value = 500
    request_show_calls: list[bool] = []
    original_show_window = bar.show_window

    def track_show(window: int, command: int) -> None:
        original_show_window(window, command)
        if window == 4:
            request_show_calls.append(command != 0)
        else:
            pass

    bar.user.ShowWindow.side_effect = track_show

    def script() -> None:
        bar.show(replace(READY, request="open notepad"))
        assert bar.request.is_shown is True
        bar.sent()
        # Open the real TextField via clicking the status area.
        bar.click(STATUS_LEFT + 5)
        bar.user.GetForegroundWindow.return_value = 600
        assert bar.sent() == [{"type": "bar_command", "command": "compose"}]
        request_show_calls.clear()

        # Pointer lock closes the open TextField and sends cancel_compose before bar_ack.
        bar.show(
            replace(
                READY,
                request="open notepad",
                interactive=False,
                pointer_lock_id=10,
                pointer_ack_id=10,
            )
        )
        assert bar.sent() == [
            {"type": "bar_command", "command": "cancel_compose"},
            {"type": "bar_ack", "id": 10},
        ]
        assert field_window.withdraw.called
        bar.user.SetForegroundWindow.assert_called_with(500)

        # Reopen TextField, then disconnect: request_panel must hide without flashing visible.
        bar.show(replace(READY, request="open notepad"))
        bar.click(STATUS_LEFT + 5)
        bar.user.GetForegroundWindow.return_value = 600
        bar.sent()
        request_show_calls.clear()
        bar.show(replace(READY, connected=False, interactive=False, request=""))
        assert bar.sent() == [{"type": "bar_command", "command": "cancel_compose"}]
        assert bar.request.is_shown is False
        assert True not in request_show_calls

    bar.run(script)


def test_dragging_the_windows_bar_clicks_nothing_and_stays_on_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)

    def script() -> None:
        bar.show(READY)
        bar.sent()
        left, top = bar.places[-1]
        x, y = left + BUTTON_LEFT + 5, round(top + LINE)

        def pointer(name: str, x_root: int, y_root: int) -> None:
            event = SimpleNamespace(
                x=x_root - bar.places[-1][0],
                y=y_root - bar.places[-1][1],
                x_root=x_root,
                y_root=y_root,
            )
            bar.handlers[name](event)

        pointer("<ButtonPress-1>", x, y)
        # A shaky click is not a drag, so it leaves the text field open.
        pointer("<B1-Motion>", x - 1, y)
        assert not bar.field.close.called
        pointer("<B1-Motion>", x - 30, y - 20)
        assert bar.places[-1] == (left - 30, top - 20)
        bar.field.close.assert_called_once_with(submit=False)
        pointer("<B1-Motion>", x - 5000, y - 20)
        assert bar.places[-1] == (0, top - 20)
        pointer("<ButtonRelease-1>", x - 5000, y - 20)
        assert bar.sent() == []
        # A longer question keeps the place that the user chose.
        bar.show(replace(READY, question_id=1, assistant_text="哪一天？" * 60))
        assert bar.places[-1][0] == 0

    bar.run(script)


@pytest.mark.parametrize(
    "question_id, text, is_submitted, expected",
    [
        (None, " 打开记事本 ", True, {"type": "bar_text", "text": "打开记事本"}),
        (7, "周五", True, {"type": "question_response", "id": 7, "text": "周五"}),
        (None, "  ", True, {"type": "bar_command", "command": "cancel_compose"}),
        (7, "周", False, {"type": "bar_command", "command": "cancel_compose"}),
    ],
)
def test_the_text_field_sends_once_and_gives_the_keyboard_back(
    monkeypatch: pytest.MonkeyPatch,
    question_id: int | None,
    text: str,
    is_submitted: bool,
    expected: dict[str, str | int],
) -> None:
    """The gateway holds the task from compose on, so each opening needs exactly one end."""
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch, has_field=True)
    entry = MagicMock(get=Mock(return_value=text))
    monkeypatch.setattr(bar.module.tkinter, "Toplevel", MagicMock())
    monkeypatch.setattr(bar.module, "tkinter_font", MagicMock())
    monkeypatch.setattr(bar.module, "ttk", MagicMock())
    monkeypatch.setattr(bar.module.tkinter, "Text", Mock(return_value=entry))
    bar.user.GetForegroundWindow.return_value = 500
    bar.user.GetAncestor.return_value = 600
    field = bar.module.TextField(bar.root, 1.0)
    field.open(question_id)
    bar.user.GetForegroundWindow.return_value = 600
    field.close(submit=is_submitted)
    # Hiding the field takes its focus, which asks to close it once more.
    field.close(submit=False)
    assert bar.sent() == [{"type": "bar_command", "command": "compose"}, expected]
    bar.user.SetForegroundWindow.assert_called_with(500)
    # Text that was not sent is there the next time.
    assert entry.delete.called is (expected["type"] != "bar_command")


def test_leaving_the_text_field_for_another_window_keeps_that_window_in_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch, has_field=True)
    monkeypatch.setattr(bar.module.tkinter, "Toplevel", MagicMock())
    monkeypatch.setattr(bar.module, "tkinter_font", MagicMock())
    monkeypatch.setattr(bar.module, "ttk", MagicMock())
    monkeypatch.setattr(bar.module.tkinter, "Text", MagicMock())
    bar.user.GetForegroundWindow.return_value = 500
    bar.user.GetAncestor.return_value = 600
    field = bar.module.TextField(bar.root, 1.0)
    field.open(None)
    bar.user.GetForegroundWindow.return_value = 700
    field.close(submit=False)
    bar.user.SetForegroundWindow.assert_called_once_with(600)


@pytest.mark.parametrize("is_macos", [False, True])
def test_a_desktop_starts_the_bar_with_its_controls(
    monkeypatch: pytest.MonkeyPatch, is_macos: bool
) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", is_macos)
    start = Mock(side_effect=OSError("not started"))
    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(OSError):
        Gateway().start_bar()
    arguments = start.call_args.args[0]
    assert "--controls" in arguments and ("--cursor" in arguments) is is_macos
    assert start.call_args.kwargs["stdout"] == subprocess.PIPE
    assert bar_control.BAR_MODULE in arguments


def test_a_bar_behind_a_launcher_names_the_process_of_its_windows() -> None:
    bar = BarProcess(Mock(pid=10, stdin=io.BytesIO()))
    try:
        bar.control_loop = Mock()
        assert bar.window_process_id == 10
        bar.receive(b'{"type":"bar_process","id":11}')
        assert bar.window_process_id == 11
    finally:
        bar.close()


class FakeWaveIn:
    """Fills each buffer that is handed to it, in turn, until the microphone is unplugged."""

    def __init__(self, frame_count: int) -> None:
        self.frames = [bytes([n]) * FRAME_BYTES for n in range(1, frame_count + 1)]
        self.waiting: list[ctypes.Structure] = []
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Callable[..., int]:
        def call(*arguments: ctypes.c_void_p | int | None) -> int:
            self.calls.append(name)
            return 0

        return call

    def waveInAddBuffer(self, device: int, header: ctypes.c_void_p, size: int) -> int:
        assert not header._obj.dwFlags & WHDR_DONE
        self.waiting.append(header._obj)
        return 0

    def wait(self, event: int, milliseconds: int) -> int:
        if not self.frames:
            return 0x102
        else:
            header, frame = self.waiting.pop(0), self.frames.pop(0)
            ctypes.memmove(header.lpData, frame, len(frame))
            header.dwBytesRecorded = len(frame)
            header.dwFlags |= WHDR_DONE
            return 0


def test_the_windows_microphone_writes_every_frame_in_order_until_it_is_gone() -> None:
    """The device must be closed again too, or the next click on the microphone finds it in use."""
    count = BUFFER_COUNT * 2 + 3
    winmm, audio, status = FakeWaveIn(count), io.BytesIO(), io.StringIO()
    kernel = Mock(WaitForSingleObject=winmm.wait)
    with pytest.raises(OSError, match="麦克风已断开"):
        record(winmm, kernel, audio, status, True)
    assert audio.getvalue() == b"".join(
        bytes([n]) * FRAME_BYTES for n in range(1, count + 1)
    )
    assert status.getvalue() == "READY\n"
    assert winmm.calls[-1] == "waveInClose"
    kernel.CloseHandle.assert_called_once()


def test_a_windows_microphone_that_does_not_open_is_not_ready() -> None:
    status = io.StringIO()
    with pytest.raises(OSError, match="无法打开麦克风"):
        record(
            Mock(waveInOpen=Mock(return_value=4)), Mock(), io.BytesIO(), status, True
        )
    assert status.getvalue() == ""


@pytest.mark.parametrize(
    "changes, chinese, english",
    [
        ({}, "轻点开始输入", "Click to type"),
        ({"mic_active": True}, "正在监听", "Listening"),
        # A reason that the microphone is off is worth more than the invitation.
        ({"mic_message": "麦克风已断开"}, "麦克风已断开", "麦克风已断开"),
        ({"question_id": 1}, "等待回复", "Waiting for your reply"),
        ({"phase": Phase.CONFIRMING}, "等待确认", "Waiting for your confirmation"),
    ],
)
def test_the_windows_bar_follows_the_language(
    changes: dict[str, bool | int], chinese: str, english: str
) -> None:
    for bar, brief in ((Bar(chinese=True), chinese), (Bar(), english)):
        for name, value in changes.items():
            setattr(bar, name, value)
        assert bar.view().brief == brief


def test_a_windows_microphone_without_sound_never_says_that_it_is_ready() -> None:
    """The capsule would show that it listens while nothing reaches the gateway."""
    status, waits = io.StringIO(), []
    kernel = Mock(WaitForSingleObject=lambda event, wait: waits.append(wait) or 0x102)
    with pytest.raises(OSError, match="disconnected"):
        record(FakeWaveIn(0), kernel, io.BytesIO(), status, False)
    assert status.getvalue() == "" and waits == [STARTUP_TIMEOUT_MILLISECONDS]


def test_hidden_windows_bar_panels_exclude_from_capture_before_hiding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 10 rejects WDA_EXCLUDEFROMCAPTURE after SW_HIDE or UpdateLayeredWindow, and rejects UpdateLayeredWindow if hidden before its first frame."""
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)
    events: dict[int, list[str]] = {}
    affinities: dict[int, int] = {}
    hidden: set[int] = set()
    updated: set[int] = set()

    def record_style(window: int, index: int, style: int) -> None:
        bar.set_style(window, index, style)
        events.setdefault(window, []).append("style")

    def record_affinity(window: int, value: int) -> int:
        events.setdefault(window, []).append("affinity")
        if window in hidden or window in updated:
            return 0
        else:
            affinities[window] = value
            return 1

    def read_affinity(window: int, affinity: ctypes.c_void_p) -> int:
        affinity._obj.value = affinities.get(window, 0)
        return 1

    def record_show(window: int, command: int) -> None:
        bar.show_window(window, command)
        if command == 0:
            hidden.add(window)
            events.setdefault(window, []).append("hide")
        else:
            hidden.discard(window)
            events.setdefault(window, []).append("show")

    def record_place(window: int, screen: int, corner, size, *rest: int) -> int:
        if window in hidden and window not in updated:
            raise AssertionError("UpdateLayeredWindow called after hiding first")
        else:
            updated.add(window)
            events.setdefault(window, []).append("ulw")
            bar.place(window, screen, corner, size, *rest)
            return 1

    bar.user.SetWindowLongW.side_effect = record_style
    bar.user.SetWindowDisplayAffinity.side_effect = record_affinity
    bar.user.GetWindowDisplayAffinity.side_effect = read_affinity
    bar.user.ShowWindow.side_effect = record_show
    bar.user.UpdateLayeredWindow.side_effect = record_place

    def script() -> None:
        for handle in (1, 2, 3):
            assert events[handle][:4] == ["style", "affinity", "ulw", "hide"]
            assert affinities[handle] == bar.module.WDA_EXCLUDEFROMCAPTURE
        bar.show(READY)

    bar.run(script)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows status bar")
def test_real_hidden_picture_window_stays_excluded_and_draws_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tkinter = pytest.importorskip("tkinter")
    from ctypes import wintypes

    from gateway.bar import windows as bar_windows
    from PIL import Image

    real_ulw = bar_windows.user32.UpdateLayeredWindow
    ulw_results: list[int] = []

    def checked_ulw(*args: object) -> int:
        result = real_ulw(*args)
        ulw_results.append(result)
        return result

    monkeypatch.setattr(bar_windows.user32, "UpdateLayeredWindow", checked_ulw)
    root = tkinter.Tk()
    probe = bar_windows.PictureWindow(
        tkinter.Toplevel(root), "40x40+0+0", is_shown=True
    )
    can_exclude = probe.is_excluded
    probe.close()
    probe.window.destroy()
    if not can_exclude:
        root.destroy()
        pytest.skip("WDA_EXCLUDEFROMCAPTURE is unavailable in this session")
    else:
        pass
    panel = bar_windows.PictureWindow(root, "200x80+100+100", is_shown=False)
    try:
        assert panel.is_excluded is True
        panel.set_visible(True)
        panel.show(Image.new("RGBA", (200, 80), (40, 120, 200, 255)), 100, 100)
        panel.set_visible(False)
        panel.set_visible(True)
        panel.show(Image.new("RGBA", (200, 80), (40, 120, 200, 255)), 120, 120)
        assert len(ulw_results) == 3 and all(ulw_results)
        affinity = wintypes.DWORD()
        bar_windows.user32.GetWindowDisplayAffinity(
            panel.handle, ctypes.byref(affinity)
        )
        assert affinity.value == bar_windows.WDA_EXCLUDEFROMCAPTURE
    finally:
        panel.close()
        root.destroy()
