"""Browser tap interruption and Windows digitizer ownership without live devices."""

from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest
from patching import patched_all

if sys.platform != "win32":
    pytest.skip("Windows desktop input", allow_module_level=True)

from gateway import server
from gateway.desktop import browser_touch, win_digitizer, windows
from gateway.session.gateway import Gateway


@contextmanager
def desktop_hooks(
    gateway: Gateway, listeners: windows.InputListeners
) -> Iterator[Mock]:
    install = Mock(return_value=listeners)
    with (
        patched_all("session", DESKTOP=True, MACOS=False),
        patch.multiple(
            server,
            create=True,
            CLIENT=False,
            NATIVE_CLIENT=False,
            STATUS_BAR=False,
            gateway=gateway,
            warm_up=AsyncMock(),
            DesktopPage=Mock(),
            BrowserInput=browser_touch.BrowserInput,
            on_physical_input=install,
        ),
        patch.object(gateway, "frame_loop", AsyncMock()),
    ):
        yield install


@pytest.mark.parametrize(
    "source",
    [
        "tap",
        "tap first",
        "mouse first",
        "queued tap",
        "late mouse",
        "fallback",
        "native question",
    ],
)
def test_browser_tap_stops_once(source: str) -> None:
    """A browser tap stops the task once even when a promoted click also arrives."""

    async def run() -> None:
        gateway = Gateway()
        gateway.client_process_id = 42
        listeners = windows.InputListeners(Mock(), Mock())
        receiver = Mock(spec=win_digitizer.Receiver)
        receiver.matches.return_value = True
        start = Mock(return_value=receiver)
        if source == "fallback":
            start.side_effect = OSError("digitizer unavailable")
        with (
            desktop_hooks(gateway, listeners) as install,
            patch.object(
                win_digitizer.USER,
                "GetSystemMetrics",
                return_value=0x84 if source == "tap" else 0x81,
            ),
            patch.object(win_digitizer, "start_receiver", start),
            patch.object(browser_touch, "window_process_id", return_value=42),
        ):
            async with server.lifespan(server.app):
                assert gateway.input_monitor() is listeners
                current, contact, allowed = start.call_args.args
                assert allowed == {"chrome.exe", "msedge.exe"}
                native = install.call_args.args[0]
                gateway.task = task = asyncio.create_task(asyncio.Event().wait())
                if source == "native question":
                    gateway.client_process_id = None
                    gateway.native_controls_active = True
                    gateway.executor = Mock(stopped=asyncio.Event())
                    gateway.question_owner = gateway.executor, task
                    gateway.pending_question = (
                        asyncio.get_running_loop().create_future()
                    )
                assert current() is task
                if source in ("mouse first", "fallback"):
                    native(False)
                if source != "fallback":
                    contact(task, 55)
                if source == "queued tap":
                    await asyncio.sleep(0)
                if source in ("tap first", "queued tap"):
                    native(False)
                await asyncio.wait({task}, timeout=1)
                if source == "late mouse":
                    native(False)
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                assert task.cancelled() and gateway.task is None
                assert gateway.stop_generation == 1
        for listener in listeners:
            listener.stop.assert_called_once_with()
        if source != "fallback":
            receiver.stop.assert_called_once_with()

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        "focus",
        "process",
        "prompt starts",
        "prompt ends",
        "immediate reply",
        "deferred reply",
        "task replaced",
        "task finished",
    ],
)
def test_queued_tap_cannot_interrupt_a_different_target(change: str) -> None:
    """A queued contact must keep its original task, process and prompt exemption."""

    async def run() -> None:
        gateway = Gateway()
        inputs = browser_touch.BrowserInput(gateway, asyncio.get_running_loop())
        monitor = windows.InputListeners(Mock(), Mock())
        gateway.task = task = asyncio.create_task(asyncio.Event().wait())
        with (
            patch.object(win_digitizer, "start_receiver", win_digitizer.Receiver),
            patch.object(win_digitizer, "foreground", return_value=55) as foreground,
            patch.object(win_digitizer, "browser_window", return_value=True),
            patch.object(
                browser_touch, "window_process_id", return_value=42
            ) as process,
            patch.object(gateway, "on_input", wraps=gateway.on_input) as interrupt,
        ):
            inputs.start(monitor)
            if change == "prompt ends":
                monitor.client_process_id = 77
            elif change in ("immediate reply", "deferred reply"):
                gateway.executor = Mock(stopped=asyncio.Event())
                gateway.question_owner = gateway.executor, task
                gateway.pending_question = asyncio.get_running_loop().create_future()
            inputs.contact(task, 55)
            if change == "focus":
                foreground.return_value = 56
            elif change == "process":
                process.return_value = 43
            elif change in ("immediate reply", "deferred reply"):
                if change == "deferred reply":
                    await asyncio.sleep(0)
                gateway.pending_question.set_result("Monday")
                gateway.pending_question = None
                gateway.question_owner = None
            elif change == "task replaced":
                gateway.task = asyncio.create_task(asyncio.Event().wait())
            elif change == "task finished":
                task.cancel()
            else:
                monitor.client_process_id = 77 if change == "prompt starts" else None
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            interrupt.assert_not_called()
            assert gateway.task.done() == (change == "task finished")
        task.cancel()
        gateway.task.cancel()
        await asyncio.gather(task, gateway.task, return_exceptions=True)
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("usage", [0, 1, 2, 4])
def test_existing_digitizer_registration_is_not_replaced(
    monkeypatch: pytest.MonkeyPatch, usage: int, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(win_digitizer, "registrations", lambda: {usage: None})
    with patch.object(win_digitizer, "create_window") as create:
        worker = win_digitizer.Receiver(Mock(), Mock(), browser_touch.BROWSERS)
        worker.run()
        assert worker.ready.is_set() and worker.hwnd is None
        create.assert_not_called()
        assert "already registered" in caplog.text


def test_registration_list_can_grow() -> None:
    def query(entries, capacity, size):
        if entries is None or len(entries) < 9:
            capacity._obj.value = 9
            ctypes.set_last_error(win_digitizer.ERROR_INSUFFICIENT_BUFFER)
            return 0xFFFFFFFF
        entries[0] = win_digitizer.Registration(win_digitizer.DIGITIZER, 4, 0, 42)
        return 1

    with patch.object(win_digitizer, "registered_devices", side_effect=query):
        assert win_digitizer.registrations() == {4: 42}


def test_cancelled_start_skips_registration() -> None:
    worker = win_digitizer.Receiver(Mock(), Mock(), browser_touch.BROWSERS)

    def create(*args):
        worker.closing.set()
        return 42

    with (
        patch.object(win_digitizer, "registrations", return_value={}),
        patch.object(win_digitizer, "create_window", side_effect=create),
        patch.object(win_digitizer, "configure") as configure,
        patch.object(win_digitizer, "destroy_window") as destroy,
    ):
        worker.run()
        configure.assert_not_called()
        destroy.assert_called_once_with(42)


def test_failed_window_post_wakes_the_receiver_thread() -> None:
    worker = win_digitizer.Receiver(Mock(), Mock(), browser_touch.BROWSERS)
    wake = threading.Event()
    worker.hwnd = 42

    def notify(*args):
        wake.set()
        return True

    with (
        patch.object(worker, "run", lambda: wake.wait(3)),
        patch.object(win_digitizer, "post_message", return_value=0),
        patch.object(win_digitizer, "post_thread_message", side_effect=notify) as post,
    ):
        worker.start()
        try:
            worker.stop()
            post.assert_called_once_with(worker.native_id, win_digitizer.WM_STOP, 0, 0)
            assert not worker.is_alive()
        finally:
            wake.set()
            worker.join(1)


@pytest.mark.parametrize("result", [0, -1])
def test_remove_only_registrations_still_owned(
    result: int, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        patch.object(
            win_digitizer, "registrations", side_effect=[{}, {1: 42, 2: 99, 4: 42}]
        ),
        patch.object(win_digitizer, "create_window", return_value=42),
        patch.object(win_digitizer, "get_message", return_value=result),
        patch.object(win_digitizer, "register_devices", return_value=1) as register,
        patch.object(win_digitizer, "destroy_window") as destroy,
    ):
        win_digitizer.Receiver(Mock(), Mock(), browser_touch.BROWSERS).run()
        assert ("Windows digitizer unavailable" in caplog.text) == (result == -1)
        setup, cleanup = register.call_args_list
        for call, usages, flags, target in (
            (setup, [1, 2, 4], 0x0100 | 0x2000, 42),  # INPUTSINK | DEVNOTIFY
            (cleanup, [1, 4], 0x0001, None),  # REMOVE
        ):
            items, count, size = call.args
            assert size == ctypes.sizeof(win_digitizer.Registration)
            assert count == len(items) == len(usages)
            assert sorted(item.usage for item in items) == usages
            assert all(
                (item.page, item.flags, item.target) == (0x0D, flags, target)
                for item in items
            )
        destroy.assert_called_once_with(42)


def test_tip_requires_contact_and_release_before_repeating() -> None:
    device = win_digitizer.Device.__new__(win_digitizer.Device)
    device.ids, device.length, device.down = {6: [1]}, 18, set()
    report = ctypes.c_ubyte(6)
    address = ctypes.addressof(report)
    tip = win_digitizer.TIP
    reports = [{0x32}, {tip}, {tip}, set(), {tip}]
    with patch.object(device, "decode", side_effect=reports):
        assert not device.pressed(address, 17)
        edges = [device.pressed(address, 18) for _ in reports]
        assert edges == [False, True, False, False, True]
        report.value = 9
        assert not device.pressed(address, 18)


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param(0, id="absent"),
        pytest.param(0x80, id="no-touch-or-pen"),
        pytest.param(1, id="not-ready"),
        pytest.param(OSError("digitizer unavailable"), id="query-failed"),
    ],
)
def test_no_ready_digitizer_uses_native_hooks(flags: int | OSError) -> None:
    """Keyboard and mouse keep the direct callback when touch and pen are unavailable."""

    async def run() -> None:
        gateway = Gateway()
        listeners = windows.InputListeners(Mock(), Mock())
        adapter = Mock(wraps=browser_touch.BrowserInput)
        with (
            desktop_hooks(gateway, listeners) as install,
            patch.object(server, "BrowserInput", adapter),
            patch.object(
                win_digitizer.USER, "GetSystemMetrics", side_effect=[flags]
            ) as metrics,
            patch.object(win_digitizer, "Receiver") as receiver,
            patch.object(gateway, "on_input", wraps=gateway.on_input) as interrupt,
        ):
            async with server.lifespan(server.app):
                adapter.assert_not_called()
                receiver.assert_not_called()
                assert gateway.input_monitor() is listeners
                notify = install.call_args.args[0]
                gateway.task = task = asyncio.create_task(asyncio.Event().wait())
                notify(False, True)
                await asyncio.sleep(0)
                interrupt.assert_called_once_with(False, True)
                assert not task.done()
                notify(False)
                await asyncio.wait({task}, timeout=1)
                assert task.cancelled() and gateway.stop_generation == 1
                metrics.assert_called_once_with(win_digitizer.SM_DIGITIZER)
        for listener in listeners:
            listener.stop.assert_called_once_with()

    asyncio.run(run())


def tip_report(receiver: win_digitizer.Receiver) -> tuple[win_digitizer.Device, int]:
    device = win_digitizer.Device.__new__(win_digitizer.Device)
    device.ids, device.length, device.down = {6: [1, 2]}, 18, set()
    receiver.devices[42] = device
    header = win_digitizer.Header.from_buffer(receiver.buffer)
    header.kind, header.device = win_digitizer.RIM_TYPEHID, 42
    offset = ctypes.sizeof(header)
    report = (win_digitizer.DWORD * 2).from_buffer(receiver.buffer, offset)
    report[0], report[1] = device.length, 1
    header.size = offset + 8 + device.length
    receiver.buffer[offset + 8] = 6
    return device, header.size


@pytest.mark.parametrize(
    "target,orientation,point",
    [
        ("bar", 1, (-1200, 899)),
        ("bar", 2, (-1280, 350)),
        ("bar", 3, (-401, 300)),
        ("bar", 4, (-321, 849)),
        ("page", 1, (-1200, 899)),
        ("unknown", 1, (-1200, 899)),
        ("unmapped", 1, None),
        ("invalid", 0, None),
        ("invalid", 5, None),
    ],
)
def test_tap_during_native_question(
    target: str, orientation: int, point: tuple[int, int] | None
) -> None:
    """In portrait, a tap on the reply bar used to stop the task at the mirrored point."""
    task = Mock(spec=asyncio.Task)
    gateway = Mock(
        task=task,
        native_controls_active=True,
        client_process_id=None,
        pending_confirm=None,
    )
    gateway.question_owner = gateway.executor, task
    inputs = browser_touch.BrowserInput(gateway, Mock())
    monitor = windows.InputListeners(Mock(), Mock())
    with patch.object(win_digitizer, "start_receiver", win_digitizer.Receiver):
        receiver = inputs.start(monitor)
    assert receiver is not None
    monitor.bar = Mock(window_process_id=77)
    receiver.contact = Mock()
    device, size = tip_report(receiver)
    device.handle, device.data = 42, None
    device.axes = {0x30: (0, 12000), 0x31: (0, 6000)}

    def pointer(handle, info):
        info._obj.orientation = orientation
        return True

    def rects(handle, physical, display):
        screen = display._obj
        screen.left, screen.top, screen.right, screen.bottom = -1600, 100, 0, 1100
        return target != "unmapped"

    def value(kind, page, link, axis, output, data, address, length):
        assert page == 1 and link == 2
        output._obj.value = {0x30: 3000, 0x31: 4800}[axis]
        return win_digitizer.HIDP_STATUS_SUCCESS

    def decode(address, length, link=0):
        return set() if link == 1 else {win_digitizer.TIP}

    with (
        patch.object(win_digitizer, "read_input", return_value=size),
        patch.object(win_digitizer, "foreground", return_value=55),
        patch.object(receiver, "matches", return_value=True),
        patch.object(device, "decode", side_effect=decode),
        patch.object(win_digitizer, "get_pointer", side_effect=pointer),
        patch.object(win_digitizer, "get_rects", side_effect=rects),
        patch.object(win_digitizer, "get_value", side_effect=value),
        patch.object(
            win_digitizer,
            "process_at",
            return_value={"bar": 77, "page": 42}.get(target),
        ) as hit,
    ):
        receiver.packet(1)
        receiver.packet(2)
        if point is None:
            hit.assert_not_called()
        else:
            hit.assert_called_once_with(*point)
        if target == "page":
            receiver.contact.assert_called_once_with(task, 55)
        else:
            receiver.contact.assert_not_called()


def test_contact_held_across_task_start_requires_release() -> None:
    """A finger already on the screen must not stop a new task."""
    task = Mock(spec=asyncio.Task)
    current = Mock(return_value=None)
    contact = Mock()
    receiver = win_digitizer.Receiver(current, contact, browser_touch.BROWSERS)
    device, size = tip_report(receiver)
    tip = {win_digitizer.TIP}

    def read_input(*args):
        current.return_value = task
        return size

    with (
        patch.object(win_digitizer, "read_input", side_effect=read_input),
        patch.object(win_digitizer, "foreground", return_value=55) as foreground,
        patch.object(receiver, "matches", return_value=True),
        patch.object(device, "decode", return_value=tip) as decode,
    ):
        receiver.packet(1)
        foreground.assert_not_called()
        receiver.packet(2)
        contact.assert_not_called()
        decode.return_value = set()
        receiver.packet(3)
        contact.assert_not_called()
        decode.return_value = tip
        receiver.packet(4)
        contact.assert_called_once_with(task, 55)


@pytest.mark.parametrize("switch_task", [False, True])
def test_native_notifications_reach_the_gateway_unchanged(switch_task: bool) -> None:
    """A digitizer must not merge ordinary input or drop a queued key after a task switch."""

    async def run() -> None:
        gateway = Gateway()
        inputs = browser_touch.BrowserInput(gateway, asyncio.get_running_loop())
        inputs.receiver = Mock(spec=win_digitizer.Receiver)
        gateway.task = first = asyncio.create_task(asyncio.Event().wait())
        with patch.object(gateway, "on_input", wraps=gateway.on_input) as interrupt:
            inputs.native(False)
            inputs.native(False)
            if switch_task:
                gateway.task = asyncio.create_task(asyncio.Event().wait())
            active = gateway.task
            await asyncio.sleep(0)
            assert interrupt.call_count == 2
            await asyncio.wait({active}, timeout=1)
            assert active.cancelled() and first.cancelled() == (not switch_task)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await gateway.http.aclose()

    asyncio.run(run())
