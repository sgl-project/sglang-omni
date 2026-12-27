from __future__ import annotations

import asyncio
import sys
import types
from unittest.mock import Mock

import pytest

from gateway.desktop import stop_shortcut


def test_stop_shortcut_matching_requires_exact_modifiers() -> None:
    codes = {"escape": 53, "a": 0}
    assert stop_shortcut.matches("Escape", 53, set(), codes)
    assert not stop_shortcut.matches("Option+Escape", 53, set(), codes)
    assert stop_shortcut.matches("Option+Escape", 53, {"option"}, codes)
    assert not stop_shortcut.matches("Option+Escape", 53, {"option", "shift"}, codes)
    assert stop_shortcut.matches("Control+Option+A", 0, {"control", "option"}, codes)


def test_gateway_stop_shortcut_defaults_to_escape() -> None:
    from gateway.config import Settings

    assert Settings().stop_shortcut == "Escape"
    assert Settings(stop_shortcut="Option+Escape").stop_shortcut == "Option+Escape"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
def test_macos_option_escape_does_not_leave_a_lone_escape_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.desktop import macos_input

    monkeypatch.setattr(
        macos_input,
        "settings",
        types.SimpleNamespace(stop_shortcut="Option+Escape"),
    )
    q = macos_input.Q
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.callback = Mock()
    monitor.generation = 0
    monitor.ignored_process_id = monitor.client_process_id = None
    monitor.composing = False

    def send(key_code: int, flags: int = 0) -> None:
        event = q.CGEventCreateKeyboardEvent(None, key_code, True)
        q.CGEventSetFlags(event, flags)
        monitor.receive(None, q.kCGEventKeyDown, event, None)

    send(macos_input.KEYS["escape"])
    monitor.callback.assert_not_called()
    send(macos_input.KEYS["escape"], q.kCGEventFlagMaskAlternate)
    monitor.callback.assert_called_once_with(True, False)

    # Another physical key still interrupts, as before.
    send(0)
    monitor.callback.assert_called_with(False, False)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows input hook")
def test_windows_option_escape_does_not_leave_a_lone_escape_stop() -> None:
    from gateway.desktop import windows

    down = set()
    assert not windows.stop_matches("Option+Escape", 0x1B, lambda vk: vk in down)
    down.add(0x12)
    assert windows.stop_matches("Option+Escape", 0x1B, lambda vk: vk in down)
    down.clear()
    assert not windows.stop_matches("Option+Escape", 0x1B, lambda vk: vk in down)


def supervised_server(gateway):
    from gateway.supervised import SupervisedServer

    server = SupervisedServer.__new__(SupervisedServer)
    server.has_own_bar = True
    server.gateway = gateway
    server.commands = asyncio.Queue()

    class Loop:
        def call_soon_threadsafe(self, callback, *args):
            callback(*args)

    server.loop = Loop()
    return server


@pytest.mark.parametrize("running", [False, True])
def test_shared_open_shortcut_stops_a_task_or_toggles_the_microphone(running) -> None:
    from gateway.supervised import Command

    gateway = Mock()
    gateway.task = Mock(done=Mock(return_value=False)) if running else None
    gateway.pending = None
    gateway.mic_active = False
    server = supervised_server(gateway)

    server.receive(Command(shortcut="open"))

    if running:
        gateway.on_input.assert_called_once_with(True)
        assert server.commands.empty()
    else:
        gateway.on_input.assert_not_called()
        assert server.commands.get_nowait() == Command(mic=True)


def test_shared_open_shortcut_toggles_microphone_off_when_it_is_on() -> None:
    from gateway.supervised import Command

    gateway = Mock()
    gateway.task = gateway.pending = None
    gateway.mic_active = True
    server = supervised_server(gateway)

    server.receive(Command(shortcut="open"))

    assert server.commands.get_nowait() == Command(mic=False)
