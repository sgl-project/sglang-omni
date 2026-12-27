"""Desktop safety checks. These tests do not capture the screen or post events."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import importlib
import io
import itertools
import json
import socket
import subprocess
import sys
import threading
import time
import types
from array import array
from collections import deque
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import httpx

ORIGINAL_ASYNC_SEND = httpx.AsyncClient.send
REAL_SLEEP = asyncio.sleep
import gateway
import pytest
from fastapi import WebSocket
from gateway import server
from gateway.executor import actions as executor_actions
from gateway.executor import browser
from gateway.executor import checks as executor_checks
from gateway.executor import executor
from gateway.executor import options as executor_options
from gateway.executor import tabs
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.server import local_client, own_page
from gateway.session import bar_control, failures
from gateway.session import options as session_options
from gateway.session import routing
from gateway.session.gateway import Gateway
from patching import patch_all
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

if sys.platform == "darwin":
    import AppKit
    import Quartz as Q
    from gateway.desktop import accessibility as ax
    from gateway.desktop import macos, macos_input, page_answer
elif sys.platform == "win32":
    from gateway.desktop import uia
    from gateway.desktop import windows as windows_desktop
    from gateway.desktop import windows_volume
    from gateway.desktop.windows import on_physical_input


FieldValue = str | bool | None | tuple[int, int, int, int]


@dataclass
class Desktop:
    window: int = 1
    editable: int = 2
    editable_focus: bool = False
    actions: list[str] = field(default_factory=list)
    monitor: Mock = field(default_factory=lambda: Mock(generation=0))

    def presses_checkout(self, hit, enter: bool = False) -> bool:
        return False

    def buttons_within(self, target, action: dict, hits: tuple, controls) -> list:
        return []

    def security_switch(self, target, action, hits, controls, entry) -> None:
        return None

    def leave_system_prompts(self) -> None:
        pass

    def foreground(self) -> int:
        return self.window

    def initial_pointer(self) -> dict[str, tuple[float, float]]:
        return {"desktop_point": (20, 50), "px": (32, 80)}

    def focus(self, target: int) -> int:
        return self.editable

    def is_text_field(self, element: object) -> bool:
        return self.editable_focus

    def is_rebuilt_focus(self, before: int, now: int) -> bool:
        return False

    async def page_ready(self, target: int) -> bool:
        return False

    def hit(self, target: int, action: dict) -> None:
        return None

    def same_hits(self, target, before: tuple, after: tuple) -> bool:
        return before == after

    async def action_hits(self, target: int, action: dict) -> tuple:
        hits = [self.hit(target, action)]
        if action["action"] == "drag":
            hits.append(
                self.hit(
                    target,
                    {"action": "click", "x": action["to_x"], "y": action["to_y"]},
                )
            )
        return tuple(hits)

    async def act(
        self,
        target: int,
        action: dict,
        control: dict | None = None,
        *,
        may_act=None,
        stopped=None,
        expected_hits=None,
        expected_text_focus=None,
        accept_rebuilt_field=False,
        listed_controls=(),
    ) -> None:
        self.actions.append(action["action"])

    def apps_on_other_screens(self) -> list[str]:
        return []

    async def title(self) -> str:
        return "Editor"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)


@pytest.fixture(autouse=True)
def no_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real dialog of the Mac that runs the tests must not change them; test_system_prompts.py has pretend ones."""
    if sys.platform == "darwin":
        monkeypatch.setattr(
            macos.DesktopPage, "leave_system_prompts", lambda page: None
        )


@pytest.fixture(autouse=True)
def us_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shortcut with Command depends on the keyboard layout in use, which may differ on the Mac that runs the tests."""
    if sys.platform == "darwin":
        characters = {
            key_code: name if len(name) == 1 else ""
            for name, key_code in macos_input.KEYS.items()
        }
        monkeypatch.setattr(
            macos_input,
            "characters_with_command",
            lambda key_codes, keyboard_type: characters,
        )
    else:
        pass


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    for module in ("session", "executor"):
        patch_all(monkeypatch, module, "DESKTOP", True)
        patch_all(monkeypatch, module, "MACOS", True)
    return Desktop()


@pytest.mark.parametrize(
    "answer,approved",
    [
        ("确认。", True),
        ("Confirm!", True),
        ("确认发送。", True),
        ("確認。", True),
        ("確認發送。", True),
        ("不確認", False),
        ("好的。", True),
        ("OK.", True),
        ("Yes, send it.", True),
        ("Yes. Go ahead.", True),
        ("Okay, yes, send it!", True),
        ("好的，确认。", True),
        ("是的是的", True),
        ("Yes, but wait", False),
        ("Yes. Go ahead. Wait.", False),
        ("Yes, go ahead and cancel", False),
        ("No, go ahead and cancel", False),
        ("No. Yes.", False),
        ("Yes? Go ahead?", False),
        ("Yes, go ahead,", False),
        ("Don't go ahead", False),
        ("好的，等一下", False),
        ("好的，确认一下收件人", False),
        ("是的，不要发", False),
        ("不，确定", False),
        ("确定吗", False),
        ("OK, but change the subject", False),
        ("不确认", False),
        ("可以先别发吗", False),
        ("好的，把收件人改掉", False),
        ("取消", False),
        ("don't confirm", False),
    ],
)
def test_spoken_confirmation_is_one_complete_answer(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, answer: str, approved: bool
) -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.tabs = Tabs([desktop])
        route = AsyncMock(return_value={"action": "ignore"})
        monkeypatch.setattr(routing, "route_request", route)
        future = asyncio.get_running_loop().create_future()
        gateway.pending_confirm = future
        gateway.start_text(answer, 0)
        await gateway.pending
        assert future.result() is approved
        route.assert_not_awaited()
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("change", ["focus", "window", "stop"])
def test_fast_route_cannot_type_after_a_change(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    async def run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        gateway = Gateway()
        gateway.tabs = Tabs([desktop])

        async def route(*args) -> dict:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass  # Simulate a reply delivered despite cancellation.
            return {"action": "type_text", "text": "do not insert"}

        monkeypatch.setattr(routing, "route_request", route)
        gateway.start_text("write", 0)
        request = gateway.pending
        await started.wait()
        if change == "focus":
            desktop.editable += 1
        elif change == "window":
            desktop.window += 1
        else:
            await gateway.stop("button")
        release.set()
        await asyncio.gather(request, return_exceptions=True)
        assert not desktop.actions
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("change", [None, "window"])
def test_dictation_reads_the_focus_once_the_page_is_there(
    desktop: Desktop, change: str | None
) -> None:
    """A browser that builds its page only now has no focus to read while the user speaks."""

    async def run() -> None:
        async def page_ready(target: int) -> bool:
            desktop.editable = 7
            if change:
                desktop.window += 1
            return True

        desktop.editable, desktop.page_ready = None, page_ready
        gateway = Gateway()
        gateway.tabs = Tabs([desktop])
        gateway.start_text("开始听写。hello", 0)
        await asyncio.gather(gateway.pending, return_exceptions=True)
        assert desktop.actions == ([] if change else ["type_text"])
        await gateway.http.aclose()

    asyncio.run(run())


def test_stop_cancels_finalized_asr(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        started = asyncio.Event()
        gateway = Gateway()
        gateway.tabs = Tabs([desktop])

        async def late_transcript(*args, **kwargs) -> httpx.Response:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return httpx.Response(
                    200,
                    json={"text": "开始听写。late"},
                    request=httpx.Request("POST", "http://localhost/"),
                )

        monkeypatch.setattr(gateway.http, "post", late_transcript)
        await gateway.on_mic(array("h", [5000] * 2048).tobytes())
        for _ in range(5):
            await gateway.on_mic(bytes(4096))
        request = gateway.pending
        await started.wait()
        assert gateway.utterance_final.is_set()
        await gateway.stop("disconnect")
        await asyncio.wait_for(request, 1)
        assert not desktop.actions and not gateway.dictating
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("same", [True, False])
def test_the_page_decides_whether_a_confirmed_target_is_still_the_same(
    desktop: Desktop, same: bool
) -> None:
    async def run() -> None:
        hits = iter([(1, "Pay"), (2, "")])
        desktop.hit = lambda target, action: next(hits)
        desktop.same_hits = lambda target, before, after: same
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()
        asked = runner.allowed({"action": "click", "x": 1, "y": 1}, 1, 2)
        if same:
            assert await asked
        else:
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await asked

    asyncio.run(run())


def test_confirmation_is_bound_to_target_and_interruption(desktop: Desktop) -> None:
    async def run() -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()

        async def changed(action: dict) -> bool:
            desktop.window += 1
            return True

        confirm.side_effect = changed
        with pytest.raises(PlaywrightError, match="window changed"):
            await runner.allowed({"action": "key", "key": "Command+w"}, 1, 2)
        confirm.side_effect = None
        runner.stopped.set()
        assert not await runner.allowed({"action": "key", "key": "Enter"}, 2, 2)

    asyncio.run(run())


@pytest.mark.parametrize(
    "key,asks",
    [
        # macOS deletion, Empty Trash, Delete Immediately and Force Quit shortcuts.
        ("Command+Backspace", True),
        ("Command + Backspace", True),
        ("Cmd+Backspace", True),
        ("Meta+Backspace", True),
        ("Command+Shift+Backspace", True),
        ("Command+Option+Backspace", True),
        ("Command+Option+Shift+Backspace", True),
        ("Shift+Command+Backspace", True),
        ("Option+Command+Backspace", True),
        ("Command+Option+Escape", True),
        ("Command+Option+Esc", True),
        ("Cmd+Alt+Esc", True),
        ("Option+Command+Escape", True),
        ("Command+Option+Shift+Escape", True),
        # Existing destructive, close and modified-submit shortcuts.
        ("Delete", True),
        ("ForwardDelete", True),
        ("Delete+Tab", True),
        ("Ctrl+Alt+Delete", True),
        ("Alt+F4", True),
        ("Alt+F4+Tab", True),
        ("Command+w", True),
        ("Shift+Command+q", True),
        ("ControlOrMeta+w", True),
        ("Command+Enter", True),
        ("Command+NumpadEnter", True),
        ("Shift+Enter+Tab", True),
        ("Enter+Tab", True),
        ("Command+Backspace+Tab", True),
        ("Command+Option+Escape+Tab", True),
        # The focus of this desktop is outside a text field.
        ("Backspace", True),
        # Ordinary editing, navigation and zoom shortcuts must not ask.
        ("Option+Backspace", False),
        ("Alt+Backspace", False),
        ("Control+Backspace", False),
        ("Ctrl+Backspace", False),
        ("Shift+Backspace", False),
        ("Escape", False),
        ("Command+Escape", False),
        ("Option+Escape", False),
        ("Command+Shift+Escape", False),
        ("Command+z", False),
        ("Command+c", False),
        ("Command+v", False),
        ("Command+a", False),
        ("Command+s", False),
        ("Command++", False),
        ("+", False),
        ("NumpadEnter", False),
    ],
)
def test_destructive_shortcuts_require_confirmation(
    desktop: Desktop, key: str, asks: bool
) -> None:
    """macOS deletion and force-quit shortcuts must ask for confirmation without flagging safe edits."""

    async def run() -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()
        allowed = await runner.allowed({"action": "key", "key": key}, 1, 2)
        assert allowed is (not asks)
        assert confirm.await_count == int(asks)

    asyncio.run(run())


@pytest.mark.parametrize(
    "platform,key,asks",
    [
        ("darwin", "ControlOrMeta+Backspace", True),
        ("win32", "ControlOrMeta+Backspace", False),
        ("linux", "ControlOrMeta+Backspace", False),
        ("win32", "ControlOrMeta+w", True),
        ("linux", "ControlOrMeta+q", True),
    ],
)
def test_control_or_meta_shortcuts_follow_host_platform(
    desktop: Desktop,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    key: str,
    asks: bool,
) -> None:
    """ControlOrMeta+Backspace is Command-based only on macOS, while w and q always ask."""
    monkeypatch.setattr(sys, "platform", platform)

    async def run() -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()
        allowed = await runner.allowed({"action": "key", "key": key}, 1, 2)
        assert allowed is (not asks)
        assert confirm.await_count == int(asks)

    asyncio.run(run())


@pytest.mark.parametrize("key", ["\tEnter", "NumpadEnter\n", "\tSpace\n"])
def test_whitespace_padded_activation_keys_check_focused_control(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """Tabs or newlines around activation keys must still trigger focused-control confirmation."""

    class FocusedSendDesktop:
        def foreground(self) -> int:
            return 1

        async def focused_label(self) -> str:
            return "Pay"

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)

    async def run() -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([FocusedSendDesktop()]), AsyncMock(), confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "press_key", "key": key}, 1)
        assert confirm.await_count == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "peer,host,origin,allowed",
    [
        ("127.0.0.1", "127.0.0.1:8900", None, True),
        ("::1", "localhost:8900", "http://localhost:8900", True),
        ("127.0.0.1", "localhost:8900", "http://localhost:8901", False),
        ("127.0.0.1", "other.example", "http://other.example", False),
        ("192.0.2.1", "localhost:8900", None, False),
    ],
)
def test_desktop_socket(
    peer: str, host: str, origin: str | None, allowed: bool
) -> None:
    assert local_client(web_socket(peer, host, origin)) is allowed


def web_socket(peer: str, host: str, origin: str | None) -> WebSocket:
    headers = [(b"host", host.encode())]
    if origin:
        headers.append((b"origin", origin.encode()))
    return WebSocket(
        {
            "type": "websocket",
            "scheme": "ws",
            "client": (peer, 1234),
            "path": "/ws",
            "headers": headers,
        },
        AsyncMock(),
        AsyncMock(),
    )


@pytest.mark.parametrize(
    "peer,host,origin,allowed",
    [
        ("127.0.0.1", "localhost:8900", None, True),
        ("127.0.0.1", "LOCALHOST:8900", "http://localhost:8900", True),
        ("127.0.0.1", "localhost:80", "http://localhost", True),
        ("::1", "[::1]:8900", "http://[::1]:8900", True),
        ("192.0.2.1", "box.example:8900", "http://box.example:8900", True),
        ("192.0.2.1", "box.example", "https://box.example", True),
        ("127.0.0.1", "localhost:8900", "http://localhost:8901", False),
        ("127.0.0.1", "localhost:8900", "https://evil.example", False),
        ("127.0.0.1", "evil.example:8900", "http://evil.example:8900", False),
        ("127.0.0.1", "localhost:8900", "null", False),
    ],
)
def test_only_the_gateway_page_may_connect(
    monkeypatch: pytest.MonkeyPatch,
    peer: str,
    host: str,
    origin: str | None,
    allowed: bool,
) -> None:
    async def run() -> None:
        socket = web_socket(peer, host, origin)
        assert own_page(socket) is allowed
        gateway = Gateway()
        monkeypatch.setattr(server, "gateway", gateway)
        patch_all(monkeypatch, "session", "DESKTOP", False)
        patch_all(monkeypatch, "session", "MACOS", False)
        patch_all(monkeypatch, "session", "FRONT_WS", "")
        socket.accept, socket.close = AsyncMock(), AsyncMock()
        socket.send_text = AsyncMock()
        socket.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
        await server.client_socket(socket)
        assert socket.accept.await_count == allowed
        assert socket.close.await_count == (not allowed)
        await gateway.http.aclose()

    asyncio.run(run())


def test_last_client_disconnect_clears_reported_process_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hello must not leave its process exempt from input after the last page closes."""

    async def run() -> None:
        gateway = Gateway()
        monkeypatch.setattr(server, "gateway", gateway)
        patch_all(monkeypatch, "session", "DESKTOP", False)
        patch_all(monkeypatch, "session", "MACOS", False)
        patch_all(monkeypatch, "session", "FRONT_WS", "")
        monkeypatch.setattr(server, "own_page", lambda socket: True)
        inboxes = [asyncio.Queue(), asyncio.Queue()]
        clients = []
        for inbox, pid in zip(inboxes, (77, 88)):
            ready = asyncio.Event()
            inbox.put_nowait(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "hello", "pid": pid}),
                }
            )

            async def receive(inbox=inbox, ready=ready) -> dict:
                if inbox.empty():
                    ready.set()
                else:
                    pass
                return await inbox.get()

            client = asyncio.create_task(
                server.client_socket(AsyncMock(receive=receive))
            )
            clients.append(client)
            await asyncio.wait_for(ready.wait(), 1)
            assert gateway.client_process_id == pid
        inboxes[0].put_nowait({"type": "websocket.disconnect"})
        await clients[0]
        assert gateway.client_process_id == 88
        inboxes[1].put_nowait({"type": "websocket.disconnect"})
        await clients[1]
        assert gateway.client_process_id is None
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS screen capture")
def test_capture_shares_timeout_between_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content, image = Mock(), Mock()
    target = Mock(display_id=1, image_size=(100, 100))
    display = Mock()
    display.displayID.return_value = target.display_id
    status_bar = Mock()
    status_bar.owningApplication.return_value.processID.return_value = 42
    shareable = Mock(displays=lambda: [display], windows=lambda: [status_bar])
    content.result.return_value = (shareable, None)
    image.result.side_effect = TimeoutError
    monkeypatch.setattr(macos, "SC", Mock())
    monkeypatch.setattr(macos, "Future", Mock(side_effect=[content, image]))
    monkeypatch.setattr(macos, "time", Mock(monotonic=Mock(side_effect=[0, 0, 0.75])))

    with pytest.raises(PlaywrightError, match="timed out"):
        asyncio.run(
            macos.DesktopPage.screenshot(
                Mock(hidden_process_id=42), target=target, timeout=1000
            )
        )
    macos.SC.SCContentFilter.alloc.return_value.initWithDisplay_excludingWindows_.assert_called_once_with(
        display, [status_bar]
    )
    content.result.assert_called_once_with(timeout=1)
    image.result.assert_called_once_with(timeout=0.25)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS screen capture")
@pytest.mark.parametrize(
    "late,timeout,tries,succeeds",
    [(2, 0, 3, True), (3, 0, 3, False), (1, 1000, 1, False)],
)
def test_a_late_capture_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
    late: int,
    timeout: float,
    tries: int,
    succeeds: bool,
) -> None:
    error = PlaywrightTimeoutError("Screen capture timed out")
    capture = Mock(side_effect=[error] * late + [b"jpeg"])
    monkeypatch.setattr(macos, "screenshot", capture)
    page = Mock(hidden_process_id=None)
    looking = macos.DesktopPage.screenshot(page, target=Mock(), timeout=timeout)
    if succeeds:
        assert asyncio.run(looking) == b"jpeg"
    else:
        with pytest.raises(PlaywrightTimeoutError):
            asyncio.run(looking)
    assert capture.call_count == tries


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS screen capture")
def test_a_capture_that_fails_otherwise_is_not_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = Mock(side_effect=PlaywrightError("Display disconnected during capture"))
    monkeypatch.setattr(macos, "screenshot", capture)
    with pytest.raises(PlaywrightError, match="disconnected"):
        asyncio.run(
            macos.DesktopPage.screenshot(Mock(hidden_process_id=None), target=Mock())
        )
    capture.assert_called_once()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
def test_retina_and_secondary_screen_mapping() -> None:
    displays = {1: (0, 0, 1470, 956), 2: (-1920, -100, 0, 980), 3: (0, -1440, 2560, 0)}
    window = (-700, 50, 200, 800)
    assert macos.display_for_window(window, displays) == 2
    target = macos.Target(7, 9, window, 2, displays[2], 0)
    assert target.point(500, 500) == (-960, 440)
    assert target.point(1000, 1000) == (-1, 979)
    assert target.image_size == (1280, 720)
    retina = macos.Target(7, 9, window, 1, displays[1], 0)
    assert retina.point(500, 500) == (735, 478)
    assert macos.display_for_window((100, -700, 800, 50), displays) == 3
    with pytest.raises(PlaywrightError):
        target.point(-1, 1000)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS window list")
def test_chrome_suggestions_window_is_not_the_foreground() -> None:
    # Bounds seen on a MacBook Air with Chrome's address bar suggestions open over the page window.
    def window(number: int, pid: int, x: int, y: int, width: int, height: int) -> dict:
        bounds = {"X": x, "Y": y, "Width": width, "Height": height}
        return {
            "kCGWindowNumber": number,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": 0,
            "kCGWindowBounds": bounds,
        }

    page = (368.0, 33.0, 1330.0, 905.0)
    windows = [
        window(101314, 7, 467, 58, 646, 458),
        window(100181, 7, 368, 33, 962, 872),
        window(5, 8, 0, 0, 1470, 956),
    ]
    assert macos.front_window(windows, 7, page) == (100181, page)
    assert macos.front_window(windows, 7, None) == (101314, (467, 58, 1113, 516))
    assert macos.front_window(windows, 9, page) == (0, (0, 0, 0, 0))


# Two displays side by side, tops aligned: a 2560x1440 main display and a 1600x1000 display to its left.
DUAL = {1: (0, 0, 2560, 1440), 2: (-1600, 0, 0, 1000)}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
def test_dual_display_points_stay_on_their_own_display() -> None:
    main, left = (macos.Target(7, 9, (0, 0, 1, 1), n, DUAL[n], 0) for n in (1, 2))
    assert main.point(500, 500) == (1280, 720)
    assert left.point(500, 500) == (-800, 500)
    # The seam: the left display's last column is -1, the main display's first is 0.
    assert left.point(1000, 500)[0] == -1 and main.point(0, 500)[0] == 0
    assert main.point(1000, 1000) == (2559, 1439)
    # Below the shorter left display there is no screen; its grid never reaches y >= 1000.
    assert all(left.point(x, 1000)[1] == 999 for x in (0, 500, 1000))
    for x, y in ((-1, 500), (500, 1001)):
        with pytest.raises(PlaywrightError):
            left.point(x, y)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize(
    "window,display",
    [
        ((-800, 100, 200, 600), 2),  # 80% on the left display
        ((-490, 100, 510, 600), 1),  # 51% on the main display
        ((-510, 100, 490, 600), 2),  # 51% on the left display
        ((-500, 100, 500, 600), 1),  # an even split goes to the first listed display
        (
            (-400, 900, 600, 1300),
            1,
        ),  # mostly below the left display, where there is no screen
    ],
)
def test_dual_display_window_owner(window, display) -> None:
    assert macos.display_for_window(window, DUAL) == display
    assert macos.display_for_window(window, dict(DUAL)) == display


def page_on_fake_displays(monkeypatch: pytest.MonkeyPatch, state: dict):
    """A page whose front app has the window in state, or none, on the displays in state."""

    class Rect:
        def __init__(self, rect):
            self.origin = rect[:2]
            self.size = Mock(width=rect[2] - rect[0], height=rect[3] - rect[1])

    def windows(options, relative):
        if state["window"] is None:
            return []
        x1, y1, x2, y2 = state["window"]
        bounds = {"X": x1, "Y": y1, "Width": x2 - x1, "Height": y2 - y1}
        return [
            {
                "kCGWindowOwnerPID": 5,
                "kCGWindowLayer": state.get("layer", 0),
                "kCGWindowNumber": 11,
                "kCGWindowBounds": bounds,
            }
        ]

    app = Mock(processIdentifier=lambda: 5, localizedName=lambda: "Finder")
    monkeypatch.setattr(macos, "front_app", lambda: app)
    monkeypatch.setattr(macos.Q, "CGWindowListCopyWindowInfo", windows)
    monkeypatch.setattr(
        macos.Q,
        "CGGetActiveDisplayList",
        lambda n, a, b: (0, list(state["displays"]), len(state["displays"])),
    )
    monkeypatch.setattr(
        macos.Q, "CGDisplayBounds", lambda i: Rect(state["displays"][i])
    )
    monkeypatch.setattr(macos.ax, "attribute", lambda element, name: None)
    page = object.__new__(macos.DesktopPage)
    page.monitor, page.asked = Mock(generation=0), {5}
    return page


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize(
    "change",
    [
        "moved to the main display",
        "left display unplugged",
        "same bounds, new display ID",
        "left display unplugged before macOS moves the window",
        "dragged below the left display, onto no screen",
    ],
)
def test_a_window_change_across_displays_invalidates_the_target(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    state = {"window": (-1200, 100, -300, 700), "displays": dict(DUAL)}
    page = page_on_fake_displays(monkeypatch, state)
    before = page.foreground()
    assert before.display_id == 2 and before.display == DUAL[2]
    assert page.foreground() == before
    if change == "moved to the main display":
        state["window"] = (300, 100, 1200, 700)
    elif change == "left display unplugged":
        state["displays"] = {1: DUAL[1]}
        state["window"] = (300, 100, 1200, 700)
    elif change == "same bounds, new display ID":
        state["displays"] = {1: DUAL[1], 3: DUAL[2]}
    else:
        if change.startswith("left display unplugged"):
            state["displays"] = {1: DUAL[1]}
        else:
            state["window"] = (-1200, 1100, -300, 1300)
        # hold() reads the foreground while the user speaks, so this must not raise; nothing may act on it either.
        nowhere = page.foreground()
        assert nowhere.display_id == 0
        monkeypatch.setattr(macos.Q, "CGEventTapIsEnabled", lambda tap: True)
        monkeypatch.setattr(macos.AX, "AXIsProcessTrusted", lambda: True)
        monkeypatch.setattr(macos.Q, "CGPreflightScreenCaptureAccess", lambda: True)
        page.monitor.tap = None
        with pytest.raises(PlaywrightError, match="on no display"):
            page.check(nowhere)
        return
    assert page.foreground() != before


DUAL_ORDERS = [dict(DUAL), dict(reversed(DUAL.items()))]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize("displays", DUAL_ORDERS, ids=["main first", "main second"])
@pytest.mark.parametrize("used", [1, 2])
def test_a_front_app_without_a_window_stays_on_the_last_display(
    monkeypatch: pytest.MonkeyPatch, displays: dict, used: int
) -> None:
    on_display = {1: (300, 100, 1200, 700), 2: (-1200, 100, -300, 700)}
    state = {"window": None, "displays": displays}
    page = page_on_fake_displays(monkeypatch, state)
    assert page.foreground().display_id == next(iter(displays))
    state["window"] = on_display[used]
    assert page.foreground().display_id == used
    assert asyncio.run(page.title()) == "Finder"
    state["window"] = None
    bare = page.foreground()
    assert (bare.window, bare.display_id, bare.display) == (0, used, DUAL[used])
    assert page.foreground() == bare
    assert asyncio.run(page.title()) == "Finder (no window on screen)"
    # A window that is still sliding in is on no display, so it does not count as the last one.
    state["window"] = (-9000, 100, -8000, 700)
    assert page.foreground().display_id == 0
    state["window"] = None
    assert page.foreground() == bare
    other = 3 - used
    state["window"] = on_display[other]
    assert page.foreground().display_id == other
    state["window"], state["displays"] = None, {used: DUAL[used]}
    assert page.foreground().display_id == used


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize("displays", DUAL_ORDERS, ids=["main first", "main second"])
@pytest.mark.parametrize("used", [1, 2])
def test_only_a_focused_window_on_the_screen_moves_the_display(
    monkeypatch: pytest.MonkeyPatch, displays: dict, used: int
) -> None:
    on_display = {1: (300, 100, 1200, 700), 2: (-1200, 100, -300, 700)}
    other = 3 - used
    state = {"window": on_display[used], "displays": displays}
    page = page_on_fake_displays(monkeypatch, state)
    page.foreground()
    focused = {}
    monkeypatch.setattr(
        macos.ax,
        "attribute",
        lambda element, name: (
            "focused" if name == "AXFocusedWindow" else focused.get(name)
        ),
    )
    monkeypatch.setattr(macos.ax, "bounds", lambda element: focused["bounds"])
    state["window"] = None
    # The desktop of Finder covers all displays; a window of another Space or a minimized one keeps its place, and an
    # app without windows can report one far away.
    for bounds in (
        (-1920, 0, 1920, 1080),
        on_display[other],
        (-15000, 16000, -14999, 16001),
    ):
        focused["bounds"] = bounds
        assert page.foreground().display_id == used
        assert asyncio.run(page.title()) == "Finder (no window on screen)"
    state.update(window=(-15000, 16000, -14999, 16001), layer=1)
    assert page.foreground().display_id == used
    # An alert is on the screen, above the normal windows.
    state.update(window=on_display[other], layer=8)
    focused.update(AXTitle="Alert", bounds=on_display[other])
    alert = page.foreground()
    assert (alert.window, alert.bounds, alert.display_id) == (
        11,
        on_display[other],
        other,
    )
    assert asyncio.run(page.title()) == "Finder — Alert"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize("displays", DUAL_ORDERS, ids=["main first", "main second"])
@pytest.mark.parametrize("used", [1, 2])
def test_a_click_on_the_wallpaper_keeps_the_model_on_its_display(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, displays: dict, used: int
) -> None:
    on_display = {1: (300, 100, 1200, 700), 2: (-1200, 100, -300, 700)}
    other = 3 - used
    state = {"window": on_display[used], "displays": displays}
    page = page_on_fake_displays(monkeypatch, state)
    # The wallpaper is clicked, then a click there opens a window on the other display.
    after_click = iter([None, on_display[other]])
    shots, clicks, looks, prompts = [], [], [], []
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40)).save(buffer, "JPEG")

    async def screenshot(*, target, **_) -> bytes:
        shots.append(target.display_id)
        return buffer.getvalue()

    async def act(target, action, *_, **__) -> None:
        assert page.foreground() == target
        clicks.append(target.display_id)
        state["window"] = next(after_click)

    monkeypatch.setattr(page, "screenshot", screenshot)
    monkeypatch.setattr(page, "act", act)
    monkeypatch.setattr(page, "elements", AsyncMock(return_value=[]))
    monkeypatch.setattr(page, "page_ready", AsyncMock(return_value=False))
    monkeypatch.setattr(page, "action_hits", AsyncMock(return_value=(None,)))
    monkeypatch.setattr(page, "focus", lambda target: None)
    replies = iter(["click 900 900 Desktop\n", "click 500 500 Disk\n", "done ok\n"])

    class Scripted(executor.Executor):
        async def deltas(self, client, image, text):
            looks.append(shots[-1])
            prompts.append(text)
            yield next(replies)

    run = Scripted("", "fake", Tabs([page]), AsyncMock(), AsyncMock(return_value=False))
    run.may_act.set()
    asyncio.run(run.run("Open the disk"))
    assert looks == [used, used, other]
    assert clicks == [used, used]
    assert "Active window: Finder (no window on screen)\n" in prompts[1]
    assert "Active window: Finder\n" in prompts[2]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize(
    ("displays", "expected"), [(DUAL, ["Chrome", "Mail"]), ({1: DUAL[1]}, [])]
)
def test_only_applications_on_a_display_out_of_view_are_named(
    monkeypatch: pytest.MonkeyPatch, displays: dict, expected: list[str]
) -> None:
    def window(pid: int, x: int, layer: int = 0) -> dict:
        bounds = {"X": x, "Y": 100, "Width": 500, "Height": 500}
        return {
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": layer,
            "kCGWindowBounds": bounds,
        }

    # TextEdit (5) is in front on the main display. Its second window, Notes beside it, a menu bar item and a helper are left out.
    windows = [
        window(5, 100),
        window(5, -900),
        window(6, -900),
        window(7, 700),
        window(8, -900, layer=25),
        window(9, -900),
        window(10, -1500),
        window(6, -1500),
    ]
    names = {
        5: "TextEdit",
        6: "Chrome",
        7: "Notes",
        8: "Clock",
        9: "Helper",
        10: "Mail",
    }

    def application(pid: int) -> Mock:
        app = Mock()
        app.localizedName.return_value = names[pid]
        app.activationPolicy.return_value = (
            macos.AppKit.NSApplicationActivationPolicyAccessory
            if pid == 9
            else macos.AppKit.NSApplicationActivationPolicyRegular
        )
        return app

    running = Mock(runningApplicationWithProcessIdentifier_=application)
    monkeypatch.setattr(macos.AppKit, "NSRunningApplication", running)
    monkeypatch.setattr(macos, "active_displays", lambda: dict(displays))
    monkeypatch.setattr(macos, "on_screen_windows", lambda: windows)
    page = object.__new__(macos.DesktopPage)
    target = macos.Target(5, 11, (100, 100, 600, 600), 1, DUAL[1], 0)
    monkeypatch.setattr(page, "foreground", lambda: target)
    assert page.apps_on_other_screens() == expected


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS display geometry")
@pytest.mark.parametrize("off_display_reads", [2, 100])
def test_a_step_waits_for_a_new_window_to_land_on_a_display(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, off_display_reads: int
) -> None:
    """A new window on the second display slides in for ~400 ms with bounds on no display (measured on a dual display)."""
    nowhere = macos.Target(5, 11, (-2601, 300, -1901, 748), 0, DUAL[1], 0)
    landed = macos.Target(5, 11, (-1200, 300, -500, 748), 2, DUAL[2], 0)
    reads, shots = [], []

    class Page:
        url = "desktop://"

        def foreground(self):
            reads.append(1)
            return nowhere if len(reads) <= off_display_reads else landed

        def focus(self, target):
            return None

        async def screenshot(self, *, target=None, **_):
            shots.append(target)
            return b""

        async def page_ready(self, target) -> bool:
            return False

        async def elements(self, target):
            return []

        def apps_on_other_screens(self) -> list[str]:
            return []

        async def title(self):
            return "Probe"

    class Done(executor.Executor):
        async def deltas(self, client, image, text):
            yield "done ok\n"

    async def emit(event):
        pass

    run = Done("", "fake", tabs.Tabs([Page()]), emit, AsyncMock(return_value=False))
    run.may_act.set()
    if off_display_reads > 10:
        with pytest.raises(PlaywrightError, match="on no display"):
            asyncio.run(run.run("Save"))
        assert shots == []
    else:
        asyncio.run(run.run("Save"))
        assert shots and all(shot == landed for shot in shots)


def test_hold_during_command_then_confirm_once(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.tabs = Tabs([desktop])
        asked = asyncio.Event()
        events = []

        async def record(event: dict) -> None:
            events.append(event["type"])
            if event["type"] == "confirm_request":
                asked.set()

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(
            routing,
            "route_request",
            AsyncMock(return_value={"action": "press_key", "key": "Command+w"}),
        )
        gateway.start_text("close the window", 0)
        request = gateway.pending
        await asyncio.wait_for(asked.wait(), 1)
        assert not desktop.actions
        gateway.start_text("确认", 1)
        await gateway.pending
        await asyncio.wait_for(request, 1)
        assert desktop.actions == ["press_key"]
        assert events.count("confirm_request") == 1
        assert gateway.pending_confirm is None
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
@pytest.mark.parametrize(
    "message, virtual_key, expected",
    [
        pytest.param(0x100, 0x1B, [True], id="escape"),
        pytest.param(0x104, 0x09, [False], id="alt-tab"),
        pytest.param(0x105, 0x09, [], id="system-key-up"),
        pytest.param(0x201, None, [False], id="left"),
        pytest.param(0x204, None, [False], id="right"),
        pytest.param(0x207, None, [False], id="middle"),
        pytest.param(0x20B, None, [False], id="side"),
        pytest.param(0x20A, None, [False], id="wheel"),
        pytest.param(0x20E, None, [False], id="horizontal-wheel"),
        pytest.param(0x200, None, [], id="move"),
        pytest.param(0x208, None, [], id="middle-up"),
    ],
)
def test_windows_physical_input(
    message: int, virtual_key: int | None, expected: list[bool]
) -> None:
    interruptions: list[bool] = []
    with (
        patch("gateway.desktop.windows.keyboard.Listener") as keyboard,
        patch("gateway.desktop.windows.mouse.Listener") as mouse,
    ):
        on_physical_input(interruptions.append)

    listener = mouse if virtual_key is None else keyboard
    injected = 0x01 if virtual_key is None else 0x10
    event_filter = listener.call_args.kwargs["win32_event_filter"]
    assert event_filter(
        message, Mock(flags=injected, vkCode=virtual_key, dwExtraInfo=None)
    )
    assert interruptions == []
    assert event_filter(message, Mock(flags=0, vkCode=virtual_key, dwExtraInfo=None))
    assert interruptions == expected


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
@pytest.mark.parametrize(
    "message, extra_info, expected",
    [
        # Windows marks the mouse messages it promotes from a touch or pen contact with the 0xFF5157xx signature in
        # the extra information (the low byte's top bit set for touch, clear for a pen); both arrive flagged
        # injected. The values were seen on a ThinkPad X1 Yoga: 0xFF515789 for a finger, 0xFF51570A for a pen tip.
        pytest.param(0x201, 0xFF515789, [False], id="touch-tap"),
        pytest.param(0x204, 0xFF515789, [False], id="touch-press-and-hold"),
        pytest.param(0x201, 0xFF51570A, [False], id="pen-tap"),
        pytest.param(0x200, 0xFF515789, [], id="touch-move"),
        pytest.param(0x202, 0xFF515789, [], id="touch-lift"),
        # This program's own events through pynput carry no extra information; ctypes reads the null pointer as None.
        pytest.param(0x201, None, [], id="own-click"),
        pytest.param(0x20A, None, [], id="own-wheel"),
        # Injected input from other software is still not the user.
        pytest.param(0x201, 0x12345678, [], id="other-program"),
        pytest.param(0x201, 0xFF515600, [], id="near-signature"),
    ],
)
def test_windows_touch_and_pen_taps_count_as_the_user(
    message: int, extra_info: int | None, expected: list[bool]
) -> None:
    interruptions: list[bool] = []
    with (
        patch("gateway.desktop.windows.keyboard.Listener"),
        patch("gateway.desktop.windows.mouse.Listener") as mouse,
    ):
        on_physical_input(interruptions.append)

    event_filter = mouse.call_args.kwargs["win32_event_filter"]
    assert event_filter(message, Mock(flags=0x01, vkCode=None, dwExtraInfo=extra_info))
    assert interruptions == expected


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
@pytest.mark.parametrize(
    "pid,kind,target,confirm_acts,question_acts",
    [
        (77, "LeftMouseDown", 77, True, True),
        (77, "LeftMouseDown", 78, False, False),
        (77, "ScrollWheel", 77, True, True),
        (77, "ScrollWheel", 78, False, False),
        (77, "KeyDown", 77, True, True),
        (77, "KeyDown", 78, False, False),
        (77, "Escape", 77, False, False),
        (None, "LeftMouseDown", 77, False, True),
        ("77", "LeftMouseDown", 77, False, True),
    ],
)
@pytest.mark.parametrize("asks", ["confirm_request", "assistant_message"])
def test_windows_only_input_on_the_client_answers_what_the_gateway_asks(
    monkeypatch: pytest.MonkeyPatch,
    asks: str,
    pid: int | str | None,
    kind: str,
    target: int,
    confirm_acts: bool,
    question_acts: bool,
) -> None:
    """When a Windows client names its process in hello, only input on its windows is exempt during prompts."""
    acts = confirm_acts if asks == "confirm_request" else question_acts
    user32 = Mock()
    user32.GetForegroundWindow.return_value = 500
    user32.WindowFromPoint.return_value = 500
    user32.GetAncestor.side_effect = lambda window, flags: window

    def get_window_pid(window: int, out_pid) -> int:
        out_pid._obj.value = target
        return 1

    user32.GetWindowThreadProcessId.side_effect = get_window_pid
    monkeypatch.setattr(windows_desktop, "user32", user32)

    async def run() -> None:
        gateway = Gateway()
        with (
            patch("gateway.desktop.windows.keyboard.Listener") as keyboard_listener,
            patch("gateway.desktop.windows.mouse.Listener") as mouse_listener,
        ):
            listeners = on_physical_input(gateway.on_input)

        key_filter = keyboard_listener.call_args.kwargs["win32_event_filter"]
        mouse_filter = mouse_listener.call_args.kwargs["win32_event_filter"]
        page = Desktop(monitor=listeners)
        page.keyboard = Mock(
            press=AsyncMock(side_effect=lambda key: page.actions.append("press_key"))
        )
        gateway.tabs = Tabs([page])
        inbox: asyncio.Queue[dict] = asyncio.Queue()
        asked, finished = asyncio.Event(), asyncio.Event()

        async def record(event: dict) -> None:
            if event["type"] == asks:
                asked.set()
            elif event["type"] in ("action", "done", "stopped"):
                finished.set()

        async def ask(agent: Executor, task: str) -> None:
            page.actions.append(await agent.ask("Which day?"))
            await agent.emit({"type": "done", "answer": ""})

        monkeypatch.setattr(Executor, "run", ask)
        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(server, "gateway", gateway)
        patch_all(monkeypatch, "session", "DESKTOP", True)
        patch_all(monkeypatch, "session", "MACOS", False)
        patch_all(monkeypatch, "session", "FRONT_WS", "")
        monkeypatch.setattr(server, "own_page", lambda socket: True)
        monkeypatch.setattr(server, "local_client", lambda socket: True)
        monkeypatch.setattr(
            routing,
            "route_request",
            AsyncMock(
                return_value=(
                    {"action": "press_key", "key": "Alt+F4"}
                    if asks == "confirm_request"
                    else {"action": "look"}
                )
            ),
        )

        def send(**event) -> None:
            inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(event)})

        client = asyncio.create_task(
            server.client_socket(AsyncMock(receive=AsyncMock(side_effect=inbox.get)))
        )
        send(type="hello", pid=pid)
        send(type="text", text="close the window")
        await asyncio.wait_for(asked.wait(), 1)
        if kind in ("KeyDown", "Escape"):
            key_filter(
                windows_desktop.WM_KEYDOWN,
                Mock(flags=0, vkCode=0x1B if kind == "Escape" else 0x41),
            )
        else:
            message = (
                windows_desktop.mouse.Listener.WM_LBUTTONDOWN
                if kind == "LeftMouseDown"
                else windows_desktop.mouse.Listener.WM_MOUSEWHEEL
            )
            mouse_filter(
                message,
                Mock(flags=0, dwExtraInfo=None, pt=Mock(x=100, y=200)),
            )
        await asyncio.sleep(0)
        if asks == "confirm_request":
            send(type="confirm", id=gateway.confirmation_id, ok=True)
        else:
            send(type="question_response", id=gateway.question_id, text="press_key")
        await asyncio.wait_for(finished.wait(), 1)
        assert page.actions == (["press_key"] if acts else [])
        assert getattr(listeners, "client_process_id", None) is None
        inbox.put_nowait({"type": "websocket.disconnect"})
        await client
        assert gateway.client_process_id is None
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
def test_windows_process_at_uses_top_level_owner_for_webview2_child_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clicks on a WebView2 child window belong to the host client process that owns its top-level window."""
    child_hwnd, host_hwnd = 501, 500
    window_pids = {child_hwnd: 99, host_hwnd: 77}
    user32 = Mock()
    user32.WindowFromPoint.return_value = child_hwnd
    user32.GetAncestor.side_effect = lambda window, flags: (
        host_hwnd
        if window == child_hwnd and flags == windows_desktop.GA_ROOT
        else window
    )

    def get_window_pid(window: int, out_pid) -> int:
        out_pid._obj.value = window_pids.get(window, 0)
        return 1

    user32.GetWindowThreadProcessId.side_effect = get_window_pid
    monkeypatch.setattr(windows_desktop, "user32", user32)

    events: list[tuple[bool, bool]] = []
    with (
        patch("gateway.desktop.windows.keyboard.Listener"),
        patch("gateway.desktop.windows.mouse.Listener") as mouse_listener,
    ):
        listeners = on_physical_input(
            lambda is_escape, is_client=False: events.append((is_escape, is_client))
        )

    listeners.client_process_id = 77
    mouse_filter = mouse_listener.call_args.kwargs["win32_event_filter"]
    assert mouse_filter(
        windows_desktop.mouse.Listener.WM_LBUTTONDOWN,
        Mock(flags=0, dwExtraInfo=None, pt=Mock(x=100, y=200)),
    )
    assert events == [(False, True)]
    user32.GetAncestor.assert_called_once_with(child_hwnd, windows_desktop.GA_ROOT)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
def test_input_on_the_windows_bar_is_not_a_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar's own process counts, not the launcher that a virtual environment starts first. Escape stops everywhere."""
    monkeypatch.setattr(windows_desktop, "process_at", lambda x, y: x)
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda window: 42)
    monkeypatch.setattr(windows_desktop, "user32", Mock())
    events: list[tuple[bool, ...]] = []
    with (
        patch("gateway.desktop.windows.keyboard.Listener") as keyboard_listener,
        patch("gateway.desktop.windows.mouse.Listener") as mouse_listener,
    ):
        listeners = on_physical_input(lambda *event: events.append(event))
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse, page.monitor = Mock(), listeners
    page.pointer_bar = Mock(process=Mock(pid=41), window_process_id=42)
    click = mouse_listener.call_args.kwargs["win32_event_filter"]
    press = keyboard_listener.call_args.kwargs["win32_event_filter"]
    for process_id in (42, 41):
        click(0x201, Mock(flags=0, dwExtraInfo=None, pt=Mock(x=process_id, y=0)))
    for virtual_key in (0x41, 0x1B):
        press(windows_desktop.WM_KEYDOWN, Mock(flags=0, vkCode=virtual_key))
    assert events == [(False, True), (False, False), (False, True), (True, False)]
    page.pointer_bar = None
    click(0x201, Mock(flags=0, dwExtraInfo=None, pt=Mock(x=42, y=0)))
    assert events[-1] == (False,)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows physical input")
@pytest.mark.parametrize(
    "front, program, is_client",
    [
        (42, r"C:\Windows\SystemApps\TextInputHost.exe", True),
        (42, r"C:\Windows\notepad.exe", False),
        (42, None, False),
        # The user types into another program, so this is a takeover.
        (7, r"C:\Windows\SystemApps\TextInputHost.exe", False),
    ],
)
def test_picking_a_candidate_while_typing_into_the_windows_bar_is_not_a_takeover(
    monkeypatch: pytest.MonkeyPatch, front: int, program: str | None, is_client: bool
) -> None:
    monkeypatch.setattr(windows_desktop, "process_at", lambda x, y: 99)
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda window: front)
    monkeypatch.setattr(windows_desktop, "process_executable", lambda pid: program)
    monkeypatch.setattr(windows_desktop, "user32", Mock())
    events: list[tuple[bool, ...]] = []
    with (
        patch("gateway.desktop.windows.keyboard.Listener"),
        patch("gateway.desktop.windows.mouse.Listener") as mouse_listener,
    ):
        listeners = on_physical_input(lambda *event: events.append(event))
    listeners.bar = Mock(window_process_id=42)
    click = mouse_listener.call_args.kwargs["win32_event_filter"]
    click(0x201, Mock(flags=0, dwExtraInfo=None, pt=Mock(x=0, y=0)))
    assert events == [(False, is_client)]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
@pytest.mark.parametrize("is_over_bar", [False, True])
def test_windows_actions_wait_until_the_bar_lets_them_through(
    monkeypatch: pytest.MonkeyPatch, is_over_bar: bool
) -> None:
    async def run() -> None:
        order: list[str] = []
        controller = Mock(position=(0, 0))
        controller.click.side_effect = lambda *arguments: order.append("click")
        controller.press.side_effect = lambda button: order.append("press")
        controller.scroll.side_effect = lambda dx, dy: order.append("scroll")
        monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
        monkeypatch.setattr(
            windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1280, 720))
        )
        monkeypatch.setattr(windows_desktop.asyncio, "sleep", AsyncMock())
        monkeypatch.setattr(
            windows_desktop, "process_at", lambda x, y: 42 if is_over_bar else 7
        )
        desktop_mouse = windows_desktop.DesktopMouse()
        desktop_mouse.bar = Mock(
            window_process_id=42,
            lock_pointer=AsyncMock(side_effect=lambda: order.append("lock")),
            unlock_pointer=Mock(side_effect=lambda pointer_id: order.append("unlock")),
        )
        await desktop_mouse.click(100, 100)
        await desktop_mouse.dblclick(100, 100)
        await desktop_mouse.wheel(0, 400)
        expected = ["press", "click", "scroll"]
        assert order == (
            [step for name in expected for step in ("lock", name, "unlock")]
            if is_over_bar
            else expected
        )
        order.clear()
        # A drag that starts elsewhere may still cross the bar.
        await desktop_mouse.drag(100, 100, 200, 200)
        assert order == ["lock", "press", "unlock"]
        if is_over_bar:
            desktop_mouse.bar.lock_pointer.side_effect = TimeoutError
            order.clear()
            with pytest.raises(PlaywrightError):
                await desktop_mouse.click(100, 100)
            assert order == []
        else:
            pass

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_click_releases_button_when_cancelled_during_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        controller = Mock()
        monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
        monkeypatch.setattr(
            windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1280, 720))
        )
        desktop_mouse = windows_desktop.DesktopMouse()

        # Cancel during hover: the button was never pressed, so it must not be released.
        hovering = asyncio.Event()

        async def block_on_hover(_: float) -> None:
            hovering.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(windows_desktop.asyncio, "sleep", block_on_hover)
        task = asyncio.create_task(desktop_mouse.click(100, 100))
        await asyncio.wait_for(hovering.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        controller.press.assert_not_called()
        controller.release.assert_not_called()

        # Cancel during hold: the pressed left button must be released.
        holding = asyncio.Event()

        async def block_on_hold(_: float) -> None:
            if controller.press.called:
                holding.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(windows_desktop.asyncio, "sleep", block_on_hold)
        task = asyncio.create_task(desktop_mouse.click(100, 100))
        await asyncio.wait_for(holding.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        controller.press.assert_called_once_with(windows_desktop.mouse.Button.left)
        controller.release.assert_called_once_with(windows_desktop.mouse.Button.left)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_keyboard_press_releases_modifiers_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, object]] = []

    class FailingController:
        def press(self, key: object) -> None:
            if key == "a":
                raise RuntimeError("injected key failure")
            events.append(("press", key))

        def release(self, key: object) -> None:
            events.append(("release", key))

    monkeypatch.setattr(
        windows_desktop.keyboard, "Controller", lambda: FailingController()
    )
    desktop_keyboard = windows_desktop.DesktopKeyboard()
    with pytest.raises(RuntimeError, match="injected key failure"):
        asyncio.run(desktop_keyboard.press("control+shift+a"))
    assert events == [
        ("press", windows_desktop.keyboard.Key.ctrl),
        ("press", windows_desktop.keyboard.Key.shift),
        ("release", windows_desktop.keyboard.Key.shift),
        ("release", windows_desktop.keyboard.Key.ctrl),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_keyboard_press_supports_plus_shortcuts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Literal plus shortcuts must emit physical VK_OEM_PLUS on Windows and reject bad prefixes."""
    events: list[tuple[str, object]] = []
    sleeps: list[float] = []

    class RecordingController:
        def press(self, key: object) -> None:
            events.append(("press", key))

        def release(self, key: object) -> None:
            events.append(("release", key))

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(
        windows_desktop.keyboard, "Controller", lambda: RecordingController()
    )
    monkeypatch.setattr(windows_desktop.asyncio, "sleep", record_sleep)
    desktop_keyboard = windows_desktop.DesktopKeyboard()

    oem_plus = windows_desktop.keyboard.KeyCode.from_vk(windows_desktop.VK_OEM_PLUS)
    for shortcut, expected_keys, expected_sleep in (
        ("+", ["+"], 0.12),
        ("plus", ["+"], 0.12),
        ("PLUS", ["+"], 0.12),
        (
            "Control++",
            [
                windows_desktop.keyboard.Key.ctrl,
                windows_desktop.keyboard.Key.shift,
                oem_plus,
            ],
            windows_desktop.SETTLE_S,
        ),
        (
            "Control+plus",
            [
                windows_desktop.keyboard.Key.ctrl,
                windows_desktop.keyboard.Key.shift,
                oem_plus,
            ],
            windows_desktop.SETTLE_S,
        ),
        (
            "Control+Shift++",
            [
                windows_desktop.keyboard.Key.ctrl,
                windows_desktop.keyboard.Key.shift,
                oem_plus,
            ],
            windows_desktop.SETTLE_S,
        ),
        (
            "Control+Shift+plus",
            [
                windows_desktop.keyboard.Key.ctrl,
                windows_desktop.keyboard.Key.shift,
                oem_plus,
            ],
            windows_desktop.SETTLE_S,
        ),
    ):
        events.clear()
        sleeps.clear()
        asyncio.run(desktop_keyboard.press(shortcut))
        assert events == [
            *[("press", key) for key in expected_keys],
            *[("release", key) for key in reversed(expected_keys)],
        ]
        assert sleeps == [expected_sleep]

    events.clear()
    for invalid in (
        "",
        "   ",
        "Control+",
        "++",
        "+++",
        "Control+++",
        "Ctrl++S",
        "+Control",
        "plus+",
        "+plus",
        "Control++plus",
        "plus+a",
    ):
        with pytest.raises(PlaywrightError, match="unknown key"):
            asyncio.run(desktop_keyboard.press(invalid))
    for non_modifier in (
        "Space++",
        "Space+plus",
        "Space+a",
        "a++",
        "a+b",
        "Enter++",
        "Enter+a",
        "Tab+c",
    ):
        with pytest.raises(PlaywrightError, match="unknown modifier"):
            asyncio.run(desktop_keyboard.press(non_modifier))
    assert events == []


def test_windows_keyboard_press_rejects_non_modifier_prefixes_cross_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise DesktopKeyboard.press modifier validation on any OS without Win32."""
    events: list[tuple[str, object]] = []

    class FakeKey:
        ctrl = "ctrl"
        shift = "shift"
        alt = "alt"
        cmd = "cmd"
        enter = "enter"
        esc = "esc"
        tab = "tab"
        backspace = "backspace"
        delete = "delete"
        space = "space"
        left = "left"
        right = "right"
        up = "up"
        down = "down"
        home = "home"
        end = "end"
        page_up = "page_up"
        page_down = "page_down"
        insert = "insert"
        print_screen = "print_screen"
        caps_lock = "caps_lock"
        num_lock = "num_lock"
        scroll_lock = "scroll_lock"
        pause = "pause"
        menu = "menu"
        for _n in range(1, 25):
            locals()[f"f{_n}"] = f"f{_n}"

    class FakeKeyCode:
        @staticmethod
        def from_vk(vk: int) -> tuple[str, int]:
            return ("vk", vk)

    class FakeController:
        def press(self, key: object) -> None:
            events.append(("press", key))

        def release(self, key: object) -> None:
            events.append(("release", key))

    fake_keyboard = types.SimpleNamespace(
        Key=FakeKey, KeyCode=FakeKeyCode, Controller=FakeController
    )
    fake_mouse = types.SimpleNamespace(
        Button=types.SimpleNamespace(left="left"),
        Controller=FakeController,
        Listener=types.SimpleNamespace(
            WM_LBUTTONDOWN=1,
            WM_RBUTTONDOWN=2,
            WM_MBUTTONDOWN=3,
            WM_XBUTTONDOWN=4,
            WM_MOUSEWHEEL=5,
            WM_MOUSEHWHEEL=6,
        ),
    )
    fake_pynput = types.ModuleType("pynput")
    fake_pynput.keyboard = fake_keyboard  # type: ignore[attr-defined]
    fake_pynput.mouse = fake_mouse  # type: ignore[attr-defined]
    fake_windll = MagicMock()

    monkeypatch.setitem(sys.modules, "pynput", fake_pynput)
    # The window property store declares COM types at import time, even for a keyboard-only test.
    monkeypatch.setitem(
        sys.modules,
        "comtypes",
        types.SimpleNamespace(
            GUID=ctypes.c_wchar_p,
            IUnknown=ctypes.Structure,
            COMMETHOD=Mock(),
            HRESULT=ctypes.c_long,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "gateway.desktop.windows_volume",
        types.SimpleNamespace(set_muted=None, set_volume=None),
    )
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    desktop_pkg = importlib.import_module("gateway.desktop")
    previous_module = sys.modules.get("gateway.desktop.windows")
    had_attr = hasattr(desktop_pkg, "windows")
    previous_attr = getattr(desktop_pkg, "windows", None)
    sys.modules.pop("gateway.desktop.windows", None)
    try:
        win_mod = importlib.import_module("gateway.desktop.windows")

        async def no_sleep(_seconds: float) -> None:
            return None

        monkeypatch.setattr(win_mod.asyncio, "sleep", no_sleep)
        kb = win_mod.DesktopKeyboard()

        for non_modifier in ("Space+a", "a+b", "Enter+a", "Tab+c", "Space++"):
            with pytest.raises(PlaywrightError, match="unknown modifier"):
                asyncio.run(kb.press(non_modifier))
        assert events == []

        asyncio.run(kb.press("Control+a"))
        assert events == [
            ("press", "ctrl"),
            ("press", "a"),
            ("release", "a"),
            ("release", "ctrl"),
        ]
        events.clear()
        asyncio.run(kb.press("Control+Shift++"))
        assert events == [
            ("press", "ctrl"),
            ("press", "shift"),
            ("press", ("vk", win_mod.VK_OEM_PLUS)),
            ("release", ("vk", win_mod.VK_OEM_PLUS)),
            ("release", "shift"),
            ("release", "ctrl"),
        ]
    finally:
        if previous_module is None:
            sys.modules.pop("gateway.desktop.windows", None)
        else:
            sys.modules["gateway.desktop.windows"] = previous_module
        if had_attr:
            desktop_pkg.windows = previous_attr  # type: ignore[attr-defined]
        elif hasattr(desktop_pkg, "windows"):
            del desktop_pkg.windows  # type: ignore[attr-defined]
        else:
            pass


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
@pytest.mark.parametrize(
    "combo", ["Insert", "PrintScreen", "Shift+F13", "ContextMenu", "Menu"]
)
def test_windows_keyboard_press_accepts_more_playwright_key_names(
    monkeypatch: pytest.MonkeyPatch, combo: str
) -> None:
    events: list[tuple[str, object]] = []
    sleeps: list[float] = []

    class RecordingController:
        def press(self, key: object) -> None:
            events.append(("press", key))

        def release(self, key: object) -> None:
            events.append(("release", key))

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    expected = {
        "Insert": [windows_desktop.keyboard.Key.insert],
        "PrintScreen": [windows_desktop.keyboard.Key.print_screen],
        "Shift+F13": [
            windows_desktop.keyboard.Key.shift,
            windows_desktop.keyboard.Key.f13,
        ],
        "ContextMenu": [windows_desktop.keyboard.Key.menu],
        "Menu": [windows_desktop.keyboard.Key.menu],
    }[combo]
    expected_sleep = 0.12 if combo == "Insert" else windows_desktop.SETTLE_S
    monkeypatch.setattr(
        windows_desktop.keyboard, "Controller", lambda: RecordingController()
    )
    monkeypatch.setattr(windows_desktop.asyncio, "sleep", record_sleep)
    desktop_keyboard = windows_desktop.DesktopKeyboard()
    asyncio.run(desktop_keyboard.press(combo))
    assert events == [
        *[("press", key) for key in expected],
        *[("release", key) for key in reversed(expected)],
    ]
    assert sleeps == [expected_sleep]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_keyboard_press_rejects_an_unknown_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = Mock()
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", lambda: controller)
    desktop_keyboard = windows_desktop.DesktopKeyboard()
    with pytest.raises(PlaywrightError, match="unknown key"):
        asyncio.run(desktop_keyboard.press("NotAKey"))
    controller.press.assert_not_called()
    controller.release.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "failure, expect_free",
    [
        pytest.param("empty", False, id="empty-clipboard-fails"),
        pytest.param("alloc", False, id="global-alloc-fails"),
        pytest.param("lock-write", True, id="global-lock-write-fails"),
        pytest.param("set-data", True, id="set-clipboard-data-fails"),
    ],
)
def test_windows_swap_clipboard_raises_and_frees_on_win32_failure(
    monkeypatch: pytest.MonkeyPatch, failure: str, expect_free: bool
) -> None:
    user32 = Mock()
    user32.CreateWindowExW.return_value = user32.GetClipboardOwner.return_value = 789
    user32.OpenClipboard.return_value = 1
    user32.GetClipboardData.return_value = 0
    user32.EmptyClipboard.return_value = 0 if failure == "empty" else 1
    user32.SetClipboardData.return_value = 0 if failure == "set-data" else 42
    user32.EnumClipboardFormats.return_value = 0

    kernel32 = Mock()
    kernel32.GlobalFree.return_value = 0
    kernel32.GlobalAlloc.return_value = 0 if failure == "alloc" else 101
    kernel32.GlobalLock.return_value = 0 if failure == "lock-write" else 202
    kernel32.GetLastError.return_value = 0

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", Mock())

    with pytest.raises(PlaywrightError):
        asyncio.run(windows_desktop.swap_clipboard("hello", 789))

    assert user32.CloseClipboard.call_args_list == [call(), call()]
    if expect_free:
        kernel32.GlobalFree.assert_called_once_with(101)
    else:
        kernel32.GlobalFree.assert_not_called()


def next_clipboard_format(clipboard: dict[int, int], previous: int) -> int:
    """EnumClipboardFormats over formats kept in a dict, in the order they were put there."""
    format_ids = list(clipboard)
    later = format_ids[format_ids.index(previous) + 1 :] if previous else format_ids
    return later[0] if later else 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
def test_windows_type_marks_pasted_clipboard_as_unrecorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text pasted on Windows carries history and cloud exclusion markers only while pasting."""
    format_ids = {
        "ExcludeClipboardContentFromMonitorProcessing": 0xC101,
        "CanIncludeInClipboardHistory": 0xC102,
        "CanUploadToCloudClipboard": 0xC103,
    }
    previous_bytes = "copied by the user".encode("utf-16-le") + b"\x00\x00"
    allocations: dict[int, bytearray] = {1: bytearray(previous_bytes)}
    clipboard: dict[int, int] = {windows_desktop.UNICODE_TEXT: 1}
    next_handle = 2

    def global_alloc(flags: int, size: int) -> int:
        nonlocal next_handle
        handle = next_handle
        next_handle += 1
        allocations[handle] = bytearray(size)
        return handle

    def fake_memmove(destination: int, source: bytes, size: int) -> None:
        allocations[destination][:size] = source[:size]

    def fake_string_at(handle: int, size: int) -> bytes:
        return bytes(allocations[handle][:size])

    def empty_clipboard() -> int:
        clipboard.clear()
        return 1

    def set_clipboard_data(format_id: int, handle: int) -> int:
        clipboard[format_id] = handle
        return handle

    user32 = Mock()
    user32.CreateWindowExW.return_value = user32.GetClipboardOwner.return_value = 789
    user32.OpenClipboard.return_value = 1
    user32.EnumClipboardFormats.side_effect = lambda previous: next_clipboard_format(
        clipboard, previous
    )
    user32.GetClipboardData.side_effect = lambda format_id: clipboard.get(format_id, 0)
    user32.EmptyClipboard.side_effect = empty_clipboard
    user32.SetClipboardData.side_effect = set_clipboard_data
    user32.RegisterClipboardFormatW.side_effect = lambda name: format_ids.get(name, 0)

    kernel32 = Mock()
    kernel32.GlobalFree.return_value = 0
    kernel32.GlobalAlloc.side_effect = global_alloc
    kernel32.GlobalLock.side_effect = lambda handle: handle
    kernel32.GlobalUnlock.return_value = 0
    kernel32.GlobalSize.side_effect = lambda handle: len(allocations[handle])
    kernel32.GetLastError.return_value = 0

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", fake_memmove)
    monkeypatch.setattr(windows_desktop.ctypes, "string_at", fake_string_at)
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    during_paste: dict[int, bytes] = {}

    async def fake_press(combo: str) -> None:
        assert combo == "control+v"
        for format_id, handle in clipboard.items():
            during_paste[format_id] = bytes(allocations[handle])

    async def allow_focus() -> tuple[int, tuple[int, ...]]:
        return 1, (42, 1)

    desktop_keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(desktop_keyboard, "check_focus", allow_focus)
    monkeypatch.setattr(desktop_keyboard, "press", fake_press)

    asyncio.run(desktop_keyboard.type("dictated"))

    assert during_paste[windows_desktop.UNICODE_TEXT] == (
        "dictated".encode("utf-16-le") + b"\x00\x00"
    )
    for format_id in format_ids.values():
        assert during_paste.get(format_id) == b"\x00\x00\x00\x00"

    restored = {
        format_id: bytes(allocations[handle]) for format_id, handle in clipboard.items()
    }
    assert restored == {windows_desktop.UNICODE_TEXT: previous_bytes}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("lock-marker", id="global-lock-marker-fails"),
        pytest.param("set-marker", id="set-clipboard-marker-fails"),
    ],
)
def test_windows_swap_clipboard_frees_marker_handle_on_failure(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A failed write of an exclusion marker frees only the marker handle."""
    user32 = Mock()
    user32.CreateWindowExW.return_value = user32.GetClipboardOwner.return_value = 789
    user32.OpenClipboard.return_value = 1
    user32.GetClipboardData.return_value = 0
    user32.EmptyClipboard.return_value = 1
    user32.RegisterClipboardFormatW.return_value = 0xC101
    user32.SetClipboardData.side_effect = (
        [41, 0] if failure == "set-marker" else [41, 42]
    )
    user32.EnumClipboardFormats.return_value = 0

    kernel32 = Mock()
    kernel32.GlobalFree.return_value = 0
    kernel32.GlobalAlloc.side_effect = [101, 102]
    kernel32.GlobalLock.side_effect = (
        [201, 0] if failure == "lock-marker" else [201, 202]
    )
    kernel32.GetLastError.return_value = 0

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", Mock())

    with pytest.raises(PlaywrightError):
        asyncio.run(windows_desktop.swap_clipboard("hello", 789))

    kernel32.GlobalFree.assert_called_once_with(102)
    assert user32.CloseClipboard.call_args_list == [call(), call()]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_windows_type_restores_only_its_own_clipboard(
    monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """Restoring after a Windows paste must not overwrite new clipboard contents."""
    previous_bytes = "copied by the user".encode("utf-16-le") + b"\x00\x00"
    external_bytes = "copied during paste".encode("utf-16-le") + b"\x00\x00"
    allocations: dict[int, bytearray] = {1: bytearray(previous_bytes)}
    clipboard: dict[int, int] = {windows_desktop.UNICODE_TEXT: 1}
    next_handle = 2
    sequence = 10
    dirty = False

    def global_alloc(flags: int, size: int) -> int:
        nonlocal next_handle
        handle = next_handle
        next_handle += 1
        allocations[handle] = bytearray(size)
        return handle

    def fake_memmove(destination: int, source: bytes, size: int) -> None:
        allocations[destination][:size] = source[:size]

    def fake_string_at(handle: int, size: int) -> bytes:
        return bytes(allocations[handle][:size])

    def empty_clipboard() -> int:
        nonlocal sequence, dirty
        clipboard.clear()
        sequence += 1
        dirty = True
        return 1

    def set_clipboard_data(format_id: int, handle: int) -> int:
        nonlocal sequence, dirty
        clipboard[format_id] = handle
        sequence += 1
        dirty = True
        return handle

    def close_clipboard() -> int:
        nonlocal sequence, dirty
        # Mirror Windows synthesizing legacy text formats on CloseClipboard.
        if dirty:
            sequence += 3
            dirty = False
        return 1

    user32 = Mock()
    user32.CreateWindowExW.return_value = user32.GetClipboardOwner.return_value = 789
    user32.OpenClipboard.return_value = 1
    user32.EnumClipboardFormats.side_effect = lambda previous: next_clipboard_format(
        clipboard, previous
    )
    user32.GetClipboardData.side_effect = lambda format_id: clipboard.get(format_id, 0)
    user32.EmptyClipboard.side_effect = empty_clipboard
    user32.SetClipboardData.side_effect = set_clipboard_data
    user32.CloseClipboard.side_effect = close_clipboard
    user32.RegisterClipboardFormatW.side_effect = [0xC101, 0xC102, 0xC103]
    user32.GetClipboardSequenceNumber.side_effect = lambda: sequence

    kernel32 = Mock()
    kernel32.GlobalFree.return_value = 0
    kernel32.GlobalAlloc.side_effect = global_alloc
    kernel32.GlobalLock.side_effect = lambda handle: handle
    kernel32.GlobalUnlock.return_value = 0
    kernel32.GlobalSize.side_effect = lambda handle: len(allocations[handle])
    kernel32.GetLastError.return_value = 0

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", fake_memmove)
    monkeypatch.setattr(windows_desktop.ctypes, "string_at", fake_string_at)
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    async def fake_press(combo: str) -> None:
        nonlocal next_handle, sequence
        assert combo == "control+v"
        if changed:
            handle = next_handle
            next_handle += 1
            allocations[handle] = bytearray(external_bytes)
            clipboard.clear()
            clipboard[windows_desktop.UNICODE_TEXT] = handle
            sequence += 1
            user32.GetClipboardOwner.return_value = 321

    async def allow_focus() -> tuple[int, tuple[int, ...]]:
        return 1, (42, 1)

    desktop_keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(desktop_keyboard, "check_focus", allow_focus)
    monkeypatch.setattr(desktop_keyboard, "press", fake_press)

    asyncio.run(desktop_keyboard.type("dictated"))

    expected_bytes = external_bytes if changed else previous_bytes
    assert bytes(allocations[clipboard[windows_desktop.UNICODE_TEXT]]) == expected_bytes
    assert user32.EmptyClipboard.call_count == (1 if changed else 2)
    assert user32.CloseClipboard.call_count == 3


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "new_copy, owned_sequence",
    [
        pytest.param(False, 15, id="unchanged"),
        pytest.param(True, 15, id="changed-before-paste"),
        pytest.param(True, 0, id="changed-from-zero-sequence"),
    ],
)
def test_windows_type_keeps_clipboard_checked_before_paste(
    monkeypatch: pytest.MonkeyPatch, new_copy: bool, owned_sequence: int
) -> None:
    """A copy during the final Windows focus check must not be pasted or overwritten."""
    previous_bytes = "copied by the user".encode("utf-16-le") + b"\x00\x00"
    external_bytes = "copied before paste".encode("utf-16-le") + b"\x00\x00"
    allocations: dict[int, bytearray] = {1: bytearray(previous_bytes)}
    clipboard: dict[int, int] = {windows_desktop.UNICODE_TEXT: 1}
    next_handle = 2
    sequence = 5
    focus_calls = 0

    def global_alloc(flags: int, size: int) -> int:
        nonlocal next_handle
        handle = next_handle
        next_handle += 1
        allocations[handle] = bytearray(size)
        return handle

    def fake_memmove(destination: int, source: bytes, size: int) -> None:
        allocations[destination][:size] = source[:size]

    def fake_wstring_at(handle: int) -> str:
        return bytes(allocations[handle]).decode("utf-16-le").rstrip("\x00")

    def empty_clipboard() -> int:
        clipboard.clear()
        return 1

    def set_clipboard_data(format_id: int, handle: int) -> int:
        clipboard[format_id] = handle
        return handle

    user32 = Mock()
    user32.CreateWindowExW.return_value = user32.GetClipboardOwner.return_value = 789
    user32.OpenClipboard.return_value = 1
    user32.EnumClipboardFormats.side_effect = lambda previous: next_clipboard_format(
        clipboard, previous
    )
    user32.GetClipboardData.side_effect = lambda format_id: clipboard.get(format_id, 0)
    user32.EmptyClipboard.side_effect = empty_clipboard
    user32.SetClipboardData.side_effect = set_clipboard_data

    def close_clipboard() -> int:
        nonlocal sequence
        if user32.EmptyClipboard.call_count:
            sequence = owned_sequence
        return 1

    user32.CloseClipboard.side_effect = close_clipboard
    user32.RegisterClipboardFormatW.side_effect = [0xC101, 0xC102, 0xC103]
    user32.GetClipboardSequenceNumber.side_effect = lambda: sequence

    kernel32 = Mock()
    kernel32.GlobalFree.return_value = 0
    kernel32.GlobalAlloc.side_effect = global_alloc
    kernel32.GlobalLock.side_effect = lambda handle: handle
    kernel32.GlobalUnlock.return_value = 0
    kernel32.GlobalSize.side_effect = lambda handle: len(allocations[handle])
    kernel32.GetLastError.return_value = 0

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", fake_memmove)
    monkeypatch.setattr(
        windows_desktop.ctypes,
        "string_at",
        lambda handle, size: bytes(allocations[handle][:size]),
    )
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    pasted: list[tuple[str, str]] = []

    async def fake_check_focus() -> tuple[int, tuple[int, ...]]:
        nonlocal focus_calls, next_handle, sequence
        focus_calls += 1
        if new_copy and focus_calls == 2:
            handle = next_handle
            next_handle += 1
            allocations[handle] = bytearray(external_bytes)
            clipboard.clear()
            clipboard[windows_desktop.UNICODE_TEXT] = handle
            sequence += 1
            user32.GetClipboardOwner.return_value = 321
        else:
            pass
        return 1, (42, 1)

    async def fake_press(combo: str) -> None:
        pasted.append((combo, fake_wstring_at(clipboard[windows_desktop.UNICODE_TEXT])))

    desktop_keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(desktop_keyboard, "check_focus", fake_check_focus)
    monkeypatch.setattr(desktop_keyboard, "press", fake_press)

    if new_copy:
        with pytest.raises(PlaywrightError, match="Clipboard changed before paste"):
            asyncio.run(desktop_keyboard.type("dictated"))
        assert pasted == []
        assert (
            bytes(allocations[clipboard[windows_desktop.UNICODE_TEXT]])
            == external_bytes
        )
        assert user32.EmptyClipboard.call_count == 1
        assert user32.CloseClipboard.call_count == 3
    else:
        asyncio.run(desktop_keyboard.type("dictated"))
        assert pasted == [("control+v", "dictated")]
        assert (
            bytes(allocations[clipboard[windows_desktop.UNICODE_TEXT]])
            == previous_bytes
        )
        assert user32.EmptyClipboard.call_count == 2
        assert user32.CloseClipboard.call_count == 3


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("cancelled", [False, True], ids=["completed", "cancelled"])
def test_windows_type_waits_before_restoring_clipboard_on_cancel(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    """Cancelling a Windows paste keeps the pasted text on the clipboard for a grace period."""
    events: list[str] = []
    in_settle = asyncio.Event()

    async def fake_swap_clipboard(text: str, window: int) -> str:
        events.append(f"set:{text}")
        return "copied by the user"

    def fake_restore_clipboard(
        formats: str, window: int, expected_sequence: int
    ) -> None:
        events.append(f"restore:{formats}:{expected_sequence}")

    async def fake_sleep(delay: float) -> None:
        events.append(f"sleep:{delay}")
        if cancelled and delay == windows_desktop.SETTLE_S:
            in_settle.set()
            await asyncio.Event().wait()

    controller = Mock()
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.user32, "CreateWindowExW", Mock(return_value=789)
    )
    monkeypatch.setattr(windows_desktop.user32, "DestroyWindow", Mock(return_value=1))
    monkeypatch.setattr(windows_desktop.user32, "GetClipboardOwner", lambda: 789)
    monkeypatch.setattr(windows_desktop, "swap_clipboard", fake_swap_clipboard)
    monkeypatch.setattr(windows_desktop, "restore_clipboard", fake_restore_clipboard)
    monkeypatch.setattr(
        windows_desktop.user32, "GetClipboardSequenceNumber", lambda: 77
    )
    monkeypatch.setattr(windows_desktop.asyncio, "sleep", fake_sleep)

    async def allow_focus() -> tuple[int, tuple[int, ...]]:
        return 1, (42, 1)

    async def run() -> None:
        desktop_keyboard = windows_desktop.DesktopKeyboard()
        monkeypatch.setattr(desktop_keyboard, "check_focus", allow_focus)
        task = asyncio.create_task(desktop_keyboard.type("dictated"))
        if cancelled:
            await in_settle.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task

    asyncio.run(run())

    expected_events = [
        "set:dictated",
        f"sleep:{windows_desktop.SETTLE_S}",
        *([f"sleep:{windows_desktop.PASTE_GRACE_S}"] if cancelled else []),
        "restore:copied by the user:77",
    ]
    assert events == expected_events


HTML_FORMAT, RTF_FORMAT, PNG_FORMAT, SHELL_ITEMS_FORMAT, DROP_EFFECT_FORMAT = (
    0xC100,
    0xC101,
    0xC102,
    0xC103,
    0xC104,
)
DATA_OBJECT_FORMAT = 0xC105
PRIVACY_FORMATS = {
    "ExcludeClipboardContentFromMonitorProcessing": 0xC200,
    "CanIncludeInClipboardHistory": 0xC201,
    "CanUploadToCloudClipboard": 0xC202,
}
# Windows makes the other formats of a family from the first one present (Microsoft Learn, Synthesized Clipboard Formats).
SYNTHESIZED_FAMILIES = (
    ((13, 1, 7), (16, 1, 7, 13)),
    ((8, 17, 2), (2, 9, 17, 8)),
    ((14, 3), (3, 14)),
)
# Bitmap, palette and metafile picture are drawn handles; they are compared by presence only.
SYNTHESIZED_HANDLE_FORMATS = {2, 3, 9}
SYNTHESIZED = -1


@dataclass(frozen=True)
class Rendered:
    """A format the copying app renders only when asked, or fails to render when payload is None."""

    payload: bytes | None


@dataclass(frozen=True)
class Metafile:
    """An enhanced metafile handle, whose bits cannot be read when bits is None."""

    bits: bytes | None


class WindowsClipboard:
    """The Win32 clipboard in memory: formats in order, the owner of each handle, rendering on request, the sequence
    number, and the formats Windows makes from others when the clipboard closes."""

    def __init__(
        self,
        formats: list[tuple[int, bytes | Rendered | Metafile | str]],
        failures: dict[str, set[int]] | None = None,
    ) -> None:
        self.failures = failures or {}
        self.exceptions: dict[tuple[str, int], type[OSError | ctypes.ArgumentError]] = (
            {}
        )
        self.calls: list[str] = []
        self.writes: list[int] = []
        self.problems: list[str] = []
        self.memory: dict[int, bytearray] = {}
        self.metafiles: dict[int, bytes | None] = {}
        self.owners: dict[int, str] = {}
        self.locks: dict[int, int] = {}
        self.entries: list[list[int]] = []
        self.pending: dict[int, bytes | None] = {}
        self.sources: dict[int, int] = {}
        self.names = {
            **PRIVACY_FORMATS,
            "HTML Format": HTML_FORMAT,
            "Rich Text Format": RTF_FORMAT,
            "PNG": PNG_FORMAT,
            "Shell IDList Array": SHELL_ITEMS_FORMAT,
            "Preferred DropEffect": DROP_EFFECT_FORMAT,
            "DataObject": DATA_OBJECT_FORMAT,
            "FileContents": 0xC106,
            "Clipboard Viewer Ignore": 0xC107,
        }
        self.next_handle = 0x1000
        self.sequence = 100
        self.owner = 123
        self.window = None
        self.is_open = self.changed = False
        self.last_error = 0
        for format_id, content in formats:
            if isinstance(content, Rendered):
                self.entries.append([format_id, 0])
                self.pending[format_id] = content.payload
            elif isinstance(content, Metafile):
                self.entries.append(
                    [format_id, self.metafile(content.bits, "clipboard")]
                )
            elif content == "handle":
                self.entries.append([format_id, self.allocate(None, "clipboard")])
            else:
                self.entries.append([format_id, self.allocate(content, "clipboard")])
        self.synthesize()

    def allocate(self, payload: bytes | None, owner: str) -> int:
        handle = self.next_handle
        self.next_handle += 8
        self.owners[handle] = owner
        if payload is not None:
            self.memory[handle] = bytearray(payload)
        else:
            pass
        return handle

    def metafile(self, bits: bytes | None, owner: str) -> int:
        handle = self.allocate(None, owner)
        self.metafiles[handle] = bits
        return handle

    def entry(self, format_id: int) -> list[int] | None:
        return next((entry for entry in self.entries if entry[0] == format_id), None)

    def synthesize(self) -> None:
        present = [entry[0] for entry in self.entries]
        for sources, made in SYNTHESIZED_FAMILIES:
            source = next(
                (format_id for format_id in sources if format_id in present), 0
            )
            for format_id in made if source else ():
                if format_id not in present:
                    self.entries.append([format_id, SYNTHESIZED])
                    self.sources[format_id] = source
                else:
                    pass

    def render(self, entry: list[int]) -> int:
        format_id, handle = entry
        if handle == 0 and self.pending.get(format_id) is not None:
            entry[1] = self.allocate(self.pending.pop(format_id), "clipboard")
            self.sequence += 1
        elif handle == SYNTHESIZED and (
            source := self.render(self.entry(self.sources[format_id]))
        ):
            source_bytes = (
                self.memory.get(source) or self.metafiles.get(source) or b"a handle"
            )
            made = b"%d from " % format_id + bytes(source_bytes)
            if format_id == windows_desktop.ENHANCED_METAFILE:
                entry[1] = self.metafile(made, "clipboard")
            elif format_id in SYNTHESIZED_HANDLE_FORMATS:
                entry[1] = self.allocate(None, "clipboard")
            else:
                entry[1] = self.allocate(made, "clipboard")
        else:
            pass
        return max(entry[1], 0)

    def contents(self) -> tuple[list[tuple[int, bytes | None]], set[int]]:
        """What a paste reads: memory formats and metafile bits in order, and which formats are drawn handles."""
        data, handles = [], set()
        for entry in self.entries:
            handle = self.render(entry)
            if handle in self.memory:
                data.append((entry[0], bytes(self.memory[handle])))
            elif handle in self.metafiles:
                data.append((entry[0], self.metafiles[handle]))
            elif handle:
                handles.add(entry[0])
            else:
                data.append((entry[0], None))
        return data, handles

    def text(self) -> str:
        handle = self.render(self.entry(windows_desktop.UNICODE_TEXT))
        return bytes(self.memory[handle]).decode("utf-16-le").rstrip("\x00")

    def check(self) -> None:
        """Closed and unlocked, every allocation freed or given to the clipboard, and no handle misused."""
        leaked = [handle for handle, owner in self.owners.items() if owner == "ours"]
        locked = [handle for handle, count in self.locks.items() if count]
        assert (self.is_open, self.problems, leaked, locked) == (False, [], [], [])

    def call(self, name: str) -> bool:
        """Records a call and says whether it is one the test makes fail."""
        self.calls.append(name)
        call_number = self.calls.count(name)
        if exception := self.exceptions.get((name, call_number)):
            raise exception(f"injected {name} failure")
        else:
            return call_number in self.failures.get(name, ())

    def release(self, handles: list[int]) -> None:
        self.owners.update(
            {handle: "freed by the clipboard" for handle in handles if handle > 0}
        )

    def open(self, window: int | None) -> int:
        if self.call("OpenClipboard") or self.is_open:
            return 0
        else:
            self.window = window
            self.is_open = True
            return 1

    def close(self) -> int:
        if self.call("CloseClipboard"):
            return 0
        else:
            pass
        if not self.is_open or any(self.locks.values()):
            self.problems.append(f"closed while open={self.is_open} locks={self.locks}")
        elif self.changed:
            self.synthesize()
            self.sequence += 1
        else:
            pass
        self.is_open = self.changed = False
        return 1

    def empty(self) -> int:
        if self.call("EmptyClipboard") or not self.is_open:
            return 0
        else:
            assert self.window
            self.owner = self.window
            self.release([handle for _, handle in self.entries])
            self.entries.clear()
            self.pending.clear()
            self.sources.clear()
            self.changed = True
            self.sequence += 1
            return 1

    def enum_formats(self, previous: int) -> int:
        format_ids = [entry[0] for entry in self.entries]
        later = format_ids[format_ids.index(previous) + 1 :] if previous else format_ids
        if self.call("EnumClipboardFormats") or not self.is_open:
            self.last_error = 1418
            return 0
        elif later:
            return later[0]
        else:
            self.last_error = 0
            return 0

    def get_data(self, format_id: int) -> int:
        entry = self.entry(format_id)
        if self.call("GetClipboardData") or not self.is_open or entry is None:
            return 0
        else:
            return self.render(entry)

    def set_data(self, format_id: int, handle: int) -> int:
        existing = self.entry(format_id)
        is_metafile = format_id == windows_desktop.ENHANCED_METAFILE
        if self.call("SetClipboardData") or not self.is_open:
            return 0
        elif self.owners.get(handle) != "ours" or is_metafile != (
            handle in self.metafiles
        ):
            self.problems.append(
                f"SetClipboardData({format_id}) of {self.owners.get(handle)}"
            )
            return 0
        elif existing is None:
            self.entries.append([format_id, handle])
        else:
            self.release([existing[1]])
            existing[1] = handle
        self.owners[handle] = "clipboard"
        self.writes.append(format_id)
        self.changed = True
        self.sequence += 1
        return handle

    def global_alloc(self, flags: int, size: int) -> int:
        if self.call("GlobalAlloc"):
            return 0
        elif flags & 0x0042 != 0x0042:
            self.problems.append(
                "clipboard memory must be moveable and zero-initialized"
            )
            return 0
        else:
            return self.allocate(bytes(size), "ours")

    def global_lock(self, handle: int) -> int:
        if self.call("GlobalLock") or not self.memory.get(handle):
            return 0
        elif self.owners[handle].startswith("freed"):
            self.problems.append(f"GlobalLock of freed memory {handle}")
            return 0
        else:
            self.locks[handle] = self.locks.get(handle, 0) + 1
            return handle * 16

    def global_unlock(self, handle: int) -> int:
        if self.call("GlobalUnlock"):
            self.last_error = 158
            return 0
        elif self.locks.get(handle):
            self.locks[handle] -= 1
        else:
            self.problems.append(f"GlobalUnlock of unlocked memory {handle}")
        return self.locks.get(handle, 0)

    def global_size(self, handle: int) -> int:
        is_live = handle in self.memory and not self.owners[handle].startswith("freed")
        if self.call("GlobalSize") or not is_live:
            return 0
        else:
            return len(self.memory[handle])

    def global_free(self, handle: int) -> int:
        if self.call("GlobalFree"):
            return handle
        elif self.owners.get(handle) == "ours" and handle in self.memory:
            self.owners[handle] = "freed"
            self.locks.pop(handle, None)
            return 0
        else:
            self.problems.append(f"GlobalFree of {self.owners.get(handle)} memory")
            return handle

    def metafile_bits(self, handle: int, size: int, buffer: ctypes.Array | None) -> int:
        bits = self.metafiles.get(handle)
        if self.call("GetEnhMetaFileBits") or not bits:
            return 0
        elif buffer is None:
            return len(bits)
        else:
            buffer[: len(bits)] = bits
            return len(bits)

    def new_metafile(self, size: int, payload: bytes) -> int:
        if self.call("SetEnhMetaFileBits"):
            return 0
        else:
            return self.metafile(bytes(payload[:size]), "ours")

    def delete_metafile(self, handle: int) -> int:
        if self.call("DeleteEnhMetaFile"):
            return 0
        elif self.owners.get(handle) == "ours" and handle in self.metafiles:
            self.owners[handle] = "freed"
            return 1
        else:
            self.problems.append(
                f"DeleteEnhMetaFile of {self.owners.get(handle)} metafile"
            )
            return 0

    def memmove(self, address: int, payload: bytes, size: int) -> None:
        self.call("memmove")
        handle = address // 16
        if self.locks.get(handle) and self.owners.get(handle) == "ours":
            self.memory[handle][:size] = payload[:size]
        else:
            self.problems.append(
                f"write to memory {handle} that is not ours and locked"
            )

    def string_at(self, address: int, size: int) -> bytes:
        self.call("string_at")
        handle = address // 16
        if not self.locks.get(handle):
            self.problems.append(f"read of unlocked memory {handle}")
        else:
            pass
        return bytes(self.memory[handle][:size])

    def set_last_error(self, code: int) -> None:
        self.last_error = code

    def register(self, name: str) -> int:
        if self.call("RegisterClipboardFormatW"):
            raise OSError("exception: access violation reading 0x0000000000000000")
        else:
            return self.names[name]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        user32 = types.SimpleNamespace(
            CreateWindowExW=Mock(return_value=789),
            DestroyWindow=Mock(return_value=1),
            GetClipboardOwner=lambda: self.owner,
            OpenClipboard=self.open,
            CloseClipboard=self.close,
            EmptyClipboard=self.empty,
            EnumClipboardFormats=self.enum_formats,
            GetClipboardData=self.get_data,
            SetClipboardData=self.set_data,
            RegisterClipboardFormatW=self.register,
            GetClipboardSequenceNumber=lambda: self.sequence,
        )
        kernel32 = types.SimpleNamespace(
            GlobalAlloc=self.global_alloc,
            GlobalLock=self.global_lock,
            GlobalUnlock=self.global_unlock,
            GlobalSize=self.global_size,
            GlobalFree=self.global_free,
            GetLastError=lambda: self.last_error,
            SetLastError=self.set_last_error,
        )
        gdi32 = types.SimpleNamespace(
            GetEnhMetaFileBits=self.metafile_bits,
            SetEnhMetaFileBits=self.new_metafile,
            DeleteEnhMetaFile=self.delete_metafile,
        )
        monkeypatch.setattr(windows_desktop, "user32", user32)
        monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
        monkeypatch.setattr(windows_desktop, "gdi32", gdi32)
        monkeypatch.setattr(windows_desktop.ctypes, "memmove", self.memmove)
        monkeypatch.setattr(windows_desktop.ctypes, "string_at", self.string_at)
        monkeypatch.setattr(windows_desktop.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)


def utf16(text: str) -> bytes:
    return text.encode("utf-16-le") + b"\x00\x00"


COPIED = {
    "screenshot": [(PNG_FORMAT, b"\x89PNG screenshot"), (8, b"BITMAPINFO and bits")],
    "files from Explorer": [
        (SHELL_ITEMS_FORMAT, b"CIDA of two files"),
        (15, b"DROPFILES C:\\report.docx\x00C:\\notes.txt\x00\x00"),
        (DROP_EFFECT_FORMAT, b"\x05\x00\x00\x00"),
    ],
    "web page text": [(HTML_FORMAT, b"Version:0.9 <b>bold</b>"), (13, utf16("bold"))],
    "Office text": [
        (RTF_FORMAT, b"{\\rtf1 {\\b bold}}"),
        (
            14,
            Metafile(
                b"\x01\x00\x00\x00\x6c\x00\x00\x00"
                + bytes(32)
                + b" EMF\x00\x00\x01\x00"
            ),
        ),
        (13, utf16("bold")),
    ],
}


def type_on_windows(
    monkeypatch: pytest.MonkeyPatch,
    clipboard: WindowsClipboard,
    text: str,
    pasted: list[str],
    windows: tuple[int, int] = (1, 1),
) -> None:
    focused = iter(windows)

    async def allow_focus() -> tuple[int, tuple[int, ...]]:
        return next(focused), (42, 1)

    async def paste(combo: str) -> None:
        assert combo == "control+v"
        pasted.append(clipboard.text())

    desktop_keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(desktop_keyboard, "check_focus", allow_focus)
    monkeypatch.setattr(desktop_keyboard, "press", paste)
    asyncio.run(desktop_keyboard.type(text))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "copied, failures",
    [
        pytest.param(COPIED["screenshot"], {}, id="screenshot"),
        pytest.param(COPIED["files from Explorer"], {}, id="static-file-list"),
        pytest.param(COPIED["web page text"], {}, id="web-page-text"),
        pytest.param(
            COPIED["web page text"], {"GlobalUnlock": {1}}, id="transient-unlock-error"
        ),
        pytest.param(COPIED["Office text"], {}, id="office-text-with-a-metafile"),
        pytest.param([(3, "handle")], {}, id="metafile-picture"),
        pytest.param(
            [(HTML_FORMAT, Rendered(b"<i>late</i>")), (13, Rendered(utf16("late")))],
            {},
            id="rendered-on-request",
        ),
        pytest.param([(2, "handle")], {}, id="bitmap-handle"),
        pytest.param(
            COPIED["screenshot"],
            {"OpenClipboard": set(range(1, 20))},
            id="busy-for-a-while",
        ),
    ],
)
def test_windows_type_puts_back_what_the_user_copied(
    monkeypatch: pytest.MonkeyPatch,
    copied: list[tuple[int, bytes | Rendered | Metafile | str]],
    failures: dict[str, set[int]],
) -> None:
    """Typing on Windows kept only copied text: a screenshot, copied files or the HTML of a web page were gone after it."""
    expected = WindowsClipboard(copied).contents()
    clipboard = WindowsClipboard(copied, failures)
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    type_on_windows(monkeypatch, clipboard, "dictated", pasted)
    type_on_windows(monkeypatch, clipboard, "and more", pasted)

    assert pasted == ["dictated", "and more"]
    assert clipboard.contents() == expected
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "copied, failures, limit_bytes, error, reads_nothing",
    [
        pytest.param(
            [*COPIED["files from Explorer"], (DATA_OBJECT_FORMAT, b"\x34\x12\x05\x00")],
            {},
            None,
            "only the app",
            True,
            id="ole-data-object",
        ),
        pytest.param(
            [(13, utf16("copied")), (0x80, "handle")],
            {},
            None,
            "only the app",
            True,
            id="owner-display",
        ),
        pytest.param(
            [(0xC106, Rendered(b"virtual file"))],
            {},
            None,
            "only the app",
            True,
            id="virtual-file",
        ),
        pytest.param(
            [(13, utf16("synthetic secret")), (0xC107, b"ignore")],
            {},
            None,
            "only the app",
            True,
            id="third-party-privacy-marker",
        ),
        pytest.param(
            [*COPIED["files from Explorer"][:2], (DROP_EFFECT_FORMAT, b"\x02\0\0\0")],
            {},
            None,
            "file transfer",
            False,
            id="cut",
        ),
        pytest.param(
            [(0x200, b"memory of the copying app")],
            {},
            None,
            "^Cannot safely preserve the clipboard: it holds data that only the app it came from can keep\\. "
            "Nothing was typed and the clipboard was left as it was; tell the user\\.$",
            True,
            id="private-format",
        ),
        pytest.param(
            [(0x300, "handle")], {}, None, "only the app", True, id="gdi-object-format"
        ),
        pytest.param(
            [(0x82, "handle")], {}, None, "only the app", True, id="display-bitmap"
        ),
        pytest.param(
            [(9, "handle")], {}, None, "only the app", True, id="palette-alone"
        ),
        pytest.param(
            COPIED["web page text"],
            {"EnumClipboardFormats": {2}},
            None,
            "could not list",
            True,
            id="formats-cannot-be-listed",
        ),
        pytest.param(
            COPIED["web page text"],
            {"EnumClipboardFormats": {1}},
            None,
            "could not list",
            True,
            id="formats-cannot-be-listed-at-all",
        ),
        pytest.param(
            [(HTML_FORMAT, Rendered(None)), (13, utf16("x"))],
            {},
            None,
            "did not hand over",
            False,
            id="app-fails-to-render",
        ),
        pytest.param(
            [(HTML_FORMAT, b""), (13, utf16("x"))],
            {},
            None,
            "did not hand over",
            False,
            id="empty-memory",
        ),
        pytest.param(
            [(14, Metafile(None)), (13, utf16("x"))],
            {},
            None,
            "did not hand over",
            False,
            id="unreadable-metafile",
        ),
        pytest.param(
            COPIED["Office text"],
            {"GetEnhMetaFileBits": {2}},
            None,
            "did not hand over",
            False,
            id="metafile-bits-cut-short",
        ),
        pytest.param(
            COPIED["web page text"],
            {"GetClipboardData": {1}},
            None,
            "did not hand over",
            False,
            id="get-data-fails",
        ),
        pytest.param(
            COPIED["web page text"],
            {"GlobalSize": {1}},
            None,
            "did not hand over",
            False,
            id="memory-size-fails",
        ),
        pytest.param(
            COPIED["web page text"],
            {"GlobalLock": {1}},
            None,
            "did not hand over",
            False,
            id="memory-cannot-be-locked",
        ),
        pytest.param(
            COPIED["screenshot"], {}, 30, "more than 0 MiB", False, id="too-large"
        ),
        pytest.param(
            COPIED["Office text"][:2],
            {},
            50,
            "more than 0 MiB",
            False,
            id="metafile-too-large",
        ),
        pytest.param(
            COPIED["screenshot"],
            {"OpenClipboard": set(range(1, 21))},
            None,
            "the clipboard is busy",
            True,
            id="clipboard-busy",
        ),
        pytest.param(
            COPIED["screenshot"],
            {"EmptyClipboard": {1}},
            None,
            "could not clear the clipboard",
            False,
            id="clipboard-cannot-be-emptied",
        ),
    ],
)
def test_windows_type_refuses_before_changing_what_it_cannot_put_back(
    monkeypatch: pytest.MonkeyPatch,
    copied: list[tuple[int, bytes | Rendered | Metafile | str]],
    failures: dict[str, set[int]],
    limit_bytes: int | None,
    error: str,
    reads_nothing: bool,
) -> None:
    """A clipboard holding what Windows typing could not copy and put back was emptied anyway, losing it."""
    expected = WindowsClipboard(copied).contents()
    clipboard = WindowsClipboard(copied, failures)
    clipboard.install(monkeypatch)
    if limit_bytes is not None:
        # Each format is under the limit; only together are they over it.
        monkeypatch.setattr(windows_desktop, "CLIPBOARD_COPY_LIMIT_BYTES", limit_bytes)
    else:
        pass
    pasted: list[str] = []

    with pytest.raises(PlaywrightError, match=error):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert pasted == []
    assert "SetClipboardData" not in clipboard.calls
    assert clipboard.calls.count("EmptyClipboard") == len(
        failures.get("EmptyClipboard", ())
    )
    # Refused from the list of formats alone, so the copying app is not asked to render anything.
    assert reads_nothing == ("GetClipboardData" not in clipboard.calls)
    assert clipboard.contents() == expected
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("marker", PRIVACY_FORMATS)
def test_windows_type_requires_privacy_formats(
    monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    """A failed registration let pasted text reach the clipboard without its marker."""
    clipboard = WindowsClipboard([(13, utf16("synthetic secret"))])
    clipboard.names[marker] = 0
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(PlaywrightError, match="register a clipboard privacy marker"):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert not pasted and "EmptyClipboard" not in clipboard.calls
    assert clipboard.text() == "synthetic secret"
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("failed_marker", [None, 1, 2, 3])
def test_windows_type_protects_both_copies(
    monkeypatch: pytest.MonkeyPatch, failed_marker: int | None
) -> None:
    """Even a failed temporary write must restore original marker values before any content."""
    markers = [(0xC202, bytes(4)), (0xC200, b"exclude"), (0xC201, b"\x01\0\0\0")]
    copied = [(13, utf16("synthetic secret")), *markers]
    failures = {"SetClipboardData": {failed_marker}} if failed_marker else {}
    clipboard = WindowsClipboard(copied, failures)
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    if failed_marker:
        with pytest.raises(PlaywrightError, match="could not write"):
            type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        assert not pasted
        assert 13 not in clipboard.writes[: failed_marker - 1]
    else:
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        assert pasted == ["dictated"]
        assert clipboard.writes[:4] == [*PRIVACY_FORMATS.values(), 13]
    assert clipboard.contents() == WindowsClipboard([*markers, copied[0]]).contents()
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize("failed_marker", [1, 2, 3])
def test_windows_type_withholds_content_if_marker_fails(
    monkeypatch: pytest.MonkeyPatch, rollback: bool, failed_marker: int
) -> None:
    """Windows could reject a marker while still accepting the secret it protected."""
    copied = [(13, utf16("synthetic secret")), (HTML_FORMAT, b"synthetic secret")]
    copied.extend((marker, bytes(4)) for marker in PRIVACY_FORMATS.values())
    rejected = {4} if rollback else set()
    rejected.add(4 + failed_marker)
    clipboard = WindowsClipboard(copied, {"SetClipboardData": rejected})
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(PlaywrightError, match="original content was withheld"):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert pasted == ([] if rollback else ["dictated"])
    assert set(clipboard.writes[4 if not rollback else 3 :]) <= set(
        PRIVACY_FORMATS.values()
    )
    assert all(entry[0] in PRIVACY_FORMATS.values() for entry in clipboard.entries)
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "boundary",
    ["GetClipboardData", "GetEnhMetaFileBits", "GlobalSize", "GlobalLock", "string_at"],
)
def test_windows_type_rejects_unreadable_snapshot(
    monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    clipboard = WindowsClipboard(COPIED["Office text"])
    clipboard.exceptions[boundary, 1] = OSError
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(PlaywrightError):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert not pasted and "EmptyClipboard" not in clipboard.calls
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "boundary, occurrence, lost",
    [
        ("GlobalAlloc", 5, RTF_FORMAT),
        ("GlobalLock", 10, RTF_FORMAT),
        ("GlobalUnlock", 10, RTF_FORMAT),
        ("memmove", 5, RTF_FORMAT),
        ("SetClipboardData", 5, RTF_FORMAT),
        ("SetEnhMetaFileBits", 1, 14),
        ("SetClipboardData", 6, 14),
    ],
)
def test_windows_type_continues_restore_after_native_exception(
    monkeypatch: pytest.MonkeyPatch, boundary: str, occurrence: int, lost: int
) -> None:
    """A ctypes failure leaked an untransferred handle and skipped the remaining formats."""
    clipboard = WindowsClipboard(COPIED["Office text"])
    clipboard.exceptions[boundary, occurrence] = (
        ctypes.ArgumentError if boundary == "memmove" else OSError
    )
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(PlaywrightError, match="not everything"):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert pasted == ["dictated"]
    kept = [entry for entry in COPIED["Office text"] if entry[0] != lost]
    assert clipboard.contents() == WindowsClipboard(kept).contents()
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("difference", [-1, 0, 1])
def test_windows_type_limits_total_bytes_including_metafiles(
    monkeypatch: pytest.MonkeyPatch, difference: int
) -> None:
    """Exercise the real size threshold without allocating a 256 MiB test fixture."""
    copied = [(PNG_FORMAT, b"image"), (14, Metafile(b"emf"))]
    clipboard = WindowsClipboard(copied)
    clipboard.install(monkeypatch)
    monkeypatch.setattr(
        windows_desktop.kernel32,
        "GlobalSize",
        lambda handle: 256 * 1024 * 1024 - len(b"emf") + difference,
    )
    pasted: list[str] = []
    if difference > 0:
        with pytest.raises(PlaywrightError, match="more than"):
            type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        assert not pasted and "EmptyClipboard" not in clipboard.calls
    else:
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        type_on_windows(monkeypatch, clipboard, "again", pasted)
        assert pasted == ["dictated", "again"]
    assert clipboard.contents() == WindowsClipboard(copied).contents()
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "cleanup, rejected", [("GlobalFree", 5), ("DeleteEnhMetaFile", 6)]
)
@pytest.mark.parametrize("raises", [False, True])
def test_windows_type_handles_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, cleanup: str, rejected: int, raises: bool
) -> None:
    """A cleanup failure must not free a handle twice or abandon subsequent formats."""
    clipboard = WindowsClipboard(
        COPIED["Office text"], {"SetClipboardData": {rejected}}
    )
    clipboard.install(monkeypatch)
    pasted: list[str] = []
    if raises:
        api = windows_desktop.kernel32 if rejected == 5 else windows_desktop.gdi32
        release = getattr(api, cleanup)

        def uncertain_release(handle: int) -> None:
            release(handle)
            raise OSError("release outcome unknown")

        monkeypatch.setattr(api, cleanup, uncertain_release)
    else:
        clipboard.failures[cleanup] = {1}

    with pytest.raises(
        PlaywrightError,
        match="release clipboard memory" if raises else "not everything",
    ):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert clipboard.text() == "bold"
    assert clipboard.calls.count(cleanup) == (1 if raises else 2)
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "failures, error, lost",
    [
        pytest.param(
            {"GlobalAlloc": {4}}, "could not allocate", set(), id="text-memory"
        ),
        pytest.param({"GlobalLock": {9}}, "could not lock", set(), id="text-lock"),
        pytest.param({"SetClipboardData": {4}}, "could not write", set(), id="text"),
        pytest.param(
            {"SetClipboardData": {2}}, "could not write", set(), id="history-marker"
        ),
        pytest.param(
            {"SetClipboardData": {4, 5}},
            "Nothing was typed, and not everything",
            {HTML_FORMAT},
            id="text-and-the-copy-back",
        ),
        pytest.param(
            {"GlobalAlloc": {4}, "EmptyClipboard": {2}},
            "Nothing was typed, and what was copied could not be put back",
            {HTML_FORMAT, 1, 7, 13, 16},
            id="text-and-emptying-for-the-copy-back",
        ),
        pytest.param(
            {"RegisterClipboardFormatW": {2}},
            "Windows clipboard operation failed",
            set(),
            id="os-error",
        ),
    ],
)
def test_windows_type_puts_the_copy_back_when_the_text_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch,
    failures: dict[str, set[int]],
    error: str,
    lost: set[int],
) -> None:
    """A failed write of the text left the clipboard empty, or holding the text, instead of what the user copied."""
    expected_data, expected_handles = WindowsClipboard(
        COPIED["web page text"]
    ).contents()
    # The five formats of the copy are each locked once while they are read, then three markers precede the text.
    assert len(expected_data) == 5
    clipboard = WindowsClipboard(COPIED["web page text"], failures)
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises((PlaywrightError, OSError), match=error):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert pasted == []
    # Written back in the same session: no other app could see the clipboard in between.
    assert clipboard.calls.count("OpenClipboard") == (
        1 if "RegisterClipboardFormatW" in failures else 2
    )
    assert clipboard.calls.count("CloseClipboard") == clipboard.calls.count(
        "OpenClipboard"
    )
    if "EmptyClipboard" in failures:
        # Only the three markers were published when neither text nor rollback succeeded.
        expected_data = [
            (format_id, bytes(4)) for format_id in PRIVACY_FORMATS.values()
        ]
    else:
        pass
    assert clipboard.contents() == (
        [kept for kept in expected_data if kept[0] not in lost],
        expected_handles,
    )
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "copied, failures, lost",
    [
        pytest.param(
            COPIED["files from Explorer"],
            {"SetClipboardData": {5}},
            {SHELL_ITEMS_FORMAT},
            id="first-format",
        ),
        pytest.param(
            COPIED["files from Explorer"],
            {"SetClipboardData": {6}},
            {15},
            id="middle-format",
        ),
        pytest.param(
            COPIED["files from Explorer"],
            {"SetClipboardData": {7}},
            {DROP_EFFECT_FORMAT},
            id="last-format",
        ),
        pytest.param(
            COPIED["files from Explorer"],
            {"GlobalAlloc": {6}},
            {15},
            id="memory-for-one-format",
        ),
        pytest.param(
            COPIED["Office text"], {"SetClipboardData": {6}}, {14, 3}, id="metafile"
        ),
        pytest.param(
            COPIED["Office text"],
            {"SetEnhMetaFileBits": {1}},
            {14, 3},
            id="metafile-bits",
        ),
    ],
)
def test_windows_type_puts_back_what_windows_takes_and_says_what_it_could_not(
    monkeypatch: pytest.MonkeyPatch,
    copied: list[tuple[int, bytes | Rendered | Metafile | str]],
    failures: dict[str, set[int]],
    lost: set[int],
) -> None:
    """One format that Windows would not take back must not cost the others, and the failure must be reported."""
    expected_data, expected_handles = WindowsClipboard(copied).contents()
    # The text and its three history markers come first, so the restore starts at the fifth write.
    clipboard = WindowsClipboard(copied, failures)
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(
        PlaywrightError,
        match="^Paste shortcut sent. Check the field and do not retry automatically. Clipboard restore failed: not everything that was copied",
    ):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)

    assert pasted == ["dictated"]
    assert clipboard.contents() == (
        [kept for kept in expected_data if kept[0] not in lost],
        expected_handles - lost,
    )
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "failures, windows, error",
    [
        pytest.param(
            {"EmptyClipboard": {2}},
            (1, 1),
            "^Paste shortcut sent. Check the field and do not retry automatically. Clipboard restore failed: what was copied could not be put back: the clipboard could not be emptied$",
            id="cannot-empty",
        ),
        pytest.param(
            {"OpenClipboard": set(range(3, 23))},
            (1, 1),
            "^Paste shortcut sent. Check the field and do not retry automatically. Clipboard restore failed: the clipboard is busy$",
            id="busy",
        ),
        pytest.param(
            {"OpenClipboard": set(range(3, 23))},
            (1, 2),
            "^Nothing was typed. Clipboard restore failed: the clipboard is busy$",
            id="busy-after-focus-moved",
        ),
    ],
)
def test_windows_type_says_when_the_copy_could_not_be_put_back(
    monkeypatch: pytest.MonkeyPatch,
    failures: dict[str, set[int]],
    windows: tuple[int, int],
    error: str,
) -> None:
    """A restore that could not get at the clipboard left the typed text there and did not say the copy was gone."""
    clipboard = WindowsClipboard(COPIED["files from Explorer"], failures)
    clipboard.install(monkeypatch)
    pasted: list[str] = []

    with pytest.raises(PlaywrightError, match=error):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted, windows)

    assert pasted == ([] if windows[0] != windows[1] else ["dictated"])
    # The text and its three history markers; a restore that fails writes nothing.
    assert clipboard.calls.count("SetClipboardData") == 4
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
def test_windows_type_puts_back_a_screenshot_when_stopped_while_pasting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop during the paste must still give back the copied screenshot once the grace period is over."""
    expected = WindowsClipboard(COPIED["screenshot"]).contents()
    clipboard = WindowsClipboard(COPIED["screenshot"])
    clipboard.install(monkeypatch)
    waits: list[float] = []

    async def record_wait(delay: float) -> None:
        waits.append(delay)

    monkeypatch.setattr(windows_desktop.asyncio, "sleep", record_wait)

    async def run() -> None:
        pasting = asyncio.Event()

        async def allow_focus() -> tuple[int, tuple[int, ...]]:
            return 1, (42, 1)

        async def paste_and_settle(combo: str) -> None:
            pasting.set()
            await asyncio.Event().wait()

        desktop_keyboard = windows_desktop.DesktopKeyboard()
        monkeypatch.setattr(desktop_keyboard, "check_focus", allow_focus)
        monkeypatch.setattr(desktop_keyboard, "press", paste_and_settle)
        task = asyncio.create_task(desktop_keyboard.type("dictated"))
        await pasting.wait()
        assert clipboard.text() == "dictated"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())

    assert waits == [windows_desktop.PASTE_GRACE_S]
    assert clipboard.contents() == expected
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("phase", ["prepare", "swap", "paste", "delayed"])
def test_windows_clipboard_copy_at_ownership_boundaries(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """A new copy between closing the clipboard and sampling its sequence was overwritten."""
    clipboard = WindowsClipboard([(13, utf16("before"))])
    clipboard.install(monkeypatch)
    api = windows_desktop.user32
    keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(keyboard, "check_focus", AsyncMock(return_value=(1, (2,))))

    def copy() -> None:
        assert not clipboard.is_open
        clipboard.owner = 456
        clipboard.sequence += int(phase != "delayed")
        clipboard.release([handle for _, handle in clipboard.entries])
        clipboard.entries = [[13, clipboard.allocate(utf16("new copy"), "clipboard")]]

    def close() -> int:
        result = clipboard.close()
        if phase == "prepare" and not clipboard.calls.count("EmptyClipboard"):
            copy()
        elif phase == "swap" and clipboard.calls.count("EmptyClipboard") == 1:
            copy()
        else:
            pass
        return result

    async def press(combo: str) -> None:
        assert combo == "control+v" and clipboard.text() == "dictated"
        copy()

    monkeypatch.setattr(api, "CloseClipboard", close)
    monkeypatch.setattr(keyboard, "press", press)
    if phase in {"prepare", "swap"}:
        with pytest.raises(PlaywrightError, match="Clipboard changed before paste"):
            asyncio.run(keyboard.type("dictated"))
    else:
        asyncio.run(keyboard.type("dictated"))
    assert clipboard.text() == "new copy"
    assert clipboard.calls.count("EmptyClipboard") == int(phase != "prepare")
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("phase", ["prepare", "swap", "restore", "synthesis"])
def test_windows_clipboard_never_restores_without_a_reliable_sequence(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    clipboard = WindowsClipboard([(13, utf16("original"))])
    clipboard.install(monkeypatch)

    def sequence() -> int:
        closes = clipboard.calls.count("CloseClipboard")
        if phase == "prepare" or (phase == "swap" and closes == 2):
            return 0
        elif clipboard.is_open and closes == 2:
            return clipboard.sequence + 1 if phase == "synthesis" else 0
        else:
            return clipboard.sequence

    monkeypatch.setattr(windows_desktop.user32, "GetClipboardSequenceNumber", sequence)
    pasted = []
    with pytest.raises(PlaywrightError, match="did not identify|was not restored"):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)
    assert pasted == (["dictated"] if phase in {"restore", "synthesis"} else [])
    assert clipboard.calls.count("EmptyClipboard") == int(phase != "prepare")
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "action", ["cancel", "shutdown", "focus", "failure", "complete"]
)
def test_windows_clipboard_stop_during_delayed_rendering(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """A stalled renderer must not delay Stop or allow a late write after cancellation."""
    clipboard = WindowsClipboard(
        [(HTML_FORMAT, Rendered(b"delayed")), (13, utf16("old"))]
    )
    clipboard.install(monkeypatch)
    keyboard = windows_desktop.DesktopKeyboard()
    release = threading.Event()
    entered = asyncio.Event()
    focus = 1

    async def check_focus() -> tuple[int, tuple[int, ...]]:
        return focus, (1,)

    monkeypatch.setattr(keyboard, "check_focus", check_focus)
    paste = AsyncMock()
    monkeypatch.setattr(keyboard, "press", paste)

    async def run() -> None:
        nonlocal focus
        loop = asyncio.get_running_loop()
        main_thread = threading.get_ident()

        def render(format_id: int) -> int:
            assert threading.get_ident() != main_thread
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=15), "renderer was never released"
            return 0 if action == "failure" else clipboard.get_data(format_id)

        monkeypatch.setattr(windows_desktop.user32, "GetClipboardData", render)
        task = asyncio.create_task(keyboard.type("dictated"))
        try:
            signal = asyncio.create_task(entered.wait())
            await asyncio.wait([signal, task], return_when=asyncio.FIRST_COMPLETED)
            assert entered.is_set() and not task.done()
            assert "EmptyClipboard" not in clipboard.calls
            with pytest.raises(PlaywrightError, match="in progress"):
                await keyboard.type("overlapping")
            if action == "shutdown":
                # asyncio.run cancels pending tasks before joining the executor.
                monkeypatch.setattr(
                    windows_desktop.user32,
                    "DestroyWindow",
                    lambda window: release.set() or 1,
                )
                return
            elif action == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                with pytest.raises(PlaywrightError, match="busy"):
                    await keyboard.type("replacement")
            elif action == "focus":
                focus = 2
            else:
                pass
        finally:
            if action != "shutdown" or sys.exception() is not None:
                release.set()
            else:
                pass
        if action == "complete":
            await task
        elif action in {"failure", "focus"}:
            with pytest.raises(PlaywrightError, match="hand over|focus changed"):
                await task
        else:
            pass

    asyncio.run(run())
    if action == "complete":
        paste.assert_awaited_once_with("control+v")
    else:
        paste.assert_not_called()
    if action in {"cancel", "shutdown", "failure"}:
        assert "EmptyClipboard" not in clipboard.calls
    else:
        pass
    assert clipboard.text() == "old"
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize(
    "boundary, session",
    [
        (api, index)
        for api in ("OpenClipboard", "EmptyClipboard", "CloseClipboard")
        for index in range(1, 3 if api == "EmptyClipboard" else 4)
    ],
)
def test_windows_clipboard_api_exceptions(
    monkeypatch: pytest.MonkeyPatch, boundary: str, session: int
) -> None:
    clipboard = WindowsClipboard([(13, utf16("before"))])
    clipboard.install(monkeypatch)
    clipboard.exceptions[boundary, session] = ctypes.ArgumentError
    pasted = []
    if boundary == "CloseClipboard":
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        assert pasted == ["dictated"]
        assert clipboard.text() == "before"
    else:
        restoring = session == (2 if boundary == "EmptyClipboard" else 3)
        with pytest.raises(
            PlaywrightError,
            match="Paste shortcut sent" if restoring else "operation failed",
        ):
            type_on_windows(monkeypatch, clipboard, "dictated", pasted)
        assert pasted == (["dictated"] if restoring else [])
        assert clipboard.text() == ("dictated" if restoring else "before")
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("session", [1, 2, 3])
def test_windows_clipboard_persistent_close_failure(
    monkeypatch: pytest.MonkeyPatch, session: int
) -> None:
    clipboard = WindowsClipboard(
        [(13, utf16("before"))], {"CloseClipboard": {session, session + 1}}
    )
    clipboard.install(monkeypatch)
    pasted = []
    with pytest.raises(PlaywrightError, match="could not close the clipboard"):
        type_on_windows(monkeypatch, clipboard, "dictated", pasted)
    assert pasted == (["dictated"] if session == 3 else [])
    assert clipboard.is_open
    assert clipboard.text() == ("dictated" if session == 2 else "before")
    # Release the deliberately stuck fake so its other resource checks still run.
    assert clipboard.close()
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
@pytest.mark.parametrize("stage", ["control", "v", "release", "settle", "cancel"])
def test_windows_clipboard_uncertain_paste_is_never_reported_as_inserted(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    clipboard = WindowsClipboard([(13, utf16("before"))], {"EmptyClipboard": {2}})
    clipboard.install(monkeypatch)
    keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(keyboard, "check_focus", AsyncMock(return_value=(1, (2,))))
    if stage == "release":
        keyboard.controller.release.side_effect = OSError
    elif stage in {"control", "v"}:
        keyboard.controller.press.side_effect = (
            [OSError] if stage == "control" else [None, OSError]
        )
    else:
        pass

    async def settle(delay: float) -> None:
        if delay == windows_desktop.SETTLE_S:
            if stage == "cancel":
                raise asyncio.CancelledError
            else:
                raise OSError
        else:
            pass

    monkeypatch.setattr(windows_desktop.asyncio, "sleep", settle)
    if stage == "cancel":
        with pytest.raises(asyncio.CancelledError) as caught:
            asyncio.run(keyboard.type("dictated"))
        assert "Clipboard restore failed" in caught.value.__notes__[-1]
    else:
        expected = {
            "control": "Nothing was typed",
            "v": "may have been sent.*do not retry",
            "release": "Paste shortcut sent.*do not retry",
            "settle": "Paste shortcut sent.*do not retry",
        }
        with pytest.raises(PlaywrightError, match=expected[stage] + ".*restore failed"):
            asyncio.run(keyboard.type("dictated"))
    assert keyboard.controller.press.call_count == (1 if stage == "control" else 2)
    clipboard.check()

    if stage == "release":
        assert keyboard.controller.release.call_count == 2
    else:
        pass


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
def test_windows_clipboard_changes_after_control_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last check before the shortcut missed a copy while Control was being pressed."""
    clipboard = WindowsClipboard([(13, utf16("old"))])
    clipboard.install(monkeypatch)
    keyboard = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(keyboard, "check_focus", AsyncMock(return_value=(1, (2,))))

    def replace_copy(key: object) -> None:
        clipboard.sequence += 1
        clipboard.owner = 456
        clipboard.release([handle for _, handle in clipboard.entries])
        clipboard.entries = [[13, clipboard.allocate(utf16("new"), "clipboard")]]

    keyboard.controller.press.side_effect = replace_copy
    with pytest.raises(PlaywrightError, match="Clipboard changed before paste"):
        asyncio.run(keyboard.type("dictated"))
    keyboard.controller.press.assert_called_once_with(windows_desktop.keyboard.Key.ctrl)
    keyboard.controller.release.assert_called_once_with(
        windows_desktop.keyboard.Key.ctrl
    )
    assert clipboard.text() == "new"
    clipboard.check()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        pytest.param(0, 1, (0, -1), id="minimum-down"),
        pytest.param(0, -1, (0, 1), id="minimum-up"),
        pytest.param(0, 99, (0, -1), id="below-one-step"),
        pytest.param(0, 100, (0, -1), id="one-step"),
        pytest.param(0, 199, (0, -1), id="below-two-steps"),
        pytest.param(0, 200, (0, -2), id="two-steps"),
        pytest.param(0, 50, (0, -1), id="small-down"),
        pytest.param(0, -50, (0, 1), id="small-up"),
        pytest.param(0, 300, (0, -3), id="large-down"),
        pytest.param(50, 0, (1, 0), id="small-right"),
        pytest.param(-250, 0, (-2, 0), id="large-left"),
        pytest.param(120, -40, (1, 1), id="diagonal"),
        pytest.param(0, 0, None, id="zero"),
    ],
)
def test_windows_wheel_preserves_small_and_horizontal_scrolls(
    monkeypatch: pytest.MonkeyPatch,
    dx: float,
    dy: float,
    expected: tuple[int, int] | None,
) -> None:
    """Small deltas used to vanish, and horizontal input was ignored."""
    controller = Mock()
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1280, 720))
    )
    monkeypatch.setattr(windows_desktop, "SETTLE_S", 0)
    desktop_mouse = windows_desktop.DesktopMouse()

    asyncio.run(desktop_mouse.wheel(dx, dy))
    if expected is None:
        controller.scroll.assert_not_called()
    else:
        controller.scroll.assert_called_once_with(*expected)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_controls_report_cached_toggle_and_selection_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing a Windows selection used to leave the control list unchanged."""
    toggle = uia.UIA.UIA_ToggleToggleStatePropertyId
    selected = uia.UIA.UIA_SelectionItemIsSelectedPropertyId
    automation = Mock()
    cached_properties: set[int] = set()
    automation.CreateCacheRequest.return_value.AddProperty.side_effect = (
        cached_properties.add
    )
    monkeypatch.setattr(
        uia.comtypes.client, "CreateObject", Mock(return_value=automation)
    )
    monkeypatch.setattr(uia, "STATE", {})

    def control(control_type: int, name: str, values: dict[int, int | bool]) -> Mock:
        element = Mock(
            CachedControlType=control_type,
            CachedName=name,
            CachedBoundingRectangle=Mock(left=2, top=2, right=20, bottom=20),
        )

        def cached(property_id: int, ignore_default: bool) -> int | bool | Mock:
            assert property_id in cached_properties
            return values.get(property_id, Mock() if ignore_default else 0)

        element.GetCachedPropertyValueEx.side_effect = cached
        return element

    checkbox = uia.UIA.UIA_CheckBoxControlTypeId
    radio = uia.UIA.UIA_RadioButtonControlTypeId
    list_item = uia.UIA.UIA_ListItemControlTypeId
    controls = [
        control(checkbox, "Sync", {toggle: uia.UIA.ToggleState_On}),
        control(checkbox, "Alerts", {toggle: uia.UIA.ToggleState_Off}),
        control(checkbox, "All", {toggle: uia.UIA.ToggleState_Indeterminate}),
        control(radio, "Day", {selected: False}),
        control(radio, "Night", {selected: True}),
        control(list_item, "Work", {selected: True}),
        control(list_item, "Home", {selected: False}),
        control(
            list_item, "Archive", {toggle: uia.UIA.ToggleState_Off, selected: True}
        ),
        control(uia.UIA.UIA_ButtonControlTypeId, "Apply", {}),
    ]
    root = automation.ElementFromHandle.return_value
    found = root.FindAllBuildCache.return_value
    found.Length = len(controls)
    found.GetElement.side_effect = controls.__getitem__
    assert [entry["name"] + entry.get("state", "") for entry in uia.read(99)] == [
        "Sync [checked]",
        "Alerts [unchecked]",
        "All [mixed]",
        "Day [unchecked]",
        "Night [checked]",
        "Work [selected]",
        "Home",
        "Archive [unchecked] [selected]",
        "Apply",
    ]
    root.FindAllBuildCache.assert_called_once()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_focused_target_reads_cached_editability_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Focused UIA reads batch properties into one cache request and retry once on transient COM errors."""
    automation = Mock()
    cached_properties: set[int] = set()
    automation.CreateCacheRequest.return_value.AddProperty.side_effect = (
        cached_properties.add
    )
    monkeypatch.setattr(
        uia.comtypes.client, "CreateObject", Mock(return_value=automation)
    )
    monkeypatch.setattr(uia, "STATE", {})

    values: dict[int, bool] = {
        uia.UIA.UIA_IsEnabledPropertyId: True,
        uia.UIA.UIA_IsPasswordPropertyId: False,
        uia.UIA.UIA_IsValuePatternAvailablePropertyId: True,
        uia.UIA.UIA_ValueIsReadOnlyPropertyId: True,
    }
    element = Mock(CachedControlType=uia.UIA.UIA_EditControlTypeId)
    element.GetRuntimeId.return_value = [42, 7]

    def cached(property_id: int, ignore_default: bool) -> bool | Mock:
        assert property_id in cached_properties
        return values.get(property_id, Mock() if ignore_default else False)

    element.GetCachedPropertyValueEx.side_effect = cached
    automation.GetFocusedElementBuildCache.side_effect = [
        OSError("transient COM timeout"),
        element,
    ]

    target = uia.focused_target()
    assert target == {
        "control_type": uia.UIA.UIA_EditControlTypeId,
        "enabled": True,
        "password": False,
        "has_value": True,
        "read_only": True,
        "has_text_edit": False,
        "runtime_id": (42, 7),
    }
    assert not uia.accepts_text(target)
    assert automation.GetFocusedElementBuildCache.call_count == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
@pytest.mark.parametrize(
    "target, expected_error",
    [
        pytest.param(None, "No focused text target", id="no-focus"),
        pytest.param(
            {
                "control_type": "Edit",
                "enabled": True,
                "password": True,
                "has_value": True,
                "read_only": False,
                "has_text_edit": False,
                "runtime_id": (42, 1),
            },
            "Secure input",
            id="password-field",
        ),
        pytest.param(
            {
                "control_type": "Button",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 2),
            },
            "focus",
            id="button",
        ),
        pytest.param(
            {
                "control_type": "CheckBox",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": False,
                "has_text_edit": False,
                "runtime_id": (42, 3),
            },
            "focus",
            id="checkbox-with-value-pattern",
        ),
        pytest.param(
            {
                "control_type": "ListItem",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 4),
            },
            "focus",
            id="select-list-item",
        ),
        pytest.param(
            {
                "control_type": "List",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 5),
            },
            "focus",
            id="list",
        ),
        pytest.param(
            {
                "control_type": "Tree",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 6),
            },
            "focus",
            id="tree",
        ),
        pytest.param(
            {
                "control_type": "Edit",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": True,
                "has_text_edit": True,
                "runtime_id": (42, 7),
            },
            "focus",
            id="readonly-edit-with-text-edit",
        ),
        pytest.param(
            {
                "control_type": "Edit",
                "enabled": False,
                "password": False,
                "has_value": True,
                "read_only": False,
                "has_text_edit": False,
                "runtime_id": (42, 8),
            },
            "focus",
            id="disabled-edit",
        ),
        pytest.param(
            {
                "control_type": "ComboBox",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": True,
                "has_text_edit": False,
                "runtime_id": (42, 9),
            },
            "focus",
            id="readonly-combobox",
        ),
        pytest.param(
            {
                "control_type": "Document",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": True,
                "has_text_edit": True,
                "runtime_id": (42, 10),
            },
            "focus",
            id="readonly-web-document",
        ),
        pytest.param(
            {
                "control_type": "Edit",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": False,
                "has_text_edit": False,
                "runtime_id": (42, 11),
            },
            None,
            id="editable-edit",
        ),
        pytest.param(
            {
                "control_type": "Document",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": True,
                "runtime_id": (42, 12),
            },
            None,
            id="editable-document",
        ),
        pytest.param(
            {
                "control_type": "ComboBox",
                "enabled": True,
                "password": False,
                "has_value": True,
                "read_only": False,
                "has_text_edit": True,
                "runtime_id": (42, 13),
            },
            None,
            id="editable-combobox",
        ),
        pytest.param(
            {
                "control_type": "Pane",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 14),
            },
            None,
            id="custom-pane",
        ),
        pytest.param(
            {
                "control_type": "DataItem",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 15),
            },
            None,
            id="spreadsheet-cell",
        ),
        pytest.param(
            {
                "control_type": "Image",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 16),
            },
            None,
            id="html-canvas",
        ),
        pytest.param(
            {
                "control_type": "Text",
                "enabled": True,
                "password": False,
                "has_value": False,
                "read_only": None,
                "has_text_edit": False,
                "runtime_id": (42, 17),
            },
            None,
            id="calculator-display",
        ),
    ],
)
def test_windows_type_checks_focused_control(
    monkeypatch: pytest.MonkeyPatch,
    target: dict | None,
    expected_error: str | None,
) -> None:
    """Windows typing refuses non-editable or password controls before touching the clipboard."""
    resolved = None
    if target is not None:
        resolved = {
            **target,
            "control_type": getattr(
                uia.UIA, f"UIA_{target['control_type']}ControlTypeId"
            ),
        }
    fake_uia = Mock(
        THREAD=None,
        focused_target=Mock(return_value=resolved),
        accepts_text=uia.accepts_text,
    )
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    swap = AsyncMock(return_value="previous")
    restore = Mock()
    press = Mock()

    async def fake_press(combo: str) -> None:
        press(combo)

    monkeypatch.setattr(
        windows_desktop.user32, "CreateWindowExW", Mock(return_value=789)
    )
    monkeypatch.setattr(windows_desktop.user32, "DestroyWindow", Mock(return_value=1))
    monkeypatch.setattr(windows_desktop.user32, "GetClipboardOwner", lambda: 789)
    monkeypatch.setattr(windows_desktop, "swap_clipboard", swap)
    monkeypatch.setattr(windows_desktop, "restore_clipboard", restore)
    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    monkeypatch.setattr(
        windows_desktop.user32, "GetClipboardSequenceNumber", lambda: 77
    )
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    kb = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(kb, "press", fake_press)

    if expected_error is None:
        asyncio.run(kb.type("probe"))
        swap.assert_called_once_with("probe", 789)
        restore.assert_called_once_with("previous", 789, 77)
        press.assert_called_once_with("control+v")
    else:
        with pytest.raises(PlaywrightError, match=expected_error):
            asyncio.run(kb.type("probe"))
        swap.assert_not_called()
        restore.assert_not_called()
        press.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
@pytest.mark.parametrize(
    "windows_seq, runtime_ids",
    [
        pytest.param([100, 200], [(42, 1), (42, 1)], id="foreground-window-changed"),
        pytest.param([100, 100], [(42, 1), (42, 2)], id="focused-control-changed"),
    ],
)
def test_windows_type_aborts_when_focus_changes_before_paste(
    monkeypatch: pytest.MonkeyPatch,
    windows_seq: list[int],
    runtime_ids: list[tuple[int, int]],
) -> None:
    """If focus moves while preparing the clipboard, paste is skipped and the clipboard is restored."""
    targets = [
        {
            "control_type": uia.UIA.UIA_EditControlTypeId,
            "enabled": True,
            "password": False,
            "has_value": True,
            "read_only": False,
            "has_text_edit": False,
            "runtime_id": rid,
        }
        for rid in runtime_ids
    ]
    fake_uia = Mock(
        THREAD=None,
        focused_target=Mock(side_effect=targets),
        accepts_text=uia.accepts_text,
    )
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    swap = AsyncMock(return_value="original")
    restore = Mock()
    press = Mock()

    async def fake_press(combo: str) -> None:
        press(combo)

    windows_iter = iter(windows_seq)
    monkeypatch.setattr(
        windows_desktop.user32, "CreateWindowExW", Mock(return_value=789)
    )
    monkeypatch.setattr(windows_desktop.user32, "DestroyWindow", Mock(return_value=1))
    monkeypatch.setattr(windows_desktop.user32, "GetClipboardOwner", lambda: 789)
    monkeypatch.setattr(windows_desktop, "swap_clipboard", swap)
    monkeypatch.setattr(windows_desktop, "restore_clipboard", restore)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: next(windows_iter)
    )
    monkeypatch.setattr(
        windows_desktop.user32, "GetClipboardSequenceNumber", lambda: 88
    )
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    kb = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(kb, "press", fake_press)

    with pytest.raises(PlaywrightError, match="Text focus changed before paste"):
        asyncio.run(kb.type("probe"))

    press.assert_not_called()
    assert swap.call_args_list == [call("probe", 789)]
    assert restore.call_args_list == [call("original", 789, 88)]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_type_falls_back_when_uia_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken UIA provider falls back to pasting rather than blocking custom apps."""
    fake_uia = Mock(
        THREAD=None,
        focused_target=Mock(side_effect=OSError("UIA unavailable")),
        accepts_text=uia.accepts_text,
    )
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    swap = AsyncMock(return_value="original")
    restore = Mock()
    press = Mock()

    async def fake_press(combo: str) -> None:
        press(combo)

    monkeypatch.setattr(
        windows_desktop.user32, "CreateWindowExW", Mock(return_value=789)
    )
    monkeypatch.setattr(windows_desktop.user32, "DestroyWindow", Mock(return_value=1))
    monkeypatch.setattr(windows_desktop.user32, "GetClipboardOwner", lambda: 789)
    monkeypatch.setattr(windows_desktop, "swap_clipboard", swap)
    monkeypatch.setattr(windows_desktop, "restore_clipboard", restore)
    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    monkeypatch.setattr(
        windows_desktop.user32, "GetClipboardSequenceNumber", lambda: 55
    )
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock)

    kb = windows_desktop.DesktopKeyboard()
    monkeypatch.setattr(kb, "press", fake_press)

    asyncio.run(kb.type("probe"))
    swap.assert_called_once_with("probe", 789)
    restore.assert_called_once_with("original", 789, 55)
    press.assert_called_once_with("control+v")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_append_checks_focus_before_control_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Appending on Windows refuses non-editable focus before sending Control+End."""
    import gateway.executor.browser as browser_mod

    monkeypatch.setattr(browser_mod, "DESKTOP", True)
    monkeypatch.setattr(browser_mod, "CLICK_MARK", False)

    press = Mock()
    type_mock = Mock()

    async def reject_focus() -> tuple[int, tuple[int, ...]]:
        raise PlaywrightError(
            "No editable field has focus. Check the app and click the intended field before typing."
        )

    async def fake_press(combo: str) -> None:
        press(combo)

    async def fake_type(text: str) -> None:
        type_mock(text)

    fake_page = Mock()
    fake_page.keyboard = types.SimpleNamespace(
        check_focus=reject_focus, press=fake_press, type=fake_type
    )
    actions = browser_mod.BrowserActions.__new__(browser_mod.BrowserActions)
    actions.page = fake_page

    with pytest.raises(PlaywrightError, match="No editable field has focus"):
        asyncio.run(actions.execute({"action": "append", "text": "more"}))

    press.assert_not_called()
    type_mock.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_elements_retries_after_transient_uia_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient UIA read error must not permanently blacklist a normal window."""
    controls = [{"role": "button", "name": "OK", "rect": (10, 20, 90, 60)}]
    read_controls = Mock(side_effect=[OSError("transient UIA failure"), controls])
    fake_uia = Mock(THREAD=None, read=read_controls)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.no_controls = set()
    page.foreground = lambda: 42
    monkeypatch.setattr(windows_desktop.user32, "FindWindowW", Mock(return_value=0))

    assert asyncio.run(page.elements()) == []
    assert 42 not in page.no_controls
    assert asyncio.run(page.elements()) == controls
    assert read_controls.call_count == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_elements_skips_zero_foreground_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero foreground handle skips UIA entirely and is not cached."""
    read_controls = Mock(return_value=[])
    fake_uia = Mock(THREAD=None, read=read_controls)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.no_controls = set()
    page.foreground = lambda: 0
    monkeypatch.setattr(windows_desktop.user32, "FindWindowW", Mock(return_value=0))

    assert asyncio.run(page.elements()) == []
    assert 0 not in page.no_controls
    read_controls.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop UIA")
def test_windows_elements_caches_empty_result_from_successful_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window whose UIA read succeeds with no controls is still cached."""
    read_controls = Mock(return_value=[])
    fake_uia = Mock(THREAD=None, read=read_controls)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(gateway.desktop, "uia", fake_uia, raising=False)

    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.no_controls = set()
    page.foreground = lambda: 99
    monkeypatch.setattr(windows_desktop.user32, "FindWindowW", Mock(return_value=0))

    assert asyncio.run(page.elements()) == []
    assert 99 in page.no_controls
    assert asyncio.run(page.elements()) == []
    read_controls.assert_called_once_with(99)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows capture")
def test_windows_pointer_tracks_the_last_successful_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a desktop resize, a click at the screenshot center used to miss the screen center."""
    controller = Mock()
    monkeypatch.setattr(
        windows_desktop.ctypes.windll.shcore, "SetProcessDpiAwareness", Mock()
    )
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(windows_desktop.keyboard, "Controller", Mock())
    monkeypatch.setattr(windows_desktop, "VIEWPORT", {"width": 1280, "height": 720})
    frame = Image.new("RGB", (1920, 1080))
    monkeypatch.setattr(windows_desktop.ImageGrab, "grab", lambda: frame)
    page = windows_desktop.DesktopPage()
    for size in ((1920, 1080), (1280, 720), (1600, 1200)):
        frame = Image.new("RGB", size)
        with Image.open(io.BytesIO(asyncio.run(page.screenshot()))) as shot:
            page.mouse.move(shot.width / 2, shot.height / 2)
        assert controller.position == (size[0] // 2, size[1] // 2)

    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", Mock(side_effect=OSError("no screen"))
    )
    with pytest.raises(PlaywrightError):
        asyncio.run(page.screenshot())
    page.mouse.move(320, 180)
    assert controller.position == (400, 300)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows window enumeration")
def test_windows_app_lookup_uses_executable_description_and_app_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    titles = {
        10: "Program Manager",
        20: "Cloaked Chrome - Google Chrome",
        30: "SGLive - Google Chrome",
        40: "Installed web app",
        50: "Chrome",
        60: "Normal tab - Google Chrome",
        70: "Calculator",
        80: "obs64.exe - Project - Visual Studio Code",
        90: "OBS 32.0",
        100: "Steam",
        110: "Steam helper dialog",
        120: "An unrelated document",
    }
    binaries = {
        10: "explorer.exe",
        20: "chrome.exe",
        30: "chrome.exe",
        40: "chrome.exe",
        50: "explorer.exe",
        60: "chrome.exe",
        70: "ApplicationFrameHost.exe",
        80: "Code.exe",
        90: "obs64.exe",
        100: "steamwebhelper.exe",
        110: "steamwebhelper.exe",
        120: "different-name.exe",
    }

    def enumerate_windows(collect, context: int) -> bool:
        for window in titles:
            assert collect(window, context)
        return True

    def get_process_id(window: int, process_id) -> None:
        process_id._obj.value = window

    def get_executable(process_id: int, flags: int, path, size) -> bool:
        path.value = binaries[process_id]
        return True

    def get_cloak_state(window: int, attribute: int, value, byte_count: int) -> int:
        assert attribute == windows_desktop.DWMWA_CLOAKED
        assert byte_count == windows_desktop.ctypes.sizeof(
            windows_desktop.wintypes.DWORD
        )
        value._obj.value = 2 if window == 20 else 0
        return 0

    monkeypatch.setattr(
        windows_desktop,
        "user32",
        Mock(
            EnumWindows=enumerate_windows,
            GetShellWindow=Mock(return_value=10),
            GetWindowLongW=Mock(return_value=0),
            IsWindowVisible=Mock(return_value=True),
            GetWindow=Mock(return_value=0),
            GetAncestor=Mock(return_value=0),
            GetWindowThreadProcessId=get_process_id,
        ),
    )
    monkeypatch.setattr(
        windows_desktop.dwmapi, "DwmGetWindowAttribute", get_cloak_state
    )
    monkeypatch.setattr(windows_desktop, "window_title", titles.__getitem__)
    monkeypatch.setattr(windows_desktop.kernel32, "OpenProcess", lambda _, __, pid: pid)
    monkeypatch.setattr(
        windows_desktop.kernel32, "QueryFullProcessImageNameW", get_executable
    )
    monkeypatch.setattr(windows_desktop.kernel32, "CloseHandle", Mock())
    descriptions = {
        "obs64.exe": "OBS Studio",
        "Code.exe": "Visual Studio Code",
        "steamwebhelper.exe": "Steam Client WebHelper",
        "different-name.exe": "Example Editor",
    }
    monkeypatch.setattr(
        windows_desktop,
        "executable_description",
        lambda path: descriptions.get(path, ""),
    )
    monkeypatch.setattr(
        windows_desktop,
        "window_app_id",
        {
            40: "Chrome._crx_pwa",
            60: "Chrome",
            100: "Valve.Steam.Client",
            110: "",
        }.__getitem__,
    )

    assert windows_desktop.matching_windows("Chrome") == [60]
    assert windows_desktop.matching_windows("calc") == [70]
    assert windows_desktop.matching_windows("File Explorer") == [50]
    assert windows_desktop.matching_windows("OBS Studio") == [90]
    assert windows_desktop.matching_windows("OBS") == [90]
    assert windows_desktop.matching_windows("OB") == []
    assert windows_desktop.matching_windows("Visual Studio Code") == [80]
    assert windows_desktop.matching_windows("Example Editor") == [120]
    assert windows_desktop.matching_windows("Steam") == [100]
    titles.pop(100)
    assert windows_desktop.matching_windows("Steam") == []

    titles[130] = "A second OBS Studio window"
    binaries[130] = binaries[90]
    assert windows_desktop.matching_windows("OBS") == [90, 130]

    titles[140] = "Obsidian"
    binaries[140] = "obsidian.exe"
    descriptions[binaries[140]] = "Obsidian Notes"
    assert windows_desktop.matching_windows("OBS") == [90, 130]

    titles[150] = "Other recording software"
    binaries[150] = r"C:\OtherApp\obs64.exe"
    descriptions[binaries[150]] = "OBS Recorder"
    assert windows_desktop.matching_windows("OBS") == []
    assert windows_desktop.matching_windows("OBS Studio") == [90, 130]

    titles.pop(60)
    assert windows_desktop.matching_windows("Chrome") == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows audio endpoint")
@pytest.mark.parametrize("percent", [-1, 0, 52, 100, 101])
def test_windows_volume_checks_the_range_and_reads_back_the_endpoint(
    monkeypatch: pytest.MonkeyPatch, percent: int
) -> None:
    endpoint = Mock()
    endpoint.GetMasterVolumeLevelScalar.return_value = 0.53
    device = Mock(Activate=Mock(return_value=endpoint))
    create = Mock(return_value=Mock(GetDefaultAudioEndpoint=Mock(return_value=device)))
    monkeypatch.setattr(windows_volume.comtypes, "CoCreateInstance", create)

    if 0 <= percent <= 100:
        assert windows_volume.set_volume(percent) == 53
        create.return_value.GetDefaultAudioEndpoint.assert_called_once_with(
            windows_volume.RENDER, windows_volume.CONSOLE
        )
        assert endpoint.method_calls == [
            call.SetMasterVolumeLevelScalar(percent / 100, None),
            call.GetMasterVolumeLevelScalar(),
        ]
    else:
        with pytest.raises(ValueError, match="between 0 and 100"):
            windows_volume.set_volume(percent)
        create.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows audio endpoint")
@pytest.mark.parametrize(
    ("current_percent", "delta_percent", "expected_percent"),
    [
        (54, 5, 59),
        (54, -12, 42),
        (99, 5, 100),
        (4, -8, 0),
        (0, -5, 0),
        (100, 5, 100),
        (54, 0, 54),
    ],
)
def test_windows_volume_applies_relative_changes_to_the_current_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    current_percent: int,
    delta_percent: int,
    expected_percent: int,
) -> None:
    endpoint = Mock()
    endpoint.GetMasterVolumeLevelScalar.side_effect = [
        current_percent / 100,
        expected_percent / 100,
    ]
    device = Mock(Activate=Mock(return_value=endpoint))
    monkeypatch.setattr(
        windows_volume.comtypes,
        "CoCreateInstance",
        Mock(return_value=Mock(GetDefaultAudioEndpoint=Mock(return_value=device))),
    )

    assert windows_volume.set_volume(delta_percent, relative=True) == expected_percent
    calls = [call.GetMasterVolumeLevelScalar()]
    if expected_percent != current_percent:
        calls.extend(
            [
                call.SetMasterVolumeLevelScalar(expected_percent / 100, None),
                call.GetMasterVolumeLevelScalar(),
            ]
        )
    else:
        pass
    assert endpoint.method_calls == calls


@pytest.mark.skipif(sys.platform != "win32", reason="Windows audio endpoint")
@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("target", [False, True])
def test_windows_system_mute_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, initial: bool, target: bool
) -> None:
    endpoint = Mock()
    endpoint.GetMute.side_effect = (
        [initial, target, target] if initial != target else [target, target]
    )
    monkeypatch.setattr(windows_volume, "default_output", Mock(return_value=endpoint))

    assert windows_volume.set_muted(target) is target
    assert windows_volume.set_muted(target) is target
    if initial != target:
        endpoint.SetMute.assert_called_once_with(target, None)
    else:
        endpoint.SetMute.assert_not_called()
    endpoint.SetMasterVolumeLevelScalar.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows audio endpoint")
def test_windows_system_mute_fails_if_readback_does_not_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(page, "leave_system_prompts", Mock())
    monkeypatch.setattr(windows_desktop, "set_muted", Mock(return_value=False))

    with pytest.raises(PlaywrightError, match="did not reach the requested state"):
        page.set_system_mute(True)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows taskbar UI Automation")
def test_windows_taskbar_controls_use_the_shell_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    button = Mock(
        CachedName="Example Editor - 1 running window",
        CachedControlType=uia.UIA.UIA_ButtonControlTypeId,
        CachedAutomationId="Appid: Example",
        CachedBoundingRectangle=Mock(left=200, top=920, right=244, bottom=960),
    )
    button.GetRuntimeId.return_value = [1, 2]
    tray = Mock(CachedAutomationId="TrayIcon")
    root = Mock()
    root.FindAllBuildCache.return_value = Mock(
        Length=2, GetElement=[tray, button].__getitem__
    )
    automation = Mock(ElementFromHandle=Mock(return_value=root))
    monkeypatch.setattr(
        uia,
        "STATE",
        {
            "automation": automation,
            "condition": Mock(),
            "taskbar_request": Mock(),
        },
    )

    assert uia.taskbar_controls(20) == [
        {
            "role": "button",
            "name": "Taskbar: Example Editor - 1 running window",
            "rect": (200, 920, 244, 960),
            "taskbar_id": "Appid: Example",
            "taskbar_runtime_id": (1, 2),
        }
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows taskbar UI Automation")
@pytest.mark.parametrize("visible", [False, True])
def test_windows_elements_include_visible_taskbar_buttons_for_a_window_without_controls(
    monkeypatch: pytest.MonkeyPatch,
    visible: bool,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.foreground = Mock(return_value=42)
    page.no_controls = {42}
    page.mouse = types.SimpleNamespace(size=(1280, 960))
    button = {"name": "Taskbar: Example Editor", "rect": (200, 920, 244, 960)}
    read = Mock(return_value=[button])
    monkeypatch.setattr(uia, "taskbar_controls", read)
    monkeypatch.setattr(windows_desktop.user32, "FindWindowW", Mock(return_value=20))
    monkeypatch.setattr(
        windows_desktop, "taskbar_owns_point", Mock(return_value=visible)
    )

    assert asyncio.run(page.elements()) == ([button] if visible else [])
    read.assert_called_once_with(20)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows taskbar click")
@pytest.mark.parametrize(
    "case",
    [
        "click",
        "wrong-window",
        "covered",
        "covered-after-check",
        "different-button",
        "interrupted",
    ],
)
def test_windows_taskbar_click_only_uses_the_verified_point(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = Mock()
    monkeypatch.setattr(page, "leave_system_prompts", Mock())
    monkeypatch.setattr(
        page, "foreground", Mock(return_value=19 if case == "wrong-window" else 10)
    )
    hit_button = Mock(
        CurrentAutomationId=(
            "Appid: Example" if case != "different-button" else "Appid: Other"
        ),
        CurrentIsEnabled=True,
        CurrentIsOffscreen=False,
    )
    hit_button.GetRuntimeId.return_value = [1, 2]
    automation = Mock(ElementFromPoint=Mock(return_value=hit_button))
    monkeypatch.setattr(uia, "STATE", {"automation": automation})
    monkeypatch.setattr(windows_desktop.user32, "FindWindowW", Mock(return_value=20))
    ownership = Mock(side_effect=[case != "covered", case != "covered-after-check"])
    monkeypatch.setattr(windows_desktop, "taskbar_owns_point", ownership)
    button = {
        "rect": (200, 920, 244, 960),
        "name": "Taskbar: Example Editor",
        "taskbar_id": "Appid: Example",
        "taskbar_runtime_id": (1, 2),
    }
    can_click = Mock(return_value=case != "interrupted")

    if case == "click":
        assert asyncio.run(page.click_taskbar_button(button, 10, can_click)) == (
            222,
            940,
        )
        page.mouse.controller.click.assert_called_once_with(
            windows_desktop.mouse.Button.left
        )
    else:
        with pytest.raises(PlaywrightError, match="taskbar button"):
            asyncio.run(page.click_taskbar_button(button, 10, can_click))
        page.mouse.controller.click.assert_not_called()
    if case == "covered":
        automation.ElementFromPoint.assert_not_called()
    else:
        automation.ElementFromPoint.assert_called_once()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows taskbar executor")
@pytest.mark.parametrize("case", ["numbered", "named", "ambiguous", "canvas"])
def test_windows_executor_verifies_listed_taskbar_buttons_and_keeps_coordinate_clicks(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.foreground = Mock(return_value=10)
    page.leave_system_prompts = Mock()
    page.mouse = types.SimpleNamespace(
        size=(1280, 800), click=AsyncMock(), point=Mock(return_value=(221, 775))
    )
    page.click_taskbar_button = AsyncMock(return_value=(222, 775))
    page.title = AsyncMock(return_value="Example window")
    button = {
        "role": "button",
        "rect": (200, 750, 244, 800),
        "name": "Taskbar: Example Editor",
        "taskbar_runtime_id": (1, 2),
    }
    buttons = (
        [button, {**button, "taskbar_runtime_id": (3, 4)}]
        if case == "ambiguous"
        else [button]
    )
    page.elements = AsyncMock(return_value=buttons if case != "canvas" else [])
    image = io.BytesIO()
    Image.new("RGB", (64, 40)).save(image, "JPEG")
    page.screenshot = AsyncMock(return_value=image.getvalue())
    emit = AsyncMock()
    agent = Executor("https://example.org/v1", "test", Tabs([page]), emit, AsyncMock())
    agent.may_act.set()
    click = {"numbered": "click #1", "canvas": "click 173 969 Canvas"}.get(
        case, "click 300 969 Taskbar: Example Editor"
    )
    replies = iter([f"{click}\n", "done ok\n"])

    async def deltas(
        client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        if case != "canvas":
            assert "#1 button Taskbar: Example Editor" in text
        else:
            assert "Taskbar:" not in text
        yield next(replies)

    monkeypatch.setattr(agent, "deltas", deltas)
    assert asyncio.run(agent.run("Choose the target")) == "ok"
    if case in ("numbered", "named"):
        page.click_taskbar_button.assert_awaited_once()
        assert page.click_taskbar_button.await_args.args[:2] == (button, 10)
        page.mouse.click.assert_not_awaited()
        assert any(
            call.args[0].get("execution_method") == "taskbar_button"
            for call in emit.await_args_list
        )
    elif case == "canvas":
        page.mouse.click.assert_awaited_once()
        page.click_taskbar_button.assert_not_awaited()
    else:
        page.mouse.click.assert_not_awaited()
        page.click_taskbar_button.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows application activation")
@pytest.mark.parametrize("minimized", [False, True], ids=["behind", "minimized"])
def test_windows_open_app_restores_an_existing_window(
    monkeypatch: pytest.MonkeyPatch,
    minimized: bool,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(page, "leave_system_prompts", Mock())
    page.keyboard = AsyncMock()
    page.foreground = Mock(side_effect=[10, 10, 42])
    monkeypatch.setattr(
        windows_desktop, "matching_windows", Mock(return_value=[42, 43])
    )
    monkeypatch.setattr(
        windows_desktop.user32, "IsIconic", Mock(side_effect=[minimized, False])
    )
    restore, activate = Mock(), Mock()
    monkeypatch.setattr(windows_desktop.user32, "ShowWindowAsync", restore)
    monkeypatch.setattr(windows_desktop.user32, "SetForegroundWindow", activate)

    asyncio.run(page.open_app("Chrome"))

    if minimized:
        restore.assert_called_once_with(42, windows_desktop.SW_RESTORE)
    else:
        restore.assert_not_called()
    activate.assert_called_once_with(42)
    page.keyboard.press.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows application activation")
@pytest.mark.parametrize(
    "activated", [True, False], ids=["retry-succeeds", "retry-denied"]
)
def test_windows_open_app_retries_before_falling_back_to_start(
    monkeypatch: pytest.MonkeyPatch,
    activated: bool,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(page, "leave_system_prompts", Mock())
    page.keyboard = AsyncMock()
    page.keyboard.controller = MagicMock()
    foreground_windows = [10] * 11 + [42] if activated else [10] * 20 + [20, 43, 43]
    page.foreground = Mock(side_effect=foreground_windows)
    monkeypatch.setattr(
        windows_desktop, "matching_windows", Mock(side_effect=[[42], [42, 43]])
    )
    monkeypatch.setattr(windows_desktop.user32, "IsIconic", Mock(return_value=False))
    monkeypatch.setattr(
        windows_desktop.user32, "GetAsyncKeyState", Mock(return_value=0)
    )
    activate = Mock(return_value=False)
    monkeypatch.setattr(windows_desktop.user32, "SetForegroundWindow", activate)

    asyncio.run(page.open_app("Chrome"))

    assert [call.args for call in activate.call_args_list] == [(42,), (42,)]
    page.keyboard.controller.pressed.assert_called_once_with(
        windows_desktop.keyboard.Key.alt
    )
    if activated:
        page.keyboard.press.assert_not_awaited()
        page.keyboard.type_keys.assert_not_awaited()
    else:
        assert [call.args[0] for call in page.keyboard.press.await_args_list] == [
            "win",
            "enter",
        ]
        page.keyboard.type_keys.assert_awaited_once_with("Chrome")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows application activation")
@pytest.mark.parametrize(
    ("name", "search_name"),
    [
        ("Chrome", "Chrome"),
        ("OBS", "OBS"),
        ("Steam", "Steam"),
        ('"Visual Studio Code"', "Visual Studio Code"),
    ],
)
def test_windows_open_app_falls_back_to_start_search(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    search_name: str,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(page, "leave_system_prompts", Mock())
    page.keyboard = AsyncMock()
    needs_browser_verification = name == "Chrome"
    page.foreground = Mock(
        side_effect=(
            [10, 10, 20, 41, 43, 43] if needs_browser_verification else [10, 10, 20, 43]
        )
    )
    match_windows = Mock(side_effect=[[], [], [43]])
    monkeypatch.setattr(windows_desktop, "matching_windows", match_windows)
    activate = Mock()
    monkeypatch.setattr(windows_desktop.user32, "SetForegroundWindow", activate)

    asyncio.run(page.open_app(name))

    activate.assert_not_called()
    assert [call.args[0] for call in page.keyboard.press.await_args_list] == [
        "win",
        "enter",
    ]
    page.keyboard.type_keys.assert_awaited_once_with(search_name)
    assert [call.args for call in match_windows.call_args_list] == [(search_name,)] * (
        3 if needs_browser_verification else 1
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows application activation")
def test_windows_open_app_stops_when_system_dialog_appears_during_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.foreground = Mock(return_value=10)
    page.keyboard = AsyncMock()
    page.keyboard.controller = MagicMock()
    monkeypatch.setattr(windows_desktop, "matching_windows", Mock(return_value=[42]))
    monkeypatch.setattr(windows_desktop.user32, "IsIconic", Mock(return_value=False))
    activate = Mock(return_value=False)
    monkeypatch.setattr(windows_desktop.user32, "SetForegroundWindow", activate)

    def check_system_prompts() -> None:
        if activate.called:
            raise PlaywrightError(windows_desktop.WINDOWS_SYSTEM_PROMPT_MESSAGE)

    monkeypatch.setattr(page, "leave_system_prompts", check_system_prompts)
    with pytest.raises(PlaywrightError, match="system dialog"):
        asyncio.run(page.open_app("Chrome"))

    activate.assert_called_once_with(42)
    page.keyboard.controller.pressed.assert_not_called()
    page.keyboard.press.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows capture")
def test_a_failed_windows_capture_is_a_screen_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", Mock(side_effect=OSError("no screen"))
    )
    with pytest.raises(PlaywrightError, match="no screen") as failed:
        asyncio.run(page.screenshot())
    assert failures.error_code(failed.value) == "screen"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
@pytest.mark.parametrize(
    "momentum,stops", [(0, 1), (2, 0)], ids=["fingers", "momentum"]
)
def test_scrolling_after_the_fingers_left_the_trackpad_does_not_stop_the_task(
    momentum: int, stops: int
) -> None:
    q = macos_input.Q
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.callback = Mock()
    monitor.generation = 0
    monitor.ignored_process_id = monitor.client_process_id = None
    event = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 1, -5)
    q.CGEventSetIntegerValueField(event, q.kCGScrollWheelEventMomentumPhase, momentum)

    monitor.receive(None, q.kCGEventScrollWheel, event, None)

    assert monitor.callback.call_count == stops
    assert monitor.generation == 1, "the page moved, so a planned click looks again"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
@pytest.mark.parametrize("is_supervised", [False, True])
def test_a_shortcut_that_voxt_swallows_does_not_reach_the_monitor(
    monkeypatch: pytest.MonkeyPatch, is_supervised: bool
) -> None:
    """In front of Voxt's tap, the monitor took SGLive's own shortcut for the user taking over, and the task ended."""
    q = macos_input.Q
    places: list[int] = []

    def refuse(tap: int, place: int, *_: object) -> None:
        places.append(place)

    monkeypatch.setattr(q, "CGGetEventTapList", lambda *_: (0, [], 0))
    monkeypatch.setattr(q, "CGEventTapCreate", refuse)
    monkeypatch.setattr(macos_input.AppKit, "NSApplicationLoad", lambda: True)
    monkeypatch.setattr(
        macos_input, "settings", types.SimpleNamespace(supervised=is_supervised)
    )

    with pytest.raises(RuntimeError, match="Input Monitoring"):
        macos_input.InputMonitor(Mock())

    assert places == [
        q.kCGTailAppendEventTap if is_supervised else q.kCGHeadInsertEventTap
    ]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
@pytest.mark.parametrize(
    "reason,reenabled",
    [("timeout", True), ("user_input", False)],
    ids=["timeout", "user_input"],
)
def test_input_monitor_reenables_event_tap_only_after_timeout(
    monkeypatch: pytest.MonkeyPatch, reason: str, reenabled: bool
) -> None:
    """A transient event-tap timeout permanently bricked macOS desktop checks until restart."""
    q = macos_input.Q
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.tap = object()
    monitor.callback = Mock()
    monitor.generation = 0
    tap_enabled = False

    def set_enabled(tap: object, enabled: bool) -> None:
        nonlocal tap_enabled
        if tap is monitor.tap:
            tap_enabled = enabled
        else:
            pass

    monkeypatch.setattr(q, "CGEventTapEnable", set_enabled)
    monkeypatch.setattr(
        q, "CGEventTapIsEnabled", lambda tap: tap is monitor.tap and tap_enabled
    )
    kind = (
        q.kCGEventTapDisabledByTimeout
        if reason == "timeout"
        else q.kCGEventTapDisabledByUserInput
    )

    monitor.receive(None, kind, None, None)

    assert monitor.generation == 1
    monitor.callback.assert_called_once_with(True)
    assert tap_enabled is reenabled
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = monitor
    target = macos.Target(1, 2, (0, 0, 100, 100), 1, (0, 0, 100, 100), 1)
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(macos.AX, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(macos.Q, "CGPreflightScreenCaptureAccess", lambda: True)
    if reenabled:
        page.check(target)
    else:
        with pytest.raises(PlaywrightError, match="Lost desktop control permission"):
            page.check(target)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
@pytest.mark.parametrize(
    "mark,key,stops,generation",
    [
        ("voxt", "v", 0, 1),
        ("voxt", "return", 0, 1),
        ("voxt", "escape", 1, 1),
        ("voxt", "click", 1, 1),
        ("voxt", "v in the bar", 0, 0),
        ("gateway", "v", 0, 0),
        ("none", "v", 1, 1),
        ("none", "escape", 1, 1),
        ("other", "v", 1, 1),
    ],
)
def test_a_voxt_paste_makes_the_task_look_again_and_does_not_stop_it(
    mark: str, key: str, stops: int, generation: int
) -> None:
    """A dictation that Voxt pasted with Command+V stopped the running task. A key of the user, or of another app, still stops it."""
    q = macos_input.Q
    marks = {
        "voxt": 0x564F5854,
        "gateway": macos_input.MARKER,
        "none": 0,
        "other": 0x41555241,
    }
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.callback = Mock()
    monitor.generation = 0
    monitor.ignored_process_id = monitor.client_process_id = None
    if key == "click":
        kind = q.kCGEventLeftMouseDown
        event = q.CGEventCreateMouseEvent(None, kind, (5, 5), q.kCGMouseButtonLeft)
    else:
        if key == "v in the bar":
            key, monitor.ignored_process_id, monitor.composing = "v", 42, True
        kind = q.kCGEventKeyDown
        event = q.CGEventCreateKeyboardEvent(None, macos_input.KEYS[key], True)
        q.CGEventSetFlags(event, q.kCGEventFlagMaskCommand if key == "v" else 0)
    q.CGEventSetIntegerValueField(event, q.kCGEventSourceUserData, marks[mark])

    monitor.receive(None, kind, event, None)

    # Input to the bar reaches the callback too, and stops nothing.
    stopping = [call for call in monitor.callback.call_args_list if not call.args[1]]
    assert len(stopping) == stops
    assert monitor.generation == generation


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input")
@pytest.mark.parametrize(
    "pid,kind,target,acts",
    [
        (77, "LeftMouseDown", 77, True),
        (77, "LeftMouseDown", 78, False),
        (77, "ScrollWheel", 78, False),
        (77, "KeyDown", 77, True),
        (77, "KeyDown", 78, False),
        (77, "Escape", 77, False),
        (None, "LeftMouseDown", 77, False),
        ("77", "LeftMouseDown", 77, False),
    ],
)
@pytest.mark.parametrize("asks", ["confirm_request", "assistant_message"])
def test_only_input_on_the_client_answers_what_the_gateway_asks(
    monkeypatch: pytest.MonkeyPatch,
    asks: str,
    pid: int | str | None,
    kind: str,
    target: int,
    acts: bool,
) -> None:
    """Other input meanwhile stops the task, so a yes cannot act on what the user changed."""
    q = macos_input.Q
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.generation = 0
    monitor.composing = False
    monitor.ignored_process_id = monitor.client_process_id = None

    class CountingDesktop(Desktop):
        def foreground(self) -> tuple[int, int]:
            return self.window, self.monitor.generation

    page = CountingDesktop(monitor=monitor)
    escape = kind == "Escape"
    fields = {
        q.kCGEventSourceUserData: 0,
        q.kCGKeyboardEventKeycode: macos_input.KEYS["escape" if escape else "a"],
        q.kCGEventTargetUnixProcessID: target,
        q.kCGScrollWheelEventMomentumPhase: 0,
    }
    monkeypatch.setattr(q, "CGEventGetIntegerValueField", lambda _, key: fields[key])
    monkeypatch.setattr(macos_input, "process_at", lambda x, y: target)
    event_kind = getattr(q, "kCGEvent" + ("KeyDown" if escape else kind))
    monkeypatch.setattr(q, "CGEventGetLocation", lambda _: Mock(x=1, y=1))

    async def run() -> None:
        gateway = Gateway()
        gateway.tabs = Tabs([page])
        monitor.callback = gateway.on_input
        inbox: asyncio.Queue[dict] = asyncio.Queue()
        asked, finished = asyncio.Event(), asyncio.Event()

        async def record(event: dict) -> None:
            if event["type"] == asks:
                asked.set()
            elif event["type"] in ("action", "done", "stopped"):
                finished.set()

        async def ask(agent: Executor, task: str) -> None:
            page.actions.append(await agent.ask("Which day?"))
            await agent.emit({"type": "done", "answer": ""})

        monkeypatch.setattr(Executor, "run", ask)
        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(server, "gateway", gateway)
        patch_all(monkeypatch, "session", "DESKTOP", True)
        patch_all(monkeypatch, "session", "MACOS", True)
        patch_all(monkeypatch, "session", "FRONT_WS", "")
        monkeypatch.setattr(server, "own_page", lambda socket: True)
        monkeypatch.setattr(server, "local_client", lambda socket: True)
        monkeypatch.setattr(
            routing,
            "route_request",
            AsyncMock(
                return_value=(
                    {"action": "press_key", "key": "Command+w"}
                    if asks == "confirm_request"
                    else {"action": "look"}
                )
            ),
        )

        def send(**event) -> None:
            inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(event)})

        client = asyncio.create_task(
            server.client_socket(AsyncMock(receive=AsyncMock(side_effect=inbox.get)))
        )
        send(type="hello", pid=pid)
        send(type="text", text="close the window")
        await asyncio.wait_for(asked.wait(), 1)
        monitor.receive(None, event_kind, None, None)
        await asyncio.sleep(0)
        if asks == "confirm_request":
            send(type="confirm", id=gateway.confirmation_id, ok=True)
        else:
            send(type="question_response", id=gateway.question_id, text="press_key")
        await asyncio.wait_for(finished.wait(), 1)
        assert page.actions == (["press_key"] if acts else [])
        assert monitor.client_process_id is None
        inbox.put_nowait({"type": "websocket.disconnect"})
        await client
        assert gateway.client_process_id is None
        await gateway.http.aclose()

    asyncio.run(run())


def test_declining_sensitive_label_from_hit_test_does_not_activate_target(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        monkeypatch.setattr(desktop, "hit", lambda target, action: (8, "Place order"))
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()
        action = {"action": "click", "element": "OK", "x": 400, "y": 200}
        assert not await runner.allowed(action, 1, 2)
        assert confirm.await_args.args[0]["target"] == "Place order"

    asyncio.run(run())


def test_drag_onto_risky_destination_requires_confirmation_and_binds_both_endpoints(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        point_hits: dict[tuple[int, int], tuple[int, str]] = {
            (200, 250): (1, "Draft.txt"),
            (700, 500): (9, "Delete forever"),
        }
        monkeypatch.setattr(
            desktop,
            "hit",
            lambda target, current_action: point_hits.get(
                (current_action["x"], current_action["y"])
            ),
        )
        drag_action = {
            "action": "drag",
            "element": "Draft.txt",
            "x": 200,
            "y": 250,
            "to_x": 700,
            "to_y": 500,
        }
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()

        assert not await runner.allowed(drag_action, 1, 2)
        assert confirm.await_args.args[0]["target"] == "Delete forever"

        async def approve_unchanged(prompt: dict) -> bool:
            return True

        confirm.side_effect = approve_unchanged
        assert await runner.allowed(drag_action, 1, 2)

        async def shift_destination(prompt: dict) -> bool:
            point_hits[(700, 500)] = (10, "Format")
            return True

        confirm.side_effect = shift_destination
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed(drag_action, 1, 2)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_secure_input_never_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ax, "secure_input", lambda: False)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyAttributeValue",
        lambda element, name, out: (0, "AXSecureTextField"),
    )
    with pytest.raises(PlaywrightError, match="Secure input"):
        ax.check_input(1)
    monkeypatch.setattr(ax, "secure_input", lambda: True)
    with pytest.raises(PlaywrightError, match="Secure input"):
        ax.check_input(None)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pasteboard")
@pytest.mark.parametrize("changed", [False, True])
def test_paste_restores_only_its_own_contents(
    monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    board = Mock()
    board.pasteboardItems.return_value = []
    board.types.return_value = []
    board.clearContents.return_value = 6
    board.changeCount.side_effect = [5, 5, 7 if changed else 6]
    monkeypatch.setattr(
        ax.AppKit, "NSPasteboard", Mock(generalPasteboard=lambda: board)
    )
    with pytest.raises(asyncio.CancelledError):
        with ax.Paste("text"):
            raise asyncio.CancelledError
    assert board.clearContents.call_count == (1 if changed else 2)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pasteboard")
@pytest.mark.parametrize("new_copy", [True, False])
def test_paste_keeps_the_clipboard_contents_checked_before_dispatch(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    new_copy: bool,
) -> None:
    """A copy during the final focus check sent the new clipboard contents to the field."""
    page, target, events = quartz_page
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    text_type = AppKit.NSPasteboardTypeString

    def focus(pid: int) -> int:
        if new_copy and board.stringForType_(text_type) == "dictated":
            board.clearContents()
            assert board.setString_forType_("new copy", text_type)
        else:
            pass
        return 1

    monkeypatch.setattr(AppKit, "NSPasteboard", Mock(generalPasteboard=lambda: board))
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
    monkeypatch.setattr(ax, "focus", focus)
    try:
        assert board.setString_forType_("original", text_type)
        typing = page.act(target, {"action": "type_text", "text": "dictated"})
        if new_copy:
            with pytest.raises(PlaywrightError, match="Clipboard changed"):
                asyncio.run(typing)
            assert "key" not in events
            assert board.stringForType_(text_type) == "new copy"
        else:
            asyncio.run(typing)
            assert events.count("key") == 1
            assert board.stringForType_(text_type) == "original"
    finally:
        board.releaseGlobally()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pasteboard")
def test_clipboard_managers_are_told_to_skip_pasted_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text dictated into a browser stayed in the history of clipboard managers."""
    text_type = ax.AppKit.NSPasteboardTypeString
    board = ax.AppKit.NSPasteboard.pasteboardWithUniqueName()
    monkeypatch.setattr(
        ax.AppKit, "NSPasteboard", Mock(generalPasteboard=lambda: board)
    )
    markers = {"org.nspasteboard.TransientType", "org.nspasteboard.AutoGeneratedType"}
    try:
        board.clearContents()
        board.setString_forType_("copied by the user", text_type)
        with ax.Paste("dictated"):
            assert board.stringForType_(text_type) == "dictated"
            assert markers <= set(board.types())
        assert board.stringForType_(text_type) == "copied by the user"
        assert markers.isdisjoint(board.types())
    finally:
        board.releaseGlobally()


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("pixels", [400, -400])
def test_a_scroll_does_not_look_like_a_mouse_wheel(
    monkeypatch: pytest.MonkeyPatch, pixels: int
) -> None:
    """Apps that smooth the mouse wheel took the whole scroll, and the step still reported success."""
    quartz = macos_input.Q
    sent = []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))
    macos_input.scroll(pixels)
    fields = [
        quartz.kCGScrollWheelEventPointDeltaAxis1,
        quartz.kCGScrollWheelEventIsContinuous,
        quartz.kCGScrollWheelEventScrollCount,
        quartz.kCGEventSourceUserData,
    ]
    assert [
        [quartz.CGEventGetIntegerValueField(event, field) for field in fields]
        for event in sent
    ] == [[-pixels, 1, 1, macos_input.MARKER]]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_shortcut_is_tagged_and_balanced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short names such as Left must send the same keystroke as ArrowLeft."""
    quartz = macos_input.Q
    sent = []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))

    def check_shortcut(shortcut: str, key_code: int, flags: int = 0) -> None:
        sent.clear()
        macos_input.keypress(shortcut)
        assert [quartz.CGEventGetType(event) for event in sent] == [
            quartz.kCGEventKeyDown,
            quartz.kCGEventKeyUp,
        ]
        # The key-up must not carry the modifiers: macOS would keep them held for the clicks that follow.
        assert [quartz.CGEventGetFlags(event) for event in sent] == [flags, 0]
        for event in sent:
            assert (
                quartz.CGEventGetIntegerValueField(
                    event, quartz.kCGKeyboardEventKeycode
                )
                == key_code
            )
            assert (
                quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
                == macos_input.MARKER
            )

    check_shortcut(
        "Command+Shift+z",
        6,
        quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
    )
    for direction, key_code in (
        ("Left", 123),
        ("Right", 124),
        ("Down", 125),
        ("Up", 126),
    ):
        check_shortcut(direction, key_code)
        check_shortcut(f"Arrow{direction}", key_code)
        check_shortcut(
            f"Shift+{direction.lower()}", key_code, quartz.kCGEventFlagMaskShift
        )

    sent.clear()
    for unknown in ("not-a-modifier+q", "not-a-key", "Command+not-a-key", "ArrowHome"):
        with pytest.raises(PlaywrightError, match="Unknown macOS shortcut"):
            macos_input.keypress(unknown)
    assert not sent


@pytest.mark.parametrize(
    "native_enabled, reply_seconds", [(True, None), (True, 12.5), (False, None)]
)
def test_desktop_lifetime_stops_listener_and_releases_client(
    desktop: Desktop,
    monkeypatch: pytest.MonkeyPatch,
    native_enabled: bool,
    reply_seconds: float | None,
) -> None:
    async def run() -> None:
        gateway = Gateway()
        listener = Mock()
        monkeypatch.setattr(server, "gateway", gateway)
        monkeypatch.setattr(
            server, "InputMonitor", lambda notify: listener, raising=False
        )
        hidden = []
        monkeypatch.setattr(
            server,
            "DesktopPage",
            lambda monitor, hidden_process_id: hidden.append(hidden_process_id)
            or desktop,
            raising=False,
        )
        patch_all(monkeypatch, "session", "FRONT_WS", "")
        monkeypatch.setattr(server, "STATUS_BAR", native_enabled)
        monkeypatch.setattr(bar_control, "REPLY_SECONDS", reply_seconds)
        bar = MagicMock(pid=4242)
        bar.poll.return_value = None
        # Note (Jinyan): an empty mock stdout reports EOF, but this fixture represents a live bar.
        monkeypatch.setattr(bar_control.BarProcess, "read_lines", Mock())
        start_bar = Mock(return_value=bar)
        monkeypatch.setattr(subprocess, "Popen", start_bar)

        async with server.lifespan(server.app):
            client = Mock(
                client=Mock(host="127.0.0.1"),
                headers={},
                url=Mock(hostname="localhost"),
            )
            client.accept = AsyncMock()
            client.close = AsyncMock()
            client.send_text = AsyncMock()
            client.receive = AsyncMock(
                side_effect=[
                    {"type": "websocket.receive", "text": json.dumps(hello)}
                    for hello in (
                        {"type": "hello", "language": "zh"},
                        {"type": "hello", "language": "fr"},
                        {"type": "hello", "frames": True},
                    )
                ]
                + [{"type": "websocket.disconnect"}]
            )
            gateway.desktop_connected = True
            await server.client_socket(client)
            # A second page is told apart from a failure, so it can say another page is in use.
            client.close.assert_awaited_once_with(code=server.DUPLICATE_PAGE)
            client.accept.reset_mock()
            gateway.desktop_connected = False
            gateway.dictating = True
            await server.client_socket(client)
            client.accept.assert_awaited_once()
            ready, state = (
                json.loads(call.args[0])
                for call in client.send_text.await_args_list[:2]
            )
            assert ready == {"type": "ready", "screen": "desktop"}
            assert state == {
                "type": "session_state",
                "connected": True,
                "native_controls": native_enabled,
                "desktop_point": [20, 50],
                "px": [32, 80],
            }
            assert (
                not gateway.dictating
                and not gateway.desktop_connected
                and not gateway.clients
            )
        listener.stop.assert_called_once()
        assert gateway.http.is_closed
        # The bar is a process of its own; left running, it would stay on the screen after the gateway is gone.
        assert gateway.bar is None
        if native_enabled:
            start_bar.assert_called_once_with(
                [
                    sys.executable,
                    "-m",
                    bar_control.BAR_MODULE,
                    "--controls",
                    "--cursor",
                    *(["--reply-seconds", "12.5"] if reply_seconds else []),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=session_options.ROOT,
            )
            bar.wait.assert_called_once()
            lines = bar.stdin.__enter__.return_value.write.call_args_list
            events = [json.loads(call.args[0]) for call in lines]
            assert [event for event in events if event["type"] == "language"] == [
                {"type": "language", "language": "zh"}
            ]
            assert desktop.pointer_bar is None and desktop.hidden_process_id is None
            # The capture leaves out the windows of this process, so the model does not see the bar.
            assert hidden == [4242]
        else:
            start_bar.assert_not_called()
            assert hidden == [None]

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_macos_shortcut_supports_plus_and_numpad_enter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Literal plus shortcuts and NumpadEnter must map cleanly without accepting malformed combos."""
    quartz = macos_input.Q
    sent = []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))

    for shortcut, expected_code, expected_flags in (
        ("+", macos_input.KEYS["="], quartz.kCGEventFlagMaskShift),
        ("plus", macos_input.KEYS["="], quartz.kCGEventFlagMaskShift),
        ("PLUS", macos_input.KEYS["="], quartz.kCGEventFlagMaskShift),
        (
            "Command++",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Command+plus",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Command + +",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Command+Shift++",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Command+Shift+plus",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Control++",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskControl | quartz.kCGEventFlagMaskShift,
        ),
        (
            "Control+plus",
            macos_input.KEYS["="],
            quartz.kCGEventFlagMaskControl | quartz.kCGEventFlagMaskShift,
        ),
        ("NumpadEnter", 76, 0),
        ("Command+NumpadEnter", 76, quartz.kCGEventFlagMaskCommand),
    ):
        sent.clear()
        macos_input.keypress(shortcut)
        assert [quartz.CGEventGetType(event) for event in sent] == [
            quartz.kCGEventKeyDown,
            quartz.kCGEventKeyUp,
        ]
        assert [
            quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode)
            for event in sent
        ] == [expected_code, expected_code]
        assert [quartz.CGEventGetFlags(event) for event in sent] == [expected_flags, 0]
        assert all(
            quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
            == macos_input.MARKER
            for event in sent
        )

    sent.clear()
    for invalid in (
        "",
        "   ",
        "Command+",
        "++",
        "+++",
        "Command+++",
        "Cmd++S",
        "+Command",
        "plus+",
        "+plus",
        "Command++plus",
        "plus+a",
    ):
        with pytest.raises(PlaywrightError, match="Unknown macOS shortcut"):
            macos_input.keypress(invalid)
    assert sent == []


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_macos_shortcut_holds_shift_for_shifted_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symbols typed with Shift, such as key ? and key *, used to raise and waste a step."""
    quartz = macos_input.Q
    sent = []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))
    shift = quartz.kCGEventFlagMaskShift
    command = quartz.kCGEventFlagMaskCommand

    shortcuts = [
        (symbol, unshifted, shift)
        for symbol, unshifted in zip(
            '~!@#$%^&*()_{}|:"<>?', "\u00601234567890-[]\\;',./"
        )
    ] + [
        ("Command+?", "/", command | shift),
        ("Shift+?", "/", shift),
        ("Command+Shift+{", "[", command | shift),
        ("/", "/", 0),
        ("Shift+/", "/", shift),
        ("Command+,", ",", command),
    ]
    for shortcut, unshifted, expected_flags in shortcuts:
        sent.clear()
        macos_input.keypress(shortcut)
        assert [quartz.CGEventGetType(event) for event in sent] == [
            quartz.kCGEventKeyDown,
            quartz.kCGEventKeyUp,
        ]
        assert [
            quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode)
            for event in sent
        ] == [macos_input.KEYS[unshifted]] * 2
        # The key-up must not carry Shift: macOS would keep it held for the clicks that follow.
        assert [quartz.CGEventGetFlags(event) for event in sent] == [expected_flags, 0]
        assert all(
            quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
            == macos_input.MARKER
            for event in sent
        )

    sent.clear()
    for unknown in ("??", "\u20ac", "Command+\u00a7", "?+a"):
        with pytest.raises(PlaywrightError, match="Unknown macOS shortcut"):
            macos_input.keypress(unknown)
    assert sent == []


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "key,settle",
    [
        ("+", "KEY_SETTLE_S"),
        ("plus", "KEY_SETTLE_S"),
        ("Command++", "SETTLE_S"),
        ("Control+plus", "SETTLE_S"),
        ("NumpadEnter", "SETTLE_S"),
    ],
)
def test_macos_plus_and_numpad_enter_settle_pacing(
    quartz_page, key: str, settle: str
) -> None:
    """Single plus settles like a fast key, while Command++ and NumpadEnter wait for the screen."""
    page, target, log = quartz_page
    asyncio.run(page.act(target, {"action": "key", "key": key}))
    assert log[-1] == getattr(macos, settle)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "key,attrs,settable,errors,has_focus,asks",
    [
        # TextEdit document and other editable fields skip confirmation for plain Command+Backspace.
        (
            "Command+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            False,
        ),
        (
            "Cmd+Backspace",
            {"AXRole": "AXTextField", "AXEnabled": True},
            {"AXValue": True},
            {},
            True,
            False,
        ),
        (
            "Meta+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXValue": True},
            {},
            True,
            False,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXGroup", "AXEnabled": True, "AXIsEditable": True},
            {},
            {},
            True,
            False,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXGroup", "AXEnabled": True, "AXEditable": True},
            {},
            {},
            True,
            False,
        ),
        # Empty Trash, Delete Immediately and extra-key combos still ask even inside TextEdit.
        (
            "Command+Shift+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            True,
        ),
        (
            "Command+Option+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            True,
        ),
        (
            "Command+Option+Shift+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace+Tab",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            True,
        ),
        # Outside editable text fields, or when read-only, disabled, secure, errored or unknown, fail closed.
        (
            "Command+Backspace",
            {"AXRole": "AXOutline", "AXEnabled": True},
            {},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXValue": False, "AXSelectedText": False},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True, "AXIsEditable": False},
            {"AXValue": True},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True, "AXEditable": False},
            {"AXValue": True},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextField", "AXEnabled": 0},
            {"AXValue": True},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {
                "AXRole": "AXTextField",
                "AXEnabled": True,
                "AXSubrole": "AXSecureTextField",
            },
            {"AXValue": True},
            {},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextField"},
            {"AXValue": True},
            {"AXEnabled": -25204},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextField", "AXEnabled": True},
            {"AXValue": True},
            {"AXSubrole": -25204},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextField", "AXEnabled": True},
            {"AXValue": True},
            {"AXIsEditable": -25204},
            True,
            True,
        ),
        (
            "Command+Backspace",
            {"AXRole": "AXTextField", "AXEnabled": True},
            {"AXValue": True},
            {"AXEditable": -25204},
            True,
            True,
        ),
        ("Command+Backspace", {}, {}, {}, False, True),
        # Backspace deletes the selected message of a mail app or file, as Delete does.
        (
            "Backspace",
            {"AXRole": "AXTextArea", "AXEnabled": True},
            {"AXSelectedText": True},
            {},
            True,
            False,
        ),
        ("Backspace", {"AXRole": "AXTable", "AXEnabled": True}, {}, {}, True, True),
        ("Backspace", {}, {}, {}, False, True),
    ],
)
def test_macos_backspace_asks_only_outside_text_field(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    attrs: dict[str, object],
    settable: dict[str, bool],
    errors: dict[str, int],
    has_focus: bool,
    asks: bool,
) -> None:
    """Backspace, alone or with Command, must not prompt in editable macOS text fields but must fail closed outside them."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    focused = object() if has_focus else None

    def fake_copy_attribute(element, name: str, out) -> tuple[int, object]:
        if name in errors:
            return errors[name], None
        if name in attrs:
            return ax.AX.kAXErrorSuccess, attrs[name]
        return ax.AX.kAXErrorAttributeUnsupported, None

    def fake_settable(element, name: str, out) -> tuple[int, bool]:
        if name in settable:
            return ax.AX.kAXErrorSuccess, settable[name]
        return ax.AX.kAXErrorAttributeUnsupported, False

    monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", fake_copy_attribute)
    monkeypatch.setattr(ax.AX, "AXUIElementIsAttributeSettable", fake_settable)
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(page, "focus", lambda current: focused)
    confirm = AsyncMock(return_value=False)

    async def run() -> None:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        allowed = await runner.allowed({"action": "key", "key": key}, target, focused)
        assert allowed is (not asks)
        assert confirm.await_count == int(asks)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "change,error_match",
    [
        ("moved_during_check", "Keyboard focus changed"),
        ("moved_during_read_stop", "Keyboard focus changed"),
        ("readonly_during_check", "Keyboard focus changed"),
        ("foreground_changed", "Foreground window or display changed"),
        ("stop_during_check", "Action interrupted by user input"),
        ("speech_during_check", "Action interrupted by user input"),
        ("user_input", "Action interrupted by user input"),
        ("confirmed_finder", ""),
    ],
)
def test_macos_exempted_command_backspace_revalidates_text_focus_before_keypress(
    quartz_page, monkeypatch: pytest.MonkeyPatch, change: str, error_match: str
) -> None:
    """An unconfirmed Command+Backspace must recheck text focus, foreground and stop state before keypress."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, log = quartz_page
    page.pointer_bar = None
    editor = object()
    finder = object()
    current = finder if change == "confirmed_finder" else editor
    editable = change != "confirmed_finder"
    attrs = {
        editor: {"AXRole": "AXTextArea", "AXEnabled": True},
        finder: {"AXRole": "AXOutline", "AXEnabled": True},
    }

    def fake_copy_attribute(element, name: str, out) -> tuple[int, object]:
        element_attrs = attrs.get(element, {})
        if name in element_attrs:
            return ax.AX.kAXErrorSuccess, element_attrs[name]
        return ax.AX.kAXErrorAttributeUnsupported, None

    def fake_settable(element, name: str, out) -> tuple[int, bool]:
        if element is editor and name == "AXSelectedText":
            return ax.AX.kAXErrorSuccess, editable
        return ax.AX.kAXErrorAttributeUnsupported, False

    monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", fake_copy_attribute)
    monkeypatch.setattr(ax.AX, "AXUIElementIsAttributeSettable", fake_settable)
    stopped = asyncio.Event()
    may_act = asyncio.Event()
    may_act.set()
    stop_scheduled = False

    def fake_ax_focus(pid: int):
        nonlocal stop_scheduled
        if not stop_scheduled:
            if change == "user_input":
                stop_scheduled = True
                page.monitor.generation += 1
            elif change == "stop_during_check":
                stop_scheduled = True
                asyncio.get_running_loop().call_soon(stopped.set)
            elif change == "speech_during_check":
                stop_scheduled = True
                asyncio.get_running_loop().call_soon(may_act.clear)
        return current

    monkeypatch.setattr(ax, "focus", fake_ax_focus)

    def fake_check(checked_target, window: bool = True) -> None:
        nonlocal current, editable
        if change == "foreground_changed":
            raise PlaywrightError(
                "Foreground window or display changed; action cancelled"
            )
        elif change == "moved_during_check":
            current = finder
        elif change == "readonly_during_check":
            editable = False

    page.check = fake_check
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(page, "focus", lambda current_target: current)

    async def sleep_with_focus_shift(seconds: float) -> None:
        nonlocal current
        await REAL_SLEEP(0)
        if seconds == macos.READ_STOP_S and change == "moved_during_read_stop":
            current = finder

    monkeypatch.setattr(asyncio, "sleep", sleep_with_focus_shift)
    confirm = AsyncMock(return_value=True)
    action = {"action": "key", "key": "Command+Backspace"}

    async def run() -> None:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act = may_act
        runner.stopped = stopped
        assert await runner.allowed(action, target, current)
        if change == "confirmed_finder":
            assert confirm.await_count == 1
            assert runner.approved_desktop_text_focus is None
            await page.act(
                target,
                action,
                may_act=may_act,
                stopped=stopped,
                expected_hits=runner.approved_desktop_hits,
                expected_text_focus=runner.approved_desktop_text_focus,
            )
            assert "key" in log
        else:
            assert confirm.await_count == 0
            assert runner.approved_desktop_text_focus is editor
            with pytest.raises(PlaywrightError, match=error_match):
                await page.act(
                    target,
                    action,
                    may_act=may_act,
                    stopped=stopped,
                    expected_hits=runner.approved_desktop_hits,
                    expected_text_focus=runner.approved_desktop_text_focus,
                )
            assert "key" not in log

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "key,label,asks",
    [
        ("NumpadEnter", "Pay", True),
        (" NumpadEnter ", "Delete forever", True),
        ("NumpadEnter", "Cancel", False),
    ],
)
def test_macos_numpad_enter_checks_focused_control_for_confirmation(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    label: str,
    asks: bool,
) -> None:
    """Bare NumpadEnter on macOS must inspect the focused control before activating Pay or Delete forever."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    focused = object()
    monkeypatch.setattr(ax, "focus", lambda pid: focused)
    monkeypatch.setattr(ax, "pressed_labels", lambda element: [label])
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(page, "focus", lambda current: focused)
    confirm = AsyncMock(return_value=False)

    async def run() -> None:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        allowed = await runner.allowed({"action": "key", "key": key}, target, focused)
        assert allowed is (not asks)
        assert confirm.await_count == int(asks)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_press_timeout_never_retries_as_a_coordinate_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ax, "hit", lambda x, y: 1)
    monkeypatch.setattr(ax, "attribute", lambda element, key: True)
    monkeypatch.setattr(ax, "label", lambda element: "Enable demo")
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: ax.AX.kAXErrorCannotComplete,
    )
    control = ax.Control(
        element=1, name="Enable demo", role="checkbox", rect=(0, 0, 100, 100), state=""
    )
    with pytest.raises(PlaywrightError, match="AXPress"):
        ax.press_control(control, 50, 50, False)


def test_macos_desktop_overlaps_capture_and_cancels_sibling_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def done_deltas(
        client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        yield "done ok\n"

    async def verify() -> None:
        screenshot_entered = asyncio.Event()
        elements_entered = asyncio.Event()
        fail_screenshot = False
        elements_cancelled = asyncio.Event()

        @dataclass
        class RendezvousMacPage:
            image_size: tuple[int, int] = (1280, 800)
            size: tuple[int, int] = (1280, 800)
            display_id: int = 1

            def foreground(self) -> "RendezvousMacPage":
                return self

            def focus(self, target: "RendezvousMacPage") -> int:
                return 1

            async def screenshot(
                self, target: "RendezvousMacPage | None" = None
            ) -> bytes:
                screenshot_entered.set()
                if fail_screenshot:
                    await elements_entered.wait()
                    raise RuntimeError("capture failed")
                else:
                    await asyncio.wait_for(elements_entered.wait(), timeout=0.5)
                    return b"mac-shot"

            async def page_ready(self, target) -> bool:
                return False

            async def elements(
                self, target: "RendezvousMacPage"
            ) -> list[dict[str, str]]:
                elements_entered.set()
                if fail_screenshot:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        elements_cancelled.set()
                        raise
                else:
                    await asyncio.wait_for(screenshot_entered.wait(), timeout=0.5)
                return [{"role": "button", "name": "Save"}]

            def apps_on_other_screens(self) -> list[str]:
                return []

            async def title(self) -> str:
                return "TextEdit"

        mac_page = RendezvousMacPage()
        mac_agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([mac_page]),
            AsyncMock(),
            AsyncMock(return_value=True),
        )
        mac_agent.may_act.set()
        monkeypatch.setattr(mac_agent, "deltas", done_deltas)
        patch_all(monkeypatch, "executor", "DESKTOP", True)
        patch_all(monkeypatch, "executor", "MACOS", True)
        patch_all(monkeypatch, "executor", "STYLE", "line")

        mac_result = await asyncio.wait_for(mac_agent.run("Check overlap"), timeout=1.0)
        assert mac_result == "ok"
        assert mac_agent.table == [{"role": "button", "name": "Save"}]

        screenshot_entered.clear()
        elements_entered.clear()
        fail_screenshot = True
        with pytest.raises(RuntimeError, match="capture failed"):
            await asyncio.wait_for(mac_agent.run("Check cleanup"), timeout=1.0)
        assert elements_cancelled.is_set()

    asyncio.run(verify())


def test_windows_desktop_overlaps_line_capture_checks_fence_and_skips_tools_uia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def done_deltas(
        client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        yield "done ok\n"

    async def verify() -> None:
        win_screenshot_entered = asyncio.Event()
        win_elements_entered = asyncio.Event()
        windows_elements_calls = 0
        foreground_handles = iter((101, 202, 202, 202))

        @dataclass
        class RendezvousWindowsPage:
            def foreground(self) -> int:
                return next(foreground_handles, 202)

            async def wait_for_load_state(self, state: str, timeout: float = 0) -> None:
                return None

            async def screenshot(
                self, type: str = "jpeg", quality: int = 70, timeout: float = 0
            ) -> bytes:
                win_screenshot_entered.set()
                if executor_options.STYLE != "tools":
                    await asyncio.wait_for(win_elements_entered.wait(), timeout=0.5)
                else:
                    pass
                return b"win-shot"

            async def elements(self) -> list[dict[str, str]]:
                nonlocal windows_elements_calls
                windows_elements_calls += 1
                win_elements_entered.set()
                await asyncio.wait_for(win_screenshot_entered.wait(), timeout=0.5)
                return [{"role": "button", "name": f"Call-{windows_elements_calls}"}]

            def apps_on_other_screens(self) -> list[str]:
                return []

            async def title(self) -> str:
                return "Notepad"

        win_page = RendezvousWindowsPage()
        line_agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([win_page]),
            AsyncMock(),
            AsyncMock(return_value=True),
        )
        line_agent.may_act.set()
        monkeypatch.setattr(line_agent, "deltas", done_deltas)
        patch_all(monkeypatch, "executor", "DESKTOP", True)
        patch_all(monkeypatch, "executor", "MACOS", False)
        patch_all(monkeypatch, "executor", "STYLE", "line")

        line_result = await asyncio.wait_for(
            line_agent.run("Windows line"), timeout=1.0
        )
        assert line_result == "ok"
        assert windows_elements_calls == 2
        assert line_agent.table == [{"role": "button", "name": "Call-2"}]

        windows_elements_calls = 0
        answer_chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "answer",
                                    "arguments": '{"content":"ok"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        sse_body = "data: " + json.dumps(answer_chunk) + "\n\ndata: [DONE]\n\n"
        monkeypatch.setattr(httpx.AsyncClient, "send", ORIGINAL_ASYNC_SEND)
        tools_client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=sse_body)
            )
        )
        tools_agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([win_page]),
            AsyncMock(),
            AsyncMock(return_value=True),
        )
        tools_agent.may_act.set()
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        with patch.object(httpx, "AsyncClient", return_value=tools_client):
            tools_result = await asyncio.wait_for(
                tools_agent.run("Windows tools"), timeout=1.0
            )
        assert tools_result == "ok"
        assert windows_elements_calls == 0

    asyncio.run(verify())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")
def test_a_select_line_on_the_windows_desktop_fails_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The desktop prompt has no select, yet the line was accepted, and the error it ran into ended the task."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    page = Mock(spec=windows_desktop.DesktopPage)
    page.mouse = Mock()
    page.foreground.return_value = 7
    page.title = AsyncMock(return_value="Editor")
    page.elements = AsyncMock(return_value=[])
    page.screenshot = AsyncMock(return_value=white_frame())
    page.wait_for_load_state = AsyncMock()
    page.focused_label = AsyncMock(return_value="")
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        yield "select 500 300 Large\n" if len(texts) == 1 else "done fixed"

    monkeypatch.setattr(Executor, "deltas", deltas)

    async def run() -> str | None:
        runner = Executor(
            "", "local", Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
        )
        runner.may_act.set()
        return await asyncio.wait_for(runner.run("request"), timeout=30)

    assert asyncio.run(run()) == "fixed"
    assert (
        "select 500 300 Large   FAILED: there is no select on the desktop" in texts[1]
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Quartz drag")
def test_macos_drag_maps_control_center_and_aborts_on_user_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert executor_actions.parse_action("drag #2 800 500 Move card") == {
        "action": "drag",
        "id": 2,
        "to_x": 800,
        "to_y": 500,
    }

    calls: list[tuple[float, float, float, float]] = []

    async def fake_drag(
        start_x: float, start_y: float, end_x: float, end_y: float, before_press
    ) -> None:
        await before_press()
        calls.append((start_x, start_y, end_x, end_y))

    monkeypatch.setattr(macos, "drag", fake_drag)
    monitor = Mock(generation=3)
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.clicked = {}
    page.monitor = monitor
    page.hidden_process_id = None
    monkeypatch.setattr(page, "check", lambda current_target: None)
    target = macos.Target(7, 9, (0, 0, 1000, 800), 1, (0, 0, 1000, 800), 3)

    asyncio.run(
        page.act(
            target,
            {"action": "drag", "x": 200, "y": 250, "to_x": 700, "to_y": 500},
        )
    )
    assert calls == [(200, 200, 700, 400)]

    monitor.generation = 4
    with pytest.raises(PlaywrightError, match="interrupted by user"):
        asyncio.run(
            page.act(
                target,
                {"action": "drag", "x": 200, "y": 250, "to_x": 700, "to_y": 500},
            )
        )
    assert calls == [(200, 200, 700, 400)]


@dataclass(frozen=True)
class LargeDisplay:
    """A 2560-point wide display, captured 1280 pixels wide as every Mac display is."""

    size: tuple[int, int] = (2560, 1440)
    image_size: tuple[int, int] = (1280, 720)
    display_id: int = 1

    def point(self, x: int, y: int) -> tuple[float, float]:
        return x / 1000 * self.size[0], y / 1000 * self.size[1]

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            point[0] * self.image_size[0] / self.size[0],
            point[1] * self.image_size[1] / self.size[1],
        )


@dataclass
class ButtonDesktop(Desktop):
    """One window with a small button in the middle, whose label the app can change."""

    label: str = "Save"
    captured: list[LargeDisplay | None] = field(default_factory=list)
    moved: bool = False

    def in_place(self, target: LargeDisplay, control: dict, action: dict) -> bool:
        assert control["name"] == "Save"
        return not self.moved

    def foreground(self) -> LargeDisplay:
        return LargeDisplay()

    async def screenshot(self, *, target: LargeDisplay | None = None) -> bytes:
        self.captured.append(target)
        image = Image.new("RGB", (2560, 1440), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((1240, 708, 1320, 732), fill="#eee", outline="#888")
        draw.text(
            (1280, 720),
            self.label,
            fill="black",
            font=ImageFont.load_default(13),
            anchor="mm",
        )
        buffer = io.BytesIO()
        image.resize((1280, 720)).save(buffer, "JPEG", quality=70)
        return buffer.getvalue()

    async def page_ready(self, target) -> bool:
        return False

    async def elements(self, target: LargeDisplay) -> list[dict]:
        rect = (1240, 708, 1320, 732)
        return [{"role": "button", "name": "Save", "state": "", "rect": rect}]

    async def act(
        self, target: LargeDisplay, action: dict, control: dict | None = None, **kwargs
    ) -> None:
        self.actions.append(self.label)


@pytest.mark.parametrize(
    "line,changed,pressed",
    [
        ("click 500 500 Save", False, ["Save"]),
        ("click 500 500 Save", True, []),
        ("drag 500 500 700 500 card", True, []),
        ("drag #1 700 500", True, []),
        # A control from the list is checked by its accessibility element when it is clicked.
        ("click #1", True, ["Pay"]),
        # With a held key the pointer clicks the old place, so the window is checked first.
        ("click Shift #1", False, ["Save"]),
        ("click Shift #1", True, []),
    ],
)
def test_an_action_in_a_window_whose_content_changed_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
    desktop: Desktop,
    line: str,
    changed: bool,
    pressed: list[str],
) -> None:
    page = ButtonDesktop()
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        if len(texts) == 1:
            if changed:
                # The same window shows something else by the time the model has answered.
                page.label = "Pay"
            yield f"{line}\n"
        else:
            yield "done looked again"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("save it")) == "looked again"
    assert page.actions == pressed
    assert ("SKIPPED" in texts[1]) == (not pressed)
    # Every capture is of the display the step was planned on.
    assert set(page.captured) == {LargeDisplay()}


@dataclass
class ListDesktop(ButtonDesktop):
    """Each click moves the listed button away without changing a pixel under the click."""

    async def act(
        self, target: LargeDisplay, action: dict, control: dict | None = None, **kwargs
    ) -> None:
        await super().act(target, action, control)
        self.moved = True


@pytest.mark.parametrize(
    "reply,pressed",
    [
        ("click 500 500 Save\nclick 500 500 Save", 1),
        ("click Shift #1\nclick Shift #1", 1),
        # No listed control there, so there is nothing to ask.
        ("click 500 500 Save\nclick 100 100 blank", 2),
    ],
)
def test_a_later_click_on_a_listed_control_that_moved_is_skipped(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, reply: str, pressed: int
) -> None:
    page = ListDesktop()
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        yield f"{reply}\n" if len(texts) == 1 else "done looked again"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("archive two")) == "looked again"
    assert len(page.actions) == pressed
    assert ("SKIPPED" in texts[1]) == (pressed == 1)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
@pytest.mark.parametrize(
    "name,rect,expected",
    [
        ("Archive", (100, 200, 200, 230), True),
        ("Archive", (100, 230, 200, 260), False),  # the row moved down
        ("Delete", (100, 200, 200, 230), False),  # a reused row shows another control
        ("", None, False),  # gone
    ],
)
def test_a_listed_control_is_asked_where_it_is(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    rect: tuple[int, int, int, int] | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(ax, "label", lambda element: name)
    monkeypatch.setattr(ax, "bounds", lambda element: rect)
    assert ax.in_place({"name": "Archive", "element": "row"}, 150, 215) == expected


@pytest.mark.parametrize("line", ["click 500 500 Save", "click #1"])
def test_the_note_about_a_changed_window_leaves_out_the_old_place(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, line: str
) -> None:
    page = ButtonDesktop()
    texts: list[str] = []
    monkeypatch.setattr(
        page, "foreground", lambda: LargeDisplay(display_id=1 + len(texts))
    )

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        # Another window is in front as soon as the model has seen this one.
        texts.append(text)
        yield f"{line}\n" if len(texts) == 1 else "done looked again"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("save it")) == "looked again"
    assert page.actions == []
    assert "the active window changed before click" in texts[1]
    assert "write done" in texts[1]  # the way out when the target is gone
    assert line not in texts[1]


@pytest.mark.parametrize("macos", [True, False])
@pytest.mark.parametrize(
    "lines,typed",
    [
        ("type milk\nkey Control+s", True),
        ("type milk\nkey Tab\nkey Control+s", True),
        # A key that ends the step on purpose (Enter) is not used here: the lines after it are dropped, not skipped.
        ("key Escape\nkey Control+s", False),
    ],
)
def test_the_note_about_a_changed_window_says_what_was_typed_before_it(
    monkeypatch: pytest.MonkeyPatch,
    desktop: Desktop,
    lines: str,
    typed: bool,
    macos: bool,
) -> None:
    class Editor(ButtonDesktop):
        def foreground(self) -> LargeDisplay:
            return LargeDisplay(display_id=self.window)

        async def elements(self, target=None) -> list[dict]:
            return []

        async def focused_label(self) -> str:
            return "Text"

        async def act(self, target, action, control=None, **kwargs) -> None:
            # Another application comes to the front after the line before the last.
            if action["action"] != "type" or lines.count("\n") == 1:
                self.window += 1

    page, texts = Editor(), []

    async def capture(self) -> bytes:
        return await page.screenshot()

    async def execute(self, action: dict) -> None:
        await page.act(None, action)

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        yield f"{lines}\n" if len(texts) == 1 else "done looked again"

    patch_all(monkeypatch, "executor", "MACOS", macos)
    monkeypatch.setattr(Executor, "screenshot", capture)
    monkeypatch.setattr(Executor, "execute", execute)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    asyncio.run(runner.run("write milk and save"))
    assert "the active window changed before key" in texts[1]
    assert ("'milk' was typed before that" in texts[1]) == typed
    assert ("was typed before that" in texts[1]) == typed


@pytest.mark.parametrize("line", ["type hello", "enter"])
@pytest.mark.parametrize("settles", [True, False])
def test_the_focus_moving_away_costs_one_more_look_not_the_request(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, line: str, settles: bool
) -> None:
    page = ButtonDesktop()
    texts: list[str] = []
    focus = ["first field"]
    monkeypatch.setattr(page, "focus", lambda target: focus[0])

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        if len(texts) == 1 or not settles:
            focus[0] = f"field after look {len(texts)}"
        yield f"{line}\n" if len(texts) < 3 else "done sent"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    if settles:
        assert asyncio.run(runner.run("say hello")) == "sent"
        assert len(page.actions) == 1
        assert "the keyboard focus changed before" in texts[1]
    else:
        # The focus never rests: give up as before instead of looking until the steps run out.
        with pytest.raises(PlaywrightError, match="Keyboard focus changed"):
            asyncio.run(runner.run("say hello"))
        assert len(texts) == 2 and page.actions == []


def white_frame() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (1280, 1024), "white").save(output, "JPEG")
    return output.getvalue()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "answer,again",
    [("kAXErrorCannotComplete", True), ("kAXErrorInvalidUIElement", False)],
)
def test_a_press_the_app_did_not_answer_is_not_reported_as_failed(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, answer: str, again: bool
) -> None:
    """A button that opens a dialog often answers too late, after it has sent the mail."""
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        yield "ask click #1\nenter\n" if len(texts) < 3 else "done sent"

    async def act(target, action: dict, control: dict | None = None, **kwargs) -> None:
        desktop.actions.append(action["action"])
        ax.press_control(control, 50, 50, False)

    async def elements(target) -> list[dict]:
        return [
            {
                "role": "button",
                "name": "Send",
                "state": "",
                "rect": (0, 0, 100, 100),
                "element": 1,
            }
        ]

    monkeypatch.setattr(ax, "hit", lambda x, y: 1)
    monkeypatch.setattr(ax, "attribute", lambda element, key: True)
    monkeypatch.setattr(ax, "label", lambda element: "Send")
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(
        ax.AX, "AXUIElementPerformAction", lambda element, name: getattr(ax.AX, answer)
    )
    monkeypatch.setattr(desktop, "act", act)
    monkeypatch.setattr(desktop, "elements", elements, raising=False)
    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    target = macos.Target(7, 9, (0, 0, 1000, 800), 1, (0, 0, 1000, 800), 3)
    monkeypatch.setattr(desktop, "foreground", lambda: target)
    monkeypatch.setattr(
        desktop, "screenshot", AsyncMock(return_value=white_frame()), raising=False
    )
    monkeypatch.setattr(desktop, "in_place", lambda *_: True, raising=False)
    confirm = AsyncMock(return_value=True)
    runner = Executor("", "local", Tabs([desktop]), AsyncMock(), confirm)
    runner.may_act.set()
    asyncio.run(runner.run("send it"))
    # The Enter planned after the press is not done either way.
    assert desktop.actions == ["click", "click"]
    asked = [call.args[0].get("again", False) for call in confirm.await_args_list]
    assert asked == [False, again]
    assert ("may have been done" in texts[1]) == again
    assert ("FAILED" in texts[1]) != again


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_a_button_that_was_never_pressed_is_a_failed_press(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ax, "hit", lambda x, y: 1)
    monkeypatch.setattr(ax, "attribute", lambda element, key: True)
    monkeypatch.setattr(ax, "label", lambda element: "Send")
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyActionNames",
        lambda element, out: (ax.AX.kAXErrorCannotComplete, None),
    )
    with pytest.raises(PlaywrightError) as caught:
        ax.press_control({"name": "Send", "element": 1}, 50, 50, False)
    assert not isinstance(caught.value, executor_checks.Unanswered)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_text_the_app_did_not_answer_for_may_have_been_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ax.AX, "AXUIElementIsAttributeSettable", lambda element, name, out: (0, True)
    )
    for answer, unsure in (
        (ax.AX.kAXErrorCannotComplete, True),
        (ax.AX.kAXErrorFailure, False),
    ):
        monkeypatch.setattr(
            ax.AX, "AXUIElementSetAttributeValue", lambda element, name, text: answer
        )
        with pytest.raises(PlaywrightError) as caught:
            ax.insert(1, "hello")
        assert isinstance(caught.value, executor_checks.Unanswered) == unsure


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "states,error",
    [
        ([(0, (0, 0))] * 99, "did not enter it"),
        ([(5, (0, 5)), (5, None)], None),
        ([(5, (0, 5)), (None, (0, 5))], None),
        ([(5, (0, 5)), (None, None)], None),  # the app rebuilt the field
        ([(0, (0, 0)), (0, (0, 0)), (5, (5, 0))], None),  # the app is slow
        ([(5, (0, 5)), (5, (5, 0))], None),  # the same text over a selection
        ([(None, None)] * 2, None),  # the app does not say
    ],
)
def test_text_that_does_not_appear_may_still_be_typed(
    quartz_page, monkeypatch: pytest.MonkeyPatch, states: list, error: str | None
) -> None:
    page, target, log = quartz_page
    paste = MagicMock()
    monkeypatch.setattr(ax, "Paste", paste)
    answers = iter(states)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax, "insert", lambda element, text: True)
    monkeypatch.setattr(ax, "text_state", lambda element: next(answers))
    typing = page.act(target, {"action": "type", "text": "hello"})
    if error:
        with pytest.raises(executor_checks.Unanswered, match=error):
            asyncio.run(typing)
    else:
        asyncio.run(typing)
    paste.assert_not_called()
    assert "key" not in log


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "dom_id,way",
    [
        ("name", "paste"),
        ("", "paste"),  # a field of a page without an id
        (None, "insert"),  # the address bar of Safari, or a native app
    ],
)
def test_a_field_of_a_page_in_safari_takes_a_paste(
    quartz_page, monkeypatch: pytest.MonkeyPatch, dom_id: str | None, way: str
) -> None:
    """Safari answers that it inserted the text into the page and drops it."""
    page, target, log = quartz_page
    ways = []
    missing = ax.AX.kAXErrorAttributeUnsupported

    def read(element, name, out) -> tuple[int, str | None]:
        value = {"AXRole": "AXTextField", "AXDOMIdentifier": dom_id}.get(name)
        return (missing if value is None else 0), value

    async def wait_for_paste(element, before) -> None:
        ways.append("paste")

    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax, "text_state", lambda element: (None, None))
    monkeypatch.setattr(ax, "selection", lambda element: (0, 0))
    monkeypatch.setattr(ax, "Paste", MagicMock())
    monkeypatch.setattr(ax, "wait_for_paste", wait_for_paste)
    monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", read)
    monkeypatch.setattr(ax, "insert", lambda element, text: not ways.append("insert"))
    asyncio.run(page.act(target, {"action": "type", "text": "小明"}))
    assert ways == [way]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "original,at_paste,length,text,outcome",
    [
        ("Berry", "Berry", 5, "Peach", "paste"),
        ("", "", 0, "123", "paste"),
        ("Berry", "Berry", 5, "Berry", "uncertain"),
        ("Berry", "Peach", 5, "Peach", "inserted"),
        ("Berry", "Berry", 6, "!", "inserted"),
        ("Berry", "Berry", None, "Peach", "unreadable"),
        ("Berry", None, 5, "Peach", "unreadable"),
        (None, "Berry", 5, "Peach", "unreadable"),
    ],
)
def test_typing_after_an_app_drops_the_write(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    original: str | None,
    at_paste: str | None,
    length: int | None,
    text: str,
    outcome: Literal["paste", "inserted", "uncertain", "unreadable"],
) -> None:
    """Numbers accepted the write but left the cell unchanged. A late write must not be pasted twice."""
    page, target, events = quartz_page
    paste = MagicMock()
    write = Mock(return_value=0)
    press = Mock(wraps=macos.keypress)

    def read(element: int, name: str, out: None) -> tuple[int, str | int | None]:
        preparing_paste = paste.return_value.__enter__.called
        if name == "AXValue":
            value = at_paste if preparing_paste else original
            if value is None:
                return ax.AX.kAXErrorCannotComplete, None
            else:
                return 0, value
        elif name == "AXNumberOfCharacters":
            return 0, length if preparing_paste else len(original or "")
        else:
            return 0, "AXTextArea" if name == "AXRole" else None

    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(macos, "keypress", press)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", read)
    monkeypatch.setattr(
        ax.AX, "AXUIElementIsAttributeSettable", lambda element, name, out: (0, True)
    )
    monkeypatch.setattr(ax.AX, "AXUIElementSetAttributeValue", write)
    monkeypatch.setattr(ax, "Paste", paste)
    typing = page.act(target, {"action": "type", "text": text})
    if outcome in ("unreadable", "uncertain"):
        error = "not repeating" if length is None else "did not enter it"
        with pytest.raises(executor_checks.Unanswered, match=error):
            asyncio.run(typing)
    else:
        asyncio.run(typing)
    write.assert_called_once_with(1, "AXSelectedText", text)
    if outcome == "paste":
        paste.assert_called_once_with(text)
        press.assert_called_once_with("Command+v")
        assert events.count("key") == 1
    else:
        press.assert_not_called()
        assert "key" not in events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("interrupt", ["stop", "pause", "focus", "queued stop"])
def test_typing_interrupted_while_waiting_for_a_write(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    interrupt: Literal["stop", "pause", "focus", "queued stop"],
) -> None:
    """A stop or a focus change during a slow write must cancel the fallback paste."""
    page, target, events = quartz_page
    stopped, may_act = asyncio.Event(), asyncio.Event()
    may_act.set()
    focus = Mock(return_value=1)
    paste = MagicMock()

    async def pause(seconds: float) -> None:
        if interrupt == "queued stop":
            await REAL_SLEEP(0)
        elif seconds == macos.READ_STOP_S:
            return
        elif interrupt == "stop":
            stopped.set()
        elif interrupt == "pause":
            may_act.clear()
        else:
            focus.return_value = 2

    def prepare_paste() -> MagicMock:
        asyncio.get_running_loop().call_soon(stopped.set)
        return paste.return_value

    if interrupt == "queued stop":
        paste.return_value.__enter__.side_effect = prepare_paste
    else:
        pass
    monkeypatch.setattr(asyncio, "sleep", pause)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(ax, "focus", focus)
    monkeypatch.setattr(ax, "insert", lambda element, text: True)
    monkeypatch.setattr(ax, "text_state", lambda element: (5, (0, 5)))
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyAttributeValue",
        lambda element, name, out: (0, "Berry" if name == "AXValue" else None),
    )
    monkeypatch.setattr(ax, "Paste", paste)
    with pytest.raises(PlaywrightError, match="interrupted|focus changed"):
        asyncio.run(
            page.act(
                target,
                {"action": "type_text", "text": "Pear"},
                may_act=may_act,
                stopped=stopped,
            )
        )
    if interrupt == "queued stop":
        paste.return_value.__exit__.assert_called_once()
    else:
        paste.assert_not_called()
    assert "key" not in events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "action_kind,role,initial_focus",
    [
        ("type", "AXTextField", "first"),
        ("type_text", "AXCell", "first"),
        ("type_text", "AXTextField", None),
        ("type_text", "AXCell", "second"),
    ],
)
def test_typing_keeps_the_field_checked_before_dispatch(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    action_kind: str,
    role: str,
    initial_focus: str | None,
) -> None:
    """A focus shift in the same window during the stop check redirected text to another field."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, events = quartz_page
    focus = Mock(return_value=initial_focus)
    paste = MagicMock()
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
    monkeypatch.setattr(ax, "Paste", paste)
    monkeypatch.setattr(ax, "focus", focus)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyAttributeValue",
        lambda element, name, out: (0, role if name == "AXRole" else None),
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementIsAttributeSettable",
        lambda element, name, out: (0, role == "AXTextField"),
    )

    async def pause(seconds: float) -> None:
        if seconds == macos.READ_STOP_S:
            focus.return_value = "second"
        else:
            pass

    monkeypatch.setattr(asyncio, "sleep", pause)
    runner = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    action = {"action": action_kind, "text": "hello"}

    async def type_text() -> None:
        assert await runner.allowed(action, target, page.focus(target))
        await page.act(
            target,
            action,
            expected_hits=runner.approved_desktop_hits,
            expected_text_focus=runner.approved_desktop_text_focus,
        )

    if initial_focus != "second":
        error = "No focused text target" if initial_focus is None else "focus changed"
        with pytest.raises(PlaywrightError, match=error):
            asyncio.run(type_text())
        paste.assert_not_called()
        assert "key" not in events
    else:
        asyncio.run(type_text())
        paste.assert_called_once_with("hello")
        assert events.count("key") == 1


class RebuiltField:
    """A page whose rebuild replaces its text field with a new element, as React does when a key of the field changes."""

    def __init__(self, change: dict[str, FieldValue]) -> None:
        self.change = change
        self.focused = "field 0"
        self.elements = {
            "field 0": {
                "AXRole": "AXTextField",
                "AXDescription": None if "unnamed_before" in change else "Search",
                "AXValue": None if "unreadable_before" in change else "draft",
                "AXWindow": "window",
                "AXParent": "page",
                "rect": (10, 10, 90, 30),
                "writable": True,
            },
            "page": {"AXRole": "AXWebArea", "AXURL": "https://shop.test/"},
            "reloaded page": {"AXRole": "AXWebArea", "AXURL": "https://shop.test/"},
        }

    def rebuild(self) -> None:
        old = self.focused
        self.focused = f"field {int(old.split()[1]) + 1}"
        self.elements[self.focused] = {**self.elements[old], **self.change}
        if "AXURL" in self.change:
            self.elements["page"]["AXURL"] = self.change["AXURL"]
        else:
            pass
        if "old_stays" not in self.change:
            self.elements[old] = None
        else:
            pass

    def read(self, element: str, name: str, out: None) -> tuple[int, FieldValue]:
        if self.elements[element] is None and "old_is_slow" in self.change:
            return ax.AX.kAXErrorCannotComplete, None
        elif self.elements[element] is None:
            return ax.AX.kAXErrorInvalidUIElement, None
        else:
            value = self.elements[element].get(name)
            return (ax.AX.kAXErrorNoValue if value is None else 0), value

    def read_focus(self, pid: int) -> str:
        if "rebuilt_again" in self.change and self.focused != "field 0":
            self.rebuild()
        else:
            pass
        return self.focused

    def install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        page: macos.DesktopPage,
        target: macos.Target,
    ) -> None:
        patch_all(monkeypatch, "executor", "DESKTOP", True)
        patch_all(monkeypatch, "executor", "MACOS", True)
        monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
        monkeypatch.setattr(page, "foreground", lambda: target)
        monkeypatch.setattr(ax, "focus", self.read_focus)
        monkeypatch.setattr(
            ax, "bounds", lambda element: self.elements[element]["rect"]
        )
        monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", self.read)
        monkeypatch.setattr(
            ax.AX,
            "AXUIElementIsAttributeSettable",
            lambda element, name, out: (0, self.elements[element]["writable"]),
        )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("moment", ["approval", "typing", "paste"])
@pytest.mark.parametrize(
    "change,types",
    [
        ({}, True),
        ({"AXSubrole": "AXSearchField"}, True),
        ({"rebuilt_again": True}, True),
        ({"old_stays": True}, False),
        ({"old_is_slow": True}, False),
        ({"AXDescription": "Recipient"}, False),
        ({"AXDescription": None, "unnamed_before": True}, False),
        ({"AXValue": "draft for another person"}, False),
        ({"unreadable_before": True}, False),
        ({"AXRole": "AXTextArea"}, False),
        ({"rect": (10, 60, 90, 80)}, False),
        ({"AXWindow": "other window"}, False),
        ({"AXURL": "https://shop.test/pay"}, False),
        ({"AXParent": "reloaded page"}, False),
        ({"AXSubrole": "AXSecureTextField"}, False),
        ({"writable": False}, False),
    ],
)
def test_typing_goes_on_in_a_field_that_its_page_rebuilt(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, FieldValue],
    types: bool,
    moment: str,
) -> None:
    """A search box that opened its suggestions and rebuilt itself was never typed into: every look ended in a changed focus."""
    page, target, events = quartz_page
    field = RebuiltField(change)
    field.install(monkeypatch, page, target)
    paste = MagicMock()
    paste.return_value.__enter__.side_effect = (
        lambda: (field.rebuild() if moment == "paste" else None) or Mock()
    )
    monkeypatch.setattr(ax, "Paste", paste)
    runner = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    action = {"action": "type", "text": "hello"}

    async def type_text() -> dict[str, FieldValue]:
        focus = page.focus(target)
        if moment == "approval":
            field.rebuild()
        else:
            pass
        assert await runner.allowed(action, target, focus)
        if moment == "typing":
            field.rebuild()
        else:
            pass
        return await page.act(
            target,
            action,
            expected_hits=runner.approved_desktop_hits,
            expected_text_focus=runner.approved_desktop_text_focus,
            accept_rebuilt_field=runner.approved_rebuilt_field,
        )

    if types:
        assert asyncio.run(type_text()) == {"typed_in_rebuilt_field": True}
    else:
        with pytest.raises(PlaywrightError):
            asyncio.run(type_text())
    assert events.count("key") == types


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "action,change,goes_on",
    [
        ({"action": "enter"}, {}, True),
        ({"action": "enter"}, {"AXValue": ""}, False),
        ({"action": "enter"}, {"AXValue": "draft for another person"}, False),
        ({"action": "enter"}, {"unreadable_before": True}, False),
        ({"action": "enter"}, {"AXValue": "draft", "typed_since": True}, False),
        ({"action": "key", "key": "Tab"}, {}, False),
        ({"action": "press_key", "key": "Down"}, {}, False),
        ({"action": "hold", "key": "Down", "ms": 100}, {}, False),
        ({"action": "enter", "ask": True}, {}, False),
        ({"action": "type", "text": "hello", "ask": True}, {}, False),
    ],
)
def test_a_rebuilt_field_gets_no_enter_meant_for_another_conversation(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    action: dict[str, str | int | bool],
    change: dict[str, FieldValue],
    goes_on: bool,
) -> None:
    """A chat that opened another conversation at the same address got the Enter, or the confirmed message, for the first."""
    page, target, _ = quartz_page
    field = RebuiltField(change)
    field.install(monkeypatch, page, target)
    monkeypatch.setattr(page, "action_hits", AsyncMock(return_value=()))
    asks = "ask" in action

    async def confirm(question: dict[str, str | int | bool]) -> bool:
        field.rebuild()
        return True

    runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
    runner.may_act.set()

    async def approve() -> bool:
        focus = page.focus(target)
        if "typed_since" in change:
            field.elements[focus]["AXValue"] = "draft hello"
            focus = page.focus(target)
        else:
            pass
        if not asks:
            field.rebuild()
        else:
            pass
        return await runner.allowed(action, target, focus)

    if goes_on:
        assert asyncio.run(approve())
    else:
        with pytest.raises(PlaywrightError, match="Keyboard focus changed"):
            asyncio.run(approve())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_confirmed_text_is_not_typed_into_a_field_rebuilt_after_the_answer(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, target, events = quartz_page
    field = RebuiltField({})
    field.install(monkeypatch, page, target)
    monkeypatch.setattr(ax, "Paste", MagicMock())
    runner = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock(return_value=True))
    runner.may_act.set()
    action = {"action": "type", "text": "hello", "ask": True}

    async def type_text() -> None:
        assert await runner.allowed(action, target, page.focus(target))
        field.rebuild()
        await page.act(
            target,
            action,
            expected_text_focus=runner.approved_desktop_text_focus,
            accept_rebuilt_field=runner.approved_rebuilt_field,
        )

    with pytest.raises(PlaywrightError, match="Keyboard focus changed"):
        asyncio.run(type_text())
    assert "key" not in events


@pytest.mark.parametrize("was_rebuilt", [True, False])
def test_a_reply_that_typed_into_a_rebuilt_field_looks_again_before_it_sends(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, was_rebuilt: bool
) -> None:
    """The rebuilt field of a chat can be another person's, who got the message from the Enter of the same reply."""
    page = ButtonDesktop()
    done_at_look: list[list[str]] = []

    async def act(target: int, action: dict[str, str], *_, **__) -> dict[str, bool]:
        page.actions.append(action["action"])
        return {"typed_in_rebuilt_field": was_rebuilt and action["action"] == "type"}

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        done_at_look.append(page.actions.copy())
        yield "type hello\nenter\n" if len(done_at_look) == 1 else "done looked again"

    monkeypatch.setattr(page, "act", act)
    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    asyncio.run(runner.run("say hello"))
    assert done_at_look[1] == (["type"] if was_rebuilt else ["type", "enter"])


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "chromium,attributes,writable,accepts_paste",
    [
        (True, {"AXRole": "AXWebArea"}, False, False),
        (True, {"AXRole": "AXButton"}, False, False),
        (True, {"AXRole": "AXStaticText"}, False, False),
        (False, {"AXRole": "AXOutline"}, False, False),
        # A spreadsheet selection can accept paste without an editable attribute.
        (True, {"AXRole": "AXCell", "AXSelected": True}, False, True),
        (False, {"AXRole": "AXCell"}, False, True),
        (True, {"AXRole": "AXRow"}, False, True),
        (False, {"AXRole": "AXTable"}, False, True),
        (True, {"AXRole": "AXCell", "AXEditable": True}, False, True),
        (False, {"AXRole": "AXList"}, False, False),
        (True, {"AXRole": "AXTextField"}, False, False),
        (False, {"AXRole": "AXTextField", "AXEditable": False}, False, False),
        (False, {"AXRole": "AXTextArea", "AXEnabled": False}, False, False),
        (True, {"AXRole": "AXTextField"}, True, True),
        (True, {"AXRole": "AXTextArea"}, True, True),
        (False, {"AXRole": "AXTextArea"}, False, True),
        (True, {"AXRole": "AXGroup"}, False, True),
    ],
)
def test_typing_after_a_missed_click(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    chromium: bool,
    attributes: dict[str, str | bool],
    writable: bool,
    accepts_paste: bool,
) -> None:
    """After a missed click, typing into the page sent a paste and reported success."""
    page, target, events = quartz_page
    paste = MagicMock()
    monkeypatch.setattr(ax, "Paste", paste)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: chromium)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    selection = None if attributes["AXRole"] == "AXList" else (0, 0)
    monkeypatch.setattr(ax, "selection", lambda element: selection)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyAttributeValue",
        lambda element, name, out: (0, attributes.get(name)),
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementIsAttributeSettable",
        lambda element, name, out: (0, writable),
    )
    typing = page.act(target, {"action": "type", "text": "534263"})
    if accepts_paste:
        asyncio.run(typing)
        paste.assert_called_once_with("534263")
        assert events.count("key") == 1
    else:
        with pytest.raises(PlaywrightError, match="focus"):
            asyncio.run(typing)
        paste.assert_not_called()
        assert "key" not in events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "role,attribute,failed_reads,answer,accepts_paste",
    [
        ("AXTextField", "AXEnabled", (1,), False, False),
        ("AXTextField", "AXEnabled", (1, 2), False, True),
        ("AXTextField", "AXSubrole", (1,), None, True),
        ("AXTextField", "AXSubrole", (1,), "AXSecureTextField", False),
        ("AXGroup", "AXSubrole", (1, 2), None, False),
        ("AXTextField", "AXSubrole", (2, 3), None, False),
        ("AXTextField", "AXIsEditable", (1,), False, False),
        ("AXTextField", "AXEditable", (1, 2), False, True),
        ("AXWebArea", "AXRole", (1,), "AXWebArea", False),
    ],
)
def test_typing_when_a_field_read_times_out(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    attribute: str,
    failed_reads: tuple[int, ...],
    answer: str | bool | None,
    accepts_paste: bool,
) -> None:
    """A single timed-out accessibility read stopped typing into a writable field."""
    page, target, events = quartz_page
    paste = MagicMock()
    reads = 0

    def read_field(element: int, name: str, out: None) -> tuple[int, str | bool | None]:
        nonlocal reads
        if name == attribute:
            reads += 1
            if reads in failed_reads:
                return ax.AX.kAXErrorCannotComplete, None
            else:
                return 0, answer
        elif name == "AXRole":
            return 0, role
        else:
            return ax.AX.kAXErrorAttributeUnsupported, None

    monkeypatch.setattr(ax, "Paste", paste)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax.AX, "AXUIElementCopyAttributeValue", read_field)
    monkeypatch.setattr(
        ax.AX, "AXUIElementIsAttributeSettable", lambda element, name, out: (0, True)
    )
    typing = page.act(target, {"action": "type", "text": "hello"})
    if accepts_paste:
        asyncio.run(typing)
        paste.assert_called_once_with("hello")
        assert events.count("key") == 1
    else:
        with pytest.raises(PlaywrightError, match="focus|Secure input"):
            asyncio.run(typing)
        assert "key" not in events
        if 1 in failed_reads:
            paste.assert_not_called()
        else:
            paste.assert_called_once_with("hello")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "bundle,chromium",
    [
        ("com.google.Chrome", True),
        ("com.google.chrome.for.testing", True),
        ("com.apple.TextEdit", False),
    ],
)
def test_only_chromium_is_asked_for_its_page_and_waited_for_once(
    quartz_page, monkeypatch: pytest.MonkeyPatch, bundle: str, chromium: bool
) -> None:
    page, target, log = quartz_page
    page.asked, page.building = set(), set()
    app = Mock(processIdentifier=lambda: 1, bundleIdentifier=lambda: bundle)
    monkeypatch.setattr(macos, "front_app", lambda: app)
    monkeypatch.setattr(
        macos.AppKit,
        "NSRunningApplication",
        Mock(runningApplicationWithProcessIdentifier_=lambda pid: app),
    )
    monkeypatch.setattr(Q, "CGWindowListCopyWindowInfo", Mock(return_value=[]))
    monkeypatch.setattr(
        macos, "front_window", Mock(return_value=(target.window, target.bounds))
    )
    monkeypatch.setattr(
        Q, "CGGetActiveDisplayList", Mock(return_value=(0, [target.display_id], 1))
    )
    monkeypatch.setattr(
        Q, "CGDisplayBounds", Mock(return_value=Q.CGRectMake(0, 0, *target.size))
    )
    asked, looks = [], iter([False, False, True])
    monkeypatch.setattr(ax, "attribute", lambda element, name: None)
    monkeypatch.setattr(ax, "ask_for_page", asked.append)
    monkeypatch.setattr(ax, "has_page", lambda pid: next(looks))
    page.foreground(), page.foreground()
    assert asked == ([1] if chromium else [])
    assert asyncio.run(page.page_ready(target)) == chromium
    assert next(looks, "waited") == ("waited" if chromium else False)
    assert not asyncio.run(page.page_ready(target))


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "guesses,then,chromium,same",
    [
        (["button"], "its text", True, True),
        (["page"], "button", True, True),  # the page is only the first guess
        (["its text"], "button", True, True),
        (["button"], "other button", True, False),
        (["button"], "its text", False, False),  # a native app does not guess
        # A control that appears later was not checked for risk.
        (["page"] * 6, "button", True, False),
        (["button"], "page", True, False),
        (["form"], "button", True, True),
        (["form"], "Delete forever", True, False),
    ],
)
def test_the_first_guess_of_a_browser_is_not_a_changed_target(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    guesses: list[str],
    then: str,
    chromium: bool,
    same: bool,
) -> None:
    page, target, log = quartz_page
    page.pointer_bar = None
    parents = {
        "its text": "button",
        "button": "form",
        "Delete forever": "form",
        "form": "page",
        "other button": "page",
    }
    answers = iter(guesses)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: chromium)
    monkeypatch.setattr(ax, "hit", lambda x, y: next(answers, then))
    monkeypatch.setattr(
        ax, "label", lambda element: element if element == "Delete forever" else ""
    )
    roles = {"page": "AXWebArea"}
    monkeypatch.setattr(
        ax,
        "attribute",
        lambda element, name: (parents if name == "AXParent" else roles).get(element),
    )
    click = {"action": "click", "x": 500, "y": 500}

    async def run() -> None:
        hits = await page.action_hits(target, click)
        await page.act(target, click, expected_hits=hits)

    if same:
        asyncio.run(run())
        assert "down" in log
    else:
        with pytest.raises(PlaywrightError, match="Action target changed"):
            asyncio.run(run())
        assert "down" not in log


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "point,asks",
    [
        ("text in Delete forever", True),
        ("icon in Delete forever", True),
        ("Delete forever", True),
        ("text in Save", False),
        ("inside transfer", True),
        ("payment icon", True),
        ("message", False),
        ("subject", False),
        ("permanent", True),
        ("text in the row", False),  # the row is named by its Delete button
        ("text in the page", False),
    ],
)
def test_a_click_on_the_text_in_a_risky_button_asks_first(
    quartz_page, monkeypatch: pytest.MonkeyPatch, point: str, asks: bool
) -> None:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    tree = {
        "inside transfer": ("AXStaticText", "Continue", "transfer"),
        "transfer": ("AXButton", "Transfer", "row"),
        "payment icon": ("AXImage", "", "payment"),
        "payment": ("AXButton", "立即付款", "row"),
        "message": ("AXStaticText", "The memo says pay now", "row"),
        "subject": ("AXLink", "Re: your latest payment", "row"),
        "permanent": ("AXButton", "永久删除", "row"),
        "text in Delete forever": ("AXStaticText", "", "span"),
        "icon in Delete forever": ("AXImage", "Bin", "Delete forever"),
        "span": ("AXGroup", "", "Delete forever"),
        "Delete forever": ("AXButton", "Delete forever", "row"),
        "text in Save": ("AXStaticText", "", "Save"),
        "Save": ("AXButton", "Save", "row"),
        "text in the row": ("AXStaticText", "", "row"),
        "row": ("AXRow", "Draft Delete forever", "page"),
        "text in the page": ("AXStaticText", "", "page"),
        "page": ("AXWebArea", "How to delete a file", "window"),
        "window": ("AXWindow", "How to delete a file", None),
    }
    keys = {"AXRole": 0, "AXTitle": 1, "AXParent": 2}
    monkeypatch.setattr(ax, "hit", lambda x, y: point)
    monkeypatch.setattr(
        ax,
        "attribute",
        lambda element, name: tree[element][keys[name]] if name in keys else None,
    )
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
    monkeypatch.setattr(page, "foreground", lambda: target)
    confirm = AsyncMock(return_value=False)

    async def run() -> bool:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        # The model names something harmless, so only what is at the point can raise the question.
        action = {"action": "click", "element": "the first one", "x": 500, "y": 500}
        return await runner.allowed(action, target)

    assert asyncio.run(run()) != asks
    assert confirm.await_count == asks


CHECKOUT_TREE = {
    "text in Start": ("AXStaticText", "", "Start"),
    "Start": ("AXButton", "Start", "form"),
    "Back": ("AXButton", "Back", "form"),
    "Terms": ("AXLink", "Terms", "form"),
    "field": ("AXTextField", "Email", "form"),
    "radio": ("AXRadioButton", "Express", "form"),
    "dropdown": ("AXPopUpButton", "Country", "form"),
    "text": ("AXStaticText", "You have 10 minutes", "form"),
    "form": ("AXGroup", "Your tickets", "page"),
    "page": ("AXWebArea", "Tickets", "window"),
    "Reload": ("AXButton", "Reload this page", "window"),
    "window": ("AXWindow", "Tickets", None),
}


def show_page(monkeypatch: pytest.MonkeyPatch, url: str | None) -> None:
    keys = {"AXRole": 0, "AXTitle": 1, "AXParent": 2}

    def attribute(element: str, name: str) -> str | None:
        if name == "AXURL":
            return url if element == "page" else None
        return CHECKOUT_TREE[element][keys[name]] if name in keys else None

    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "url,point,asks",
    [
        ("https://checkout.stubhub.com/start", "Start", True),
        ("https://checkout.stubhub.com/start", "text in Start", True),
        *(
            ("https://checkout.stubhub.com/start", point, False)
            for point in (
                "Back",
                "Terms",
                "field",
                "radio",
                "dropdown",
                "text",
                "form",
                "page",
                "Reload",  # the browser's own button
            )
        ),
        ("https://www.stubhub.com/event/1", "Start", False),
        (None, "Start", False),
    ],
)
@pytest.mark.parametrize("kind", ["click", "enter"])
def test_a_button_of_a_checkout_page_asks_first(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    url: str | None,
    point: str,
    asks: bool,
    kind: str,
) -> None:
    # Enter in a field submits it; a click only puts the cursor there.
    asks = asks or (point == "field" and kind == "enter")
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    show_page(monkeypatch, url)
    monkeypatch.setattr(ax, "hit", lambda x, y: point)
    focused = point if kind == "enter" else None
    monkeypatch.setattr(ax, "focus", lambda pid: focused)
    monkeypatch.setattr(page, "foreground", lambda: target)
    confirm = AsyncMock(return_value=False)

    async def run() -> bool:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        action = {"action": kind} | ({"x": 5, "y": 5} if kind == "click" else {})
        return await runner.allowed(action, target, focused)

    assert asyncio.run(run()) != asks
    assert confirm.await_count == asks
    if asks:
        question = confirm.await_args.args[0]
        name = "Email" if point == "field" else "Start"
        assert (question["target"], question["checkout"]) == (name, True)


# Role, name, parent, and the text beside it that names it.
SETTINGS_TREE = {
    "switch": ("AXCheckBox", "", "group", "beside"),
    "new switch": ("AXButton", "", "group", "beside"),
    "unnamed switch": ("AXCheckBox", "", "group", None),
    "beside": ("AXStaticText", "Firewall", "group", None),
    "label": ("AXStaticText", "About", "group", None),
    "tabs": ("AXTabGroup", "", "window", None),
    "group in the tabs": ("AXGroup", "", "tabs", None),
    "switch in the tabs": ("AXCheckBox", "", "group in the tabs", None),
    "options": ("AXButton", "Options…", "group", None),
    "turn off": ("AXButton", "Turn Off…", "group", None),
    "menu": ("AXPopUpButton", "", "group", "format"),
    "format": ("AXStaticText", "Format:", "group", None),
    "group": ("AXGroup", "", "window", None),
    "text in the row": ("AXStaticText", "Firewall", "row", None),
    "row": ("AXRow", "Firewall", "group", None),
    "cell": ("AXCell", "", "row of an app", None),
    "row of an app": ("AXRow", "Terminal", "group", None),
    "cancel": ("AXButton", "Cancel", "group", None),
    "field": ("AXTextField", "Search", "group", None),
    "switch in the cell": ("AXCheckBox", "Terminal", "cell", None),
    "window": ("AXWindow", "Network", None, None),
}


@pytest.fixture
def settings_page(quartz_page, monkeypatch: pytest.MonkeyPatch):
    """Runs an action on SETTINGS_TREE, and returns the names that the user was asked about."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    keys = {"AXRole": 0, "AXTitle": 1, "AXParent": 2, "AXTitleUIElement": 3}

    def ask(
        action: dict,
        point: str | None,
        listed: str | None = None,
        by_number: bool = False,
        app: str = "System Settings",
        title: str = "Network",
        default: str | None = None,
        bundle: str = "",
    ) -> list[str]:
        def attribute(element: str, name: str):
            if name == "AXFocusedWindow":
                return "window"
            elif name == "AXDefaultButton":
                return default
            elif name == "AXSubrole":
                return "AXSwitch" if element == "new switch" else None
            elif name == "AXChildren":
                return [e for e, node in SETTINGS_TREE.items() if node[2] == element]
            elif (element, name) == ("window", "AXTitle"):
                return title
            else:
                return SETTINGS_TREE[element][keys[name]] if name in keys else None

        running = Mock(localizedName=lambda: app, bundleIdentifier=lambda: bundle)
        monkeypatch.setattr(
            macos.AppKit,
            "NSRunningApplication",
            Mock(runningApplicationWithProcessIdentifier_=lambda pid: running),
        )
        monkeypatch.setattr(ax, "attribute", attribute)
        monkeypatch.setattr(ax, "hit", lambda x, y: point)
        monkeypatch.setattr(ax, "focus", lambda pid: point)
        monkeypatch.setattr(page, "foreground", lambda: target)
        confirm = AsyncMock(return_value=True)

        async def run() -> None:
            runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
            runner.may_act.set()
            entry = None
            if listed:
                entry = {
                    "role": ax.ROLES[ax.role_of(listed)],
                    "name": ax.label(listed),
                    "element": listed,
                    "rect": (0, 0, 9, 9),
                }
                runner.table = [entry]
            entry = entry if by_number else None
            assert await runner.allowed(dict(action), target, point, entry)
            # The model is not told that a switch cannot be undone.
            assert not runner.irreversible

        asyncio.run(run())
        return [call.args[0]["target"] for call in confirm.await_args_list]

    return ask


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "point,said,listed,question",
    [
        ("switch", "", None, "Firewall"),
        ("new switch", "", None, "Firewall"),  # macOS 27
        ("unnamed switch", "the toggle", None, "the toggle (Network)"),
        ("turn off", "", None, "Turn Off… (Network)"),
        ("group", "", "switch", "Firewall"),
        ("group", "Firewall", None, "Firewall"),  # nobody knows what is there
        (None, "Firewall", None, "Firewall"),
        ("options", "Firewall options", None, None),
        ("menu", "", None, None),
        ("text in the row", "Firewall", None, None),  # it opens the page
        ("group", "Firewall", "row", None),
        ("row of an app", "Firewall", None, "Terminal (Network)"),  # not listed
        ("window", "Firewall", None, None),
        (None, "Wi-Fi", None, None),
        (None, "the page", None, "the page (Network)"),  # nobody could read it
        ("group", "the page", None, "the page (Network)"),  # a switch is in it
        ("label", "the page", None, None),
        ("tabs", "the item", None, "the item (Network)"),
        ("group in the tabs", "the item", None, "the item (Network)"),
        ("group", "the item", "row of an app", "Terminal (Network)"),  # a cut list
    ],
)
@pytest.mark.parametrize("app", ["System Settings", "Notes"])
def test_a_security_switch_of_system_settings_asks_first(
    settings_page,
    point: str | None,
    said: str,
    listed: str | None,
    question: str | None,
    app: str,
) -> None:
    asked = [question] if question and app == "System Settings" else []
    click = {"action": "click", "element": said, "x": 50, "y": 50}
    assert settings_page(click, point, listed, app=app) == asked


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_system_settings_is_known_in_a_new_language(settings_page) -> None:
    click = {"action": "click", "element": "", "x": 50, "y": 50}
    bundle = "com.apple.systempreferences"
    asked = settings_page(click, "switch", app="X", title="Y", bundle=bundle)
    assert asked == ["Firewall"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_a_switch_without_any_name_asks(settings_page) -> None:
    space = {"action": "key", "key": "Space"}
    asked = settings_page(space, "unnamed switch", title="")
    assert asked == ["a control without a name"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("point", ["window", "cancel", "field", None])
@pytest.mark.parametrize(
    "key,default,asked",
    [
        ("Return", "turn off", ["Turn Off… (Network)"]),
        ("Return", "options", []),
        ("Escape", "turn off", []),
    ],
)
def test_return_asks_about_the_default_button(
    settings_page, point: str | None, key: str, default: str, asked: list[str]
) -> None:
    press = {"action": "key", "key": key}
    assert settings_page(press, point, default=default) == asked


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_the_text_beside_a_switch_is_not_its_label(settings_page) -> None:
    """Every app would ask more: a switch of a photo app is named Delete originals after import."""
    settings_page({"action": "scroll"}, "switch")  # it sets the tree
    assert ax.switch_name("switch") == "Firewall"
    assert ax.label("switch") == ""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("point", ["text in the row", "options", None, "switch"])
@pytest.mark.parametrize("listed,asked", [("switch", ["Firewall"]), ("row", [])])
def test_a_listed_switch_asks_wherever_it_moved(
    settings_page, point: str | None, listed: str, asked: list[str]
) -> None:
    click = {"action": "click", "element": "Firewall", "x": 50, "y": 50}
    assert settings_page(click, point, listed, by_number=True) == asked


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "point,action,asked",
    [
        ("switch in the cell", "click", ["Terminal (Contacts)"]),
        ("cell", "click", ["the Terminal switch (Contacts)"]),
        (None, "click", ["the Terminal switch (Contacts)"]),
        ("window", "click", []),
        ("window", "drag", []),
        ("switch in the cell", "key", ["Terminal (Contacts)"]),
        ("switch in the cell", "scroll", []),
    ],
)
def test_every_switch_of_a_security_page_asks_first(
    settings_page, point: str | None, action: str, asked: list[str]
) -> None:
    move = {"action": action, "element": "the Terminal switch", "x": 50, "y": 50}
    if action == "drag":
        move |= {"to_x": 60, "to_y": 50}
    elif action == "key":
        move = {"action": "key", "key": "Space"}
    assert settings_page(move, point, title="Contacts") == asked


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("name,asks", [("Start", True), ("Back", False)])
def test_a_listed_checkout_button_asks_when_the_hit_is_the_group_around_it(
    quartz_page, monkeypatch: pytest.MonkeyPatch, name: str, asks: bool
) -> None:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    show_page(monkeypatch, "https://checkout.stubhub.com/start")
    monkeypatch.setattr(ax, "hit", lambda x, y: "form")
    monkeypatch.setattr(ax, "focus", lambda pid: None)
    monkeypatch.setattr(page, "foreground", lambda: target)
    confirm = AsyncMock(return_value=False)

    async def run() -> bool:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        action = {"action": "click"}
        entry = {"role": "button", "name": name, "element": name, "rect": (0, 0, 9, 9)}
        runner.resolve_control(action, entry, target)
        return await runner.allowed(action, target, entry=entry)

    assert asyncio.run(run()) != asks
    assert confirm.await_count == asks
    if asks:
        assert confirm.await_args.args[0]["target"] == name


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("groups", [1, 2, 99])
@pytest.mark.parametrize(
    "url,name,asks",
    [
        ("https://checkout.stubhub.com/start", "Start", True),
        ("https://checkout.stubhub.com/start", "Back", False),
        ("https://www.stubhub.com/event/1", "Start", False),
    ],
)
def test_a_checkout_button_clicked_by_position_asks_when_the_hit_is_the_group_around_it(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    groups: int,
    url: str,
    name: str,
    asks: bool,
) -> None:
    """The hit test answers with the group this many times, then with the button."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    show_page(monkeypatch, url)
    answers = iter(["form"] * groups)
    monkeypatch.setattr(ax, "hit", lambda x, y: next(answers, name))
    monkeypatch.setattr(page, "foreground", lambda: target)
    confirm = AsyncMock(return_value=False)

    async def run() -> bool:
        runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
        runner.may_act.set()
        runner.table = [
            {"role": "button", "name": name, "element": name, "rect": (0, 0, 9, 9)},
            {
                "role": "button",
                "name": "Next",
                "element": "Start",
                "rect": (9, 0, 20, 9),
            },
        ]
        return await runner.allowed({"action": "click", "x": 50, "y": 50}, target)

    assert asyncio.run(run()) != asks
    assert confirm.await_count == asks
    if asks:
        assert confirm.await_args.args[0]["target"] == name


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "url,then,pressed",
    [
        ("https://checkout.stubhub.com/start", "Start", False),
        ("https://checkout.stubhub.com/start", "Back", True),
        ("https://www.stubhub.com/event/1", "Start", True),
    ],
)
def test_a_checkout_button_found_only_at_the_press_is_not_pressed(
    quartz_page, monkeypatch: pytest.MonkeyPatch, url: str, then: str, pressed: bool
) -> None:
    """Chromium's first guess can be the group around the button, which was not asked about."""
    page, target, log = quartz_page
    page.pointer_bar = None
    show_page(monkeypatch, url)
    answers = iter(["form"])
    monkeypatch.setattr(ax, "hit", lambda x, y: next(answers, then))
    click = {"action": "click", "x": 500, "y": 500}

    async def run() -> None:
        hits = await page.action_hits(target, click)
        await page.act(target, click, expected_hits=hits)

    if pressed:
        asyncio.run(run())
    else:
        with pytest.raises(PlaywrightError, match="Action target changed"):
            asyncio.run(run())
    assert ("down" in log) is pressed


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "role,name",
    [("AXTextField", "Text field"), ("AXPopUpButton", "Dropdown"), ("AXButton", "")],
)
def test_a_field_without_a_name_is_listed(
    monkeypatch: pytest.MonkeyPatch, role: str, name: str
) -> None:
    monkeypatch.setattr(
        ax, "attribute", lambda element, key: role if key == "AXRole" else None
    )
    assert ax.label(1) == name


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("content", ["AXGroup", "AXWebArea"])
def test_controls_with_the_same_name_are_numbered_top_to_bottom(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    """The prompt lists only #N, role and name, so two "Call mom" links must come in the order the screen shows."""
    tree = {
        "window": {"AXRole": "AXWindow", "AXChildren": ["toolbar", "content"]},
        # The browser's own link is the highest, but a page's links are listed before it.
        "toolbar": {
            "AXRole": "AXLink",
            "AXTitle": "Call mom",
            "rect": (60, 8, 125, 26),
        },
        "content": {"AXRole": content, "AXChildren": ["top", "bottom"]},
        # The top row wraps its link in a span, so a breadth-first walk reaches the bottom link first.
        "top": {"AXRole": "AXGroup", "AXChildren": ["span"]},
        "span": {"AXRole": "AXGroup", "AXChildren": ["link1"]},
        "link1": {
            "AXRole": "AXLink",
            "AXTitle": "Call mom",
            "rect": (60, 98, 125, 116),
        },
        "bottom": {"AXRole": "AXGroup", "AXChildren": ["link2"]},
        "link2": {
            "AXRole": "AXLink",
            "AXTitle": "Call mom",
            "rect": (60, 138, 125, 156),
        },
    }
    for node in tree.values():
        node.setdefault("AXEnabled", True)
    monkeypatch.setattr(ax.AX, "AXUIElementCreateApplication", lambda pid: "app")
    monkeypatch.setattr(
        ax,
        "attribute",
        lambda element, name: (
            "window"
            if (element, name) == ("app", "AXFocusedWindow")
            else tree.get(element, {}).get(name)
        ),
    )
    monkeypatch.setattr(ax, "bounds", lambda element: tree[element].get("rect"))
    links = [
        c["element"] for c in ax.controls(1, (0, 0, 800, 600)) if c["role"] == "link"
    ]
    if content == "AXWebArea":
        assert links == ["link1", "link2", "toolbar"]
    else:
        assert links == ["toolbar", "link1", "link2"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "point,actions,pressed",
    [
        ("label", ["AXPress"], True),  # a styled radio under its own label
        ("other", ["AXPress"], None),  # an unrelated control in the same group
        ("label", [], None),  # a mouse click would land on the label
    ],
)
def test_a_radio_counts_as_uncovered_only_under_its_own_label(
    monkeypatch: pytest.MonkeyPatch, point: str, actions: list[str], pressed
) -> None:
    parents = {"radio": "group", "label": "group", "other": "group", "group": "page"}
    roles = {"group": "AXGroup", "page": "AXWebArea"}
    names = {"radio": "Price", "label": "Price", "other": "Best deal"}

    def attribute(element, key):
        return {"AXParent": parents.get(element), "AXRole": roles.get(element)}.get(
            key, True
        )

    done = []
    monkeypatch.setattr(ax, "hit", lambda x, y: point)
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(ax, "label", lambda element: names.get(element, ""))
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, actions)
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: done.append(element) or ax.AX.kAXErrorSuccess,
    )
    control = ax.Control(
        element="radio", name="Price", role="radio", rect=(0, 0, 10, 10), state=""
    )
    if pressed:
        assert ax.press_control(control, 5, 5, False)
        assert done == ["radio"]
    else:
        with pytest.raises(PlaywrightError, match="covered"):
            ax.press_control(control, 5, 5, False)
        assert done == []


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_page_controls_come_first_and_a_full_toolbar_cannot_crowd_them_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbar = [f"tool{index}" for index in range(ax.MAX_CONTROLS + 10)]
    children = {"window": [*toolbar, "web"], "web": ["buy", "buy twice"]}
    roles = {"window": "AXWindow", "web": "AXWebArea"}

    def attribute(element, key):
        if key == "AXFocusedWindow":
            return "window"
        if key == "AXHidden":
            return False
        if key in ("AXVisibleChildren", "AXChildren"):
            return children.get(element)
        if key == "AXRole":
            return roles.get(element, "AXButton")
        return True

    monkeypatch.setattr(ax.AX, "AXUIElementCreateApplication", lambda pid: "app")
    monkeypatch.setattr(ax.AX, "AXUIElementSetAttributeValue", lambda *args: 0)
    monkeypatch.setattr(ax, "attribute", attribute)
    # Chromium lists the page's button a second time under another element.
    monkeypatch.setattr(ax, "label", lambda element: element.replace(" twice", ""))
    monkeypatch.setattr(ax, "bounds", lambda element: (10, 10, 20, 20))
    found = ax.controls(1, (0, 0, 100, 100))
    assert [control["name"] for control in found][:2] == ["buy", "tool0"]
    assert len(found) == ax.MAX_CONTROLS
    assert found[0]["in_page"] and not found[1]["in_page"]


# A switch as macOS 26 and macOS 27 report it.
SWITCHES = (
    {"AXRole": "AXCheckBox"},
    {"AXRole": "AXButton", "AXSubrole": "AXSwitch"},
)


def show_tree(monkeypatch: pytest.MonkeyPatch, tree: dict[str, dict]) -> None:
    """Answers accessibility reads from a tree of plain attributes; rect stands for the place."""
    parents = {
        child: name
        for name, node in tree.items()
        for child in node.get("AXChildren", ())
    }
    tree["app"] = {"AXFocusedWindow": "window"}
    monkeypatch.setattr(ax.AX, "AXUIElementCreateApplication", lambda pid: "app")
    monkeypatch.setattr(ax.AX, "AXUIElementSetAttributeValue", lambda *args: 0)
    monkeypatch.setattr(
        ax,
        "attribute",
        lambda element, name: (
            parents.get(element) if name == "AXParent" else tree[element].get(name)
        ),
    )
    monkeypatch.setattr(ax, "bounds", lambda element: tree[element].get("rect"))


def settings_tree(
    content: str = "AXGroup", switch: dict[str, str] | None = None
) -> dict[str, dict]:
    """System Settings as it answers: rows and switches have no title and do not say whether they are enabled."""
    texts = {
        "general": {"AXRole": "AXStaticText", "AXValue": "Appearance"},
        "login": {"AXRole": "AXStaticText", "AXValue": "Open at Login"},
        "secret": {
            "AXRole": "AXTextField",
            "AXSubrole": "AXSecureTextField",
            "AXValue": "hunter2",
        },
        "icon": {"AXRole": "AXImage"},
    }
    tree = {
        "window": {"AXRole": "AXWindow", "AXChildren": ["content"]},
        "content": {"AXRole": content, "AXChildren": ["list", "add", "off"]},
        "list": {
            "AXRole": "AXOutline",
            "AXChildren": [f"{name} row" for name in texts],
        },
        "add": {"AXRole": "AXButton", "AXTitle": "Add", "rect": (0, 90, 20, 99)},
        "off": {
            "AXRole": "AXButton",
            "AXTitle": "Remove",
            "AXEnabled": False,
            "rect": (20, 90, 40, 99),
        },
        "switch": {
            **(switch or {"AXRole": "AXCheckBox"}),
            "AXEnabled": True,
            "AXValue": 1,
            "rect": (80, 12, 90, 18),
        },
    }
    for index, (name, text) in enumerate(texts.items()):
        tree[name] = text
        tree[f"{name} cell"] = {"AXRole": "AXCell", "AXChildren": [name]}
        tree[f"{name} row"] = {
            "AXRole": "AXRow",
            "AXChildren": [f"{name} cell"],
            "rect": (0, index * 10, 100, index * 10 + 10),
        }
    tree["login cell"]["AXChildren"].append("switch")
    return tree


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("content", ["AXGroup", "AXWebArea"])
@pytest.mark.parametrize("switch", SWITCHES)
def test_a_row_and_its_switch_are_listed_by_the_text_in_the_row(
    monkeypatch: pytest.MonkeyPatch, content: str, switch: dict[str, str]
) -> None:
    show_tree(monkeypatch, settings_tree(content, switch))
    listed = [
        (control["role"], control["name"], control["state"])
        for control in ax.controls(1, (0, 0, 100, 100))
    ]
    # A click on a row of a plain table in a page does nothing, and a page can have a checkbox in every row.
    native = [
        ("checkbox", "Open at Login", " [checked]"),
        ("row", "Appearance", ""),
        ("row", "Open at Login", ""),
    ]
    assert sorted(listed) == sorted(
        [("button", "Add", ""), *(native if content == "AXGroup" else [])]
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("role", ["AXTable", "AXOutline"])
@pytest.mark.parametrize("on_screen", [10, 70])
def test_a_long_list_keeps_places_for_the_buttons(
    monkeypatch: pytest.MonkeyPatch, role: str, on_screen: int
) -> None:
    rows = [f"row{index}" for index in range(ax.MAX_VISITS * 2)]
    tree = {
        "window": {"AXRole": "AXWindow", "AXChildren": ["list", "group"]},
        "list": {
            "AXRole": role,
            "AXChildren": [*rows, "header"],
            "AXVisibleRows": rows[-on_screen:],
            "AXHeader": "header",
        },
        "header": {"AXRole": "AXGroup", "AXChildren": ["sort"]},
        "sort": {"AXRole": "AXButton", "AXTitle": "Date", "rect": (0, 0, 9, 9)},
        "group": {"AXRole": "AXGroup", "AXChildren": ["reply"]},
        "reply": {"AXRole": "AXButton", "AXTitle": "Reply", "rect": (0, 0, 9, 9)},
    }
    for row in rows:
        tree[row] = {"AXRole": "AXRow", "AXTitle": row, "rect": (0, 0, 9, 9)}
    show_tree(monkeypatch, tree)
    reads = Mock(wraps=ax.attribute)
    monkeypatch.setattr(ax, "attribute", reads)
    names = [control["name"] for control in ax.controls(1, (0, 0, 100, 100))]
    assert call("list", "AXVisibleChildren") not in reads.call_args_list
    assert call("list", "AXChildren") not in reads.call_args_list
    assert {"Reply", "Date"} == set(names[:2])
    assert names[2:] == rows[-on_screen:][: ax.MAX_CONTROLS - 2]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_a_listed_row_is_clicked_with_the_mouse_while_it_shows_the_same_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = settings_tree()
    show_tree(monkeypatch, tree)
    monkeypatch.setattr(ax, "hit", lambda x, y: "general")
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXShowMenu"])
    )
    row = next(
        control
        for control in ax.controls(1, (0, 0, 100, 100))
        if control["name"] == "Appearance"
    )
    assert ax.in_place(row, 50, 5)
    # False leaves the click to the mouse: a row has no press action.
    assert ax.press_control(row, 50, 5, False) is False
    tree["general"]["AXValue"] = "Erase All Content"
    assert not ax.in_place(row, 50, 5)
    with pytest.raises(ax.ControlMoved):
        ax.press_control(row, 50, 5, False)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_the_chosen_one_of_several_buttons_is_listed_as_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def attribute(element, key):
        if key == "AXFocusedWindow":
            return "window"
        if key == "AXChildren":
            return ["Light", "Dark"] if element == "window" else None
        if key == "AXRole":
            return "AXWindow" if element == "window" else "AXButton"
        if key == "AXSelected":
            return True if element == "Light" else None
        return key == "AXEnabled" or None

    monkeypatch.setattr(ax.AX, "AXUIElementCreateApplication", lambda pid: "app")
    monkeypatch.setattr(ax.AX, "AXUIElementSetAttributeValue", lambda *args: 0)
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(ax, "label", lambda element: element)
    monkeypatch.setattr(ax, "bounds", lambda element: (10, 10, 20, 20))
    found = ax.controls(1, (0, 0, 100, 100))
    assert [control["name"] + control["state"] for control in found] == [
        "Light [selected]",
        "Dark",
    ]


@pytest.fixture
def quartz_page(monkeypatch: pytest.MonkeyPatch):
    """A desktop page whose events, sleeps and lookups are recorded in order; nothing reaches the real desktop."""
    log = []
    target = macos.Target(1, 2, (0, 0, 100, 100), 3, (0, 0, 100, 100), 0)
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = Mock(generation=0)
    page.focused_fields = deque(maxlen=macos.FOCUSED_FIELDS)
    page.clicked = {}
    page.check = lambda target, window=True: None

    async def sleep(seconds: float) -> None:
        if seconds != macos.READ_STOP_S:
            log.append(seconds)

    names = {
        macos_input.Q.kCGEventMouseMoved: "move",
        macos_input.Q.kCGEventLeftMouseDown: "down",
        macos_input.Q.kCGEventLeftMouseUp: "up",
        macos_input.Q.kCGEventLeftMouseDragged: "drag",
        macos_input.Q.kCGEventKeyDown: "key",
        macos_input.Q.kCGEventKeyUp: "release",
        macos_input.Q.kCGEventScrollWheel: "wheel",
    }
    monkeypatch.setattr(
        macos_input.Q,
        "CGEventPost",
        lambda tap, event: log.append(names[macos_input.Q.CGEventGetType(event)]),
    )
    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(ax, "focus", lambda pid: None)
    monkeypatch.setattr(ax, "secure_input", lambda: False)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyAttributeValue",
        lambda element, name, out: (ax.AX.kAXErrorAttributeUnsupported, None),
    )
    return page, target, log


@pytest.mark.skipif(
    sys.platform != "darwin" or Q.CGSessionCopyCurrentDictionary() is None,
    reason="AppKit text editing requires a macOS GUI session",
)
@pytest.mark.parametrize(
    "shortcut,selection",
    [
        ("Left", (5, 0)),
        ("Right", (7, 0)),
        ("Up", (2, 0)),
        ("Down", (10, 0)),
        ("Shift+Left", (5, 1)),
    ],
)
def test_short_arrow_names_move_the_macos_caret(
    quartz_page: tuple[macos.DesktopPage, macos.Target, list[str | float]],
    monkeypatch: pytest.MonkeyPatch,
    shortcut: str,
    selection: tuple[int, int],
) -> None:
    """Commands such as key Left used to fail before reaching the text view."""
    page, target, _ = quartz_page
    view = AppKit.NSTextView.alloc().initWithFrame_(((0, 0), (400, 200)))
    view.setString_("abc\nabc\nabc")
    view.setSelectedRange_((6, 0))

    def deliver(tap: int, event: Q.CGEventRef) -> None:
        key_event = AppKit.NSEvent.eventWithCGEvent_(event)
        if key_event.type() == AppKit.NSEventTypeKeyDown:
            view.keyDown_(key_event)
        else:
            view.keyUp_(key_event)

    monkeypatch.setattr(Q, "CGEventPost", deliver)
    input_context = view.inputContext()
    input_context.activate()
    try:
        asyncio.run(page.act(target, executor_actions.parse_action(f"key {shortcut}")))
        assert view.selectedRange() == selection
    finally:
        input_context.deactivate()


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "text,selection,keys",
    [
        ("12*34=", None, "12*34="),
        ("archive", None, None),  # letters are shortcuts outside a text field
        ("555 1234", None, None),  # a space presses the focused button
        ("12*34=", (0, 0), None),  # a text field takes a paste
    ],
)
def test_arithmetic_is_pressed_only_where_there_is_no_text_field(
    quartz_page, monkeypatch: pytest.MonkeyPatch, text: str, selection, keys
) -> None:
    page, target, log = quartz_page
    quartz, typed, pasted = macos_input.Q, [], []

    def post(tap, event) -> None:
        if quartz.CGEventGetType(event) == quartz.kCGEventKeyDown:
            typed.append(
                quartz.CGEventKeyboardGetUnicodeString(event, 4, None, None)[1]
            )

    async def wait_for_paste(element, before) -> None:
        pasted.append(text)

    monkeypatch.setattr(quartz, "CGEventPost", post)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax, "insert", lambda element, text: False)
    monkeypatch.setattr(ax, "selection", lambda element: selection)
    monkeypatch.setattr(ax, "Paste", MagicMock())
    monkeypatch.setattr(ax, "wait_for_paste", wait_for_paste)
    asyncio.run(page.act(target, {"action": "type", "text": text}))
    if keys:
        assert ("".join(typed), pasted) == (keys, [])
    else:
        assert pasted == [text] and len(typed) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_click_hovers_and_holds_so_a_game_sees_it(quartz_page) -> None:
    page, target, log = quartz_page
    asyncio.run(page.act(target, {"action": "click", "x": 500, "y": 500}))
    assert log == ["move", macos_input.HOVER_S, "down", macos_input.HOLD_S, "up"]


@pytest.fixture
def app_control(monkeypatch: pytest.MonkeyPatch):
    """One listed control of an app that acts on AXPress and then gives the answer a test sets."""
    tree = {
        "outer": {"AXRole": "AXGroup", "AXParent": "window"},
        "control": {"AXRole": "AXButton", "AXParent": "outer"},
        "label": {"AXRole": "AXGroup", "AXParent": "control"},
        "nested": {"AXRole": "AXStaticText", "AXParent": "label"},
        "close_text": {"AXRole": "AXStaticText", "AXParent": "close"},
        "text": {"AXRole": "AXStaticText", "AXParent": "control"},
        "close": {"AXRole": "AXButton", "AXParent": "control"},
        "window": {"AXRole": "AXWindow"},
    }
    app = {"at": "control", "answer": 0, "presses": 0}

    def attribute(element, key):
        return True if key == "AXEnabled" else tree[element].get(key)

    def press(element, name) -> int:
        app["presses"] += 1
        return app["answer"]

    monkeypatch.setattr(ax, "hit", lambda x, y: app["at"])
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(ax, "label", lambda element: app["name"])
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(ax.AX, "AXUIElementPerformAction", press)
    return app


def app_entry(role: str, name: str) -> ax.Control:
    return ax.Control(
        element="control", name=name, role=role, rect=(40, 40, 60, 60), state=""
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("by_id", [False, True])
@pytest.mark.parametrize(
    "chromium,in_page,at,method",
    [
        (True, True, "control", "pointer"),
        (True, True, "text", "pointer"),
        (True, False, "control", "accessibility"),
        (False, True, "control", "accessibility"),
    ],
)
def test_chromium_page_button_uses_one_pointer_click(
    quartz_page,
    app_control,
    monkeypatch: pytest.MonkeyPatch,
    by_id: bool,
    chromium: bool,
    in_page: bool,
    at: str,
    method: str,
) -> None:
    page, target, log = quartz_page
    monkeypatch.setattr(macos, "is_chromium", lambda pid: chromium)
    app_control.update(name="Green", at=at)
    control = app_entry("button", "Green")
    control["in_page"] = in_page
    result = asyncio.run(
        page.act(
            target,
            {"action": "click", "x": 500, "y": 500, "element": "Green"},
            control if by_id else None,
            listed_controls=[control],
        )
    )
    assert result["execution_method"] == method
    assert app_control["presses"] == (method == "accessibility")
    assert log.count("down") == log.count("up") == (method == "pointer")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "at,chromium,in_page,group_error,group_actions,method",
    [
        ("nested", True, True, 0, ["AXShowMenu", "AXScrollToVisible"], "pointer"),
        ("nested", True, True, 0, ["AXPress"], "accessibility"),
        ("nested", True, True, 1, None, "accessibility"),
        ("outer", True, True, 0, [], "accessibility"),
        ("close_text", True, True, 0, [], "accessibility"),
        ("nested", False, True, 0, [], "accessibility"),
        ("nested", True, False, 0, [], "accessibility"),
    ],
)
def test_numbered_button_distinguishes_nested_text_from_other_hits(
    quartz_page,
    app_control,
    monkeypatch: pytest.MonkeyPatch,
    at: str,
    chromium: bool,
    in_page: bool,
    group_error: int,
    group_actions: list[str] | None,
    method: str,
) -> None:
    page, target, log = quartz_page
    monkeypatch.setattr(macos, "is_chromium", lambda pid: chromium)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyActionNames",
        lambda element, out: (
            (group_error, group_actions) if element == "label" else (0, ["AXPress"])
        ),
    )
    app_control.update(name="Green", at=at)
    control = app_entry("button", "Green")
    control["in_page"] = in_page
    result = asyncio.run(
        page.act(target, {"action": "click", "x": 500, "y": 500}, control)
    )
    assert result["execution_method"] == method
    assert app_control["presses"] == (method == "accessibility")
    assert log.count("down") == log.count("up") == (method == "pointer")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("role,name", [("checkbox", "Wi-Fi"), ("button", "Send")])
@pytest.mark.parametrize(
    "answer,unsure",
    [
        ("kAXErrorSuccess", False),
        ("kAXErrorCannotComplete", True),
        # AppKit answers this when the button acted and then raised.
        ("kAXErrorFailure", True),
    ],
)
def test_a_press_that_may_have_reached_the_app_is_not_repeated_by_the_pointer(
    quartz_page, app_control, role: str, name: str, answer: str, unsure: bool
) -> None:
    """A second press would switch Wi-Fi back or send the mail twice."""
    page, target, log = quartz_page
    app_control.update(name=name, answer=getattr(ax.AX, answer))
    press = page.act(
        target, {"action": "click", "x": 500, "y": 500}, app_entry(role, name)
    )
    if unsure:
        with pytest.raises(executor_checks.Unanswered):
            asyncio.run(press)
    else:
        assert asyncio.run(press)["execution_method"] == "accessibility"
    assert (app_control["presses"], log) == (1, [])


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("taken_over", [False, True])
def test_a_press_the_control_does_not_support_uses_the_pointer_once(
    quartz_page, app_control, monkeypatch: pytest.MonkeyPatch, taken_over: bool
) -> None:
    page, target, log = quartz_page
    app_control.update(name="Send")

    def refuse(element, name) -> int:
        page.monitor.generation += taken_over
        return ax.AX.kAXErrorActionUnsupported

    monkeypatch.setattr(ax.AX, "AXUIElementPerformAction", refuse)
    click = page.act(
        target, {"action": "click", "x": 500, "y": 500}, app_entry("button", "Send")
    )
    if taken_over:
        with pytest.raises(PlaywrightError, match="User took control"):
            asyncio.run(click)
        assert log == []
    else:
        assert asyncio.run(click)["execution_method"] == "pointer"
        assert (log.count("down"), log.count("up")) == (1, 1)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "kind,role,at,element,method",
    [
        ("click", "button", "control", "Save", "accessibility"),
        ("click", "button", "text", "the Save button", "accessibility"),
        # The point says where the caret goes.
        ("click", "field", "control", "Save", "pointer"),
        ("double_click", "button", "control", "Save", "pointer"),
        ("click", "button", "window", "Save", "pointer"),
        # A button of its own inside the listed one, as in a browser tab.
        ("click", "radio", "close", "Save", "pointer"),
        ("click", "button", "control", "Print", "pointer"),
    ],
)
def test_a_coordinate_click_on_a_listed_control_leaves_the_pointer_alone(
    quartz_page,
    app_control,
    kind: str,
    role: str,
    at: str,
    element: str,
    method: str,
) -> None:
    page, target, log = quartz_page
    app_control.update(name="Save", at=at)
    observation = asyncio.run(
        page.act(
            target,
            {"action": kind, "element": element, "x": 500, "y": 500},
            listed_controls=[app_entry(role, "Save")],
        )
    )
    assert observation["execution_method"] == method
    assert app_control["presses"] == (method == "accessibility")
    assert ("down" in log, "move" in log) == ((method == "pointer",) * 2)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize(
    "at,x,method",
    [
        ("switch", 850, "accessibility"),
        # A press on the row or its text selects the row and does not switch.
        ("login", 200, "pointer"),
        ("login row", 500, "pointer"),
    ],
)
def test_a_coordinate_click_in_a_row_presses_only_the_switch(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    switch: dict[str, str],
    at: str,
    x: int,
    method: str,
) -> None:
    page, target, log = quartz_page
    show_tree(monkeypatch, settings_tree(switch=switch))
    pressed = []
    monkeypatch.setattr(ax, "hit", lambda x, y: at)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyActionNames",
        lambda element, out: (0, ["AXPress"] if element == "switch" else []),
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: pressed.append(element) or 0,
    )
    observation = asyncio.run(
        page.act(
            target,
            {"action": "click", "element": "Open at Login", "x": x, "y": 150},
            listed_controls=ax.controls(1, (0, 0, 100, 100)),
        )
    )
    assert observation["execution_method"] == method
    assert pressed == (["switch"] if method == "accessibility" else [])
    assert ("down" in log) == (method == "pointer")


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "modifiers,held",
    [
        ("Command", ["Command"]),
        ("Shift+Command", ["Shift", "Command"]),
        # A real Control-click is a right click on a Mac.
        ("Control", ["Command"]),
        (None, []),
    ],
)
def test_a_click_with_a_held_key_uses_the_pointer(
    quartz_page, monkeypatch: pytest.MonkeyPatch, modifiers: str | None, held: list[str]
) -> None:
    page, target, log = quartz_page
    quartz, flags, pressed = macos_input.Q, [], []
    held = sum(getattr(quartz, f"kCGEventFlagMask{name}") for name in held)
    keys = sum(
        getattr(quartz, f"kCGEventFlagMask{name}")
        for name in ("Shift", "Command", "Control")
    )
    monkeypatch.setattr(
        quartz,
        "CGEventPost",
        lambda tap, event: flags.append(quartz.CGEventGetFlags(event) & keys),
    )

    monkeypatch.setattr(ax, "hit", lambda x, y: "row")
    monkeypatch.setattr(ax, "attribute", lambda element, key: True)
    monkeypatch.setattr(ax, "label", lambda element: "Budget")
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: pressed.append(True) or ax.AX.kAXErrorSuccess,
    )
    control = ax.Control(
        element="row", name="Budget", role="button", rect=(0, 0, 9, 9), state=""
    )
    action = {"action": "click", "x": 500, "y": 500}
    if modifiers:
        action["modifiers"] = modifiers
    asyncio.run(page.act(target, action, control))
    if modifiers:
        # The last events let go of the keys: macOS would keep them held for the clicks that follow.
        released = [0] * len(modifiers.split("+"))
        assert (flags[1:], pressed) == ([held, held, *released], [])
    else:
        # A listed control is still pressed without the pointer.
        assert (flags, pressed) == ([], [True])


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("modifiers", ["Command", "Shift", None])
@pytest.mark.parametrize("point,accepted", [("popup", False), ("label", True)])
def test_a_click_with_a_held_key_checks_what_covers_the_control(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    modifiers: str | None,
    point: str,
    accepted: bool,
) -> None:
    """With a held key, a click on a covered control clicked the popup over it and reported success."""
    page, target, log = quartz_page
    tree = {
        "box": {"AXParent": "row", "AXRole": "AXCheckBox", "label": "Row 2"},
        "label": {"AXParent": "row", "AXRole": "AXStaticText", "label": "Row 2"},
        "row": {"AXParent": "page", "AXRole": "AXGroup"},
        "popup": {"AXParent": "page", "AXRole": "AXList", "label": "Tips"},
        "page": {"AXRole": "AXWebArea"},
    }
    tree["box"]["AXEnabled"] = True
    pressed = []
    monkeypatch.setattr(ax, "hit", lambda x, y: point)
    monkeypatch.setattr(ax, "attribute", lambda element, key: tree[element].get(key))
    monkeypatch.setattr(ax, "label", lambda element: tree[element].get("label", ""))
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: pressed.append(element) or ax.AX.kAXErrorSuccess,
    )
    control = ax.Control(
        element="box", name="Row 2", role="checkbox", rect=(0, 0, 9, 9), state=""
    )
    monkeypatch.setattr(ax, "controls", lambda pid, display: [control])
    monkeypatch.setattr(
        macos_input.Q, "CGEventPost", lambda tap, event: log.append("sent")
    )
    action = {"action": "click", "x": 50, "y": 50}
    if modifiers:
        action["modifiers"] = modifiers
    if accepted:
        asyncio.run(page.act(target, action, control))
        assert ("sent" in log, pressed) == (
            bool(modifiers),
            [] if modifiers else ["box"],
        )
    else:
        with pytest.raises(ax.ControlMoved, match="Control is covered by AXList"):
            asyncio.run(page.act(target, action, control))
        assert ("sent" in log, pressed) == (False, [])


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_cancelled_click_lets_go_of_the_held_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quartz, sent = macos_input.Q, []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))

    async def sleep(seconds: float) -> None:
        if len(sent) == 2:
            raise asyncio.CancelledError

    async def before_press() -> None:
        pass

    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            macos_input.click(5, 5, False, before_press, quartz.kCGEventFlagMaskShift)
        )
    assert [quartz.CGEventGetType(event) for event in sent[-2:]] == [
        quartz.kCGEventLeftMouseUp,
        quartz.kCGEventFlagsChanged,
    ]
    assert quartz.CGEventGetFlags(sent[-1]) == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_cancelled_click_releases_the_button(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log = quartz_page

    async def sleep(seconds: float) -> None:
        if "down" in log:
            raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(page.act(target, {"action": "click", "x": 500, "y": 500}))
    assert log == ["move", "down", "up"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_user_who_takes_over_during_the_hover_prevents_the_click(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log = quartz_page

    async def sleep(seconds: float) -> None:
        page.monitor.generation += "move" in log

    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(PlaywrightError, match="User took control"):
        asyncio.run(page.act(target, {"action": "click", "x": 500, "y": 500}))
    assert log == ["move"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "listed,check",
    [
        (True, 1),
        (False, 1),
        (False, 2),  # before the pointer moves
        (False, 3),  # after the hover
        (True, None),  # no stop
        (False, None),
    ],
)
def test_a_stop_that_arrives_during_the_last_check_prevents_the_click(
    quartz_page, monkeypatch: pytest.MonkeyPatch, listed: bool, check: int | None
) -> None:
    """The checks block the event loop, so the gateway has not read the stop when they end."""
    page, target, log = quartz_page
    monkeypatch.setattr(asyncio, "sleep", REAL_SLEEP)
    page.pointer_bar, checks = None, []

    def press(*args, chromium: bool) -> bool:
        if listed:
            log.append("down")
        return listed

    monkeypatch.setattr(ax, "press_control", press)

    async def run() -> None:
        loop, stopped = asyncio.get_running_loop(), asyncio.Event()
        gateway, client = socket.socketpair()
        gateway.setblocking(False)

        def hit(target, action) -> None:
            checks.append(action)
            if len(checks) == check:
                client.send(b"stop")

        async def read() -> None:
            await loop.sock_recv(gateway, 4)
            stopped.set()

        page.hit = hit
        reading = asyncio.create_task(read())
        await REAL_SLEEP(0)
        click = {"action": "click", "x": 500, "y": 500}
        try:
            await page.act(
                target, click, Mock(), stopped=stopped, expected_hits=(None,)
            )
        finally:
            reading.cancel()
            gateway.close()
            client.close()

    if check is None:
        asyncio.run(run())
        assert "down" in log
    else:
        with pytest.raises(PlaywrightError, match="Action interrupted"):
            asyncio.run(run())
        assert "down" not in log


class ChromiumPage:
    """Answers a hit test as Chromium does: at once from the last answer of the page, which comes later or, in a hang, never."""

    def __init__(self, tree: dict[str, tuple[str, tuple, str | None]]) -> None:
        self.tree, self.now = tree, 0.0
        self.last: str | None = None
        self.asked: list[tuple[float, float]] = []
        self.hangs = False
        # Not where the tree says, as during an animation or under a clear layer.
        self.elsewhere: set[str] = set()
        # The page gives no answer for these, as for the text in a toggle.
        self.mute: set[str] = set()
        # How many times the event loop runs before an answer arrives.
        self.delay = 0
        self.answers: list[str | None] = []
        self.on_sleep = lambda: None

    def smallest(self, x: float, y: float, but: Iterable[str] = ()) -> str | None:
        around = [
            ((right - left) * (bottom - top), name)
            for name, (_, (left, top, right, bottom), _) in self.tree.items()
            if left <= x < right and top <= y < bottom and name not in but
        ]
        return min(around)[1] if around else None

    def hit(self, x: float, y: float) -> str | None:
        self.asked.append((x, y))
        if self.last is not None:
            left, top, right, bottom = self.tree[self.last][1]
            if left <= x < right and top <= y < bottom:
                return self.last
        # What Chromium knows itself does not have the text in a button.
        return self.smallest(x, y, but=self.texts())

    def texts(self) -> set[str]:
        return {key for key, node in self.tree.items() if node[0] == "AXStaticText"}

    def attribute(self, element: str, name: str) -> str | list[str] | None:
        if name == "AXChildren":
            return [
                key
                for key, node in self.tree.items()
                if node[2] == element and key not in self.texts()
            ]
        role, _, parent = self.tree.get(element, (None,) * 3)
        return {"AXRole": role, "AXParent": parent}.get(name)

    async def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.001)
        if self.asked and not self.hangs:
            self.answers.append(self.smallest(*self.asked[-1], but=self.elsewhere))
            self.asked.clear()
        if len(self.answers) > self.delay and not self.hangs:
            answer = self.answers.pop(0)
            if answer not in self.mute:
                self.last = answer
        self.on_sleep()


NATIVE_PID = 2
TWO_BUTTONS = {
    "window": ("AXWindow", (0, 0, 100, 100), None),
    "reload": ("AXButton", (5, 2, 25, 8), "window"),
    "page": ("AXWebArea", (0, 10, 100, 100), "window"),
    "next": ("AXButton", (10, 20, 40, 40), "page"),
    "other": ("AXButton", (60, 60, 90, 80), "page"),
}
HIDDEN_REGIONS = {
    "page": ("AXWebArea", (0, 0, 100, 100), None),
    **{f"region {i}": ("AXGroup", (50, 50, 51, 51), "page") for i in range(3)},
}


@pytest.fixture
def chromium_page(quartz_page, monkeypatch: pytest.MonkeyPatch):
    page, target, log = quartz_page
    shown = ChromiumPage(TWO_BUTTONS)
    monkeypatch.setattr(asyncio, "sleep", shown.sleep)
    monkeypatch.setattr(time, "monotonic", lambda: shown.now)
    monkeypatch.setattr(ax, "hit", shown.hit)
    monkeypatch.setattr(ax, "attribute", shown.attribute)
    monkeypatch.setattr(
        ax, "bounds", lambda element: shown.tree.get(element, (0, None))[1]
    )
    monkeypatch.setattr(ax.AX, "AXUIElementGetPid", lambda element, out: (0, 1))
    monkeypatch.setattr(macos, "is_chromium", lambda pid: pid != NATIVE_PID)
    return page, target, log, shown


DARWIN_ONLY = pytest.mark.skipif(
    sys.platform != "darwin", reason="Quartz event injection"
)
WINDOW = {"page": ("AXWebArea", (0, 0, 100, 100), None)}
TILES = WINDOW | {
    f"tile {i}": ("AXButton", (x, y, x + 10, y + 10), "page")
    for i, (y, x) in enumerate(itertools.product(range(0, 90, 10), range(0, 100, 10)))
}
SHAPES = {
    "tiles before a text": TILES | {"text": ("AXGroup", (10, 90, 90, 100), "page")},
    # What is out of sight counts as a line at the edge.
    "a long page": WINDOW
    | {f"above {i}": ("AXGroup", (0, 0, 100, 1), "page") for i in range(40)}
    | {"next": ("AXButton", (10, 20, 40, 40), "page")}
    | {f"below {i}": ("AXGroup", (0, 99, 100, 100), "page") for i in range(40)},
    "one region": WINDOW
    | {
        "region": ("AXGroup", (0, 0, 100, 100), "page"),
        "next": ("AXButton", (10, 20, 40, 40), "region"),
    },
    "buttons with a text": WINDOW
    | {
        "open": ("AXButton", (0, 0, 50, 100), "page"),
        "open text": ("AXStaticText", (20, 40, 30, 60), "open"),
        "next": ("AXButton", (50, 0, 100, 100), "page"),
        "next text": ("AXStaticText", (70, 40, 80, 60), "next"),
    },
    "a dialog": {
        "around a dialog": WINDOW["page"],
        "dialog": ("AXGroup", (20, 20, 80, 80), "around a dialog"),
        "next": ("AXButton", (60, 60, 75, 75), "dialog"),
    },
    "a menu": WINDOW
    | {
        "item": ("AXMenuItem", (20, 20, 80, 40), "page"),
        "item text": ("AXStaticText", (20, 20, 40, 40), "item"),
    },
}


@DARWIN_ONLY
@pytest.mark.parametrize("shape", ["two buttons", *SHAPES])
def test_a_later_click_waits_until_the_page_has_answered(
    chromium_page, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """While a page hung after a click, the next one landed on the Delete that came after it, also in the next reply."""
    page, target, log, shown = chromium_page
    shown.tree = SHAPES.get(shape, TWO_BUTTONS)
    shown.mute = {"item text", "around a dialog"}
    click = {"action": "click", "x": 550, "y": 550}
    monkeypatch.setattr(ax, "controls", lambda pid, display: [])

    async def held() -> None:
        pressed = log.count("down")
        with pytest.raises(PlaywrightError, match="nothing was pressed"):
            await page.act(target, click)
        assert log.count("down") == pressed

    async def run() -> None:
        for _ in range(3):
            await page.act(target, click)
        assert log.count("down") == 3
        shown.hangs = True
        for _ in range(3):
            await held()
            # The model looks again, and sees the old page.
            await page.elements(target)
        # A click in another app says nothing about this page.
        await page.act(replace(target, pid=NATIVE_PID), click)
        await held()
        shown.hangs = False
        await page.act(target, click)
        shown.hangs = True
        await held()

    asyncio.run(run())
    assert log.count("down") == 5


@DARWIN_ONLY
def test_a_moving_thing_on_a_page_does_not_hold_back_a_later_click(
    chromium_page,
) -> None:
    """A click beside an endless animation was refused each time, as only the place of the animation was asked about."""
    page, target, log, shown = chromium_page
    shown.elsewhere = {"next"}

    async def run() -> None:
        for _ in range(2):
            await page.act(target, {"action": "click", "x": 500, "y": 950})

    asyncio.run(run())
    assert log.count("down") == 2


@DARWIN_ONLY
@pytest.mark.parametrize("where", ["native", "toolbar"])
def test_a_later_click_outside_a_page_is_as_before(chromium_page, where: str) -> None:
    page, target, log, shown = chromium_page
    shown.hangs = True
    if where == "native":
        target = replace(target, pid=NATIVE_PID)
    click = {"action": "click", "x": 150, "y": 50 if where == "toolbar" else 300}

    async def run() -> list[float]:
        times = []
        for _ in range(2):
            started = shown.now
            await page.act(target, click)
            times.append(shown.now - started)
        return times

    first, second = asyncio.run(run())
    assert log.count("down") == 2
    assert second == pytest.approx(first)


@DARWIN_ONLY
@pytest.mark.parametrize("why", ["hidden regions", "clear layer", "another tab"])
def test_a_page_that_cannot_tell_gets_one_click_for_each_look(
    chromium_page, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """A clear layer over a page that was fine refused every later click for good."""
    page, target, log, shown = chromium_page
    if why == "hidden regions":
        shown.tree = HIDDEN_REGIONS
    elif why == "clear layer":
        shown.elsewhere = {"next", "other"}
    click = {"action": "click", "x": 550, "y": 550}
    monkeypatch.setattr(ax, "controls", lambda pid, display: [])

    async def run() -> None:
        if why == "another tab":
            await page.act(target, click)
            first_tab = {
                "tab": HIDDEN_REGIONS["page"],
                "next": (*TWO_BUTTONS["next"][:2], "tab"),
            }
            shown.tree, shown.last = HIDDEN_REGIONS | first_tab, "page"
            shown.elsewhere = {"next"}
            await page.elements(target)
            log.clear()
        for _ in range(3):
            await page.act(target, click)
            with pytest.raises(PlaywrightError, match="nothing was pressed"):
                await page.act(target, click)
            await page.elements(target)

    asyncio.run(run())
    assert log.count("down") == 3
    if why == "hidden regions":
        assert shown.now < 6 * page_answer.PAGE_ANSWER_S, "nothing to wait for"


@DARWIN_ONLY
def test_a_layer_that_opens_later_holds_clicks_only_for_a_while(
    chromium_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log, shown = chromium_page
    click = {"action": "click", "x": 250, "y": 300}
    monkeypatch.setattr(ax, "controls", lambda pid, display: [])

    async def run() -> None:
        await page.act(target, click)
        shown.elsewhere, shown.last = {"next", "other"}, "page"
        with pytest.raises(PlaywrightError, match="nothing was pressed"):
            await page.act(target, click)
        shown.now += page_answer.PAGE_HANG_S
        for _ in range(2):
            await page.elements(target)
            await page.act(target, click)

    asyncio.run(run())
    assert log.count("down") == 3


@DARWIN_ONLY
@pytest.mark.parametrize("delay", range(9))
def test_the_questions_do_not_look_like_a_change_at_the_point(
    chromium_page, delay: int
) -> None:
    """The last answer to the questions, a panel behind the button, still stood for the button, which cancelled the click."""
    page, target, log, shown = chromium_page
    shown.tree = TWO_BUTTONS | {"panel": ("AXGroup", (5, 15, 95, 95), "page")}
    shown.delay = delay
    click = {"action": "click", "x": 250, "y": 300}

    async def run() -> None:
        for _ in range(2):
            await page.act(target, click, expected_hits=(("next", ""),))

    asyncio.run(run())
    assert log.count("down") == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("by", ["stop", "speech", "input"])
def test_the_wait_for_a_page_ends_when_the_user_steps_in(
    chromium_page, by: str
) -> None:
    page, target, log, shown = chromium_page
    click = {"action": "click", "x": 250, "y": 300}

    async def run() -> float:
        stopped, may_act = asyncio.Event(), asyncio.Event()
        may_act.set()
        shown.hangs = True
        await page.act(target, click)
        log.clear()
        started = shown.now

        def step_in() -> None:
            if shown.now - started < macos_input.HOVER_S + 0.05:
                return
            elif by == "stop":
                stopped.set()
            elif by == "speech":
                may_act.clear()
            else:
                page.monitor.generation = 1

        shown.on_sleep = step_in
        with pytest.raises(PlaywrightError, match="interrupted by user input"):
            await page.act(target, click, stopped=stopped, may_act=may_act)
        return shown.now - started

    assert asyncio.run(run()) < macos_input.HOVER_S + 0.1
    assert log == ["move"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "confirmed,hangs,moved",
    [
        (True, True, False),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_a_listed_link_is_pressed_only_after_the_page_has_answered(
    chromium_page,
    monkeypatch: pytest.MonkeyPatch,
    confirmed: bool,
    hangs: bool,
    moved: bool,
) -> None:
    """A page can give the link another meaning while it hangs, and a press through accessibility would still reach it."""
    page, target, log, shown = chromium_page
    pressed = []
    monkeypatch.setattr(ax, "label", lambda element: "Next")
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, ["AXPress"])
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: pressed.append(element)
        or (ax.AX.kAXErrorSuccess if confirmed else ax.AX.kAXErrorCannotComplete),
    )
    result = (
        contextlib.nullcontext()
        if confirmed
        else pytest.raises(executor_checks.Unanswered)
    )
    link = ax.Control(
        element="next", name="Next", role="link", rect=(10, 20, 40, 40), state=""
    )
    monkeypatch.setattr(ax, "controls", lambda pid, display: [link])
    click = {"action": "click", "x": 250, "y": 300}
    # The list was read before the page scrolled.
    listed = click | {"y": 700} if moved else click

    async def run() -> None:
        with result:
            await page.act(target, click, link)
        shown.hangs = hangs
        await page.act(target, dict(listed), link)

    if hangs:
        with pytest.raises(PlaywrightError, match="nothing was pressed"):
            asyncio.run(run())
    else:
        asyncio.run(run())
    assert pressed == ["next"] * (1 if hangs else 2)
    assert "down" not in log


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_speech_during_hover_prevents_click(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log = quartz_page

    async def run() -> None:
        may_act = asyncio.Event()
        may_act.set()

        async def sleep(seconds: float) -> None:
            if "move" in log:
                may_act.clear()

        monkeypatch.setattr(asyncio, "sleep", sleep)
        with pytest.raises(PlaywrightError, match="Action interrupted"):
            await page.act(
                target, {"action": "click", "x": 500, "y": 500}, may_act=may_act
            )

    asyncio.run(run())
    assert log == ["move"]


@pytest.fixture
def held_keys(quartz_page, monkeypatch: pytest.MonkeyPatch):
    """The page of quartz_page with real sleeps, and its key events as (kind, key code, flags, marker, time)."""
    page, target, _ = quartz_page
    quartz, events = macos_input.Q, []

    def record(tap, event) -> None:
        code = quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode)
        marker = quartz.CGEventGetIntegerValueField(
            event, quartz.kCGEventSourceUserData
        )
        kind = (
            "down" if quartz.CGEventGetType(event) == quartz.kCGEventKeyDown else "up"
        )
        events.append(
            (kind, code, quartz.CGEventGetFlags(event), marker, time.monotonic())
        )

    monkeypatch.setattr(quartz, "CGEventPost", record)
    monkeypatch.setattr(asyncio, "sleep", REAL_SLEEP)
    return page, target, events


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "keys,codes,modifier",
    [
        ("ArrowRight", [124], None),
        ("ArrowRight+d", [124, 2], None),
        ("Shift+Left", [123], "kCGEventFlagMaskShift"),
    ],
)
def test_held_keys_are_down_together_for_the_time(
    held_keys, keys: str, codes: list[int], modifier: str | None
) -> None:
    page, target, events = held_keys
    asyncio.run(page.act(target, {"action": "hold", "key": keys, "ms": 250}))
    flags = getattr(macos_input.Q, modifier) if modifier else 0
    marker = macos_input.MARKER
    # The key-up must not carry the modifiers: macOS would keep them held for the clicks that follow.
    assert [event[:4] for event in events] == [
        *(("down", code, flags, marker) for code in codes),
        *(("up", code, 0, marker) for code in codes),
    ]
    assert events[len(codes)][4] - events[len(codes) - 1][4] >= 0.25


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("reason", ["stop", "window", "takeover"])
def test_a_hold_cut_short_releases_every_key(held_keys, reason: str) -> None:
    page, target, events = held_keys

    def changed_window(target) -> None:
        raise PlaywrightError("Foreground window or display changed")

    async def run() -> None:
        action = {"action": "hold", "key": "ArrowRight+d", "ms": 3000}
        task = asyncio.create_task(page.act(target, action))
        while len(events) < 2 and not task.done():
            await REAL_SLEEP(0)
        if reason == "stop":
            task.cancel()
        elif reason == "window":
            page.check = changed_window
        else:
            page.monitor.generation += 1
        expected = asyncio.CancelledError if reason == "stop" else PlaywrightError
        with pytest.raises(expected):
            await task

    asyncio.run(run())
    assert [event[:2] for event in events] == [
        ("down", 124),
        ("down", 2),
        ("up", 124),
        ("up", 2),
    ]
    assert events[-1][4] - events[0][4] < 2


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "keys,milliseconds,message",
    [
        ("ArrowRight", 3001, "hold takes 1 to 3000 milliseconds"),
        ("ArrowRight+Nope", 500, "Unknown macOS keys"),
        ("w+Command", 500, "Unknown macOS keys"),
    ],
)
def test_a_hold_that_is_refused_presses_nothing(
    held_keys, keys: str, milliseconds: int, message: str
) -> None:
    page, target, events = held_keys
    with pytest.raises(PlaywrightError, match=message):
        asyncio.run(
            page.act(target, {"action": "hold", "key": keys, "ms": milliseconds})
        )
    assert not events


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_holding_space_on_a_send_button_names_it(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The confirmation reads the label from hit, so a hold that presses the focused button must report it."""
    page, target, _ = quartz_page
    monkeypatch.setattr(ax, "focus", lambda pid: "button")
    monkeypatch.setattr(ax, "pressed_labels", lambda element: ["Send"])
    hold = {"action": "hold", "ms": 500}
    for keys in ("ArrowRight+Space", "Space + d", "Space "):
        assert page.hit(target, {**hold, "key": keys}) == ("button", "Send")
    assert page.hit(target, {**hold, "key": "ArrowRight+d"}) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_drag_hovers_holds_and_paces_steps(quartz_page) -> None:
    page, target, log = quartz_page
    asyncio.run(
        page.act(
            target, {"action": "drag", "x": 100, "y": 200, "to_x": 900, "to_y": 600}
        )
    )
    assert log == [
        "move",
        macos_input.HOVER_S,
        "down",
        macos_input.HOLD_S,
        *["drag", macos_input.DRAG_STEP_S] * macos_input.DRAG_STEP_COUNT,
        "up",
        macos.SETTLE_S,
    ]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize("cancel_at", ["hover", "hold", "mid_drag"])
def test_a_cancelled_drag_releases_the_button_at_the_last_point(
    quartz_page, monkeypatch: pytest.MonkeyPatch, cancel_at: str
) -> None:
    page, target, _ = quartz_page
    quartz = macos_input.Q
    names = {
        quartz.kCGEventMouseMoved: "move",
        quartz.kCGEventLeftMouseDown: "down",
        quartz.kCGEventLeftMouseDragged: "drag",
        quartz.kCGEventLeftMouseUp: "up",
    }
    events: list[tuple[str, tuple[float, float], int, int]] = []

    def record(tap, event) -> None:
        point = quartz.CGEventGetLocation(event)
        events.append(
            (
                names[quartz.CGEventGetType(event)],
                (float(point.x), float(point.y)),
                quartz.CGEventGetIntegerValueField(
                    event, quartz.kCGEventSourceUserData
                ),
                quartz.CGEventGetIntegerValueField(
                    event, quartz.kCGMouseEventClickState
                ),
            )
        )

    monkeypatch.setattr(quartz, "CGEventPost", record)

    async def run() -> None:
        reached = asyncio.Event()

        async def sleep(seconds: float) -> None:
            if seconds == macos.READ_STOP_S:
                return
            kinds = [kind for kind, *_ in events]
            should_block = (
                (cancel_at == "hover" and kinds == ["move"])
                or (cancel_at == "hold" and kinds == ["move", "down"])
                or (cancel_at == "mid_drag" and kinds.count("drag") == 3)
            )
            if should_block:
                reached.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(asyncio, "sleep", sleep)
        action = {"action": "drag", "x": 100, "y": 200, "to_x": 900, "to_y": 600}
        task = asyncio.create_task(page.act(target, action))
        try:
            await asyncio.wait_for(reached.wait(), timeout=0.5)
        finally:
            if not task.done():
                task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    kinds = [kind for kind, *_ in events]
    assert all(marker == macos_input.MARKER for _, _, marker, _ in events)
    if cancel_at == "hover":
        assert kinds == ["move"]
    elif cancel_at == "hold":
        assert kinds == ["move", "down", "up"]
        assert events[-1][1] == (10.0, 20.0)
        assert events[-1][3] == 1
    else:
        assert kinds == ["move", "down", "drag", "drag", "drag", "up"]
        assert events[-1][1] == events[-2][1] == (25.0, 27.5)
        assert events[-1][3] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "reason,pattern",
    [
        ("takeover", "interrupted by user"),
        ("speech", "Action interrupted"),
        ("stop", "Action interrupted"),
        ("target", "Action target changed"),
    ],
)
def test_a_change_during_drag_hover_prevents_the_press(
    quartz_page, monkeypatch: pytest.MonkeyPatch, reason: str, pattern: str
) -> None:
    page, target, log = quartz_page
    checks = 0

    def check(current_target, window: bool = True) -> None:
        nonlocal checks
        checks += 1

    page.check = check

    async def run() -> None:
        may_act = asyncio.Event()
        may_act.set()
        stopped = asyncio.Event()
        destination = (2, "Column")

        def hit(current_target, entry: dict):
            return (1, "Card") if entry["x"] == 100 else destination

        page.hit = hit

        async def sleep(seconds: float) -> None:
            nonlocal destination
            if seconds != macos.READ_STOP_S and "move" in log:
                if reason == "takeover":
                    page.monitor.generation += 1
                elif reason == "speech":
                    may_act.clear()
                elif reason == "stop":
                    stopped.set()
                else:
                    destination = (3, "Trash")

        monkeypatch.setattr(asyncio, "sleep", sleep)
        action = {"action": "drag", "x": 100, "y": 200, "to_x": 900, "to_y": 600}
        expected_hits = ((1, "Card"), (2, "Column")) if reason == "target" else None
        with pytest.raises(PlaywrightError, match=pattern):
            await page.act(
                target,
                action,
                may_act=may_act,
                stopped=stopped,
                expected_hits=expected_hits,
            )

    asyncio.run(run())
    assert log == ["move"]
    if reason == "takeover":
        assert checks == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "action,settle",
    [
        ({"action": "key", "key": "5"}, "KEY_SETTLE_S"),
        ({"action": "key", "key": "ArrowLeft"}, "KEY_SETTLE_S"),
        ({"action": "key", "key": "Command+w"}, "SETTLE_S"),
        ({"action": "key", "key": "Escape"}, "SETTLE_S"),
        ({"action": "enter"}, "SETTLE_S"),
        ({"action": "scroll", "dy": 300}, "SETTLE_S"),
        ({"action": "drag", "x": 1, "y": 1, "to_x": 9, "to_y": 9}, "SETTLE_S"),
    ],
)
def test_an_action_waits_for_the_screen_to_follow(
    quartz_page, action: dict, settle: str
) -> None:
    page, target, log = quartz_page
    asyncio.run(page.act(target, action))
    assert log[-1] == getattr(macos, settle)


@pytest.mark.parametrize(
    "line,point",
    [
        ("scroll 950 500 300", (950, 500)),
        ("scroll 950,500 300", (950, 500)),
        ("scroll 950, 500, 300 Buy tickets", (950, 500)),
        ("scroll 300", None),
        ("scroll 950 500", "unreadable"),
    ],
)
def test_a_scroll_line_says_where(
    monkeypatch: pytest.MonkeyPatch, line: str, point
) -> None:
    where = {"x": point[0], "y": point[1]} if isinstance(point, tuple) else {}
    for desktop in (True, False):
        patch_all(monkeypatch, "executor", "DESKTOP", desktop)
        # The browser prompt has only the form without a place.
        if point == "unreadable" or (where and not desktop):
            with pytest.raises(ValueError):
                executor_actions.parse_action(line)
        else:
            assert executor_actions.parse_action(line) == {
                "action": "scroll",
                **where,
                "dy": 300,
            }


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_scroll_moves_the_pointer_to_its_place_without_a_click(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log = quartz_page
    quartz, posted = macos_input.Q, []
    post = quartz.CGEventPost

    def record(tap, event) -> None:
        posted.append(event)
        post(tap, event)

    monkeypatch.setattr(quartz, "CGEventPost", record)
    action = {"action": "scroll", "x": 900, "y": 500, "dy": 300}
    result = asyncio.run(page.act(target, action))
    assert log == ["move", macos_input.HOVER_S, "wheel", macos.SETTLE_S]
    assert tuple(quartz.CGEventGetLocation(posted[0])) == (90, 50)
    assert result["desktop_point"] == (90, 50)
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.callback, monitor.generation = Mock(), 0
    for event in posted:
        monitor.receive(None, quartz.CGEventGetType(event), event, None)
    monitor.callback.assert_not_called()
    assert monitor.generation == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_input_during_the_hover_cancels_a_scroll(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, log = quartz_page

    async def user_clicks(seconds: float) -> None:
        page.monitor.generation += seconds == macos_input.HOVER_S

    monkeypatch.setattr(asyncio, "sleep", user_clicks)
    with pytest.raises(PlaywrightError, match="interrupted by user input"):
        asyncio.run(
            page.act(target, {"action": "scroll", "x": 900, "y": 500, "dy": 300})
        )
    assert log == ["move"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_a_scroll_waits_for_the_panel_over_its_place(
    quartz_page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, target, _ = quartz_page
    page.pointer_bar = Mock(process=Mock(pid=42))
    monkeypatch.setattr(
        macos, "window_frames", lambda *args, **kwargs: [(80, 40, 100, 60)]
    )
    # The pointer itself is away from the panel.
    monkeypatch.setattr(macos.Q, "CGEventGetLocation", lambda _: (5.0, 5.0))
    scroll = {"action": "scroll", "x": 900, "y": 500, "dy": 300}
    assert page.panel_overlaps(target, scroll)
    assert not page.panel_overlaps(target, {**scroll, "x": 100})
    assert not page.panel_overlaps(target, {"action": "scroll", "dy": 300})


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("x", [900, 1200])
def test_a_scroll_never_asks_first(
    quartz_page, monkeypatch: pytest.MonkeyPatch, x: int
) -> None:
    """Neither for what is under its place nor for the name after it; a place off the display fails as it is done."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    page, target, log = quartz_page
    page.pointer_bar = Mock(process=Mock(pid=42))
    monkeypatch.setattr(macos, "window_frames", lambda *args, **kwargs: [])
    monkeypatch.setattr(ax, "hit", lambda x, y: "Buy now")
    monkeypatch.setattr(ax, "pressed_labels", lambda element: [element])
    monkeypatch.setattr(page, "foreground", lambda: target)
    confirm = AsyncMock(return_value=False)

    runner = Executor("", "", Tabs([page]), AsyncMock(), confirm)
    runner.may_act.set()
    action = runner.read_action(f"scroll {x} 500 300 Buy now")
    assert asyncio.run(runner.allowed(action, target))
    confirm.assert_not_awaited()
    run = page.act(target, action, expected_hits=runner.approved_desktop_hits)
    if x > 1000:
        with pytest.raises(PlaywrightError, match="outside the captured display"):
            asyncio.run(run)
        assert not log
    else:
        asyncio.run(run)
        assert "wheel" in log


def test_only_the_desktop_scroll_tool_takes_a_place() -> None:
    """The tool lists are made at import, so each mode is read in a process of its own."""
    script = (
        "import sys; from gateway import config; config.settings = config.from_command_line();"
        "from gateway.executor import actions; from gateway.tool_calls import ToolCall;"
        "call = ToolCall(function={'name': 'scroll', 'arguments': sys.stdin.read()});"
        "print(call.action(actions.EXECUTOR_PARAMETERS))"
    )
    for mode, arguments in (
        ("--desktop", {"x": 750, "y": 500, "dy": 300}),
        ("--no-desktop", {"dy": 300}),
    ):
        reply = subprocess.run(
            [sys.executable, "-c", script, mode],
            input=json.dumps(arguments),
            cwd=Path(gateway.__path__[0]).parent,
            capture_output=True,
            text=True,
            check=True,
        )
        assert reply.stdout.strip() == str({"action": "scroll", **arguments})


def test_a_windows_scroll_moves_the_pointer_to_its_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)
    mouse = Mock(wheel=AsyncMock())
    agent = Executor(
        "", "deepseek-chat", Tabs([Mock(mouse=mouse)]), AsyncMock(), AsyncMock()
    )
    agent.image_size = (1280, 800)
    asyncio.run(agent.execute(agent.read_action("scroll 960 200 300")))
    assert [call[0] for call in mouse.mock_calls] == ["move", "wheel"]
    mouse.move.assert_called_once_with(960, 200)
    mouse.wheel.assert_awaited_once_with(0, 300)
    mouse.reset_mock()
    with pytest.raises(PlaywrightError, match="outside the captured display"):
        asyncio.run(agent.execute(agent.read_action("scroll 1400 200 300")))
    asyncio.run(agent.execute(agent.read_action("scroll 300")))
    mouse.move.assert_not_called()
    mouse.wheel.assert_awaited_once_with(0, 300)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "fresh,clicked",
    [
        ([(10, "button", "Buy")], (45, 45)),  # moved by a late layout
        ([(11, "button", "Buy"), (10, "button", "Buy")], (45, 45)),  # one per row
        ([], None),  # gone
        ([(11, "button", "Buy")], None),  # gone, and another row has one too
        ([(10, "button", "Sold")], None),  # renamed
    ],
)
def test_a_moved_control_is_read_again_once(
    quartz_page, monkeypatch: pytest.MonkeyPatch, fresh: list, clicked
) -> None:
    page, target, log = quartz_page

    def control(element: int, role: str, name: str, at: int = 40) -> ax.Control:
        rect = (at, at, at + 10, at + 10)
        return ax.Control(element=element, role=role, name=name, rect=rect, state="")

    pressed = []

    def press(control, x, y, double, held, *, chromium) -> bool:
        if control["rect"][0] == 10:
            raise ax.ControlMoved("Control changed")
        pressed.append((x, y))
        return True

    monkeypatch.setattr(ax, "press_control", press)
    monkeypatch.setattr(
        ax, "controls", lambda pid, display: [control(*row) for row in fresh]
    )
    action = {"action": "click", "x": 150, "y": 150}
    run = page.act(target, action, control(10, "button", "Buy", 10))
    if clicked:
        asyncio.run(run)
        assert pressed == [clicked]
        assert (action["x"], action["y"]) == (450, 450)
    else:
        with pytest.raises(ax.ControlMoved):
            asyncio.run(run)
        assert pressed == []


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("role,closing", [("menu", True), ("button", False)])
@pytest.mark.parametrize("pressed", [True, False])
def test_the_next_click_waits_until_a_chosen_menu_has_closed(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    closing: bool,
    pressed: bool,
) -> None:
    page, target, _ = quartz_page
    waits = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(ax, "press_control", Mock(return_value=pressed))
    monkeypatch.setattr(macos, "click", AsyncMock())
    monkeypatch.setattr(macos.asyncio, "sleep", sleep)
    control = ax.Control(
        element=1, role=role, name="Dark", rect=(10, 10, 20, 20), state=""
    )
    asyncio.run(page.act(target, {"action": "click", "x": 150, "y": 150}, control))
    assert (sum(waits) >= 0.35) is closing


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "point,accepted", [("toolbar", True), ("popup", False), ("page", False)]
)
def test_a_hit_on_the_container_of_a_control_is_not_a_cover(
    monkeypatch: pytest.MonkeyPatch, point: str, accepted: bool
) -> None:
    parents = {"field": "group", "group": "toolbar", "popup": "window"}
    parents.update(toolbar="page", page="window")

    def attribute(element, key):
        return {
            "AXParent": parents.get(element),
            "AXRole": {"popup": "AXList", "page": "AXWebArea"}.get(element, "AXGroup"),
        }.get(key, True)

    monkeypatch.setattr(ax, "hit", lambda x, y: point)
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(
        ax, "label", lambda element: {"field": "Address", "popup": "Tips"}.get(element)
    )
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, out: (0, [])
    )
    control = ax.Control(
        element="field", name="Address", role="field", rect=(0, 0, 9, 9), state=""
    )
    if accepted:
        assert ax.press_control(control, 5, 5, False) is False
    else:
        with pytest.raises(ax.ControlMoved, match="Control is covered by AX"):
            ax.press_control(control, 5, 5, False)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "layer,accepted",
    [
        ({}, True),  # what Chrome lays over its tab strip
        ({"AXParent": "page"}, False),  # the backdrop of a dialog in a web page
        ({"AXParent": "sheet"}, False),
        ({"AXParent": "other window"}, False),
        ({"AXChildren": ["item"]}, False),
        ({"actions": ["AXPress"]}, False),
        ({"label": "Tips"}, False),
        ({"AXRole": "AXList"}, False),
    ],
)
def test_an_empty_layer_of_the_browser_window_does_not_cover_a_tab(
    monkeypatch: pytest.MonkeyPatch, layer: dict, accepted: bool
) -> None:
    tree = {
        "tab": {"AXParent": "strip", "AXRole": "AXRadioButton", "label": "Answer"},
        "strip": {"AXParent": "window", "AXRole": "AXTabGroup"},
        "page": {"AXParent": "window", "AXRole": "AXWebArea"},
        "sheet": {"AXParent": "window", "AXRole": "AXSheet"},
        "window": {"AXRole": "AXWindow"},
        "other window": {"AXRole": "AXWindow"},
        "layer": {"AXParent": "window", "AXRole": "AXGroup", "actions": [], **layer},
    }
    tree["tab"].update(AXEnabled=True, actions=["AXPress"])
    pressed = []
    monkeypatch.setattr(ax, "hit", lambda x, y: "layer")
    monkeypatch.setattr(ax, "attribute", lambda element, key: tree[element].get(key))
    monkeypatch.setattr(ax, "label", lambda element: tree[element].get("label", ""))
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyActionNames",
        lambda element, out: (0, tree[element].get("actions")),
    )
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementPerformAction",
        lambda element, name: pressed.append(element) or ax.AX.kAXErrorSuccess,
    )
    control = ax.Control(
        element="tab", name="Answer", role="radio", rect=(0, 0, 9, 9), state=""
    )
    if accepted:
        assert ax.press_control(control, 5, 5, False)
        assert pressed == ["tab"]
    else:
        with pytest.raises(ax.ControlMoved, match="Control is covered by AX"):
            ax.press_control(control, 5, 5, False)
        assert pressed == []


def test_keys_that_move_the_focus_do_not_cancel_the_typing_after_them(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Page(Desktop):
        async def act(self, target, action, control=None, **kwargs) -> None:
            self.actions.append(action["action"])
            self.editable += action["action"] == "key"

        async def page_ready(self, target) -> bool:
            return False

        async def elements(self, target) -> list:
            return []

        async def screenshot(self, target=None) -> bytes:
            return frame

    buffer = io.BytesIO()
    Image.new("RGB", (64, 40)).save(buffer, "JPEG")
    frame = buffer.getvalue()
    page = Page()
    monkeypatch.setattr(
        Page, "foreground", lambda self: Mock(image_size=(64, 40), size=(64, 40))
    )
    fence = page.foreground()
    monkeypatch.setattr(Page, "foreground", lambda self: fence)
    runner = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    replies = iter(["key Command+l\ntype hello\n", "done ok\n"])

    async def deltas(client, image, text):
        yield next(replies)

    monkeypatch.setattr(runner, "deltas", deltas)
    assert asyncio.run(runner.run("type hello")) == "ok"
    assert page.actions == ["key", "type"]


def test_the_history_says_which_key_a_listed_click_held(monkeypatch, desktop):
    texts, replies = [], iter(["click Shift #1", "click #1", "done checked"])

    async def deltas(self, client, image, text):
        texts.append(text)
        yield next(replies) + "\n"

    patch_all(monkeypatch, "executor", "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([ButtonDesktop()]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("select it")) == "checked"
    assert '"Save" (click with Shift)' in texts[1]
    assert '"Save" (click)' not in texts[1]
    assert '"Save" (click)' in texts[2]


@pytest.mark.parametrize("second", ["click #1", "click 500 500 Save"])
def test_review_compares_control_centres(monkeypatch, desktop, second):
    page = ButtonDesktop()
    replies = iter(["click #1", second, "done checked"])
    reviews = []

    async def deltas(self, client, image, text):
        reviews.append(isinstance(image, tuple))
        yield next(replies) + "\n"

    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("save it")) == "checked"
    assert page.actions == ["Save"]
    assert reviews == [False, False, True]


@pytest.mark.parametrize(
    "enabled,change_window", [(True, False), (False, False), (True, True)]
)
def test_review_after_checkbox_state_changes(
    monkeypatch, desktop, enabled, change_window
):
    class Checkbox(Desktop):
        checked = False

        def foreground(self):
            return LargeDisplay(display_id=self.window)

        async def elements(self, target):
            return [
                {
                    "role": "checkbox",
                    "name": "Alerts",
                    "state": " checked" if self.checked else " unchecked",
                    "rect": (1240, 708, 1320, 732),
                }
            ]

        async def screenshot(self, *, target):
            buffer = io.BytesIO()
            image = Image.new("RGB", target.image_size, "white")
            if self.checked:
                ImageDraw.Draw(image).rectangle((634, 354, 646, 366), fill="black")
            image.save(buffer, "PNG")
            return buffer.getvalue()

        async def act(self, target, action, control=None, **kwargs):
            self.actions.append(action["action"])
            self.checked = not self.checked
            if change_window:
                self.window += 1

    page = Checkbox()
    prompts = []
    reviews = []

    async def deltas(self, client, image, text):
        prompts.append(text)
        if isinstance(image, tuple):
            reviews.append(image)
        yield "click #1\n" if len(prompts) <= 2 else "done checked"

    monkeypatch.setattr(executor, "REVIEW_REPEAT", enabled)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    asyncio.run(runner.run("enable alerts"))
    assert "Alerts checked" in prompts[1]
    assert "NO EFFECT" not in prompts[1]
    if enabled and not change_window:
        assert page.actions == ["click"]
        assert page.checked
        assert len(reviews) == 1
        _, before, after = reviews[0]
        for uri, expected in [(before, 255), (after, 0)]:
            with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))) as crop:
                center = crop.getpixel((crop.width // 2, crop.height // 2))[0]
                assert abs(center - expected) < 10
    else:
        assert not reviews
        assert page.actions == ["click", "click"]


@pytest.mark.parametrize(
    "drawn,moves,noted",
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_small_change_is_noted_when_the_switch_renames_itself(
    monkeypatch, desktop, drawn, moves, noted
):
    class Switch(Desktop):
        on = False

        def foreground(self):
            return LargeDisplay(display_id=self.window)

        async def elements(self, target):
            name = "On" if self.on else "Off"
            return [{"role": "button", "name": name, "rect": (1240, 708, 1320, 732)}]

        async def screenshot(self, *, target):
            buffer = io.BytesIO()
            image = Image.new("RGB", target.image_size, "white")
            if self.on and drawn:
                ImageDraw.Draw(image).rectangle((634, 354, 646, 366), fill="black")
            image.save(buffer, "PNG")
            return buffer.getvalue()

        async def act(self, target, action, control=None, **kwargs):
            self.on = not self.on
            if moves:
                self.window += 1

    prompts = []

    async def deltas(self, client, image, text):
        prompts.append(text)
        yield "click #1\n" if len(prompts) == 1 else "done It is on."

    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([Switch()]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    asyncio.run(runner.run("turn it on"))
    assert "button On" in prompts[1]
    assert ("SMALL CHANGE" in prompts[1]) is noted
    assert "NO EFFECT" not in prompts[1]


@pytest.mark.parametrize("listed", [True, False])
def test_a_count_in_the_name_of_another_control_is_not_stuck(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, listed: bool
) -> None:
    class Stepper(ButtonDesktop):
        count = 0

        async def elements(self, target) -> list[dict]:
            value = self.count if listed else ""
            return [
                {"role": "button", "name": "+", "rect": (1240, 708, 1320, 732)},
                {"role": "text", "name": f"Quantity {value}", "rect": (0, 0, 90, 30)},
            ]

        async def screenshot(self, *, target=None) -> bytes:
            buffer = io.BytesIO()
            image = Image.new("RGB", target.image_size, "white")
            ImageDraw.Draw(image).text(
                (20, 20), str(self.count), "black", ImageFont.load_default(24)
            )
            image.save(buffer, "PNG")
            return buffer.getvalue()

        async def act(self, target, action, control=None, **kwargs) -> None:
            self.count += 1

    page, texts, events = Stepper(), [], []

    async def emit(event: dict) -> None:
        events.append(event)

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        texts.append(text)
        yield "click #1\n" if page.count < 14 else "done It is 14."

    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([page]), emit, AsyncMock())
    runner.may_act.set()
    asyncio.run(runner.run("set the quantity to 14"))
    assert "SMALL CHANGE" in texts[1]
    assert page.count == (14 if listed else executor.SMALL_CHANGE_REPEATS)
    assert (events[-1].get("status") == "stuck") is not listed


@pytest.mark.parametrize("total", [3, 7])
@pytest.mark.parametrize(
    "mode", ["counter", "renumber", "no_handle", "resize", "shift"]
)
def test_desktop_count_follows_the_control(monkeypatch, desktop, total, mode):
    class Counter(ButtonDesktop):
        handle = object()

        async def elements(self, target):
            control = (await super().elements(target))[0]
            control["name"] = self.label
            if mode != "no_handle":
                control["element"] = self.handle
            if self.actions and mode in ("resize", "shift"):
                # Symmetric growth keeps the center fixed. One-sided growth moves it.
                left = 1220 if mode == "resize" else 1240
                control["rect"] = (left, 708, 1340, 732)
            if mode == "renumber" and self.actions:
                return [
                    dict(control, name="Other", rect=(0, 0, 40, 40), element=object()),
                    control,
                ]
            return [control]

        async def act(self, target, action, control=None, **kwargs):
            self.actions.append(action["element"])
            self.label = f"Pad {len(self.actions)}" if mode != "renumber" else "Updated"

    page = Counter(label="Pad")
    reviews = []

    async def deltas(self, client, image, text):
        reviews.append(isinstance(image, tuple))
        if page.actions and mode == "shift":
            assert self.expected_clicks == ((504, 500, page.label),)
        number = 2 if mode == "renumber" and page.actions else 1
        yield f"click #{number}\n"

    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor, "MAX_STEPS", 25)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor(
        "", "local", Tabs([page]), AsyncMock(), AsyncMock(), click_count=(total, 1)
    )
    runner.may_act.set()
    answer = asyncio.run(runner.run("click the counter"))
    assert len(page.actions) == total
    assert page.actions[0] == "Pad"
    assert page.actions[1] == ("Updated" if mode == "renumber" else "Pad 1")
    assert answer == f"Dispatched {total} clicks."
    assert not any(reviews)


@pytest.mark.parametrize(
    "change",
    ["handle", "role", "position", "resize_without_handle", "window", "replaced"],
)
def test_desktop_count_drops_on_target_change(monkeypatch, desktop, change):
    class Replacement(ButtonDesktop):
        handle = object()

        def foreground(self):
            return LargeDisplay(
                display_id=2 if self.actions and change == "window" else 1
            )

        async def elements(self, target):
            entry = (await super().elements(target))[0]
            if change not in ("position", "resize_without_handle"):
                entry["element"] = self.handle
            if self.actions:
                if change == "handle":
                    entry["element"] = object()
                elif change == "replaced":
                    # The original control still exists elsewhere, with the same name.
                    return [
                        dict(entry, element=object()),
                        dict(entry, rect=(0, 0, 80, 24)),
                    ]
                elif change == "role":
                    entry["role"] = "checkbox"
                elif change == "position":
                    entry["rect"] = (100, 100, 180, 124)
                elif change == "resize_without_handle":
                    entry["rect"] = (1220, 708, 1340, 732)
            return [entry]

    page = Replacement()

    async def deltas(self, client, image, text):
        if len(page.actions) == 1:
            if change == "replaced":
                # The original handle moved. Its replacement at the old location must not bypass review.
                assert self.expected_clicks == ((16, 8, "Save"),)
            else:
                assert not self.expected_clicks
        yield "click #1\n" if len(page.actions) < 2 else "done checked"

    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor(
        "", "local", Tabs([page]), AsyncMock(), AsyncMock(), click_count=(2, 1)
    )
    runner.may_act.set()
    assert asyncio.run(runner.run("press twice")) == "checked"
    assert runner.click_count is None
    assert not runner.expected_clicks


def test_desktop_count_matches_a_renamed_group(monkeypatch, desktop):
    class Pair(ButtonDesktop):
        async def elements(self, target):
            return [
                {
                    "role": "button",
                    "name": f"{key} {self.actions.count(key)}",
                    "rect": (x, 700, x + 80, 740),
                    "element": key,
                }
                for x, key in [(600, "A"), (1880, "B")]
            ]

        async def act(self, target, action, control=None, **kwargs):
            self.actions.append(control["element"])

    async def deltas(self, client, image, text):
        assert not isinstance(image, tuple)
        if page.actions:
            n = len(page.actions) // 2
            assert self.expected_clicks == ((250, 500, f"A {n}"), (750, 500, f"B {n}"))
        yield "click #1\nclick #2\n"

    page = Pair()
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor(
        "", "local", Tabs([page]), AsyncMock(), AsyncMock(), click_count=(3, 2)
    )
    runner.may_act.set()
    assert (
        asyncio.run(runner.run("repeat the pair three times")) == "Dispatched 6 clicks."
    )
    assert page.actions == list("ABABAB")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "name,listed,listed_role,hit_role,hit_name",
    [
        ("the Green button", "Green", "button", "AXButton", "Blue"),
        ("Green按钮", "Green", "button", "AXButton", "Blue"),
        ("绿色按钮", "绿色", "button", "AXButton", "Blue"),
        ("綠色按鈕", "綠色", "button", "AXButton", "Blue"),
        ("绿色单选按钮", "绿色", "radio", "AXRadioButton", "Blue"),
        ("the + button", "+", "button", "AXButton", "-"),
        ("+按钮", "+", "button", "AXButton", "-"),
        ("Search text box", "Search", "field", "AXButton", "Blue"),
        ("搜索输入框", "搜索", "field", "AXButton", "Blue"),
        ("Green", "Green", "button", "AXTextField", "Search"),
        ("Green", "Green", "button", "AXTextArea", "Search"),
        ("Green", "Green", "button", "AXComboBox", "Search"),
    ],
)
def test_named_click_rejects_another_control(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    listed: str,
    listed_role: str,
    hit_role: str,
    hit_name: str,
) -> None:
    page, target, posted_events = quartz_page
    control = {"name": listed, "role": listed_role, "rect": (20, 40, 40, 60)}
    monkeypatch.setattr(page, "hit", lambda target, action: (2, hit_name))
    attributes = {"AXRole": hit_role, "AXTitle": hit_name}
    monkeypatch.setattr(ax, "attribute", lambda element, key: attributes.get(key))
    with pytest.raises(PlaywrightError, match=f"hits '{hit_name}'"):
        asyncio.run(
            page.act(
                target,
                {"action": "click", "element": name, "x": 800, "y": 500},
                listed_controls=[control],
            )
        )
    assert "down" not in posted_events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("kind", ["click", "double_click"])
@pytest.mark.parametrize("name", ["Green", "Green button"])
@pytest.mark.parametrize(
    "hit_role,parent_role",
    [
        ("AXWebArea", "AXWebArea"),
        ("AXGroup", "AXWebArea"),
        ("AXButton", "AXWebArea"),
        ("AXStaticText", "AXButton"),
    ],
)
def test_named_coordinate_miss_fails_before_posting_mouse_events(
    quartz_page,
    desktop: Desktop,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    name: str,
    hit_role: str,
    parent_role: str,
) -> None:
    """A named miss must fail before a wrong button can receive input."""
    page, target, posted_events = quartz_page
    control = {
        "role": "button",
        "name": "Green",
        "rect": (20, 40, 40, 60),
        "element": 1,
        "state": "",
    }
    buffer = io.BytesIO()
    Image.new("RGB", target.image_size, "white").save(buffer, "JPEG")
    monkeypatch.setattr(page, "foreground", lambda: target)
    monkeypatch.setattr(page, "page_ready", AsyncMock(return_value=False))
    monkeypatch.setattr(page, "focus", lambda target: None)
    monkeypatch.setattr(page, "elements", AsyncMock(return_value=[control]))
    monkeypatch.setattr(page, "screenshot", AsyncMock(return_value=buffer.getvalue()))
    monkeypatch.setattr(page, "title", AsyncMock(return_value="B2 fixture"))
    monkeypatch.setattr(page, "hit", lambda target, action: (2, ""))

    def attribute(element: int, attribute_name: str) -> str | int | None:
        if attribute_name == "AXRole":
            return (
                hit_role
                if element == 2
                else parent_role if element == 3 else "AXWebArea"
            )
        elif attribute_name == "AXParent":
            return element + 1 if element < 4 else None
        elif attribute_name == "AXTitle":
            return (
                "Blue"
                if (element == 2 and hit_role == "AXButton")
                or (element == 3 and parent_role == "AXButton")
                else None
            )
        else:
            return None

    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, output: (0, [])
    )
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor, "MAX_STEPS", 2)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    command = "double" if kind == "double_click" else "click"
    replies = iter([f"{command} 800 500 {name}\n", "done inspected\n"])

    async def deltas(
        client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        yield next(replies)

    emit = AsyncMock()
    runner = Executor("", "local", Tabs([page]), emit, AsyncMock(return_value=False))
    runner.may_act.set()
    monkeypatch.setattr(runner, "deltas", deltas)
    asyncio.run(runner.run("Click Green once"))
    actions = [
        call.args[0]
        for call in emit.await_args_list
        if call.args[0]["type"] == "action"
    ]
    assert len(actions) == 1
    assert actions[0]["status"] == "failed"
    assert "Green" in actions[0]["message"]
    assert "down" not in posted_events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "hit_role,parent_role,pressable,name,x",
    [
        ("AXImage", "AXWebArea", False, "Green", 800),
        ("AXStaticText", "AXWebArea", False, "Green", 800),
        ("AXHeading", "AXWebArea", False, "Green", 800),
        ("AXTextField", "AXWebArea", False, "Green", 800),
        ("AXWebArea", None, False, "Green checkbox", 800),
        ("AXWebArea", None, False, "the Green button", 300),
        ("AXGroup", "AXButton", False, "Green", 800),
        ("AXGroup", "AXWebArea", True, "Green", 800),
        ("AXGroup", "AXWebArea", False, "Sun", 800),
        ("AXGroup", "AXWebArea", False, "Green", 300),
        (None, None, False, "Green", 800),
        ("AXGroup", None, False, "Green", 800),
        ("AXGroup", "AXWebArea", False, "", 800),
    ],
)
def test_background_guard_keeps_content_and_on_target_coordinate_clicks(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    hit_role: str | None,
    parent_role: str | None,
    pressable: bool,
    name: str,
    x: int,
) -> None:
    """A listed tab with the same name must not suppress clicks on unlisted content."""
    page, target, posted_events = quartz_page
    control = {
        "role": "tab",
        "name": "Green",
        "rect": (20, 40, 40, 60),
        "element": 1,
        "state": "",
    }

    def attribute(element: int, attribute_name: str) -> str | int | None:
        if attribute_name == "AXRole":
            return hit_role if element == 2 else parent_role
        elif attribute_name == "AXParent":
            return 3 if element == 2 else None
        else:
            return None

    monkeypatch.setattr(
        page, "hit", lambda target, action: (2, "") if hit_role else None
    )
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(
        ax.AX,
        "AXUIElementCopyActionNames",
        lambda element, output: (0, ["AXPress"] if pressable else []),
    )
    observation = asyncio.run(
        page.act(
            target,
            {"action": "click", "element": name, "x": x, "y": 500},
            listed_controls=[dict(control, rect=(60, 40, 70, 60)), control],
        )
    )
    assert observation["execution_method"] == "pointer"
    assert posted_events.count("down") == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_background_guard_uses_display_relative_control_bounds(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A display left of the main screen must not turn an on-target click into a miss."""
    page, _, posted_events = quartz_page
    target = macos.Target(1, 2, (-100, 0, 0, 100), 3, (-100, 0, 0, 100), 0)
    monkeypatch.setattr(page, "hit", lambda target, action: (2, ""))
    monkeypatch.setattr(
        ax, "attribute", lambda element, name: "AXWebArea" if name == "AXRole" else None
    )
    control = {
        "role": "button",
        "name": "Green",
        "rect": (20, 40, 40, 60),
        "element": 1,
        "state": "",
    }
    asyncio.run(
        page.act(
            target,
            {"action": "click", "element": "Green", "x": 300, "y": 500},
            listed_controls=[control],
        )
    )
    assert posted_events.count("down") == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "name,wanted,pointed_at",
    [
        ("A+ button", "A+", "A-"),
        ("A- button", "A\u2212", "A+"),
        ("C# button", "C#", "C++"),
        ("+5 button", "+5", "-5"),
        ("Add #3 button", "+ Add #3", "+ Add #4"),
        ("+ Add #3 button", "+ Add #3", "- Add #3"),
        ("+ C+ button", "+ C+", "+ C++ >"),
    ],
)
def test_named_click_tells_names_with_the_same_letters_apart(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    wanted: str,
    pointed_at: str,
) -> None:
    """The point is on a listed button, but not on the one that the model names."""
    page, target, posted_events = quartz_page
    controls = [
        {
            "role": "button",
            "name": listed,
            "rect": rect,
            "element": element,
            "state": "",
        }
        for element, listed, rect in [
            (1, pointed_at, (20, 40, 40, 60)),
            (2, wanted, (60, 40, 80, 60)),
        ]
    ]
    monkeypatch.setattr(page, "hit", lambda target, action: (1, pointed_at))
    attributes = {"AXRole": "AXButton", "AXTitle": pointed_at}
    monkeypatch.setattr(ax, "attribute", lambda element, key: attributes.get(key))
    press_control = Mock(return_value=True)
    monkeypatch.setattr(ax, "press_control", press_control)
    with pytest.raises(PlaywrightError, match="Click missed"):
        asyncio.run(
            page.act(
                target,
                {"action": "click", "element": name, "x": 300, "y": 500},
                listed_controls=controls,
            )
        )
    press_control.assert_not_called()
    assert "down" not in posted_events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "name,listed",
    [
        ("Save button", "Save\u2026"),
        ("New button", "+ New"),
        ("Next > button", "Next"),
        ("Sign in button", "Sign-in"),
        ("the Green button.", "Green"),
        ("\uff0b button", "+"),
        ("Add #3 button", "+ Add #3"),
        ("+ Add #3", "Add #3"),
        ("Page #2", "Page #2 >"),
        ("Word", "Word\u2122"),
        ("Word\u2122 button", "Word"),
    ],
)
def test_named_click_ignores_symbols_that_only_one_name_has(
    name: str, listed: str
) -> None:
    control = {"role": "button", "name": listed}
    assert macos.matching_controls(name, [control]) == [control]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_literal_button_name_takes_precedence_over_role_suffix(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Green button names a literal control before it describes the Green button."""
    page, target, posted_events = quartz_page
    controls = [
        {
            "role": "button",
            "name": "Green",
            "rect": (20, 40, 40, 60),
            "element": 1,
            "state": "",
        },
        {
            "role": "button",
            "name": "Green button",
            "rect": (60, 40, 80, 60),
            "element": 2,
            "state": "",
        },
    ]
    monkeypatch.setattr(page, "hit", lambda target, action: (1, "Green"))
    monkeypatch.setattr(
        ax, "attribute", lambda element, name: "AXButton" if name == "AXRole" else None
    )
    monkeypatch.setattr(ax, "label", lambda element: "Green")
    with pytest.raises(PlaywrightError, match="Click missed 'Green button'"):
        asyncio.run(
            page.act(
                target,
                {"action": "click", "element": "Green button", "x": 300, "y": 500},
                listed_controls=controls,
            )
        )
    assert "down" not in posted_events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize("child_role", ["AXStaticText", "AXImage"])
@pytest.mark.parametrize("inside_button", [False, True])
def test_unlisted_content_group_can_share_a_listed_control_name(
    quartz_page,
    monkeypatch: pytest.MonkeyPatch,
    child_role: str,
    inside_button: bool,
) -> None:
    """Chromium exposes a canvas with fallback text as a group around its content."""
    page, target, posted_events = quartz_page
    roles = {
        2: "AXGroup",
        3: "AXButton" if inside_button else "AXWebArea",
        4: child_role,
    }

    def attribute(element: int, attribute_name: str) -> str | int | list[int] | None:
        if attribute_name == "AXRole":
            return roles.get(element)
        elif attribute_name == "AXTitle":
            return "Blue" if inside_button and element == 3 else None
        elif attribute_name == "AXParent":
            return 3 if element == 2 else None
        elif attribute_name == "AXChildren":
            return [4] if element == 2 else []
        else:
            return None

    monkeypatch.setattr(page, "hit", lambda target, action: (2, ""))
    monkeypatch.setattr(ax, "attribute", attribute)
    monkeypatch.setattr(
        ax.AX, "AXUIElementCopyActionNames", lambda element, output: (0, [])
    )
    controls = [
        {
            "role": "radio",
            "name": "Whiteboard",
            "rect": (20, 40, 40, 60),
            "element": 1,
            "state": "",
        }
    ]
    operation = page.act(
        target,
        {"action": "click", "element": "Whiteboard", "x": 800, "y": 500},
        listed_controls=controls,
    )
    if inside_button:
        with pytest.raises(PlaywrightError, match="Click missed"):
            asyncio.run(operation)
        assert "down" not in posted_events
    else:
        observation = asyncio.run(operation)
        assert observation["execution_method"] == "pointer"
        assert posted_events.count("down") == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_only_unselected_native_tabs_are_marked_for_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = {
        "window": {
            "AXRole": "AXWindow",
            "AXChildren": ["selected", "other", "radio", "unknown", "web"],
        },
        "web": {"AXRole": "AXWebArea", "AXChildren": ["page tab"]},
    }
    for i, name in enumerate(("selected", "other", "radio", "unknown", "page tab")):
        tree[name] = {
            "AXRole": "AXRadioButton",
            "AXSubrole": None if name == "radio" else "AXTabButton",
            "AXValue": None if name == "unknown" else name == "selected",
            "AXTitle": name,
            "AXEnabled": True,
            "rect": (50 * i, 0, 50 * i + 40, 40),
        }
    show_tree(monkeypatch, tree)
    controls = ax.controls(1, (0, 0, 800, 600))
    assert len(controls) == 5
    assert [c["name"] for c in controls if c.get("inactive_tab")] == ["other"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
def test_macos_modified_space_on_focused_risky_control_asks_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS desktop confirmation checks must inspect focused controls on modified Space."""
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    monkeypatch.setattr(macos.ax, "focus", lambda pid: "focused-delete-element")
    monkeypatch.setattr(macos.ax, "pressed_labels", lambda element: ["Delete"])
    target = macos.Target(7, 9, (0, 0, 1470, 956), 1, (0, 0, 1470, 956), 1)
    assert page.hit(target, {"action": "key", "key": "Shift+Space"}) == (
        "focused-delete-element",
        "Delete",
    )
    assert page.hit(target, {"action": "press_key", "key": "Control+Space"}) == (
        "focused-delete-element",
        "Delete",
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "name, nearby, asks",
    [
        ("Subscribe", "$12/month", True),
        ("Subscribe", "Newsletter", False),
        ("Upgrade plan", "每月 18 元", True),
        ("Delete", "Trash", True),
        ("Delete", "Inbox", False),
        ("删除", "此操作无法撤销", True),
    ],
)
def test_ax_control_uses_nearby_static_text(monkeypatch, name, nearby, asks):
    tree = {
        "button": {"AXRole": "AXButton", "AXParent": "group", "AXTitle": name},
        "group": {"AXRole": "AXGroup", "AXChildren": ["text", "button"]},
        "text": {"AXRole": "AXStaticText", "AXValue": nearby},
    }
    monkeypatch.setattr(ax, "attribute", lambda node, key: tree.get(node, {}).get(key))
    assert macos.DesktopPage.presses_checkout(("button", name)) is asks
