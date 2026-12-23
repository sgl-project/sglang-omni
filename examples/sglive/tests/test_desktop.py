"""Desktop safety checks. These tests do not capture the screen or post events."""

import asyncio
import base64
import io
import json
import socket
import subprocess
import sys
from array import array
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx

ORIGINAL_ASYNC_SEND = httpx.AsyncClient.send
REAL_SLEEP = asyncio.sleep
import pytest
from fastapi import WebSocket
from gateway import executor, server
from gateway.click_review import ClickReview
from gateway.executor import Executor, Tabs
from gateway.server import Gateway, local_client, own_page
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway import accessibility as ax
    from gateway import macos, macos_input
elif sys.platform == "win32":
    from gateway import desktop as windows_desktop
    from gateway.desktop import on_physical_input


@dataclass
class Desktop:
    window: int = 1
    editable: int = 2
    actions: list[str] = field(default_factory=list)
    monitor: Mock = field(default_factory=lambda: Mock(generation=0))

    def foreground(self) -> int:
        return self.window

    def initial_pointer(self) -> dict[str, tuple[float, float]]:
        return {"desktop_point": (20, 50), "px": (32, 80)}

    def focus(self, target: int) -> int:
        return self.editable

    async def page_ready(self, target: int) -> bool:
        return False

    def hit(self, target: int, action: dict) -> None:
        return None

    def hit_control(
        self, hit: tuple[int | str, str] | None, controls: list[dict]
    ) -> bool:
        return False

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
    ) -> None:
        self.actions.append(action["action"])

    async def title(self) -> str:
        return "Editor"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Desktop:
    for module in (server, executor):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", True)
    return Desktop()


@pytest.mark.parametrize(
    "answer,approved",
    [
        ("确认。", True),
        ("Confirm!", True),
        ("确认发送。", True),
        ("好的。", True),
        ("OK.", True),
        ("Yes, send it.", True),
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
        monkeypatch.setattr(server, "route_request", route)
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

        monkeypatch.setattr(server, "route_request", route)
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
        hits = iter([(1, "Send"), (2, "")])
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
        monkeypatch.setattr(server, "DESKTOP", False)
        monkeypatch.setattr(server, "MACOS", False)
        monkeypatch.setattr(server, "FRONT_WS", "")
        socket.accept, socket.close = AsyncMock(), AsyncMock()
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
        monkeypatch.setattr(server, "DESKTOP", False)
        monkeypatch.setattr(server, "MACOS", False)
        monkeypatch.setattr(server, "FRONT_WS", "")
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

    class Rect:
        def __init__(self, rect):
            self.origin = rect[:2]
            self.size = Mock(width=rect[2] - rect[0], height=rect[3] - rect[1])

    def windows(options, relative):
        x1, y1, x2, y2 = state["window"]
        bounds = {"X": x1, "Y": y1, "Width": x2 - x1, "Height": y2 - y1}
        return [
            {
                "kCGWindowOwnerPID": 5,
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 11,
                "kCGWindowBounds": bounds,
            }
        ]

    monkeypatch.setattr(macos, "front_app", lambda: Mock(processIdentifier=lambda: 5))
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

        async def title(self):
            return "Probe"

    class Done(executor.Executor):
        async def deltas(self, client, image, text):
            yield "done ok\n"

    async def emit(event):
        pass

    run = Done("", "fake", executor.Tabs([Page()]), emit, AsyncMock(return_value=False))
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
            server,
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
        patch("gateway.desktop.keyboard.Listener") as keyboard,
        patch("gateway.desktop.mouse.Listener") as mouse,
    ):
        on_physical_input(interruptions.append)

    listener = mouse if virtual_key is None else keyboard
    injected = 0x01 if virtual_key is None else 0x10
    event_filter = listener.call_args.kwargs["win32_event_filter"]
    assert event_filter(message, Mock(flags=injected, vkCode=virtual_key))
    assert interruptions == []
    assert event_filter(message, Mock(flags=0, vkCode=virtual_key))
    assert interruptions == expected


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
    user32.OpenClipboard.return_value = 1
    user32.GetClipboardData.return_value = 0
    user32.EmptyClipboard.return_value = 0 if failure == "empty" else 1
    user32.SetClipboardData.return_value = 0 if failure == "set-data" else 42

    kernel32 = Mock()
    kernel32.GlobalAlloc.return_value = 0 if failure == "alloc" else 101
    kernel32.GlobalLock.return_value = 0 if failure == "lock-write" else 202

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", Mock())

    with pytest.raises(PlaywrightError):
        windows_desktop.swap_clipboard("hello")

    user32.CloseClipboard.assert_called_once_with()
    if expect_free:
        kernel32.GlobalFree.assert_called_once_with(101)
    else:
        kernel32.GlobalFree.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
def test_windows_swap_clipboard_skips_unreadable_previous_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = Mock()
    user32.OpenClipboard.return_value = 1
    user32.GetClipboardData.return_value = 99
    user32.EmptyClipboard.return_value = 1
    user32.SetClipboardData.return_value = 42

    kernel32 = Mock()
    kernel32.GlobalAlloc.return_value = 101
    # First lock (reading previous) fails; second lock (writing new text) succeeds.
    kernel32.GlobalLock.side_effect = [0, 202]

    monkeypatch.setattr(windows_desktop, "user32", user32)
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    monkeypatch.setattr(windows_desktop.ctypes, "memmove", Mock())

    assert windows_desktop.swap_clipboard("hello") is None
    kernel32.GlobalUnlock.assert_called_once_with(101)
    kernel32.GlobalFree.assert_not_called()
    user32.CloseClipboard.assert_called_once_with()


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
def test_only_input_on_the_client_answers_a_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    pid: int | str | None,
    kind: str,
    target: int,
    acts: bool,
) -> None:
    """Other input during the question stops the task, so a yes cannot act on what the user changed meanwhile."""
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
            if event["type"] == "confirm_request":
                asked.set()
            elif event["type"] in ("action", "stopped"):
                finished.set()

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(server, "gateway", gateway)
        monkeypatch.setattr(server, "DESKTOP", True)
        monkeypatch.setattr(server, "MACOS", True)
        monkeypatch.setattr(server, "FRONT_WS", "")
        monkeypatch.setattr(server, "own_page", lambda socket: True)
        monkeypatch.setattr(server, "local_client", lambda socket: True)
        monkeypatch.setattr(
            server,
            "route_request",
            AsyncMock(return_value={"action": "press_key", "key": "Command+w"}),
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
        send(type="confirm", id=gateway.confirmation_id, ok=True)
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
        monkeypatch.setattr(desktop, "hit", lambda target, action: (8, "Submit"))
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
        runner.may_act.set()
        action = {"action": "click", "element": "OK", "x": 400, "y": 200}
        assert not await runner.allowed(action, 1, 2)
        assert confirm.await_args.args[0]["target"] == "Submit"

    asyncio.run(run())


def test_drag_onto_risky_destination_requires_confirmation_and_binds_both_endpoints(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        point_hits: dict[tuple[int, int], tuple[int, str]] = {
            (200, 250): (1, "Draft.txt"),
            (700, 500): (9, "Delete"),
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
        assert confirm.await_args.args[0]["target"] == "Delete"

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
    monkeypatch.setattr(ax, "attribute", lambda element, name: "AXSecureTextField")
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
    board.changeCount.side_effect = [5, 5, 6, 7 if changed else 6]
    monkeypatch.setattr(
        ax.AppKit, "NSPasteboard", Mock(generalPasteboard=lambda: board)
    )
    with pytest.raises(asyncio.CancelledError):
        with ax.Paste("text"):
            raise asyncio.CancelledError
    assert board.clearContents.call_count == (1 if changed else 2)


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
def test_shortcut_is_tagged_and_balanced(monkeypatch: pytest.MonkeyPatch) -> None:
    quartz = macos_input.Q
    sent = []
    monkeypatch.setattr(quartz, "CGEventPost", lambda tap, event: sent.append(event))
    macos_input.keypress("Command+Shift+z")
    assert [quartz.CGEventGetType(event) for event in sent] == [
        quartz.kCGEventKeyDown,
        quartz.kCGEventKeyUp,
    ]
    # The key-up must not carry the modifiers: macOS would keep them held for the clicks that follow.
    assert [quartz.CGEventGetFlags(event) for event in sent] == [
        quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift,
        0,
    ]
    for event in sent:
        assert (
            quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
            == macos_input.MARKER
        )
    for alias, full_name in (
        ("Left", "arrowleft"),
        ("Right", "arrowright"),
        ("Down", "arrowdown"),
        ("Up", "arrowup"),
    ):
        before = len(sent)
        macos_input.keypress(alias)
        pair = sent[before:]
        assert [quartz.CGEventGetType(event) for event in pair] == [
            quartz.kCGEventKeyDown,
            quartz.kCGEventKeyUp,
        ]
        assert [
            quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode)
            for event in pair
        ] == [macos_input.KEYS[full_name]] * 2
        assert all(
            quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
            == macos_input.MARKER
            for event in pair
        )
    expected_count = len(sent)
    for unknown in ("not-a-modifier+q", "not-a-key", "Command+not-a-key"):
        with pytest.raises(PlaywrightError):
            macos_input.keypress(unknown)
    assert len(sent) == expected_count


@pytest.mark.parametrize("native_enabled", [True, False])
def test_desktop_lifetime_stops_listener_and_releases_client(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch, native_enabled: bool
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
        monkeypatch.setattr(server, "FRONT_WS", "")
        monkeypatch.setattr(server, "STATUS_BAR", native_enabled)
        bar = MagicMock(pid=4242)
        bar.poll.return_value = None
        # Note (Jinyan): an empty mock stdout reports EOF, but this fixture represents a live bar.
        monkeypatch.setattr(server.BarProcess, "read_lines", Mock())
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
            client.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
            gateway.desktop_connected = True
            await server.client_socket(client)
            # A second page is told apart from a failure, so it can say another page is in use.
            client.close.assert_awaited_once_with(code=server.DUPLICATE_PAGE)
            client.accept.reset_mock()
            gateway.desktop_connected = False
            gateway.dictating = True
            await server.client_socket(client)
            client.accept.assert_awaited_once()
            assert json.loads(client.send_text.await_args_list[0].args[0]) == {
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
                [sys.executable, "-m", server.BAR_MODULE, "--controls", "--cursor"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=server.ROOT,
            )
            bar.wait.assert_called_once()
            assert desktop.pointer_bar is None and desktop.hidden_process_id is None
            # The capture leaves out the windows of this process, so the model does not see the bar.
            assert hidden == [4242]
        else:
            start_bar.assert_not_called()
            assert hidden == [None]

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
        monkeypatch.setattr(executor, "DESKTOP", True)
        monkeypatch.setattr(executor, "MACOS", True)
        monkeypatch.setattr(executor, "STYLE", "line")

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
                if executor.STYLE != "tools":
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
        monkeypatch.setattr(executor, "DESKTOP", True)
        monkeypatch.setattr(executor, "MACOS", False)
        monkeypatch.setattr(executor, "STYLE", "line")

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
        monkeypatch.setattr(executor, "STYLE", "tools")
        with patch.object(httpx, "AsyncClient", return_value=tools_client):
            tools_result = await asyncio.wait_for(
                tools_agent.run("Windows tools"), timeout=1.0
            )
        assert tools_result == "ok"
        assert windows_elements_calls == 0

    asyncio.run(verify())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Quartz drag")
def test_macos_drag_maps_control_center_and_aborts_on_user_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert executor.parse_action("drag #2 800 500 Move card") == {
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
        ("click #1", True, ["Send"]),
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
                page.label = "Send"
            yield f"{line}\n"
        else:
            yield "done looked again"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
    monkeypatch.setattr(executor, "STYLE", "line")
    runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("save it")) == "looked again"
    assert page.actions == []
    assert "the active window changed before click" in texts[1]
    assert "write done" in texts[1]  # the way out when the target is gone
    assert line not in texts[1]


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
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
        yield "click #1\nenter\n" if len(texts) < 3 else "done sent"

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
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
    assert not isinstance(caught.value, executor.Unanswered)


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
        assert isinstance(caught.value, executor.Unanswered) == unsure


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz event injection")
@pytest.mark.parametrize(
    "states,error",
    [
        ([(0, (0, 0))] * 99, "did not enter it"),
        ([(0, (0, 0)), (0, (0, 0)), (5, (5, 0))], None),  # the app is slow
        ([(5, (0, 5)), (5, (5, 0))], None),  # the same text over a selection
        ([(None, None)] * 2, None),  # the app does not say
    ],
)
def test_text_that_does_not_appear_may_still_be_typed(
    quartz_page, monkeypatch: pytest.MonkeyPatch, states: list, error: str | None
) -> None:
    page, target, log = quartz_page
    answers = iter(states)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(ax, "focus", lambda pid: 1)
    monkeypatch.setattr(ax, "insert", lambda element, text: True)
    monkeypatch.setattr(ax, "text_state", lambda element: next(answers))
    typing = page.act(target, {"action": "type", "text": "hello"})
    if error:
        with pytest.raises(executor.Unanswered, match=error):
            asyncio.run(typing)
    else:
        asyncio.run(typing)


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
    monkeypatch.setattr(macos, "front_window", lambda *args: (2, (0, 0, 100, 100)))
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
        (["form"], "Delete", True, False),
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
        "Delete": "form",
        "form": "page",
        "other button": "page",
    }
    answers = iter(guesses)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: chromium)
    monkeypatch.setattr(ax, "hit", lambda x, y: next(answers, then))
    monkeypatch.setattr(
        ax, "label", lambda element: element if element == "Delete" else ""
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
        ("text in Delete", True),
        ("icon in Delete", True),
        ("Delete", True),
        ("text in Save", False),
        ("text in the row", False),  # the row is named by its Delete button
        ("text in the page", False),
    ],
)
def test_a_click_on_the_text_in_a_risky_button_asks_first(
    quartz_page, monkeypatch: pytest.MonkeyPatch, point: str, asks: bool
) -> None:
    monkeypatch.setattr(executor, "DESKTOP", True)
    monkeypatch.setattr(executor, "MACOS", True)
    page, target, _ = quartz_page
    page.pointer_bar = None
    tree = {
        "text in Delete": ("AXStaticText", "", "span"),
        "icon in Delete": ("AXImage", "Bin", "Delete"),
        "span": ("AXGroup", "", "Delete"),
        "Delete": ("AXButton", "Delete", "row"),
        "text in Save": ("AXStaticText", "", "Save"),
        "Save": ("AXButton", "Save", "row"),
        "text in the row": ("AXStaticText", "", "row"),
        "row": ("AXRow", "Draft Delete", "page"),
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


@pytest.fixture
def quartz_page(monkeypatch: pytest.MonkeyPatch):
    """A desktop page whose events, sleeps and lookups are recorded in order; nothing reaches the real desktop."""
    log = []
    target = macos.Target(1, 2, (0, 0, 100, 100), 3, (0, 0, 100, 100), 0)
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = Mock(generation=0)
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
    monkeypatch.setattr(ax, "check_input", lambda element: None)
    return page, target, log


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

    def press(*args) -> bool:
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

    def press(control, x, y, double) -> bool:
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


@pytest.mark.parametrize("second", ["click #1", "click 500 500 Save"])
def test_review_compares_control_centres(monkeypatch, desktop, second):
    page = ButtonDesktop()
    replies = iter(["click #1", second, "done checked"])
    reviews = []

    async def deltas(self, client, image, text):
        reviews.append(isinstance(image, tuple))
        yield next(replies) + "\n"

    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
    monkeypatch.setattr(executor, "SETTLE_S", 0)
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

    monkeypatch.setattr(executor, "SETTLE_S", 0)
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

    monkeypatch.setattr(executor, "SETTLE_S", 0)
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
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor(
        "", "local", Tabs([page]), AsyncMock(), AsyncMock(), click_count=(3, 2)
    )
    runner.may_act.set()
    assert (
        asyncio.run(runner.run("repeat the pair three times")) == "Dispatched 6 clicks."
    )
    assert page.actions == list("ABABAB")


DEFAULT_COUNTER_CONTROLS: tuple[dict, ...] = (
    {
        "role": "button",
        "name": "Blue",
        "state": "",
        "rect": (600, 708, 680, 732),
        "element": "blue_element",
    },
    {
        "role": "button",
        "name": "Green",
        "state": "",
        "rect": (1240, 708, 1320, 732),
        "element": "green_element",
    },
    {
        "role": "text",
        "name": "Note",
        "state": "",
        "rect": (600, 820, 1400, 960),
        "element": "note_element",
    },
    {
        "role": "button",
        "name": "保存",
        "state": "",
        "rect": (1400, 708, 1480, 732),
        "element": "save_cn_element",
    },
)


@dataclass
class CounterDesktop(Desktop):
    """A macOS desktop page with Blue, Green, Note and a small click counter beside Green."""

    controls: list[dict] = field(
        default_factory=lambda: [dict(control) for control in DEFAULT_COUNTER_CONTROLS]
    )
    clicks: int = 0
    page_hit: tuple[str, str] | None = None
    live_hit_matches: bool = False
    hit_calls: int = 0
    display_id: int = 1

    def foreground(self) -> LargeDisplay:
        return LargeDisplay(display_id=self.display_id)

    def in_place(self, target: LargeDisplay, control: dict, action: dict) -> bool:
        return True

    def hit(self, target: LargeDisplay, action: dict) -> tuple[str, str] | None:
        self.hit_calls += 1
        return self.page_hit

    def hit_control(self, hit: tuple[str, str] | None, controls: list[dict]) -> bool:
        return self.live_hit_matches

    async def elements(self, target: LargeDisplay) -> list[dict]:
        return self.controls

    async def screenshot(self, *, target: LargeDisplay | None = None) -> bytes:
        image = Image.new("RGB", (1280, 720), "white")
        draw = ImageDraw.Draw(image)
        if self.clicks:
            draw.rectangle((700, 354, 712, 366), fill="black")
        else:
            pass
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()

    async def act(
        self,
        target: LargeDisplay,
        action: dict,
        control: dict | None = None,
        *,
        may_act: asyncio.Event | None = None,
        stopped: asyncio.Event | None = None,
        expected_hits: tuple[tuple[str, str] | None, ...] | None = None,
    ) -> None:
        self.actions.append(action["action"])
        if control is not None and control["name"] == "Green":
            self.clicks += 1
        elif action["action"] == "click" and "x" in action:
            x, y = (
                min(size - 1, action[axis] / 1000 * size)
                for axis, size in zip("xy", target.size)
            )
            green = next(
                (entry for entry in self.controls if entry["name"] == "Green"), None
            )
            if green is not None:
                left, top, right, bottom = green["rect"]
                if left <= x < right and top <= y < bottom:
                    self.clicks += 1
                else:
                    pass
            else:
                pass
        else:
            pass


def run_desktop_replies(
    monkeypatch: pytest.MonkeyPatch,
    page: CounterDesktop,
    replies: list[str],
    *,
    task: str = "click target",
    confirm: AsyncMock | None = None,
) -> tuple[str | None, list[str], list[dict]]:
    """Run Executor in line mode against a desktop page with scripted replies."""
    prompts: list[str] = []
    events: list[dict] = []
    remaining = iter(replies)

    async def deltas(
        self: Executor, client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        prompts.append(text)
        yield next(remaining)

    async def emit(event: dict) -> None:
        events.append(event)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    runner = Executor(
        "",
        "local",
        Tabs([page]),
        emit,
        confirm if confirm is not None else AsyncMock(return_value=True),
    )
    runner.may_act.set()
    answer = asyncio.run(runner.run(task))
    return answer, prompts, events


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Accessibility")
@pytest.mark.parametrize(
    "hit_element,expected_role,expected_name,matched",
    [
        (None, "button", "Green", False),
        ("web_area", "button", "Green", False),
        ("green_button", "button", "Green", True),
        ("green_text_child", "button", "Green", True),
        ("recreated_green_button", "button", "Green", True),
        ("recreated_green_text", "button", "Green", True),
        ("page_text", "radio", "Vacation policy", True),
        ("page_image", "radio", "Whiteboard", True),
        ("unnamed_row_text", "radio", "Vacation policy", True),
        ("blue_text_child", "button", "Green", False),
        ("blue_image_child", "button", "Green", False),
        ("green_group", "button", "Green", False),
        ("green_heading", "button", "Green", False),
        ("blue_button", "button", "Green", False),
        ("call_mom_link", "checkbox", "Call mom", False),
    ],
)
def test_macos_hit_control_distinguishes_controls_children_and_backgrounds(
    monkeypatch: pytest.MonkeyPatch,
    hit_element: str | None,
    expected_role: str,
    expected_name: str,
    matched: bool,
) -> None:
    """Accept a matching control or page text/image outside any listed control, while rejecting empty space or another control."""
    tree = {
        "web_area": {"AXRole": "AXWebArea", "label": "Green"},
        "green_group": {"AXRole": "AXGroup", "AXParent": "web_area", "label": "Green"},
        "green_heading": {
            "AXRole": "AXHeading",
            "AXParent": "green_group",
            "label": "Green",
        },
        "page_text": {
            "AXRole": "AXStaticText",
            "AXParent": "green_heading",
            "label": "",
        },
        "page_image": {
            "AXRole": "AXImage",
            "AXParent": "green_group",
            "label": "",
        },
        "unnamed_row": {"AXRole": "AXRow", "AXParent": "web_area", "label": ""},
        "unnamed_row_text": {
            "AXRole": "AXStaticText",
            "AXParent": "unnamed_row",
            "label": "",
        },
        "green_button": {
            "AXRole": "AXButton",
            "AXParent": "web_area",
            "label": "Green",
        },
        "green_text_child": {
            "AXRole": "AXStaticText",
            "AXParent": "green_button",
            "label": "icon",
        },
        "recreated_green_button": {
            "AXRole": "AXButton",
            "AXParent": "web_area",
            "label": "Green",
        },
        "recreated_green_text": {
            "AXRole": "AXStaticText",
            "AXParent": "recreated_green_button",
            "label": "",
        },
        "blue_button": {"AXRole": "AXButton", "AXParent": "web_area", "label": "Blue"},
        "blue_text_child": {
            "AXRole": "AXStaticText",
            "AXParent": "blue_button",
            "label": "",
        },
        "blue_image_child": {
            "AXRole": "AXImage",
            "AXParent": "blue_button",
            "label": "",
        },
        "call_mom_link": {
            "AXRole": "AXLink",
            "AXParent": "web_area",
            "label": "Call mom",
        },
    }
    monkeypatch.setattr(
        ax, "attribute", lambda element, key: tree.get(element, {}).get(key)
    )
    monkeypatch.setattr(
        ax, "label", lambda element: tree.get(element, {}).get("label", "")
    )
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    controls = [
        ax.Control(
            role=expected_role,
            name=expected_name,
            rect=(0, 0, 10, 10),
            element=(
                "green_button"
                if expected_name == "Green"
                else f"{expected_name.lower().replace(' ', '_')}_control"
            ),
            state="",
        )
    ]
    hit = (hit_element, tree[hit_element]["label"]) if hit_element is not None else None
    assert page.hit_control(hit, controls) is matched


@pytest.mark.parametrize(
    "line,page_hit,expected_message",
    [
        ("click 600 500 Green", None, "use click #2"),
        ("click 600 500 the Green button", None, "use click #2"),
        ("double 600 500 Green", None, "use double #2"),
        ("click 250 500 Green", ("blue_element", "Blue"), "use click #2"),
        ("click 600 500 保存按钮。", None, "use click #4"),
    ],
)
def test_missed_click_beside_listed_control_fails_instead_of_succeeding(
    monkeypatch: pytest.MonkeyPatch,
    desktop: Desktop,
    line: str,
    page_hit: tuple[str, str] | None,
    expected_message: str,
) -> None:
    """Clicking empty space or another control while naming a listed button must fail, not succeed."""
    page = CounterDesktop(page_hit=page_hit)
    answer, prompts, events = run_desktop_replies(
        monkeypatch,
        page,
        [f"{line}\ntype ignored\n", "click #2\n", "done clicked"],
        task="click Green",
    )
    assert answer == "clicked"
    action_events = [event for event in events if event["type"] == "action"]
    assert [event["status"] for event in action_events] == ["failed", "succeeded"]
    assert action_events[0]["failed"] is True
    assert expected_message in action_events[0]["message"]
    assert "FAILED:" in prompts[1] and expected_message in prompts[1]
    assert page.actions == ["click"]
    assert page.clicks == 1


def test_missed_click_in_tools_mode_fails_and_unnamed_none_is_not_blocked(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop
) -> None:
    """Tools mode reports a missed click without control numbers and never turns element=None into 'None'."""
    page = CounterDesktop(
        controls=[
            {"role": "button", "name": "Green", "rect": (1240, 708, 1320, 732)},
            {"role": "radio", "name": "None", "rect": (100, 100, 180, 140)},
        ]
    )
    events: list[dict] = []
    outcomes: list[str] = []
    actions = iter(
        [
            {"action": "click", "x": 600, "y": 500, "element": "Green"},
            {"action": "click", "x": 900, "y": 900, "element": None},
            {"action": "done", "answer": "stopped"},
        ]
    )

    async def ask_model(
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
        note: str = "",
    ) -> AsyncIterator[tuple[dict, str]]:
        outcomes.append(outcome)
        action = next(actions)
        yield action, action["action"]

    async def emit(event: dict) -> None:
        events.append(event)

    monkeypatch.setattr(executor, "STYLE", "tools")
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    runner = Executor("", "local", Tabs([page]), emit, AsyncMock(return_value=True))
    monkeypatch.setattr(runner, "ask_model", ask_model)
    runner.may_act.set()
    assert asyncio.run(runner.run("click Green")) == "stopped"
    action_events = [event for event in events if event["type"] == "action"]
    assert [event["status"] for event in action_events] == ["failed", "succeeded"]
    assert "aim inside the control" in action_events[0]["message"]
    assert "#1" not in action_events[0]["message"]
    assert "FAILED:" in outcomes[1] and "aim inside the control" in outcomes[1]
    assert page.actions == ["click"]


@pytest.mark.parametrize(
    "controls,line,live_hit_matches,should_fail,expected_message,expected_clicks",
    [
        # Coordinate click inside a listed control's box succeeds without extra hit checks.
        (
            list(DEFAULT_COUNTER_CONTROLS),
            "click 500 500 Green",
            False,
            False,
            "",
            1,
        ),
        # Grid coordinate 1000 clamps inside a button reaching the display's right edge.
        (
            [{"role": "button", "name": "Green", "rect": (2500, 708, 2560, 732)}],
            "click 1000 500 Green",
            False,
            False,
            "",
            1,
        ),
        # Multiple controls sharing a name list every matching reference.
        (
            [
                {"role": "button", "name": "Green", "rect": (100, 100, 200, 140)},
                {"role": "button", "name": "Green", "rect": (300, 100, 400, 140)},
            ],
            "click 800 500 Green",
            False,
            True,
            "#1, #2",
            0,
        ),
        # Role word disambiguates checkbox from link with the same label.
        (
            [
                {"role": "checkbox", "name": "Call mom", "rect": (100, 100, 140, 140)},
                {"role": "link", "name": "Call mom", "rect": (200, 100, 320, 140)},
            ],
            "click 100 80 Call mom checkbox",
            False,
            True,
            "use click #1",
            0,
        ),
        # Multi-word "radio button" narrows to radio rather than button.
        (
            [
                {"role": "radio", "name": "Call mom", "rect": (100, 100, 140, 140)},
                {"role": "button", "name": "Call mom", "rect": (200, 100, 320, 140)},
            ],
            "click 100 80 Call mom radio button",
            False,
            True,
            "use click #1",
            0,
        ),
        # Exact control names containing a role word (such as Chrome's "New Tab" button) still match.
        (
            [{"role": "button", "name": "New Tab", "rect": (100, 100, 180, 140)}],
            "click 600 500 New Tab",
            False,
            True,
            "use click #1",
            0,
        ),
        (
            [{"role": "button", "name": "New Tab", "rect": (100, 100, 180, 140)}],
            "click 600 500 the New Tab button",
            False,
            True,
            "use click #1",
            0,
        ),
        # Role words inside a listed control's own label are never stripped ("Close" must not match "Close Tab").
        (
            [{"role": "button", "name": "Close Tab", "rect": (100, 100, 180, 140)}],
            "click 600 500 Close",
            False,
            False,
            "",
            0,
        ),
        # Explicit role mismatch never falls back to an unrelated control type (e.g. a Search field).
        (
            [{"role": "field", "name": "Search", "rect": (100, 100, 400, 140)}],
            "click 600 500 Search button",
            False,
            False,
            "",
            0,
        ),
        # Non-role modifiers ("box", "first") and shorter prefixes never collide with other controls.
        (
            [{"role": "button", "name": "Green", "rect": (100, 100, 200, 140)}],
            "click 600 500 Green box",
            False,
            False,
            "",
            0,
        ),
        (
            [{"role": "field", "name": "Name", "rect": (100, 100, 260, 140)}],
            "click 600 500 First Name",
            False,
            False,
            "",
            0,
        ),
        (
            [
                {
                    "role": "button",
                    "name": "Save as template",
                    "rect": (100, 100, 260, 140),
                }
            ],
            "click 600 500 Save",
            False,
            False,
            "",
            0,
        ),
        # Unlisted canvas/game targets are never blocked.
        (
            [{"role": "button", "name": "Back", "rect": (10, 10, 60, 40)}],
            "click 600 500 DIALOG",
            False,
            False,
            "",
            0,
        ),
        # A live AX hit on a moved control rescues the click and reuses action_hits once.
        (
            [
                {
                    "role": "button",
                    "name": "Green",
                    "rect": (100, 100, 200, 140),
                    "element": "green_element",
                }
            ],
            "click 600 500 Green",
            True,
            False,
            "",
            0,
        ),
    ],
)
def test_missed_listed_control_matching_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    desktop: Desktop,
    controls: list[dict],
    line: str,
    live_hit_matches: bool,
    should_fail: bool,
    expected_message: str,
    expected_clicks: int,
) -> None:
    page = CounterDesktop(controls=controls, live_hit_matches=live_hit_matches)
    answer, _, events = run_desktop_replies(monkeypatch, page, [f"{line}\n", "done ok"])
    assert answer == "ok"
    action_events = [event for event in events if event["type"] == "action"]
    assert len(action_events) == 1
    if should_fail:
        assert action_events[0]["status"] == "failed"
        assert expected_message in action_events[0]["message"]
        assert page.actions == []
    else:
        assert action_events[0]["status"] == "succeeded"
        assert page.actions == ["click"]
        assert page.hit_calls == 1
    assert page.clicks == expected_clicks


def test_missed_click_on_risky_control_fails_without_confirmation(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop
) -> None:
    """Missing a risky listed button fails before asking the user to confirm."""
    page = CounterDesktop(
        controls=[{"role": "button", "name": "Delete", "rect": (1240, 708, 1320, 732)}]
    )
    confirm = AsyncMock(return_value=True)
    answer, _, events = run_desktop_replies(
        monkeypatch,
        page,
        ["click 200 200 Delete\n", "done ok"],
        task="delete item",
        confirm=confirm,
    )
    assert answer == "ok"
    confirm.assert_not_awaited()
    assert [event["status"] for event in events if event["type"] == "action"] == [
        "failed"
    ]
    assert page.actions == []


def test_window_change_during_pause_skips_instead_of_failing_missed_click(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop
) -> None:
    """If the front window changes while speech pauses execution, the action is skipped rather than failed."""
    page = CounterDesktop()
    events: list[dict] = []
    prompts: list[str] = []
    replies = iter(["click 600 500 Green\n", "done ok"])

    async def run() -> str | None:
        async def deltas(
            self: Executor, client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                self.may_act.clear()

                def switch_and_resume() -> None:
                    page.display_id = 2
                    self.may_act.set()

                asyncio.get_running_loop().call_soon(switch_and_resume)
            else:
                pass
            yield next(replies)

        async def emit(event: dict) -> None:
            events.append(event)

        monkeypatch.setattr(Executor, "deltas", deltas)
        monkeypatch.setattr(executor, "STYLE", "line")
        monkeypatch.setattr(executor, "SETTLE_S", 0)
        runner = Executor("", "local", Tabs([page]), emit, AsyncMock(return_value=True))
        runner.may_act.set()
        return await runner.run("click Green")

    assert asyncio.run(run()) == "ok"
    assert [event for event in events if event["type"] == "action"] == []
    assert [
        event["status"] for event in events if event["type"] == "action_feedback"
    ] == ["skipped"]
    assert "SKIPPED:" in prompts[1]
    assert page.actions == []


@pytest.mark.parametrize(
    "line,expect_no_effect",
    [
        ("click 900 900", True),
        ("click 900 900 empty space", True),
        ("click #2", False),
    ],
)
def test_empty_desktop_click_reports_no_effect_while_small_change_does_not(
    monkeypatch: pytest.MonkeyPatch,
    desktop: Desktop,
    line: str,
    expect_no_effect: bool,
) -> None:
    """Clicking empty desktop space reports no effect, while a small counter update does not."""
    page = CounterDesktop()
    answer, prompts, events = run_desktop_replies(
        monkeypatch, page, [f"{line}\n", "done checked"], task="check click"
    )
    assert answer == "checked"
    assert page.actions == ["click"]
    action_events = [event for event in events if event["type"] == "action"]
    assert len(action_events) == 1
    assert action_events[0]["status"] == "succeeded"
    feedback = [
        event
        for event in events
        if event["type"] == "action_feedback" and event.get("status") == "no_effect"
    ]
    assert ("NO EFFECT: the screen did not change" in prompts[1]) is expect_no_effect
    assert bool(feedback) is expect_no_effect
    if expect_no_effect:
        assert page.clicks == 0
        assert feedback[0]["action_id"] == action_events[0]["action_id"]
    else:
        assert page.clicks == 1
        assert "SMALL CHANGE:" in prompts[1]
