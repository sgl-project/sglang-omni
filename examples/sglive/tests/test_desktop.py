"""Desktop safety checks. These tests do not capture the screen or post events."""

import asyncio
import io
import json
import subprocess
import sys
from array import array
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx

ORIGINAL_ASYNC_SEND = httpx.AsyncClient.send
import pytest
from fastapi import WebSocket
from gateway import executor, server
from gateway.executor import Executor, Tabs
from gateway.server import Gateway, local_client
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway import accessibility as ax
    from gateway import macos, macos_input


@dataclass
class Desktop:
    window: int = 1
    editable: int = 2
    actions: list[str] = field(default_factory=list)

    def foreground(self) -> int:
        return self.window

    def focus(self, target: int) -> int:
        return self.editable

    def hit(self, target: int, action: dict) -> None:
        return None

    async def act(self, target: int, action: dict) -> None:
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
        monkeypatch.setattr(
            server, "route_request", AsyncMock(return_value={"action": "ignore"})
        )
        future = asyncio.get_running_loop().create_future()
        gateway.pending_confirm = future
        gateway.start_text(answer, 0)
        await gateway.pending
        assert future.result() is approved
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
    headers = [(b"host", host.encode())]
    if origin:
        headers.append((b"origin", origin.encode()))
    socket = WebSocket(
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
    assert local_client(socket) is allowed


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
    for event in sent:
        assert (
            quartz.CGEventGetFlags(event)
            == quartz.kCGEventFlagMaskCommand | quartz.kCGEventFlagMaskShift
        )
        assert (
            quartz.CGEventGetIntegerValueField(event, quartz.kCGEventSourceUserData)
            == macos_input.MARKER
        )
    with pytest.raises(PlaywrightError):
        macos_input.keypress("not-a-modifier+q")
    assert len(sent) == 2


def test_desktop_lifetime_stops_listener_and_releases_client(
    desktop: Desktop, monkeypatch: pytest.MonkeyPatch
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
        bar = MagicMock(pid=4242)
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
            client.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
            gateway.desktop_connected = True
            await server.client_socket(client)
            client.close.assert_awaited_once_with(code=1008)
            gateway.desktop_connected = False
            gateway.dictating = True
            await server.client_socket(client)
            client.accept.assert_awaited_once()
            assert (
                not gateway.dictating
                and not gateway.desktop_connected
                and not gateway.clients
            )
        listener.stop.assert_called_once()
        assert gateway.http.is_closed
        # The bar is a process of its own; left running, it would stay on the screen after the gateway is gone.
        start_bar.assert_called_once()
        bar.wait.assert_called_once()
        assert gateway.bar is None
        # The capture leaves out the windows of this process, so the model does not see the bar.
        assert hidden == [4242]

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
    monkeypatch.setattr(
        macos,
        "drag",
        lambda start_x, start_y, end_x, end_y: calls.append(
            (start_x, start_y, end_x, end_y)
        ),
    )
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
    with pytest.raises(PlaywrightError, match="before drag"):
        asyncio.run(
            page.act(
                target,
                {"action": "drag", "x": 200, "y": 250, "to_x": 700, "to_y": 500},
            )
        )


@dataclass(frozen=True)
class LargeDisplay:
    """A 2560-point wide display, captured 1280 pixels wide as every Mac display is."""

    size: tuple[int, int] = (2560, 1440)
    image_size: tuple[int, int] = (1280, 720)
    display_id: int = 1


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

    async def elements(self, target: LargeDisplay) -> list[dict]:
        rect = (1240, 708, 1320, 732)
        return [{"role": "button", "name": "Save", "state": "", "rect": rect}]

    async def act(
        self, target: LargeDisplay, action: dict, control: dict | None = None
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
    assert ("changed" in texts[1]) == (not pressed)
    # Every capture is of the display the step was planned on.
    assert set(page.captured) == {LargeDisplay()}


@dataclass
class ListDesktop(ButtonDesktop):
    """Each click moves the listed button away without changing a pixel under the click."""

    async def act(
        self, target: LargeDisplay, action: dict, control: dict | None = None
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
