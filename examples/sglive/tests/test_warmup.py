"""A gateway warms its own model servers when it starts, so the user's first request does not meet a cold one."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import wave
from array import array
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from gateway import executor, server
from PIL import Image
from playwright.async_api import Error as PlaywrightError

LOCAL = "http://127.0.0.1:28903/v1"
OTHER = "http://127.0.0.2:28905/v1"
IDLE = {"loads": [{"num_running_reqs": 0}]}
BUSY = {"loads": [{"num_running_reqs": 1}]}
# Any click or key press on this page changes its title.
PAGE = """<title>untouched</title><button style="position:fixed;inset:0;width:100%"
onclick="document.title='clicked'">button</button><script>onkeydown=()=>document.title='pressed'</script>"""


class ModelServer:
    """Answers every endpoint with something to perform, and keeps the requests."""

    def __init__(self, loads: dict | None = IDLE) -> None:
        self.loads = loads
        self.unreachable_host = ""
        self.route = {
            "content": "<function=press_key><parameter=key>Enter</parameter></function>"
        }
        self.step = "click 500 500 button\n"
        self.routes: list[dict] = []
        self.steps: list[dict] = []
        self.recordings: list[bytes] = []
        # A stuck server never answers its first routing request, and the held requests only once that one was given up.
        self.is_stuck = False
        self.held = self.routes
        self.given_up = asyncio.Event()

    async def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            self.recordings.append(request.content)
            return httpx.Response(200, json={"text": ""})
        elif request.url.host == self.unreachable_host:
            raise httpx.ConnectError("refused")
        elif request.method == "GET" and self.loads is None:
            raise httpx.ReadTimeout("")
        elif request.method == "GET":
            # A server still counts a request just after replying to it.
            return httpx.Response(200, json=BUSY if self.routes else self.loads)
        body = json.loads(request.content)
        requests = self.steps if body.get("stream") else self.routes
        requests.append(body)
        if self.is_stuck and requests is self.routes and len(requests) == 1:
            try:
                await asyncio.Event().wait()
            finally:
                self.given_up.set()
        elif self.is_stuck and requests is self.held:
            await self.given_up.wait()
        else:
            pass
        if requests is self.routes:
            return httpx.Response(200, json={"choices": [{"message": self.route}]})
        else:
            chunk = {"choices": [{"index": 0, "delta": {"content": self.step}}]}
            return httpx.Response(
                200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            )


async def make_gateway(
    monkeypatch: pytest.MonkeyPatch, models: ModelServer, url: str = LOCAL
) -> server.Gateway:
    gateway = server.Gateway()
    await gateway.http.aclose()
    gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
    gateway.broadcast = AsyncMock()
    monkeypatch.setattr(server, "gateway", gateway)
    for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
        monkeypatch.setattr(server, name, url)
    return gateway


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The gateway's only page, in place of a browser."""
    page = AsyncMock()
    page.evaluate.return_value = ["", False, False]
    shot = io.BytesIO()
    Image.new("RGB", (1280, 800)).save(shot, "JPEG")
    page.screenshot.return_value = shot.getvalue()
    context = AsyncMock(on=Mock(), new_page=AsyncMock(return_value=page))
    driver = AsyncMock()
    driver.chromium.launch.return_value.new_context.return_value = context
    manager = MagicMock(start=AsyncMock(return_value=driver))
    monkeypatch.setattr(server, "async_playwright", Mock(return_value=manager))
    return page


async def warm_up_line(capsys: pytest.CaptureFixture[str]) -> str:
    """The line the gateway prints once the warm-up is over."""
    printed = ""
    for _ in range(500):
        printed += capsys.readouterr().err
        if "Warm-up" in printed:
            lines = [line for line in printed.splitlines() if "Warm-up" in line]
            assert len(lines) == 1 and " ms" in lines[0]
            return lines[0]
        await asyncio.sleep(0.01)
    pytest.fail("the gateway started and left its model servers cold")


async def until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    pytest.fail("timed out")


def image(body: dict) -> bytes:
    url = body["messages"][1]["content"][0]["image_url"]["url"]
    return base64.b64decode(url.partition(",")[2])


def test_the_first_request_finds_its_prompts_cached_and_an_untouched_page(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    start_page = tmp_path / "page.html"
    start_page.write_text(PAGE, encoding="utf-8")
    monkeypatch.setattr(server, "START_URL", start_page.as_uri())

    async def run() -> None:
        models = ModelServer()
        gateway = await make_gateway(monkeypatch, models)
        lifespan = server.lifespan(server.app)
        try:
            await lifespan.__aenter__()
        except PlaywrightError as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        try:
            await warm_up_line(capsys)
            assert await gateway.tabs.page.title() == "untouched"
            assert not gateway.memory.lines() and not gateway.samples["asr_ms"]
            assert (len(models.routes), len(models.steps)) == (2, 2)
            upload = models.recordings[0]
            with wave.open(io.BytesIO(upload[upload.index(b"RIFF") :])) as wav:
                assert wav.getnframes() == wav.getframerate() == server.MIC_RATE

            models.step = "done ok\n"
            monkeypatch.setattr(
                server, "route_request", AsyncMock(return_value={"action": "look"})
            )
            gateway.start_text("Click the button", 0.0)
            await until(lambda: len(models.steps) == 3)
        finally:
            await lifespan.__aexit__(None, None, None)

        # What the two warm-up prompts have in common is what a hybrid model keeps, so a real prompt must start with it.
        first, second, user = models.steps
        assert first["messages"][0] == second["messages"][0] == user["messages"][0]
        assert image(first) != image(second)
        assert {Image.open(io.BytesIO(image(body))).size for body in models.steps} == {
            tuple(executor.VIEWPORT.values())
        }

    asyncio.run(run())


def test_both_routing_prompts_start_as_the_users_does(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    """With a session of any content, a prompt has to share more than the two warm-up prompts share with each other."""

    async def run() -> None:
        models = ModelServer()
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            for text in ("Open the first result", "Now the second"):
                gateway.start_text(text, 0.0)
                await until(lambda: gateway.pending is None and gateway.task.done())
        first, second, *users = models.routes
        shared = os.path.commonprefix(
            [body["messages"][1]["content"] for body in (first, second)]
        )
        assert shared and len(users) == 2
        for body in users:
            assert body["messages"][0] == first["messages"][0]
            assert body["tools"] == first["tools"] == second["tools"]
            assert body["messages"][1]["content"].startswith(shared)

    asyncio.run(run())


@pytest.mark.parametrize("is_routed_at_once", [False, True])
def test_a_request_during_the_warm_up_is_served_and_ends_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    is_routed_at_once: bool,
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        if is_routed_at_once:
            models.held = models.steps
            models.route = {"content": "<function=look></function>"}
            models.step = "key Enter\ndone ok\n"
        else:
            pass
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            gateway.start_text("Submit it with the keyboard", 0.0)
            await until(lambda: page.keyboard.press.await_count)
            assert "stopped" in await warm_up_line(capsys)
        assert len(models.routes) == 2
        assert all("Submit it" in str(body) for body in models.steps)

    asyncio.run(run())


def test_the_warm_up_ends_before_listening_ahead_sends_a_partial(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    """The partial transcripts and drafts competed with the warm-up until the user stopped talking."""
    monkeypatch.setattr(server, "LISTEN_AHEAD", True)

    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            await gateway.on_mic(array("h", [10000, -10000] * 1024).tobytes())
            assert "stopped" in await warm_up_line(capsys)
            assert gateway.speech and gateway.pending is None
        assert len(models.recordings) == 1

    asyncio.run(run())


def test_the_warm_up_does_not_outlive_the_gateway(
    monkeypatch: pytest.MonkeyPatch, page: AsyncMock
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
        assert models.given_up.is_set()

    asyncio.run(run())


@pytest.mark.parametrize(
    "vision_url,unreachable_host,routes,steps",
    [
        (LOCAL, "127.0.0.1", 0, 0),
        (OTHER, "127.0.0.1", 0, 2),
        (OTHER, "127.0.0.2", 2, 0),
    ],
)
def test_an_unreachable_model_server_is_only_reported(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    vision_url: str,
    unreachable_host: str,
    routes: int,
    steps: int,
) -> None:
    """One that was down also kept the other cold."""

    async def run() -> None:
        models = ModelServer()
        models.unreachable_host = unreachable_host
        gateway = await make_gateway(monkeypatch, models)
        monkeypatch.setattr(server, "VISION_URL", vision_url)
        async with server.lifespan(server.app):
            assert "ConnectError" in await warm_up_line(capsys)
            assert (len(models.routes), len(models.steps)) == (routes, steps)
            assert len(models.recordings) == 1
            models.unreachable_host = ""
            gateway.start_text("Submit it with the keyboard", 0.0)
            await until(lambda: page.keyboard.press.await_count)

    asyncio.run(run())


def test_a_reply_that_cannot_be_read_does_not_end_the_warm_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    """A malformed routing call left the executor cold, and prose in tools style left its second prompt unsent."""
    monkeypatch.setattr(executor, "STYLE", "tools")

    async def run() -> None:
        models = ModelServer()
        call = {"function": {"name": "press_key", "arguments": '{"key": '}}
        models.route = {"tool_calls": [call]}
        models.step = "There is nothing to do."
        await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            assert "failed" not in await warm_up_line(capsys)
        assert (len(models.routes), len(models.steps)) == (2, 2)
        # The task comes before the screenshots here, so the two part at the task.
        first, second = (body["messages"] for body in models.steps)
        assert first[0] == second[0] and first[1] != second[1]

    asyncio.run(run())


@pytest.mark.parametrize(
    "url,vision_model,loads,routes,steps,recordings",
    [
        ("http://localhost:28903/v1", "local", IDLE, 2, 2, 1),
        ("http://10.0.0.7:28903/v1", "local", IDLE, 2, 2, 1),
        # Hosted endpoints charge for each request.
        ("https://api.example.com/v1", "local", IDLE, 0, 0, 0),
        ("https://8.8.8.8/v1", "local", IDLE, 0, 0, 0),
        (LOCAL, "claude-sonnet-5-5", IDLE, 2, 0, 1),
        # Another session's steps would wait for the warm-up.
        (LOCAL, "local", BUSY, 0, 0, 1),
        # A distant server reports its load too late, and so does localhost on Windows, where connecting takes 0.25 s.
        (LOCAL, "local", None, 2, 2, 1),
    ],
)
def test_only_an_idle_server_of_ones_own_is_warmed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    url: str,
    vision_model: str,
    loads: dict | None,
    routes: int,
    steps: int,
    recordings: int,
) -> None:
    claude = MagicMock()
    monkeypatch.setattr(executor.anthropic, "AsyncAnthropic", claude)
    monkeypatch.setattr(server, "VISION_MODEL", vision_model)

    async def run() -> None:
        models = ModelServer(loads)
        await make_gateway(monkeypatch, models, url)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
        assert (len(models.routes), len(models.steps)) == (routes, steps)
        assert len(models.recordings) == recordings
        claude.return_value.messages.stream.assert_not_called()

    asyncio.run(run())


def test_the_users_desktop_is_not_read_before_a_client_connects(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The README tells users to close private windows before they connect, not before they start the gateway."""
    desktop = MagicMock()
    for module in (server, executor):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
    monkeypatch.setattr(server, "STATUS_BAR", False)
    monkeypatch.setattr(server, "DesktopPage", lambda: desktop, raising=False)
    monkeypatch.setattr(server, "on_physical_input", lambda notify: (), raising=False)

    async def run() -> None:
        models = ModelServer()
        await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            assert len(models.steps) == 2
            assert desktop.mock_calls == []

    asyncio.run(run())


def make_socket(
    events: list[dict], disconnect: asyncio.Event, *, local: bool = False
) -> AsyncMock:
    async def receive() -> dict:
        await disconnect.wait()
        return {"type": "websocket.disconnect"}

    def record(text: str) -> None:
        event = json.loads(text)
        if event["type"] != "frame":
            events.append(event)

    socket = AsyncMock(
        headers={},
        receive=AsyncMock(side_effect=receive),
        send_text=AsyncMock(side_effect=record),
    )
    if local:
        socket.client = Mock(host="127.0.0.1")
        socket.url = Mock(hostname="127.0.0.1")
    return socket


def test_models_ready_is_sent_after_warm_up_and_replayed_on_late_connect(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DESKTOP", False)
    release_warmup = asyncio.Event()
    warmup_started = asyncio.Event()

    class GatedModelServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and not request.url.path.endswith(
                "/audio/transcriptions"
            ):
                warmup_started.set()
                await release_warmup.wait()
            return await super().respond(request)

    async def run() -> None:
        models = GatedModelServer()
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        early_events: list[dict] = []
        late_events: list[dict] = []
        reconnect_events: list[dict] = []
        early_disconnect = asyncio.Event()
        late_disconnect = asyncio.Event()
        reconnect_disconnect = asyncio.Event()
        early_socket = make_socket(early_events, early_disconnect)
        late_socket = make_socket(late_events, late_disconnect)
        reconnect_socket = make_socket(reconnect_events, reconnect_disconnect)

        async with server.lifespan(server.app):
            await asyncio.wait_for(warmup_started.wait(), timeout=2)
            early_task = asyncio.create_task(server.client_socket(early_socket))
            await until(lambda: early_socket in gateway.clients)
            assert not gateway.models_ready
            assert early_events == [{"type": "ready", "screen": "browser"}]

            release_warmup.set()
            await warm_up_line(capsys)
            await until(
                lambda: early_events
                == [
                    {"type": "ready", "screen": "browser"},
                    {"type": "models_ready"},
                ]
            )
            assert gateway.models_ready

            late_task = asyncio.create_task(server.client_socket(late_socket))
            await until(lambda: late_socket in gateway.clients)
            assert late_events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready"},
            ]
            assert early_events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready"},
            ]

            late_disconnect.set()
            await asyncio.wait_for(late_task, timeout=2)

            reconnect_task = asyncio.create_task(server.client_socket(reconnect_socket))
            await until(lambda: reconnect_socket in gateway.clients)
            assert reconnect_events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready"},
            ]

            early_disconnect.set()
            reconnect_disconnect.set()
            await asyncio.wait_for(
                asyncio.gather(early_task, reconnect_task), timeout=2
            )

        assert not gateway.models_ready

    asyncio.run(run())


@pytest.mark.parametrize("case", ["hosted", "unreachable", "user_request"])
def test_models_ready_still_fires_when_warm_up_is_skipped_interrupted_or_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    case: str,
) -> None:
    async def run() -> None:
        models = ModelServer()
        url = LOCAL
        if case == "hosted":
            url = "https://api.example.com/v1"
        elif case == "unreachable":
            models.unreachable_host = "127.0.0.1"
        else:
            models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models, url)
        async with server.lifespan(server.app):
            if case == "user_request":
                await until(lambda: models.routes)
                gateway.start_text("Submit it with the keyboard", 0.0)
                await until(lambda: page.keyboard.press.await_count)
            await warm_up_line(capsys)
            await until(lambda: gateway.models_ready)
            ready_calls = [
                call.args[0]
                for call in gateway.broadcast.await_args_list
                if call.args and call.args[0] == {"type": "models_ready"}
            ]
            assert ready_calls == [{"type": "models_ready"}]

    asyncio.run(run())


def test_cancelled_warm_up_on_shutdown_does_not_emit_models_ready(
    monkeypatch: pytest.MonkeyPatch, page: AsyncMock
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            assert not gateway.models_ready
        assert not gateway.models_ready
        ready_calls = [
            call.args[0]
            for call in gateway.broadcast.await_args_list
            if call.args and call.args[0] == {"type": "models_ready"}
        ]
        assert ready_calls == []

    asyncio.run(run())


def test_models_ready_replayed_after_ready_on_desktop_late_connect(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    desktop = MagicMock()
    for module in (server, executor):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
    monkeypatch.setattr(server, "STATUS_BAR", False)
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DesktopPage", lambda: desktop, raising=False)
    monkeypatch.setattr(server, "on_physical_input", lambda notify: (), raising=False)

    async def run() -> None:
        models = ModelServer()
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        events: list[dict] = []
        disconnect = asyncio.Event()
        socket = make_socket(events, disconnect, local=True)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            await until(lambda: gateway.models_ready)
            client_task = asyncio.create_task(server.client_socket(socket))
            await until(lambda: any(e["type"] == "mic_state" for e in events))
            assert events[0] == {"type": "ready", "screen": "desktop"}
            assert [event["type"] for event in events[:4]] == [
                "ready",
                "models_ready",
                "session_state",
                "mic_state",
            ]
            disconnect.set()
            await asyncio.wait_for(client_task, timeout=2)

    asyncio.run(run())
