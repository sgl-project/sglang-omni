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
    asr_started = asyncio.Event()
    router_started = asyncio.Event()
    release_asr = asyncio.Event()
    release_models = asyncio.Event()

    class GatedModelServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                asr_started.set()
                await release_asr.wait()
            elif request.method == "POST":
                router_started.set()
                await release_models.wait()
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
            await asyncio.wait_for(asr_started.wait(), timeout=2)
            await asyncio.wait_for(router_started.wait(), timeout=2)
            early_task = asyncio.create_task(server.client_socket(early_socket))
            await until(lambda: early_socket in gateway.clients)
            assert gateway.ready_models == ()
            assert early_events == [{"type": "ready", "screen": "browser"}]

            release_asr.set()
            await until(
                lambda: early_events
                == [
                    {"type": "ready", "screen": "browser"},
                    {"type": "models_ready", "models": ["asr"]},
                ]
            )
            assert gateway.ready_models == ("asr",)

            release_models.set()
            await warm_up_line(capsys)
            await until(
                lambda: early_events[-1]
                == {
                    "type": "models_ready",
                    "models": ["router", "executor", "asr"],
                }
            )
            assert gateway.ready_models == ("router", "executor", "asr")
            early_count = len(early_events)

            late_task = asyncio.create_task(server.client_socket(late_socket))
            await until(lambda: late_socket in gateway.clients)
            assert late_events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready", "models": ["router", "executor", "asr"]},
            ]
            assert len(early_events) == early_count

            late_disconnect.set()
            await asyncio.wait_for(late_task, timeout=2)

            reconnect_task = asyncio.create_task(server.client_socket(reconnect_socket))
            await until(lambda: reconnect_socket in gateway.clients)
            assert reconnect_events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready", "models": ["router", "executor", "asr"]},
            ]

            early_disconnect.set()
            reconnect_disconnect.set()
            await asyncio.wait_for(
                asyncio.gather(early_task, reconnect_task), timeout=2
            )

        assert gateway.ready_models == ()

    asyncio.run(run())


@pytest.mark.parametrize(
    "case,expected",
    [
        ("asr_down", ()),
        ("asr_answered", ("asr",)),
        ("router_answered", ("router",)),
    ],
)
def test_user_request_while_loading_does_not_claim_unanswered_models_ready(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tmp_path: Path,
    case: str,
    expected: tuple[str, ...],
) -> None:
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DESKTOP", False)
    executor_started = asyncio.Event()
    asr_answered = asyncio.Event()

    class LoadingModelServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                if case in ("asr_down", "router_answered"):
                    raise httpx.ConnectError("refused")
                response = await super().respond(request)
                asr_answered.set()
                return response
            if case == "router_answered" and request.method == "POST":
                body = json.loads(request.content)
                if body.get("stream") and not self.steps:
                    self.steps.append(body)
                    executor_started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        self.given_up.set()
                elif not body.get("stream") and len(self.routes) >= 2:
                    await self.given_up.wait()
            return await super().respond(request)

    async def run() -> None:
        models = LoadingModelServer()
        if case in ("asr_down", "asr_answered"):
            models.is_stuck = True
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        early_events: list[dict] = []
        early_disconnect = asyncio.Event()
        early_socket = make_socket(early_events, early_disconnect)
        late_events: list[dict] = []
        late_disconnect = asyncio.Event()
        late_socket = make_socket(late_events, late_disconnect)

        async with server.lifespan(server.app):
            early_task = asyncio.create_task(server.client_socket(early_socket))
            await until(lambda: early_socket in gateway.clients)
            if case == "asr_answered":
                await asyncio.wait_for(asr_answered.wait(), timeout=2)
                await until(lambda: models.routes)
                await until(lambda: gateway.ready_models == ("asr",))
            elif case == "router_answered":
                await asyncio.wait_for(executor_started.wait(), timeout=2)
                await until(lambda: gateway.ready_models == ("router",))
            else:
                await until(lambda: models.routes)

            gateway.start_text("Submit it with the keyboard", 0.0)
            await until(lambda: page.keyboard.press.await_count)
            assert "stopped" in await warm_up_line(capsys)
            assert gateway.ready_models == expected
            ready_events = [e for e in early_events if e["type"] == "models_ready"]
            if expected:
                assert ready_events[-1] == {
                    "type": "models_ready",
                    "models": list(expected),
                }
                assert all(set(e["models"]) <= set(expected) for e in ready_events)
            else:
                assert ready_events == []

            late_task = asyncio.create_task(server.client_socket(late_socket))
            await until(lambda: late_socket in gateway.clients)
            expected_late = [{"type": "ready", "screen": "browser"}]
            if expected:
                expected_late.append({"type": "models_ready", "models": list(expected)})
            assert late_events == expected_late

            early_disconnect.set()
            late_disconnect.set()
            await asyncio.wait_for(asyncio.gather(early_task, late_task), timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize(
    "case,expected",
    [
        ("all_down", ()),
        ("server_500", ()),
        ("timeout", ()),
        ("hosted", ()),
        ("busy_local", ("asr",)),
        ("asr_down", ("router", "executor")),
        ("router_down", ("executor", "asr")),
        ("executor_down", ("router", "asr")),
        ("unreadable_200", ("router", "executor", "asr")),
    ],
)
def test_models_ready_reports_only_models_that_answered(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    case: str,
    expected: tuple[str, ...],
) -> None:
    if case == "unreadable_200":
        monkeypatch.setattr(executor, "STYLE", "tools")

    class ConfigurableModelServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if case == "all_down":
                raise httpx.ConnectError("refused")
            elif case == "server_500":
                if request.method == "GET":
                    return httpx.Response(200, json=IDLE)
                return httpx.Response(500, json={"error": "server error"})
            elif case == "timeout":
                raise httpx.ReadTimeout("timed out")
            elif case == "asr_down" and request.url.path.endswith(
                "/audio/transcriptions"
            ):
                raise httpx.ConnectError("refused")
            return await super().respond(request)

    async def run() -> None:
        models = ConfigurableModelServer(BUSY if case == "busy_local" else IDLE)
        url = "https://api.example.com/v1" if case == "hosted" else LOCAL
        if case == "router_down":
            models.unreachable_host = "127.0.0.1"
        elif case == "executor_down":
            models.unreachable_host = "127.0.0.2"
        elif case == "unreadable_200":
            call = {"function": {"name": "press_key", "arguments": '{"key": '}}
            models.route = {"tool_calls": [call]}
            models.step = "There is nothing to do."
        gateway = await make_gateway(monkeypatch, models, url)
        if case in ("router_down", "executor_down"):
            monkeypatch.setattr(server, "VISION_URL", OTHER)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            assert gateway.ready_models == expected
            ready_calls = [
                call.args[0]
                for call in gateway.broadcast.await_args_list
                if call.args and call.args[0].get("type") == "models_ready"
            ]
            if expected:
                assert ready_calls[-1] == {
                    "type": "models_ready",
                    "models": list(expected),
                }
                assert all(set(call["models"]) <= set(expected) for call in ready_calls)
            else:
                assert ready_calls == []

    asyncio.run(run())


def test_cancelled_warm_up_on_shutdown_does_not_emit_models_ready(
    monkeypatch: pytest.MonkeyPatch, page: AsyncMock
) -> None:
    class StuckAllServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                await asyncio.Event().wait()
            return await super().respond(request)

    async def run() -> None:
        models = StuckAllServer()
        models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            assert gateway.ready_models == ()
        assert gateway.ready_models == ()
        ready_calls = [
            call.args[0]
            for call in gateway.broadcast.await_args_list
            if call.args and call.args[0].get("type") == "models_ready"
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
            await until(lambda: gateway.ready_models == ("router", "executor", "asr"))
            client_task = asyncio.create_task(server.client_socket(socket))
            await until(lambda: any(e["type"] == "mic_state" for e in events))
            assert events[0] == {"type": "ready", "screen": "desktop"}
            assert events[1] == {
                "type": "models_ready",
                "models": ["router", "executor", "asr"],
            }
            assert [event["type"] for event in events[:4]] == [
                "ready",
                "models_ready",
                "session_state",
                "mic_state",
            ]
            disconnect.set()
            await asyncio.wait_for(client_task, timeout=2)

    asyncio.run(run())


def test_late_connect_does_not_miss_model_ready_during_handshake(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DESKTOP", False)
    release_models = asyncio.Event()
    handshake_paused = asyncio.Event()
    resume_handshake = asyncio.Event()

    class GatedAfterAsr(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and not request.url.path.endswith(
                "/audio/transcriptions"
            ):
                await release_models.wait()
            return await super().respond(request)

    async def run() -> None:
        models = GatedAfterAsr()
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        events: list[dict] = []
        disconnect = asyncio.Event()

        async def send_text(text: str) -> None:
            event = json.loads(text)
            if event["type"] != "frame":
                events.append(event)
            if event == {"type": "models_ready", "models": ["asr"]}:
                handshake_paused.set()
                await resume_handshake.wait()

        socket = make_socket(events, disconnect)
        socket.send_text = AsyncMock(side_effect=send_text)

        async with server.lifespan(server.app):
            await until(lambda: gateway.ready_models == ("asr",))
            client_task = asyncio.create_task(server.client_socket(socket))
            await asyncio.wait_for(handshake_paused.wait(), timeout=2)
            assert socket not in gateway.clients

            release_models.set()
            await warm_up_line(capsys)
            assert gateway.ready_models == ("router", "executor", "asr")

            resume_handshake.set()
            await until(lambda: socket in gateway.clients)
            assert events == [
                {"type": "ready", "screen": "browser"},
                {"type": "models_ready", "models": ["asr"]},
                {"type": "models_ready", "models": ["router", "executor", "asr"]},
            ]
            disconnect.set()
            await asyncio.wait_for(client_task, timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize(
    "case,expected",
    [
        ("router_200_error", ("executor", "asr")),
        ("router_finish_error", ("executor", "asr")),
        ("router_204_empty", ("executor", "asr")),
        ("router_bad_json", ("executor", "asr")),
        ("executor_sse_error", ("router", "asr")),
        ("executor_event_error", ("router", "asr")),
        ("executor_empty_choice_dict", ("router", "asr")),
        ("executor_finish_abort", ("router", "asr")),
        ("executor_sse_malformed", ("router", "asr")),
        ("executor_204_empty", ("router", "asr")),
        ("asr_200_error", ("router", "executor")),
        ("asr_error_with_empty_text", ("router", "executor")),
    ],
)
def test_models_ready_rejects_http_200_errors_malformed_and_empty_replies(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    case: str,
    expected: tuple[str, ...],
) -> None:
    class BadReplyServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                if case == "asr_200_error":
                    return httpx.Response(200, json={"error": "model unavailable"})
                elif case == "asr_error_with_empty_text":
                    return httpx.Response(
                        200, json={"error": "model failed", "text": ""}
                    )
                return await super().respond(request)
            if request.method == "POST":
                body = json.loads(request.content)
                if not body.get("stream"):
                    if case == "router_200_error":
                        return httpx.Response(
                            200, json={"error": {"message": "model loading"}}
                        )
                    elif case == "router_finish_error":
                        return httpx.Response(
                            200,
                            json={
                                "choices": [
                                    {"message": self.route, "finish_reason": "error"}
                                ]
                            },
                        )
                    elif case == "router_204_empty":
                        return httpx.Response(204)
                    elif case == "router_bad_json":
                        return httpx.Response(200, text="<html>bad gateway</html>")
                else:
                    if case == "executor_sse_error":
                        return httpx.Response(
                            200,
                            text='data: {"error": {"message": "oom"}}\n\ndata: [DONE]\n\n',
                        )
                    elif case == "executor_event_error":
                        return httpx.Response(
                            200,
                            text='event: error\ndata: {"choices": [{"delta": {"content": "ok"}}]}\n\n',
                        )
                    elif case == "executor_empty_choice_dict":
                        return httpx.Response(
                            200,
                            text='data: {"choices": [{}]}\n\ndata: [DONE]\n\n',
                        )
                    elif case == "executor_finish_abort":
                        return httpx.Response(
                            200,
                            text='data: {"choices": [{"delta": {"content": "x"}, "finish_reason": "abort"}]}\n\ndata: [DONE]\n\n',
                        )
                    elif case == "executor_sse_malformed":
                        return httpx.Response(200, text="data: {broken\n\n")
                    elif case == "executor_204_empty":
                        return httpx.Response(204)
            return await super().respond(request)

    async def run() -> None:
        models = BadReplyServer()
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            assert gateway.ready_models == expected
            ready_calls = [
                call.args[0]
                for call in gateway.broadcast.await_args_list
                if call.args and call.args[0].get("type") == "models_ready"
            ]
            assert ready_calls[-1] == {
                "type": "models_ready",
                "models": list(expected),
            }
            assert all(set(call["models"]) <= set(expected) for call in ready_calls)

    asyncio.run(run())


def test_stalled_browser_does_not_delay_cancelling_warm_up_on_user_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DESKTOP", False)
    release_asr = asyncio.Event()
    release_browser = asyncio.Event()
    browser_stalled = asyncio.Event()

    class GatedAsrStuckRouter(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                await release_asr.wait()
            return await super().respond(request)

    async def run() -> None:
        models = GatedAsrStuckRouter()
        models.is_stuck = True
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        events: list[dict] = []
        disconnect = asyncio.Event()

        async def send_text(text: str) -> None:
            event = json.loads(text)
            if event["type"] != "frame":
                events.append(event)
            if event["type"] == "phase":
                browser_stalled.set()
                await release_browser.wait()

        socket = make_socket(events, disconnect)
        socket.send_text = AsyncMock(side_effect=send_text)

        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            client_task = asyncio.create_task(server.client_socket(socket))
            try:
                await until(lambda: socket in gateway.browser_senders)
                sender = gateway.browser_senders[socket]
                # Fill BrowserSender past its high-water mark so the next broadcast waits on writable.
                sender.enqueue("phase", json.dumps({"type": "phase", "phase": "fill"}))
                await asyncio.wait_for(browser_stalled.wait(), timeout=2)
                for index in range(130):
                    sender.enqueue(
                        "phase", json.dumps({"type": "phase", "phase": index})
                    )
                assert not sender.writable.is_set()

                release_asr.set()
                await until(lambda: gateway.ready_models == ("asr",))

                gateway.start_text("Submit it with the keyboard", 0.0)
                await asyncio.wait_for(models.given_up.wait(), timeout=2)
                assert not models.steps

                release_browser.set()
                await until(lambda: page.keyboard.press.await_count == 1)
                assert "stopped" in await warm_up_line(capsys)
                assert gateway.ready_models == ("asr",)
            finally:
                release_browser.set()
                disconnect.set()
                await asyncio.wait_for(client_task, timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize("yield_before_reentry", [False, True])
def test_stale_warm_up_from_failed_startup_does_not_pollute_next_lifespan(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    yield_before_reentry: bool,
) -> None:
    release_first = asyncio.Event()
    first_started = asyncio.Event()
    first_tasks: list[asyncio.Task] = []
    fail_second_run = False
    real_warm_up = server.warm_up

    async def tracked_warm_up(*args, **kwargs) -> None:
        if not first_tasks:
            first_tasks.append(asyncio.current_task())
        await real_warm_up(*args, **kwargs)

    monkeypatch.setattr(server, "warm_up", tracked_warm_up)

    class TwoPhaseServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if fail_second_run:
                raise httpx.ConnectError("refused")
            if request.url.path.endswith("/audio/transcriptions"):
                first_started.set()
                await release_first.wait()
            elif request.method == "POST":
                await release_first.wait()
            return await super().respond(request)

    async def run() -> None:
        nonlocal fail_second_run
        models = TwoPhaseServer()
        gateway = await make_gateway(monkeypatch, models)
        real_playwright = server.async_playwright
        if yield_before_reentry:
            failing_manager = MagicMock(
                start=AsyncMock(side_effect=RuntimeError("playwright startup failed"))
            )
            monkeypatch.setattr(
                server, "async_playwright", Mock(return_value=failing_manager)
            )
        else:
            monkeypatch.setattr(
                server,
                "async_playwright",
                Mock(side_effect=RuntimeError("sync playwright startup failed")),
            )

        try:
            with pytest.raises(RuntimeError, match="playwright startup failed"):
                async with server.lifespan(server.app):
                    pass
            if yield_before_reentry:
                await asyncio.wait_for(first_started.wait(), timeout=2)

            fail_second_run = True
            monkeypatch.setattr(server, "async_playwright", real_playwright)
            async with server.lifespan(server.app):
                await warm_up_line(capsys)
                assert gateway.ready_models == ()
                release_first.set()
                if first_tasks:
                    await asyncio.wait_for(first_tasks[0], timeout=2)
                assert gateway.ready_models == ()
                ready_calls = [
                    call.args[0]
                    for call in gateway.broadcast.await_args_list
                    if call.args and call.args[0].get("type") == "models_ready"
                ]
                assert ready_calls == []
        finally:
            release_first.set()
            if first_tasks and not first_tasks[0].done():
                first_tasks[0].cancel()
                await asyncio.gather(first_tasks[0], return_exceptions=True)

    asyncio.run(run())


def test_stalled_browser_does_not_freeze_ready_models_for_new_clients(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "DESKTOP", False)
    release_asr = asyncio.Event()
    release_models = asyncio.Event()
    release_browser = asyncio.Event()
    browser_stalled = asyncio.Event()

    class TwoStageServer(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                await release_asr.wait()
            elif request.method == "POST":
                await release_models.wait()
            return await super().respond(request)

    async def run() -> None:
        models = TwoStageServer()
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            monkeypatch.setattr(server, name, LOCAL)

        stalled_events: list[dict] = []
        stalled_disconnect = asyncio.Event()

        async def stalled_send(text: str) -> None:
            event = json.loads(text)
            if event["type"] != "frame":
                stalled_events.append(event)
            if event["type"] == "phase":
                browser_stalled.set()
                await release_browser.wait()

        stalled_socket = make_socket(stalled_events, stalled_disconnect)
        stalled_socket.send_text = AsyncMock(side_effect=stalled_send)

        fresh_events: list[dict] = []
        fresh_disconnect = asyncio.Event()
        fresh_socket = make_socket(fresh_events, fresh_disconnect)

        async with server.lifespan(server.app):
            stalled_task = asyncio.create_task(server.client_socket(stalled_socket))
            fresh_task: asyncio.Task | None = None
            try:
                await until(lambda: stalled_socket in gateway.browser_senders)
                sender = gateway.browser_senders[stalled_socket]
                sender.enqueue("phase", json.dumps({"type": "phase", "phase": "fill"}))
                await asyncio.wait_for(browser_stalled.wait(), timeout=2)
                for index in range(130):
                    sender.enqueue(
                        "phase", json.dumps({"type": "phase", "phase": index})
                    )
                assert not sender.writable.is_set()

                release_asr.set()
                await until(lambda: gateway.ready_models == ("asr",))

                release_models.set()
                await until(
                    lambda: gateway.ready_models == ("router", "executor", "asr")
                )

                fresh_task = asyncio.create_task(server.client_socket(fresh_socket))
                await until(lambda: fresh_socket in gateway.clients)
                assert fresh_events[:2] == [
                    {"type": "ready", "screen": "browser"},
                    {
                        "type": "models_ready",
                        "models": ["router", "executor", "asr"],
                    },
                ]
                release_browser.set()
                await warm_up_line(capsys)
            finally:
                release_browser.set()
                stalled_disconnect.set()
                fresh_disconnect.set()
                tasks = [stalled_task] + ([fresh_task] if fresh_task else [])
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)

    asyncio.run(run())
