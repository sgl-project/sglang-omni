"""A gateway warms its own model servers when it starts, so the user's first request does not meet a cold one."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from gateway import executor, server
from PIL import Image
from playwright.async_api import Error as PlaywrightError

LOCAL = "http://127.0.0.1:28903/v1"
IDLE = {"loads": [{"num_running_reqs": 0}]}
# Any click or key press on this page changes its title.
PAGE = """<title>untouched</title><button style="position:fixed;inset:0;width:100%"
onclick="document.title='clicked'">button</button><script>onkeydown=()=>document.title='pressed'</script>"""


class ModelServer:
    """Answers every endpoint with something to perform, and keeps the requests."""

    def __init__(self, loads: dict | None = IDLE) -> None:
        self.loads = loads
        self.is_reachable = True
        self.step = "click 500 500 button\n"
        self.routes: list[dict] = []
        self.steps: list[dict] = []
        self.recordings: list[bytes] = []
        # A stuck server never answers its first routing request, and the next one only once the first was given up.
        self.is_stuck = False
        self.given_up = asyncio.Event()

    async def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            self.recordings.append(request.content)
            return httpx.Response(200, json={"text": ""})
        elif not self.is_reachable:
            raise httpx.ConnectError("refused")
        elif request.method == "GET" and self.loads is None:
            raise httpx.ReadTimeout("")
        elif request.method == "GET":
            return httpx.Response(200, json=self.loads)
        body = json.loads(request.content)
        if "tools" not in body:
            self.steps.append(body)
            chunk = {"choices": [{"index": 0, "delta": {"content": self.step}}]}
            return httpx.Response(
                200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            )
        self.routes.append(body)
        if self.is_stuck and len(self.routes) == 1:
            try:
                await asyncio.Event().wait()
            finally:
                self.given_up.set()
        elif self.is_stuck:
            await self.given_up.wait()
        call = "<function=press_key><parameter=key>Enter</parameter></function>"
        return httpx.Response(200, json={"choices": [{"message": {"content": call}}]})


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
    """The first request after a model server start took 19.1 s to its first action, the next one 0.46 s."""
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


def test_a_request_during_the_warm_up_is_served_and_ends_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            gateway.start_text("Submit it with the keyboard", 0.0)
            await until(lambda: page.keyboard.press.await_count)
            assert "request" in await warm_up_line(capsys)
        assert (len(models.routes), len(models.steps)) == (2, 0)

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


def test_an_unreachable_model_server_is_only_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_reachable = False
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            assert "ConnectError" in await warm_up_line(capsys)
            assert len(models.recordings) == 1
            models.is_reachable = True
            gateway.start_text("Submit it with the keyboard", 0.0)
            await until(lambda: page.keyboard.press.await_count)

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
        (LOCAL, "local", {"loads": [{"num_running_reqs": 1}]}, 0, 0, 1),
        # A cold server, or one behind a slow link, does not report its load in time.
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
