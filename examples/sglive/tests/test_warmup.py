"""A gateway warms its own model servers when it starts, so the user's first request does not meet a cold one."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import threading
import wave
from array import array
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from gateway import server, warmup
from gateway.executor import executor, options
from gateway.session import gateway as session_gateway
from gateway.session import routing, speaker, speech
from gateway.session.gateway import Gateway
from gateway.tick import TickConfig, system_prompt
from patching import patch_all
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
) -> Gateway:
    gateway = Gateway()
    await gateway.http.aclose()
    gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
    gateway.broadcast = AsyncMock()
    monkeypatch.setattr(server, "gateway", gateway)
    for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
        patch_all(monkeypatch, "session", name, url)
    return gateway


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The gateway's only page, in place of a browser."""
    page = AsyncMock(on=Mock(), url="http://site/")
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
    patch_all(monkeypatch, "executor", "DUMP_DIR", str(tmp_path))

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
            # A dump holds the steps of requests, and the warm-up is none.
            assert not (tmp_path / "log.txt").exists()
            assert not gateway.memory.lines() and not gateway.samples["asr_ms"]
            assert (len(models.routes), len(models.steps)) == (4, 2)
            upload = models.recordings[0]
            with wave.open(io.BytesIO(upload[upload.index(b"RIFF") :])) as wav:
                assert wav.getnframes() == wav.getframerate() == speech.MIC_RATE

            models.step = "done ok\n"
            monkeypatch.setattr(
                routing, "route_request", AsyncMock(return_value={"action": "look"})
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
            tuple(options.VIEWPORT.values())
        }

    asyncio.run(run())


def test_the_tick_policy_is_warmed_with_requests_of_its_own_shape(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    """The first request with an image waits 1.3 s for the server's image decoder, which is six ticks."""
    patch_all(monkeypatch, "session", "STYLE", "tick")
    monkeypatch.setattr(warmup, "STYLE", "tick")
    config = TickConfig()

    async def run() -> None:
        models = ModelServer()
        await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            assert "router warm, executor warm" in await warm_up_line(capsys)
        assert (len(models.routes), len(models.steps)) == (4, 2)
        for body in models.steps:
            system, request = body["messages"]
            assert system["content"] == system_prompt(config)
            frames = [
                part["image_url"]["url"].partition(",")[2]
                for part in request["content"]
                if part["type"] == "image_url"
            ]
            assert [
                Image.open(io.BytesIO(base64.b64decode(frame))).size for frame in frames
            ] == [config.frame_box] * config.frames

    asyncio.run(run())


def test_the_speaker_model_downloads_beside_a_running_gateway(
    monkeypatch: pytest.MonkeyPatch, page: AsyncMock
) -> None:
    """A slow download keeps SGLive neither from starting nor from quitting."""
    downloaded, model = threading.Event(), Mock()

    def download() -> Mock:
        downloaded.wait(20)
        return model

    monkeypatch.setattr(speaker, "load_speaker_model", download)

    async def run() -> None:
        gateway = await make_gateway(monkeypatch, ModelServer())
        async with asyncio.timeout(10):
            async with server.lifespan(server.app):
                assert gateway.speakers.model is None
            downloaded.set()
            while gateway.speakers.model is not model:
                await asyncio.sleep(0.01)

    asyncio.run(run())


def test_both_routing_prompts_start_as_the_users_does(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    page.title.return_value = ""
    monkeypatch.setattr(
        executor.Executor, "read_pressed", AsyncMock(return_value=[True])
    )
    """With a session of any content, a prompt has to share more than the two warm-up prompts share with each other."""
    arguments = {"press_key": '{"key": "Enter"}', "dictate": '{"skip": ""}'}

    async def run() -> None:
        models = ModelServer()
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await warm_up_line(capsys)
            # Note (Jiaxin Deng): the budget drops the first request before the last sentence, so that session begins with an action.
            gateway.memory.budget_characters = 140
            for text, tool in (
                ("Open the first result", "press_key"),
                ("Now the second", "dictate"),
                ("And the third", "dictate"),
                ("Then the fourth", "dictate"),
            ):
                call = {"function": {"name": tool, "arguments": arguments[tool]}}
                models.route = {"tool_calls": [call]}
                gateway.start_text(text, 0.0)
                await until(lambda: gateway.pending is None and gateway.task.done())
        warm, users = models.routes[:4], models.routes[4:]
        assert len(users) == 4
        assert "you: type_text And the third" in users[3]["messages"][1]["content"]
        assert (
            'The user now says: "Then the fourth"' in users[3]["messages"][1]["content"]
        )
        # The last two are spoken while a dictation runs, which has a prompt of its own.
        for (first, second), pair in ((warm[:2], users[:2]), (warm[2:], users[2:])):
            shared = os.path.commonprefix(
                [body["messages"][1]["content"] for body in (first, second)]
            )
            assert shared
            for body in (second, *pair):
                assert body["messages"][0] == first["messages"][0]
                assert body["tools"] == first["tools"]
                assert body["messages"][1]["content"].startswith(shared)
        assert warm[0]["messages"][0] != warm[2]["messages"][0]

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
            # The router answered the request. Only a task that looks asks the executor.
            assert gateway.loading_models == (
                () if is_routed_at_once else ("executor",)
            )
        assert len(models.routes) == 2
        assert all("Submit it" in str(body) for body in models.steps)

    asyncio.run(run())


@pytest.mark.parametrize("tool", ["type_words", "press_key"])
def test_the_question_about_leaving_dictation_takes_the_router_out_of_loading(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    page: AsyncMock,
    tool: str,
) -> None:
    """The router has no press_key for dictated words, so that reply cannot be read."""

    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        models.route = {"content": f"<function={tool}></function>"}
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            gateway.dictating = True
            # Dictated words go to the router only when they mention dictation, and no other request follows.
            gateway.start_text("How do I turn dictation off?", 0.0)
            await asyncio.wait_for(gateway.pending, timeout=5)
            assert "stopped" in await warm_up_line(capsys)
            assert len(models.routes) == 2
            assert gateway.loading_models == ("executor",)

    asyncio.run(run())


def test_a_reply_to_the_user_that_cannot_be_read_takes_the_router_out_of_loading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    async def run() -> None:
        models = ModelServer()
        models.is_stuck = True
        models.route = {"content": "<function=press_key></function>"}
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes)
            gateway.start_text("Submit it with the keyboard", 0.0)
            await asyncio.wait_for(gateway.pending, timeout=5)
            assert "stopped" in await warm_up_line(capsys)
            errors = [
                call.args[0]
                for call in gateway.broadcast.await_args_list
                if call.args[0].get("type") == "error"
            ]
            assert len(errors) == 1 and page.keyboard.press.await_count == 0
            assert gateway.loading_models == ("executor",)

    asyncio.run(run())


def test_speech_recognised_for_the_user_takes_asr_out_of_loading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    class SlowFirstRecognition(ModelServer):
        async def respond(self, request: httpx.Request) -> httpx.Response:
            if not request.url.path.endswith("/audio/transcriptions"):
                return await super().respond(request)
            self.recordings.append(request.content)
            if len(self.recordings) == 1:
                await asyncio.Event().wait()
            else:
                pass
            return httpx.Response(200, json={"text": "Submit it with the keyboard"})

    async def run() -> None:
        models = SlowFirstRecognition()
        models.is_stuck = True
        gateway = await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            await until(lambda: models.routes and models.recordings)
            assert "asr" in gateway.loading_models
            await gateway.on_mic(array("h", [10000, -10000] * 1024).tobytes())
            for _ in range(5):
                await gateway.on_mic(bytes(4096))
            await until(lambda: page.keyboard.press.await_count)
            assert "stopped" in await warm_up_line(capsys)
            assert len(models.recordings) == 2
            assert gateway.loading_models == ("executor",)
            assert gateway.ready_models == ()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("kind", "is_reply"),
    [
        ("action", True),
        ("declined", True),
        ("assistant_message", True),
        ("done", True),
        ("question", True),
        ("action_started", False),
        ("phase", False),
        ("screen_upload", False),
    ],
)
def test_any_reply_of_the_vision_model_takes_the_executor_out_of_loading(
    monkeypatch: pytest.MonkeyPatch, kind: str, is_reply: bool
) -> None:
    """A task that ended without an action left the executor loading."""

    async def run() -> None:
        gateway = await make_gateway(monkeypatch, ModelServer())
        for vision in (False, True):
            gateway.loading_models = ("executor",)
            executor = gateway.make_executor(vision, AsyncMock())
            if kind == "question":
                with pytest.raises(asyncio.CancelledError):
                    await executor.ask("Which one?")
            else:
                await executor.emit({"type": kind})
            assert gateway.loading_models == (
                () if vision and is_reply else ("executor",)
            )
        await gateway.http.aclose()

    asyncio.run(run())


def test_the_warm_up_ends_before_listening_ahead_sends_a_partial(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], page: AsyncMock
) -> None:
    """The partial transcripts and drafts competed with the warm-up until the user stopped talking."""
    patch_all(monkeypatch, "session", "LISTEN_AHEAD", True)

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
        (OTHER, "127.0.0.2", 4, 0),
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
        patch_all(monkeypatch, "session", "VISION_URL", vision_url)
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
    patch_all(monkeypatch, "executor", "STYLE", "tools")

    async def run() -> None:
        models = ModelServer()
        call = {"function": {"name": "press_key", "arguments": '{"key": '}}
        models.route = {"tool_calls": [call]}
        models.step = "There is nothing to do."
        await make_gateway(monkeypatch, models)
        async with server.lifespan(server.app):
            assert "failed" not in await warm_up_line(capsys)
        assert (len(models.routes), len(models.steps)) == (4, 2)
        # The task comes before the screenshots here, so the two part at the task.
        first, second = (body["messages"] for body in models.steps)
        assert first[0] == second[0] and first[1] != second[1]

    asyncio.run(run())


@pytest.mark.parametrize(
    "url,vision_model,loads,routes,steps,recordings",
    [
        ("http://localhost:28903/v1", "local", IDLE, 4, 2, 1),
        ("http://10.0.0.7:28903/v1", "local", IDLE, 4, 2, 1),
        # Hosted endpoints charge for each request.
        ("https://api.example.com/v1", "local", IDLE, 0, 0, 0),
        ("https://8.8.8.8/v1", "local", IDLE, 0, 0, 0),
        (LOCAL, "claude-sonnet-5-5", IDLE, 4, 0, 1),
        # Another session's steps would wait for the warm-up.
        (LOCAL, "local", BUSY, 0, 0, 1),
        # A distant server reports its load too late, and so does localhost on Windows, where connecting takes 0.25 s.
        (LOCAL, "local", None, 4, 2, 1),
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
    patch_all(monkeypatch, "session", "VISION_MODEL", vision_model)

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
    for module in ("session", "executor"):
        patch_all(monkeypatch, module, "DESKTOP", True)
        patch_all(monkeypatch, module, "MACOS", False)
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
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")
    patch_all(monkeypatch, "session", "FRONT_WS", "")
    patch_all(monkeypatch, "session", "DESKTOP", False)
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
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            patch_all(monkeypatch, "session", name, LOCAL)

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
            waiting = {
                "type": "models_ready",
                "models": [],
                "loading": ["router", "executor", "asr"],
            }
            assert early_events == [{"type": "ready", "screen": "browser"}, waiting]

            release_asr.set()
            await until(
                lambda: early_events
                == [
                    {"type": "ready", "screen": "browser"},
                    waiting,
                    {
                        "type": "models_ready",
                        "models": ["asr"],
                        "loading": ["router", "executor"],
                    },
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
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")
    patch_all(monkeypatch, "session", "FRONT_WS", "")
    patch_all(monkeypatch, "session", "DESKTOP", False)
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
                elif not body.get("stream") and len(self.routes) >= 4:
                    await self.given_up.wait()
            return await super().respond(request)

    async def run() -> None:
        models = LoadingModelServer()
        if case in ("asr_down", "asr_answered"):
            models.is_stuck = True
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            patch_all(monkeypatch, "session", name, LOCAL)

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

            gateway.start_text("Submit it with the keyboard", 0.0, "first")
            await until(lambda: page.keyboard.press.await_count)
            assert "stopped" in await warm_up_line(capsys)
            assert gateway.ready_models == expected
            ready_events = [e for e in early_events if e["type"] == "models_ready"]
            # The request went to the router, which has answered it; the executor was never asked again.
            # The event is about no request, so it does not carry the id of this one.
            last = {
                "type": "models_ready",
                "models": list(expected),
                "loading": ["executor"],
            }
            assert ready_events[-1] == last
            assert all(set(e["models"]) <= set(expected) for e in ready_events)

            late_task = asyncio.create_task(server.client_socket(late_socket))
            await until(lambda: late_socket in gateway.clients)
            # The request may still end while the late client connects.
            assert [event for event in late_events if "request" not in event] == [
                {"type": "ready", "screen": "browser"},
                last,
            ]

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
        patch_all(monkeypatch, "executor", "STYLE", "tools")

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
            patch_all(monkeypatch, "session", "VISION_URL", OTHER)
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
                assert all(call["models"] == [] for call in ready_calls)
            # A model that cannot be reached is not loading either.
            assert gateway.loading_models == ()
            assert all("loading" not in call for call in ready_calls[-1:])
            assert (case == "hosted") == (ready_calls == [])

    asyncio.run(run())


def test_cancelled_warm_up_on_shutdown_reports_no_model_ready(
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
        assert gateway.ready_models == gateway.loading_models == ()
        ready_calls = [
            call.args[0]
            for call in gateway.broadcast.await_args_list
            if call.args and call.args[0].get("type") == "models_ready"
        ]
        assert all(call["models"] == [] for call in ready_calls)

    asyncio.run(run())


def test_models_ready_replayed_after_ready_on_desktop_late_connect(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    desktop = MagicMock()
    for module in ("session", "executor"):
        patch_all(monkeypatch, module, "DESKTOP", True)
        patch_all(monkeypatch, module, "MACOS", False)
    monkeypatch.setattr(server, "STATUS_BAR", False)
    patch_all(monkeypatch, "session", "FRONT_WS", "")
    monkeypatch.setattr(server, "DesktopPage", lambda: desktop, raising=False)
    monkeypatch.setattr(server, "on_physical_input", lambda notify: (), raising=False)

    async def run() -> None:
        models = ModelServer()
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            patch_all(monkeypatch, "session", name, LOCAL)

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
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")
    patch_all(monkeypatch, "session", "FRONT_WS", "")
    patch_all(monkeypatch, "session", "DESKTOP", False)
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
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(models.respond))
        monkeypatch.setattr(server, "gateway", gateway)
        for name in ("EXECUTOR_URL", "VISION_URL", "ASR_URL"):
            patch_all(monkeypatch, "session", name, LOCAL)

        events: list[dict] = []
        disconnect = asyncio.Event()

        async def send_text(text: str) -> None:
            event = json.loads(text)
            if event["type"] != "frame":
                events.append(event)
            if event.get("models") == ["asr"]:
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
                {
                    "type": "models_ready",
                    "models": ["asr"],
                    "loading": ["router", "executor"],
                },
                {"type": "models_ready", "models": ["router", "executor", "asr"]},
            ]
            disconnect.set()
            await asyncio.wait_for(client_task, timeout=2)

    asyncio.run(run())


def test_warmup_yields_to_native_listen_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.listen_ahead = None
        started, stopped = asyncio.Event(), asyncio.Event()

        async def models(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        monkeypatch.setattr(warmup, "warm_models", models)
        monkeypatch.setattr(warmup, "warm_speech", models)
        try:
            warming = asyncio.create_task(warmup.warm_up(gateway, LOCAL, ""))
            await started.wait()
            gateway.speech = [b"speech"]
            gateway.hearing = Mock(listen_mode="prefill")
            await warming
            assert stopped.is_set()
        finally:
            await gateway.http.aclose()

    asyncio.run(run())
