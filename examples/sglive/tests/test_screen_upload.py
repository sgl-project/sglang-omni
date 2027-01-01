"""Every request with a screenshot in it is announced by a screen_upload start, and by an end however it ends."""

import asyncio
import io
import json
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.requests import data_url, line_body
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.session.routing import REQUEST_ID
from PIL import Image

SENT = ["start", "sent", "end"]


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40)).save(buffer, "JPEG")
    return buffer.getvalue()


SHOT = jpeg()


class Uploads:
    """An executor and a model server that write what they do into one log."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.log: list[str] = []
        self.ids: list[int] = []
        self.gate = asyncio.Event()
        self.gate.set()

    async def emit(self, event: dict) -> None:
        assert event["type"] == "screen_upload"
        self.log.append(event["state"])
        self.ids.append(event["id"])

    async def respond(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(404)
        assert b"data:image/jpeg" in request.content
        self.log.append("sent")
        await self.gate.wait()
        choice = {"index": 0, "delta": {"content": "done ok"}, "finish_reason": "stop"}
        chunk = {"choices": [choice]}
        return httpx.Response(
            self.status, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    @asynccontextmanager
    async def executor(self):
        transport = httpx.MockTransport(self.respond)
        async with httpx.AsyncClient(transport=transport) as client:
            yield Executor(
                "http://127.0.0.1:1/v1",
                "test",
                Tabs([MagicMock()]),
                self.emit,
                MagicMock(),
                http=client,
            )

    async def ask(self, agent: Executor, style: str) -> None:
        if style == "line":
            async for _ in agent.deltas(agent.http, data_url(SHOT), "text"):
                pass
        else:
            async for _ in agent.ask_tools_model(
                agent.http, "task", "", data_url(SHOT)
            ):
                pass


@pytest.mark.parametrize("style", ["line", "tools"])
@pytest.mark.parametrize("status", [200, 500])
def test_a_step_is_announced_around_its_request(style: str, status: int) -> None:
    async def run() -> None:
        uploads = Uploads(status)
        async with uploads.executor() as agent:
            for _ in range(2):
                with suppress(httpx.HTTPStatusError, ValueError):
                    await uploads.ask(agent, style)
        assert uploads.log == SENT * 2
        first, _, second, _ = uploads.ids
        assert uploads.ids == [first, first, second, second] and first != second

    asyncio.run(run())


@pytest.mark.parametrize("style", ["line", "tools"])
def test_a_cancelled_step_ends_its_upload(style: str) -> None:
    async def run() -> None:
        uploads = Uploads()
        uploads.gate.clear()
        async with uploads.executor() as agent:
            step = asyncio.create_task(uploads.ask(agent, style))
            async with asyncio.timeout(2):
                while "sent" not in uploads.log:
                    await asyncio.sleep(0.001)
            assert uploads.log == ["start", "sent"]
            step.cancel()
            await asyncio.gather(step, return_exceptions=True)
        assert uploads.log == SENT

    asyncio.run(run())


def test_a_refused_claude_request_is_announced() -> None:
    async def run() -> None:
        uploads = Uploads()

        @asynccontextmanager
        async def stream(**params):
            uploads.log.append("sent")
            raise RuntimeError("refused")
            yield

        async with uploads.executor() as agent:
            agent.model = "claude-test"
            agent.claude = SimpleNamespace(messages=SimpleNamespace(stream=stream))
            with pytest.raises(RuntimeError):
                await uploads.ask(agent, "line")
        assert uploads.log == SENT

    asyncio.run(run())


def test_a_prefill_is_announced_and_its_reused_reply_is_not() -> None:
    async def run() -> None:
        uploads = Uploads()
        async with uploads.executor() as agent:
            agent.prefill = FramePrefill(agent.base_url, agent.http, agent.emit)
            image = data_url(SHOT)
            body = agent.request(
                line_body(agent.model, image, "text", agent.line_system_prompt())
            )
            agent.prefill.warm(body)
            assert await agent.prefill.claim(body)
            assert uploads.log == SENT
            await uploads.ask(agent, "line")
            assert agent.used_draft
        assert uploads.log == SENT

    asyncio.run(run())


def test_the_event_names_no_request() -> None:
    """A cancelled prefill can end after the request's ended event, which stays the last one with its id."""

    async def run() -> None:
        gateway = Gateway()
        await gateway.http.aclose()
        client = MagicMock()
        sent: list[dict] = []

        async def send_text(line: str) -> None:
            sent.append(json.loads(line))

        client.send_text = send_text
        gateway.clients = {client}
        event = {"type": "screen_upload", "id": 1, "state": "end"}
        token = REQUEST_ID.set("a")
        try:
            await gateway.broadcast(event)
            await gateway.broadcast({"type": "phase", "phase": "observing"})
        finally:
            REQUEST_ID.reset(token)
        assert sent == [event, {"request": "a", "type": "phase", "phase": "observing"}]

    asyncio.run(run())
