"""With --ask-again-seconds, a step sends its request a second time while the model is silent."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import step_reply
from gateway.executor.prefill import HostedDraft
from gateway.executor.requests import model_call, start_turn
from pydantic import JsonValue

ASK_AGAIN_SECONDS = 5
LONGER_THAN_THAT = 10.0
# More than the clock jumps in any test, so that a request that hangs fails the test.
TEST_LIMIT_SECONDS = 25
BODY: dict[str, JsonValue] = {"model": "test", "messages": []}
KEEP_ALIVE = b": keep-alive\n\n"
SERVER_ERROR = b'data: {"error": {"message": "overloaded"}}\n\n'
DONE = b"data: [DONE]\n\n"
DROPPED = httpx.RemoteProtocolError("closed without a complete message")


def text_event(text: str) -> bytes:
    event = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps(event)}\n\n".encode()


KEY_A, KEY_B, KEY_C = (text_event(f"key {name}\n") for name in "abc")


def data_lines(*events: bytes) -> list[str]:
    return [event.decode().strip() for event in events]


class ScriptedReply(httpx.AsyncByteStream):
    """Sends its bytes in order. It waits at an event, breaks at an error, and at a number the loop's clock jumps by these seconds."""

    def __init__(
        self, *parts: bytes | asyncio.Event | httpx.HTTPError | float, status: int = 200
    ) -> None:
        self.parts = parts
        self.status = status
        self.has_begun = asyncio.Event()
        self.is_closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.has_begun.set()
        for part in self.parts:
            if isinstance(part, asyncio.Event):
                await part.wait()
            elif isinstance(part, httpx.HTTPError):
                raise part
            elif isinstance(part, float):
                loop = asyncio.get_running_loop()
                loop.time = lambda clock=loop.time, seconds=part: clock() + seconds
            else:
                yield part

    async def aclose(self) -> None:
        self.is_closed.set()


def silent_until(
    event: asyncio.Event, *parts: bytes | httpx.HTTPError
) -> ScriptedReply:
    """Only keeps the connection open for longer than a step waits, and goes on after the event."""
    return ScriptedReply(KEEP_ALIVE, LONGER_THAN_THAT, event, *parts)


class ScriptedServer:
    """Answers the requests in order and keeps their bodies and the records of the model calls."""

    def __init__(self, *replies: ScriptedReply) -> None:
        self.replies = replies
        self.request_bodies: list[dict[str, JsonValue]] = []
        self.records: list[dict[str, JsonValue]] = []

    async def answer(self, request: httpx.Request) -> httpx.Response:
        self.request_bodies.append(json.loads(request.content))
        reply = self.replies[len(self.request_bodies) - 1]
        return httpx.Response(reply.status, stream=reply)

    async def record(self, event: dict[str, JsonValue]) -> None:
        self.records.append(event)

    @asynccontextmanager
    async def step(self) -> AsyncIterator[AsyncIterator[str]]:
        start_turn(self.record, "turn")
        transport = httpx.MockTransport(self.answer)
        async with (
            asyncio.timeout(TEST_LIMIT_SECONDS),
            httpx.AsyncClient(transport=transport) as client,
            model_call("step") as call_id,
            aclosing(
                step_reply.step_lines(
                    client, "http://127.0.0.1:1/v1", BODY, call_id, "EXECUTOR_API_KEY"
                )
            ) as lines,
        ):
            yield lines

    async def step_data_lines(self) -> list[str]:
        async with self.step() as lines:
            return [line async for line in lines if line.startswith("data:")]


@pytest.fixture(autouse=True)
def ask_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(step_reply, "ASK_AGAIN_SECONDS", ASK_AGAIN_SECONDS)


def test_the_second_reply_is_read_when_the_first_stays_silent() -> None:
    """The first request is closed as soon as the second reply begins."""
    first = silent_until(asyncio.Event())
    server = ScriptedServer(first, ScriptedReply(KEY_A, first.is_closed, KEY_B))
    assert asyncio.run(server.step_data_lines()) == data_lines(KEY_A, KEY_B)
    [record] = server.records
    assert (record["outcome"], record["second_request"]) == ("returned", "used")
    request_ids = [body.pop("rid") for body in server.request_bodies]
    assert request_ids == [record["id"], f"{record['id']}-second"]
    assert server.request_bodies == [BODY, BODY]


def test_the_first_reply_is_read_when_it_still_begins_sooner() -> None:
    second = ScriptedReply(asyncio.Event())
    server = ScriptedServer(silent_until(second.has_begun, KEY_A, KEY_B), second)
    assert asyncio.run(server.step_data_lines()) == data_lines(KEY_A, KEY_B)
    assert second.is_closed.is_set()
    assert [record["second_request"] for record in server.records] == ["unused"]


def test_a_reply_that_has_begun_is_not_asked_for_again() -> None:
    server = ScriptedServer(ScriptedReply(KEY_A, LONGER_THAN_THAT, KEY_B))
    assert asyncio.run(server.step_data_lines()) == data_lines(KEY_A, KEY_B)
    assert len(server.request_bodies) == 1


@pytest.mark.parametrize(
    "second",
    [
        ScriptedReply(status=429),
        ScriptedReply(),
        ScriptedReply(SERVER_ERROR, DONE),
    ],
    ids=["refused", "empty", "error event"],
)
def test_the_first_reply_is_awaited_when_the_second_fails(
    second: ScriptedReply,
) -> None:
    """An error event in the second reply ended the step while the first could still answer."""
    server = ScriptedServer(silent_until(second.is_closed, KEY_A), second)
    assert asyncio.run(server.step_data_lines()) == data_lines(KEY_A)


def test_a_request_that_fails_at_once_is_not_hidden() -> None:
    """The step has its own waits before it asks a busy server again."""
    server = ScriptedServer(ScriptedReply(status=503))
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        asyncio.run(server.step_data_lines())
    assert len(server.request_bodies) == 1


def test_the_error_of_the_first_request_is_raised_when_the_second_is_empty() -> None:
    """The step took the empty reply for the model's answer and did not ask again."""
    second = ScriptedReply()
    first = silent_until(second.has_begun, DROPPED)
    second.parts = (first.is_closed,)
    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(ScriptedServer(first, second).step_data_lines())


def test_the_error_event_is_read_when_the_second_reply_is_empty() -> None:
    second = ScriptedReply()
    first = silent_until(second.has_begun, SERVER_ERROR, DONE)
    second.parts = (first.is_closed,)
    server = ScriptedServer(first, second)
    assert asyncio.run(server.step_data_lines()) == data_lines(SERVER_ERROR)


def test_leaving_the_step_closes_both_requests() -> None:
    second = ScriptedReply(asyncio.Event())
    first = silent_until(asyncio.Event())

    async def run() -> None:
        step = asyncio.create_task(ScriptedServer(first, second).step_data_lines())
        await asyncio.wait_for(second.has_begun.wait(), TEST_LIMIT_SECONDS)
        step.cancel()
        await asyncio.gather(step, return_exceptions=True)
        assert first.is_closed.is_set() and second.is_closed.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("ask_again_seconds", [None, ASK_AGAIN_SECONDS])
def test_leaving_a_reply_closes_its_request_at_once(
    monkeypatch: pytest.MonkeyPatch, ask_again_seconds: float | None
) -> None:
    """A server goes on writing, and charging, until the connection closes."""
    monkeypatch.setattr(step_reply, "ASK_AGAIN_SECONDS", ask_again_seconds)
    only = ScriptedReply(KEY_A, asyncio.Event())

    async def run() -> None:
        async with ScriptedServer(only).step() as lines:
            await anext(lines)
            await lines.aclose()
            assert only.is_closed.is_set()

    asyncio.run(run())


def test_a_silent_draft_is_asked_for_again() -> None:
    server = ScriptedServer(silent_until(asyncio.Event()), ScriptedReply(KEY_C))

    async def run() -> list[str]:
        transport = httpx.MockTransport(server.answer)
        async with (
            asyncio.timeout(TEST_LIMIT_SECONDS),
            httpx.AsyncClient(transport=transport) as client,
        ):
            drafts = HostedDraft("https://example.test/v1", client, AsyncMock())
            drafts.warm(BODY)
            await asyncio.sleep(0)
            assert await drafts.claim(BODY)
            return [line async for line in drafts.take(BODY).read()]

    assert asyncio.run(run()) == data_lines(KEY_C)
