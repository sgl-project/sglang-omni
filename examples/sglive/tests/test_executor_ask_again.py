"""With --ask-again-seconds, a step sends its request a second time while the model is silent."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import step_reply
from gateway.executor.prefill import HostedDraft
from gateway.executor.requests import start_turn
from test_lost_reply import DROPPED, run_task, sse

BODY = {"model": "test", "messages": []}
KEEP_ALIVE = b": keep-alive\n\n"
OWN_SERVER = "http://127.0.0.1:1/v1"


class TimedReply(httpx.AsyncByteStream):
    """Sends each part after its delay in seconds, or breaks with it."""

    def __init__(self, *parts: tuple[float, bytes | httpx.HTTPError]) -> None:
        self.parts = parts
        self.sent_parts = 0
        self.is_closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay_seconds, part in self.parts:
            await asyncio.sleep(delay_seconds)
            if isinstance(part, httpx.HTTPError):
                raise part
            else:
                self.sent_parts += 1
                yield part

    async def aclose(self) -> None:
        self.is_closed = True


def silent() -> TimedReply:
    return TimedReply(*[(0.01, KEEP_ALIVE)] * 200)


@pytest.fixture(autouse=True)
def ask_again_soon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(step_reply, "ASK_AGAIN_SECONDS", 0.1)


class Server:
    """Answers the requests in order and keeps their bodies."""

    def __init__(self, *replies: TimedReply | int) -> None:
        self.replies = replies
        self.bodies: list[dict] = []
        self.events: list[dict] = []

    async def answer(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        reply = self.replies[len(self.bodies) - 1]
        if isinstance(reply, int):
            return httpx.Response(reply)
        else:
            return httpx.Response(200, stream=reply)

    async def emit(self, event: dict) -> None:
        self.events.append(event)

    async def data(self) -> list[str]:
        """The data lines that a step reads."""
        start_turn(self.emit, "turn")
        transport = httpx.MockTransport(self.answer)
        async with httpx.AsyncClient(transport=transport) as client:
            reply = step_reply.step_lines(
                client, OWN_SERVER, BODY, "first", "EXECUTOR_API_KEY", "step"
            )
            async with aclosing(reply) as lines:
                return [line async for line in lines if line.startswith("data:")]


def data(text: str) -> str:
    return sse(text).decode().strip()


def test_the_second_reply_is_read_when_the_first_stays_silent() -> None:
    first = silent()
    server = Server(first, TimedReply((0, sse("key a\n")), (0.01, sse("key b\n"))))
    assert asyncio.run(server.data()) == [data("key a\n"), data("key b\n")]
    assert first.is_closed
    assert server.bodies[0].pop("rid") == "first"
    [record] = server.events
    assert server.bodies[1].pop("rid") == record["id"]
    assert (record["kind"], record["outcome"]) == ("step", "returned")
    assert server.bodies == [BODY, BODY]


def test_the_first_reply_is_read_when_it_still_begins_sooner() -> None:
    first = TimedReply((0.15, sse("key a\n")), (0.1, sse("key b\n")))
    second = TimedReply((0.1, sse("key c\n")))
    server = Server(first, second)
    assert asyncio.run(server.data()) == [data("key a\n"), data("key b\n")]
    assert second.is_closed and second.sent_parts == 0
    assert [event["outcome"] for event in server.events] == ["cancelled"]


def test_a_reply_that_has_begun_is_not_asked_for_again() -> None:
    server = Server(TimedReply((0, sse("key a\n")), (0.2, sse("key b\n"))))
    assert asyncio.run(server.data()) == [data("key a\n"), data("key b\n")]
    assert len(server.bodies) == 1


@pytest.mark.parametrize("second", [429, TimedReply()], ids=["refused", "empty"])
def test_the_first_reply_is_awaited_when_the_second_fails(
    second: TimedReply | int,
) -> None:
    server = Server(TimedReply((0.2, sse("key a\n"))), second)
    assert asyncio.run(server.data()) == [data("key a\n")]


def test_a_request_that_fails_at_once_is_not_hidden() -> None:
    """The step has its own waits before it asks a busy server again."""
    server = Server(503)
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        asyncio.run(server.data())
    assert len(server.bodies) == 1


def test_the_last_error_is_raised_when_both_requests_fail() -> None:
    server = Server(TimedReply((0.2, DROPPED)), 503)
    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(server.data())
    assert [event["outcome"] for event in server.events] == ["raised"]


def test_leaving_the_step_closes_both_requests() -> None:
    first, second = silent(), silent()
    server = Server(first, second)

    async def run() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await server.data()

    asyncio.run(run())
    assert first.is_closed and second.is_closed


@pytest.mark.parametrize("ask_again_seconds", [None, 1])
def test_leaving_a_reply_closes_its_request_at_once(
    monkeypatch: pytest.MonkeyPatch, ask_again_seconds: float | None
) -> None:
    """A server goes on writing, and charging, until the connection closes."""
    monkeypatch.setattr(step_reply, "ASK_AGAIN_SECONDS", ask_again_seconds)
    only = TimedReply((0, sse("key a\n")), (60, sse("key b\n")))

    async def run() -> bool:
        transport = httpx.MockTransport(Server(only).answer)
        async with httpx.AsyncClient(transport=transport) as client:
            reply = step_reply.step_lines(
                client, OWN_SERVER, BODY, "first", "EXECUTOR_API_KEY", "step"
            )
            async with aclosing(reply) as lines:
                await anext(lines)
            return only.is_closed

    assert asyncio.run(run())


def test_a_silent_draft_is_asked_for_again() -> None:
    server = Server(silent(), TimedReply((0, sse("key a\n"))))

    async def run() -> list[str]:
        transport = httpx.MockTransport(server.answer)
        async with httpx.AsyncClient(transport=transport) as client:
            drafts = HostedDraft("https://example.test/v1", client, AsyncMock())
            drafts.warm(BODY)
            await asyncio.sleep(0)
            assert await drafts.claim(BODY)
            return [line async for line in drafts.take(BODY).read()]

    assert asyncio.run(run()) == [data("key a\n")]


def test_a_task_goes_on_after_a_silent_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [
        httpx.Response(200, stream=TimedReply((0, sse("key ArrowRight\n")))),
        httpx.Response(200, stream=silent()),
        httpx.Response(200, stream=TimedReply((0, sse("done Finished\n")))),
    ]
    ended, sent, keys = run_task(monkeypatch, replies)
    assert (ended, keys) == ("Finished", 1)
    assert sent[1] == sent[2]
