"""One lost model reply in the middle of a task does not end the task."""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from gateway.executor import requests, step_reply
from gateway.executor.model import ModelCalls, wait_after
from patching import patch_all
from test_executor_dialogue import line_executor

REQUEST = httpx.Request("POST", "http://model/v1")
DROPPED = httpx.RemoteProtocolError("closed without a complete message")


def sse(text: str) -> bytes:
    event = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps(event)}\n\n".encode()


class CutOff(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield sse("key ArrowRight\nkey Arr")
        raise DROPPED


class Paced(httpx.AsyncByteStream):
    """Sends one part every 0.05 s."""

    def __init__(self, parts: list[bytes]) -> None:
        self.parts = parts

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            await asyncio.sleep(0.05)
            yield part


def reply(text: str) -> httpx.Response:
    return httpx.Response(200, content=sse(text))


def run_task(
    monkeypatch: pytest.MonkeyPatch, replies: list[httpx.Response | Exception]
) -> tuple[str | Exception | None, list[str], int]:
    """How the task ended, the text of its requests and how many keys it pressed."""
    agent, _, _ = line_executor(monkeypatch, [])
    monkeypatch.setattr(agent, "deltas", ModelCalls.deltas.__get__(agent))
    patch_all(monkeypatch, "executor", "LOST_REPLY_WAITS_S", (0, 0, 0))
    agent.may_act.set()
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.content.decode())
        result = replies[len(sent) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    async def run() -> str | Exception | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            agent.http = client
            try:
                return await agent.run("Open the report")
            except httpx.HTTPError as error:
                return error

    return asyncio.run(run()), sent, agent.execute.await_count


@pytest.mark.parametrize(
    "lost",
    [httpx.Response(429), httpx.Response(503), DROPPED],
    ids=["rate limit", "server error", "dropped"],
)
def test_task_goes_on_after_a_lost_reply(
    monkeypatch: pytest.MonkeyPatch, lost: httpx.Response | Exception
) -> None:
    ended, sent, keys = run_task(
        monkeypatch, [reply("key ArrowRight\n"), lost, reply("done Finished\n")]
    )
    assert (ended, len(sent), keys) == ("Finished", 3, 1)
    assert "key ArrowRight" in sent[2]


def test_action_before_the_break_is_done_once_and_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = httpx.Response(200, stream=CutOff())
    ended, sent, keys = run_task(monkeypatch, [broken, reply("done Finished\n")])
    assert (ended, keys) == ("Finished", 1)
    assert "key ArrowRight" not in sent[0] and "key ArrowRight" in sent[1]


@pytest.mark.parametrize("disconnect", [True, False])
def test_the_connection_after_done_cannot_lose_the_reply(
    monkeypatch: pytest.MonkeyPatch, disconnect: bool
) -> None:
    """A stalled or broken connection after the final SSE marker lost the action and repeated the request."""
    reading_tail = asyncio.Event()

    class Completed(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sse("key ArrowRight") + b"data:[DONE]\n\n"
            reading_tail.set()
            if disconnect:
                raise DROPPED
            else:
                await asyncio.Event().wait()

    monkeypatch.setattr(requests, "SILENT_LIMIT_S", 1)
    ended, sent, keys = run_task(
        monkeypatch, [httpx.Response(200, stream=Completed()), reply("done Finished")]
    )
    assert (ended, len(sent), keys) == ("Finished", 2, 1)
    assert reading_tail.is_set()
    assert "key ArrowRight" in sent[1]


def test_task_reads_the_first_delta_after_a_split_byte_order_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = Paced([b"\xef", b"\xbb\xbf" + sse("done "), sse("Finished\n")])
    first = httpx.Response(200, stream=stream)
    ended, sent, keys = run_task(monkeypatch, [first, reply("done Retried\n")])
    assert (ended, len(sent), keys) == ("Finished", 1, 0)


def test_a_complete_sse_reply_keeps_the_connection() -> None:
    """Stopping at the final marker without reading the HTTP end closed a healthy connection."""
    connections = 0

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        try:
            while True:
                await reader.readuntil(b"\r\n\r\n")
                body = b"data: [DONE]\n\n"
                headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n"
                writer.write(headers.encode() + body)
        except asyncio.IncompleteReadError:
            writer.close()

    async def run() -> None:
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with server, httpx.AsyncClient(trust_env=False) as client:
            for _ in range(2):
                async with client.stream("GET", url) as reply:
                    assert [line async for line in requests.sse_lines(reply)] == [
                        "data: [DONE]"
                    ]

    asyncio.run(run())
    assert connections == 1


def test_only_lost_replies_in_a_row_end_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy = [httpx.Response(503) for _ in range(3)]
    ended, sent, _ = run_task(
        monkeypatch, [*busy, reply("key ArrowRight\n"), *busy, httpx.Response(503)]
    )
    assert isinstance(ended, httpx.HTTPStatusError) and len(sent) == 8


@pytest.mark.parametrize(
    ("status", "headers", "lost_replies", "wait_s"),
    [
        (503, {}, 0, 1),
        (429, {}, 2, 20),
        (429, {}, 3, None),
        (429, {"retry-after": "12"}, 0, 12),
        (429, {"retry-after": "Fri, 25 Dec 2026 00:00:00 GMT"}, 1, 5),
        # The user would think that it hangs.
        (429, {"retry-after": "3600"}, 0, None),
        (400, {}, 0, None),
        # The proxy has already waited long.
        (504, {}, 0, None),
    ],
)
def test_wait_follows_the_server(
    status: int, headers: dict[str, str], lost_replies: int, wait_s: float | None
) -> None:
    response = httpx.Response(status, headers=headers, request=REQUEST)
    error = httpx.HTTPStatusError("", request=REQUEST, response=response)
    assert wait_after(error, lost_replies) == wait_s


def test_slow_reply_is_not_asked_for_again() -> None:
    """The user has already waited the full 60 s."""
    assert wait_after(httpx.ReadTimeout("slow"), 0) is None


def test_a_task_goes_on_when_a_silent_model_is_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(step_reply, "ASK_AGAIN_SECONDS", 5)

    class Silent(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b": waiting\n\n"
            loop = asyncio.get_running_loop()
            loop.time = lambda clock=loop.time: clock() + 10
            await asyncio.Event().wait()

    silent = httpx.Response(200, stream=Silent())
    replies = [reply("key ArrowRight\n"), silent, reply("done Finished\n")]
    ended, sent, keys = run_task(monkeypatch, replies)
    assert (ended, keys) == ("Finished", 1)
    assert sent[1] == sent[2]


@pytest.mark.parametrize("part", [b": waiting\n\n", b" "], ids=["comment", "space"])
def test_a_step_ends_when_the_model_only_keeps_the_connection_open(
    monkeypatch: pytest.MonkeyPatch, part: bytes
) -> None:
    """The bar said that it was looking at the screen for as long as the server sent anything."""
    monkeypatch.setattr(requests, "SILENT_LIMIT_S", 0.3)
    waiting = httpx.Response(200, stream=Paced([part] * 100))
    ended, sent, keys = run_task(monkeypatch, [waiting])
    assert isinstance(ended, httpx.ReadTimeout)
    assert (len(sent), keys) == (1, 0)


def test_a_long_reply_may_take_longer_than_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(requests, "SILENT_LIMIT_S", 0.3)
    words = [sse(word) for word in ["done ", *["word "] * 12, "\n"]]
    ended, _, _ = run_task(monkeypatch, [httpx.Response(200, stream=Paced(words))])
    assert ended == " ".join(["word"] * 12)


def test_the_time_of_an_action_is_not_the_silence_of_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(requests, "SILENT_LIMIT_S", 0.2)

    async def read() -> list[str]:
        lines = []
        stream = Paced([sse("key a\n"), sse("key b\n")])
        async for line in requests.sse_lines(httpx.Response(200, stream=stream)):
            lines.append(line)
            await asyncio.sleep(0.4)
        return lines

    assert len(asyncio.run(read())) == 2
