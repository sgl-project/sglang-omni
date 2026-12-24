"""The gateway's connection to a model server between two requests."""

import asyncio
import contextlib
import socket
import struct
import time
from array import array
from types import SimpleNamespace

import httpx
import pytest
from gateway.session.gateway import Gateway, ModelClient
from patching import patch_all

PAUSE_S = 30


def test_pause_between_requests_keeps_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request after a pause used to open a new connection, about 0.6 s to a hosted endpoint."""
    connections = 0

    async def answer(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal connections
        connections += 1
        try:
            while True:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        except asyncio.IncompleteReadError:
            writer.close()

    async def run() -> None:
        listener = await asyncio.start_server(answer, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        gateway = Gateway()
        await gateway.http.get(url)
        later = time.monotonic() + PAUSE_S
        monkeypatch.setattr(
            "httpcore._async.http11.time", SimpleNamespace(monotonic=lambda: later)
        )
        await gateway.http.get(url)
        await gateway.http.aclose()
        listener.close()

    asyncio.run(run())
    assert connections == 1


@pytest.mark.parametrize("is_reset", [False, True])
def test_request_on_a_connection_the_server_just_closed_is_sent_again(
    is_reset: bool,
) -> None:
    """A request sent about 5 s after the last one, as an SGLang server closed the connection, used to end in an error."""
    connections = 0

    async def answer_once(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal connections
        connections += 1
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        # The next request reaches the server, which closes without an answer.
        with contextlib.suppress(asyncio.IncompleteReadError):
            await reader.readuntil(b"\r\n\r\n")
        if is_reset:
            # Closing before the request was read resets the connection, and so does closing without lingering.
            writer.get_extra_info("socket").setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        else:
            pass
        writer.close()

    async def run() -> str:
        listener = await asyncio.start_server(answer_once, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        gateway = Gateway()
        await gateway.http.get(url)
        reply = await gateway.http.get(url)
        await gateway.http.aclose()
        listener.close()
        return reply.text

    assert asyncio.run(run()) == "ok"
    assert connections == 2


@pytest.mark.parametrize(
    ("failures", "requests", "status"),
    [
        ([503], 2, 200),
        ([503, 502], 3, 200),
        ([httpx.ConnectError("refused"), httpx.ReadError("reset")], 3, 200),
        ([503, 503, 503], 3, 503),
        ([429], 1, 429),
        ([400], 1, 400),
        ([504], 1, 504),
    ],
    ids=[
        "busy once",
        "busy twice",
        "unreachable twice",
        "down",
        "rate limit",
        "bad request",
        "gateway timeout",
    ],
)
def test_request_the_server_failed_is_sent_again(
    monkeypatch: pytest.MonkeyPatch,
    failures: list[int | httpx.TransportError],
    requests: int,
    status: int,
) -> None:
    """One 503 in the middle of a task used to end the whole task."""
    patch_all(monkeypatch, "session", "RETRY_PAUSES_S", (0, 0))
    left, sent = list(failures), 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        failure = left.pop(0) if left else 200
        if isinstance(failure, httpx.TransportError):
            raise failure
        return httpx.Response(failure, text="reply")

    async def run() -> httpx.Response:
        async with ModelClient(transport=httpx.MockTransport(answer)) as client:
            async with client.stream("POST", "http://model/v1", json={}) as reply:
                await reply.aread()
                return reply

    reply = asyncio.run(run())
    assert (sent, reply.status_code, reply.text) == (requests, status, "reply")


def test_slow_request_is_not_sent_again() -> None:
    """The user has already waited the full 60 s."""
    sent = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        raise httpx.ReadTimeout("slow")

    async def run() -> None:
        async with ModelClient(transport=httpx.MockTransport(answer)) as client:
            await client.post("http://model/v1")

    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(run())
    assert sent == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [("https://models.example/v1", 2), ("http://127.0.0.1:1/v1", 0)],
    ids=["hosted", "own server"],
)
def test_speech_opens_the_connections_of_the_coming_request(
    monkeypatch: pytest.MonkeyPatch, url: str, expected: int
) -> None:
    """The first request after a long pause waited about 0.6 s for its connection, once the user had stopped talking."""
    patch_all(monkeypatch, "session", "EXECUTOR_URL", url)
    patch_all(monkeypatch, "session", "VISION_URL", url)
    paths: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={})

    async def run() -> None:
        gateway = Gateway()
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            gateway.http = client
            loud = array("h", [5000] * 2048).tobytes()
            await gateway.on_mic(loud)
            await gateway.on_mic(loud)
            await gateway.connecting

    asyncio.run(run())
    assert paths == ["/v1/models"] * expected
