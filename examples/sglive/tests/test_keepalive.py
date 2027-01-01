"""The gateway's connection to a model server between two requests."""

import asyncio
import contextlib
import os
import socket
import struct
import time
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway import router
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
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


def test_a_proxy_never_gets_what_is_for_this_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a proxy, the speech for a recognizer on this machine went to it."""

    async def run() -> None:
        def listen(paths: list[str]) -> asyncio.Future[asyncio.Server]:
            async def answer(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                request = await reader.readuntil(b"\r\n\r\n")
                paths.append(request.split()[1].decode())
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                )
                writer.close()

            return asyncio.ensure_future(asyncio.start_server(answer, "127.0.0.1", 0))

        proxied: list[str] = []
        direct: list[str] = []
        async with await listen(proxied) as proxy, await listen(direct) as recognizer:
            port = recognizer.sockets[0].getsockname()[1]
            address = f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}"
            # Note (rickymao-apple): urllib reads mixed-case proxy names and ignores HTTP_PROXY under CGI.
            proxy_names = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
            for name in [key for key in os.environ if key.lower() in proxy_names]:
                monkeypatch.delenv(name)
            monkeypatch.delenv("REQUEST_METHOD", raising=False)
            monkeypatch.setenv("http_proxy", address)
            claude = Executor(
                "", "claude-sonnet-5-5", Tabs([]), AsyncMock(), AsyncMock()
            ).claude
            async with ModelClient() as models, claude:
                for host in ("127.0.0.1", "localhost"):
                    await models.get(f"http://{host}:{port}/speech")
                    await claude.get(f"http://{host}:{port}/claude", cast_to=str)
                await models.get("http://models.example/hosted")
                await claude.get("http://models.example/claude", cast_to=str)
        assert sorted(direct) == ["/claude", "/claude", "/speech", "/speech"]
        assert proxied == [
            "http://models.example/hosted",
            "http://models.example/claude",
        ]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    asyncio.run(run())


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


def test_routing_ends_when_the_model_keeps_sending_but_never_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar said "Understanding your request" for as long as the server sent a space now and then."""
    monkeypatch.setattr(router, "ROUTE_LIMIT_S", 0.5)

    async def drip(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(ConnectionError):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            while not writer.is_closing():
                writer.write(b"1\r\n \r\n")
                await writer.drain()
                await asyncio.sleep(0.05)

    async def run() -> None:
        server = await asyncio.start_server(drip, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with ModelClient() as client:
                request = router.route_request(
                    client,
                    f"http://127.0.0.1:{port}/v1",
                    "m",
                    "find a cafe",
                    [],
                    "",
                    "",
                )
                await asyncio.wait_for(request, 10)
        finally:
            server.close()

    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(run())


@pytest.mark.parametrize(
    ("url", "expected"),
    [("https://models.example/v1", 2), ("http://127.0.0.1:1/v1", 0)],
    ids=["hosted", "own server"],
)
@pytest.mark.parametrize("is_typed", [False, True], ids=["speech", "typing"])
def test_words_open_the_connections_of_the_coming_request(
    monkeypatch: pytest.MonkeyPatch, url: str, expected: int, is_typed: bool
) -> None:
    """The first request after a long pause waited about 0.6 s for its connection, once the user had stopped talking or typing."""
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
            if is_typed:
                gateway.set_composing(True)
                gateway.set_composing(True)
            else:
                loud = array("h", [5000] * 2048).tobytes()
                await gateway.on_mic(loud)
                await gateway.on_mic(loud)
            await gateway.connecting

    asyncio.run(run())
    assert paths == ["/v1/models"] * expected
