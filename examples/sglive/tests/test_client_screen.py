"""The gateway with --client-screen, whose client reads and operates the screen."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import websockets
from gateway import router
from gateway.executor import executor
from playwright.async_api import Error as PlaywrightError

FOLDER = Path(__file__).resolve().parents[1]
RECORDINGS = sorted(
    (FOLDER.parents[1] / "Voxt/internal/sglive/testdata").glob("calls_*.txt")
)
# They differ from run to run.
VOLATILE = ("t", "exec_ms", "model_ms", "gateway_ms", "summary", "action_id", "call_id")


@pytest.fixture(scope="module")
def address(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A real gateway. No model answers it, and dictation needs none."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    # Port 9 refuses connections.
    nowhere = "http://127.0.0.1:9/v1"
    options = ["--client-screen", "--port", str(port)]
    options += ["--executor-base-url", nowhere, "--asr-base-url", nowhere]
    log = tmp_path_factory.mktemp("gateway") / "log.txt"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "gateway", *options],
            cwd=FOLDER,
            env=os.environ | {"PYTHONUTF8": "1"},
            stdout=output,
            stderr=output,
        )
        try:
            started = time.monotonic()
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close()
                    break
                except OSError:
                    assert process.poll() is None, log.read_text("utf-8")
                    assert time.monotonic() - started < 60, log.read_text("utf-8")
                    time.sleep(0.1)
            yield f"ws://127.0.0.1:{port}/ws"
        finally:
            process.terminate()
            process.wait(10)


class Client:
    """A small stand-in for Voxt."""

    def __init__(self, connection: websockets.ClientConnection) -> None:
        self.connection = connection

    async def send(self, **message: str | bool | dict | None) -> None:
        await self.connection.send(json.dumps(message))

    async def receive(self) -> dict:
        """The next event that is about a request."""
        while True:
            event = json.loads(await asyncio.wait_for(self.connection.recv(), 10))
            if event["type"] not in ("session_state", "mic_state"):
                return event

    async def until(self, kind: str) -> list[dict]:
        events = [await self.receive()]
        while events[-1]["type"] != kind:
            events.append(await self.receive())
        return events


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda path: path.stem)
def test_the_gateway_still_does_what_voxt_is_tested_with(
    address: str, recording: Path
) -> None:
    """Voxt's TestRecordedSessions plays the same files to its real client."""

    async def play() -> None:
        call_ids: dict[str, str] = {}
        async with websockets.connect(address) as connection:
            client = Client(connection)
            for line in recording.read_text("utf-8").splitlines():
                message = json.loads(line[2:])
                if line.startswith("> "):
                    if message["type"] == "call_result":
                        message["call_id"] = call_ids[message["call_id"]]
                    await client.send(**message)
                    continue
                event = await client.receive()
                if event["type"] == "call":
                    call_ids[message["call_id"]] = event["call_id"]
                for key in VOLATILE:
                    assert (key in event) == (key in message)
                    event.pop(key, None), message.pop(key, None)
                assert event == message

    assert RECORDINGS
    asyncio.run(play())


async def greet(client: Client) -> None:
    assert (await client.receive())["screen"] == "client"
    await client.send(type="hello", pid=1, screen=True)


async def dictate(client: Client) -> dict:
    """Asks for some typing and returns the call for it."""
    await client.send(type="text", id="r1", text="开始听写，今天天气不错")
    return (await client.until("call"))[-1]


def test_a_client_that_answers_no_calls_is_told_so(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await client.receive()
            await client.send(type="hello", pid=1)
            await client.send(type="text", id="r1", text="开始听写，今天天气不错")
            events = await client.until("ended")
            assert [event["type"] for event in events] == ["error", "ended"]
            assert events[0]["code"] == "screen"

    asyncio.run(play())


def test_a_client_that_leaves_ends_its_call(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            left = await dictate(client)
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            await client.send(
                type="call_result", call_id=left["call_id"], output={"result": "done"}
            )
            call = await dictate(client)
            assert call["call_id"] != left["call_id"]
            await client.send(type="stop")
            assert "call" not in [
                event["type"] for event in await client.until("stopped")
            ]

    asyncio.run(play())


def test_only_the_result_of_the_open_call_counts(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            call = await dictate(client)
            for call_id in ("another", None, ["call-1"]):
                await client.send(
                    type="call_result", call_id=call_id, output={"result": "done"}
                )
            # An output that the gateway cannot read may stand for typed text.
            await client.send(
                type="call_result", call_id=call["call_id"], output="done"
            )
            action = (await client.until("action"))[-1]
            assert action["status"] == "uncertain"

    asyncio.run(play())


def test_the_client_and_not_the_gateway_asks_before_an_action(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            await client.send(type="text", id="r1", text="开始听写，回车")
            events = await client.until("call")
            assert "confirm_request" not in [event["type"] for event in events]
            assert events[-1]["arguments"] == {"action": "key", "key": "Enter"}
            await client.send(
                type="call_result",
                call_id=events[-1]["call_id"],
                output={"result": "refused", "reason": "declined"},
            )
            events = await client.until("ended")
            assert [event["type"] for event in events] == ["declined", "ended"]

    asyncio.run(play())


@pytest.mark.parametrize("phrase", ["开始听写，", "Start dictation. "])
def test_the_phrase_is_not_typed_while_the_mode_is_on(
    address: str, phrase: str
) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            for said, typed in (
                (f"{phrase}one", "one"),
                (f"{phrase}two", "two"),
                ("three", "three"),
            ):
                await client.send(type="text", id=typed, text=said)
                call = (await client.until("call"))[-1]
                assert call["arguments"] == {"action": "type", "text": typed}
                await client.send(
                    type="call_result",
                    call_id=call["call_id"],
                    output={"result": "done", "change": "seen"},
                )
                await client.until("ended")

    asyncio.run(play())


def test_a_task_that_must_look_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor, "CLIENT", True)
    with pytest.raises(PlaywrightError, match="not supported yet"):
        asyncio.run(executor.Executor.run(None, "open the first mail"))


def test_the_router_is_told_of_a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also on a computer that is not a Mac, and although the gateway itself touches none."""
    monkeypatch.setattr(router, "CLIENT", True)
    monkeypatch.setattr(router, "DESKTOP", True)
    monkeypatch.setattr(router, "MACOS", False)
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.content.decode())
        call = {"function": {"name": "look", "arguments": "{}"}}
        message = {"tool_calls": [{"id": "1", "type": "function", **call}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
            await router.route_request(
                http, "http://model/v1", "m", "find the mail", [], "", ""
            )

    asyncio.run(run())
    assert "Command+s" in asked[0] and "controls a Mac" in asked[0]
    assert "Windows" not in asked[0] and "Alt+F4" not in asked[0]
