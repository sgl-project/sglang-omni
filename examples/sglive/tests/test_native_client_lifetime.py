"""Native session cleanup without microphone capture or network connections."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from gateway import native_client, server
from gateway.native_client import NativeDesktopClient


class DesktopSocket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.outgoing: asyncio.Queue[str | bytes] = asyncio.Queue()
        self.closed = False

    def __aiter__(self) -> "DesktopSocket":
        return self

    async def __anext__(self) -> str:
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def send(self, message: str | bytes) -> None:
        self.outgoing.put_nowait(message)

    async def close(self) -> None:
        self.closed = True


class MicrophoneProcess:
    def __init__(self) -> None:
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.returncode: int | None = None
        self.terminated = asyncio.Event()
        self.reaped = asyncio.Event()

    def terminate(self) -> None:
        if not self.terminated.is_set():
            self.terminated.set()
            self.stdout.feed_eof()
            self.stderr.feed_eof()

    def kill(self) -> None:
        self.terminate()

    async def wait(self) -> int:
        await self.terminated.wait()
        self.returncode = -15
        self.reaped.set()
        return self.returncode


def test_native_connection_never_starts_capture_without_mic_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        socket = DesktopSocket()
        for event in (
            {"type": "session_state", "connected": True},
            {"type": "frame", "jpeg": "unused"},
            {"type": "mic_state", "active": True},
        ):
            socket.incoming.put_nowait(json.dumps(event))
        socket.incoming.put_nowait(None)
        spawn = AsyncMock(side_effect=AssertionError("Unexpected microphone start"))
        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        await client.run()
        spawn.assert_not_awaited()
        assert socket.outgoing.empty() and socket.closed
        assert not client.mic_active

    asyncio.run(run())


@pytest.mark.parametrize("cancel_session", [False, True])
def test_disconnect_during_microphone_start_reaps_child_and_drops_audio(
    monkeypatch: pytest.MonkeyPatch, cancel_session: bool
) -> None:
    async def run() -> None:
        socket = DesktopSocket()
        process = MicrophoneProcess()
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            spawned.set()
            return process

        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        session = asyncio.create_task(client.run())
        try:
            socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(spawned.wait(), 2)
            process.stdout.feed_data(b"\x01\x00" * 2048)
            if cancel_session:
                session.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(session, 2)
            else:
                socket.incoming.put_nowait(None)
                await asyncio.wait_for(session, 2)
            assert process.terminated.is_set() and process.reaped.is_set()
            assert socket.closed and socket.outgoing.empty()
            assert not client.mic_active
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


def test_capture_error_stops_live_microphone_but_keeps_text_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        socket = DesktopSocket()
        process = MicrophoneProcess()
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            spawned.set()
            return process

        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        session = asyncio.create_task(client.run())
        try:
            socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(spawned.wait(), 2)
            process.stderr.feed_data(b"READY\n")
            assert json.loads(await asyncio.wait_for(socket.outgoing.get(), 2))[
                "active"
            ]
            process.stderr.feed_data(b"ERROR Input device disconnected\n")
            failure = json.loads(await asyncio.wait_for(socket.outgoing.get(), 2))
            assert failure["active"] is False
            assert "Input device disconnected" in failure["message"]
            assert process.terminated.is_set()
            assert not socket.closed and not session.done()
            socket.incoming.put_nowait(None)
            await asyncio.wait_for(session, 2)
            assert process.reaped.is_set() and socket.closed
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


def test_native_session_rejects_inaudible_realtime_audio_before_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native sessions must reject realtime replies they cannot play."""
    monkeypatch.setattr(server, "NATIVE_CLIENT", True)
    monkeypatch.setattr(server, "FRONT_WS", "ws://127.0.0.1:28904/realtime")
    monkeypatch.setattr(server, "gateway", None)

    async def start() -> None:
        async with server.lifespan(server.app):
            pytest.fail("Unsupported native playback was accepted")

    with pytest.raises(RuntimeError, match="FRONT_WS=off"):
        asyncio.run(start())
