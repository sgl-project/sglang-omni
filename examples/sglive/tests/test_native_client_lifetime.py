"""Native session cleanup without microphone capture or network connections."""

import asyncio
import io
import json
import os
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import native_client, server
from gateway.native_client import NativeDesktopClient
from gateway.session import bar_control
from gateway.session.gateway import Gateway
from patching import patch_all
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close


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


class DelayedCaptureHelper(MicrophoneProcess):
    def __init__(self) -> None:
        super().__init__()
        self.stdin = Mock(write=Mock(side_effect=self.request), drain=AsyncMock())
        self.stop_requested = asyncio.Event()

    def request(self, line: bytes) -> None:
        request = json.loads(line)
        if request["method"] == "helper.hello":
            self.stdout.feed_data(b'{"id":"hello","result":{"protocol":1}}\n')
        elif request["method"] == "capture.start":
            self.stdout.feed_data(b'{"method":"capture.started","params":{}}\n')
        elif request["method"] == "capture.stop":
            self.stop_requested.set()
        else:
            pytest.fail(f"Unexpected helper request: {request['method']}")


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


@pytest.mark.parametrize("ready", [False, True])
def test_native_controls_loss_reaps_starting_or_active_microphone(
    monkeypatch: pytest.MonkeyPatch, ready: bool
) -> None:
    """Losing the native bar must end capture even while its startup is pending."""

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
            for event in (
                {"type": "session_state", "connected": True, "native_controls": True},
                {"type": "session_state", "connected": True},
                {"type": "mic_control", "active": True},
            ):
                socket.incoming.put_nowait(json.dumps(event))
            await asyncio.wait_for(spawned.wait(), 2)
            if ready:
                process.stderr.feed_data(b"READY\n")
                state = json.loads(await asyncio.wait_for(socket.outgoing.get(), 2))
                assert state["active"] is True
            else:
                process.stdout.feed_data(b"\x01\x00" * 2048)
            socket.incoming.put_nowait(
                json.dumps(
                    {
                        "type": "session_state",
                        "connected": True,
                        "native_controls": False,
                    }
                )
            )
            await asyncio.wait_for(session, 2)
            assert process.terminated.is_set() and process.reaped.is_set()
            assert socket.closed and socket.outgoing.empty()
            assert client.socket is None and client.process is None
            assert not client.mic_active
            assert client.reader is None and client.status_reader is None
            assert client.transition is not None and client.transition.done()
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


def test_native_controls_loss_during_pending_helper_stop_reaps_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling mute must not lose the live helper before it acknowledges stop."""

    async def run() -> None:
        socket = DesktopSocket()
        helper = DelayedCaptureHelper()
        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(
            native_client.asyncio,
            "create_subprocess_exec",
            AsyncMock(return_value=helper),
        )
        monkeypatch.setattr(native_client, "STOP_SECONDS", 60)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.helper_protocol = True
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-helper")
        )
        session = asyncio.create_task(client.run())
        try:
            socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            state = json.loads(await asyncio.wait_for(socket.outgoing.get(), 2))
            assert state["active"] is True
            socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": False})
            )
            await asyncio.wait_for(helper.stop_requested.wait(), 2)
            socket.incoming.put_nowait(
                json.dumps({"type": "session_state", "native_controls": False})
            )
            await asyncio.wait_for(session, 2)
            assert helper.terminated.is_set() and helper.reaped.is_set()
            assert socket.closed and socket.outgoing.empty()
            assert client.socket is None and client.process is None
            assert not client.mic_active
            assert client.reader is None and client.status_reader is None
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)
            if helper.returncode is None:
                helper.terminate()
                await helper.wait()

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
    patch_all(monkeypatch, "session", "FRONT_WS", "ws://127.0.0.1:28904/realtime")
    monkeypatch.setattr(server, "gateway", None)

    async def start() -> None:
        async with server.lifespan(server.app):
            pytest.fail("Unsupported native playback was accepted")

    with pytest.raises(RuntimeError, match="--front-ws off"):
        asyncio.run(start())


@pytest.mark.parametrize("ready", [False, True])
def test_bar_stdout_eof_alone_ends_starting_or_active_native_capture(
    monkeypatch: pytest.MonkeyPatch, ready: bool
) -> None:
    """A quiet native session previously kept recording after the bar exited."""

    async def run() -> None:
        socket = DesktopSocket()
        microphone = MicrophoneProcess()
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            spawned.set()
            return microphone

        patch_all(monkeypatch, "session", "DESKTOP", True)
        patch_all(monkeypatch, "session", "MACOS", True)
        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        read_descriptor, write_descriptor = os.pipe()
        process = Mock(
            stdin=io.BytesIO(),
            stdout=os.fdopen(read_descriptor, "rb"),
            poll=Mock(return_value=None),
            wait=Mock(return_value=0),
        )
        monkeypatch.setattr(bar_control.subprocess, "Popen", Mock(return_value=process))
        gateway = Gateway()
        destination = Mock(send_text=AsyncMock(side_effect=socket.incoming.put_nowait))
        gateway.clients.add(destination)
        gateway.start_bar()
        panel = gateway.bar
        assert panel is not None
        gateway.native_controls_active = True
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
            if ready:
                microphone.stderr.feed_data(b"READY\n")
                state = json.loads(await asyncio.wait_for(socket.outgoing.get(), 2))
                assert state["active"] is True
            else:
                microphone.stdout.feed_data(b"\x01\x00" * 2048)
                # A failed writer must not suppress the reader's EOF notification.
                panel.is_open = False
            os.close(write_descriptor)
            write_descriptor = None
            await asyncio.wait_for(session, 2)
            assert microphone.terminated.is_set() and microphone.reaped.is_set()
            assert socket.closed and socket.outgoing.empty() and not client.mic_active
            assert gateway.bar is None and not gateway.native_controls_active
            assert not panel.is_open
            destination.send_text.assert_awaited_once_with(
                json.dumps(
                    {
                        "type": "session_state",
                        "connected": True,
                        "native_controls": False,
                    }
                )
            )
        finally:
            if write_descriptor is not None:
                os.close(write_descriptor)
            await gateway.close_bar()
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)
            await asyncio.to_thread(panel.reader.join, 2)
            await asyncio.to_thread(panel.writer.join, 2)
            await gateway.http.aclose()

    asyncio.run(run())


def test_stale_bar_exit_cannot_close_replacement_or_notify_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old reader can finish after a new session has installed its own bar."""

    async def run() -> None:
        patch_all(monkeypatch, "session", "DESKTOP", True)
        gateway = Gateway()
        destination = Mock(send_text=AsyncMock())
        gateway.clients.add(destination)
        old_process = Mock()
        replacement = Mock()
        replacement.process = Mock()
        gateway.bar = replacement
        gateway.native_controls_active = True
        # Schedule the old EOF before the replacement is processed by the loop.
        gateway.schedule_bar_exit(old_process)
        await asyncio.sleep(0)
        assert gateway.bar is replacement and gateway.native_controls_active
        replacement.close.assert_not_called()
        destination.send_text.assert_not_awaited()
        await gateway.close_bar()
        # Normal shutdown clears ownership before the reader reports its EOF.
        await gateway.handle_bar_exit(replacement.process)
        replacement.close.assert_called_once()
        destination.send_text.assert_not_awaited()
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["report_active", "report_error", "report_muted"])
def test_set_microphone_connection_closed_stops_capture_without_raising(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """Disconnect while reporting mic_state must stop capture cleanly without raising."""

    async def run() -> None:
        process = MicrophoneProcess()
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            spawned.set()
            return process

        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        socket = AsyncMock()
        socket.send.side_effect = ConnectionClosedError(Close(1006, ""), None)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.socket = socket
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        if phase == "report_muted":
            client.process = process
            client.mic_active = True
            await client.set_microphone(False)
        else:
            task = asyncio.create_task(client.set_microphone(True))
            await asyncio.wait_for(spawned.wait(), 2)
            if phase == "report_active":
                process.stderr.feed_data(b"READY\n")
            else:
                process.stderr.feed_data(b"ERROR Microphone permission denied\n")
            await asyncio.wait_for(task, 2)
        assert process.terminated.is_set() and process.reaped.is_set()
        assert client.process is None and not client.mic_active
        assert client.reader is None and client.status_reader is None

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["before_hello", "exited_reader"])
def test_stop_capture_skips_helper_stop_ipc_when_capture_not_running(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Stopping a helper before capture.start or after reader exit must terminate immediately."""

    async def run() -> None:
        monkeypatch.setattr(native_client, "STOP_SECONDS", 60)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.helper_protocol = True
        if stage == "before_hello":
            socket = DesktopSocket()
            requests: list[dict] = []
            hello_received = asyncio.Event()
            helper = MicrophoneProcess()

            def record(line: bytes) -> None:
                event = json.loads(line)
                requests.append(event)
                if event["method"] == "helper.hello":
                    hello_received.set()

            helper.stdin = Mock(write=Mock(side_effect=record), drain=AsyncMock())
            monkeypatch.setattr(
                native_client, "connect", AsyncMock(return_value=socket)
            )
            monkeypatch.setattr(
                native_client.asyncio,
                "create_subprocess_exec",
                AsyncMock(return_value=helper),
            )
            monkeypatch.setattr(
                client, "microphone_executable", AsyncMock(return_value="fake-helper")
            )
            session = asyncio.create_task(client.run())
            try:
                socket.incoming.put_nowait(
                    json.dumps({"type": "mic_control", "active": True})
                )
                await asyncio.wait_for(hello_received.wait(), 1)
                socket.incoming.put_nowait(
                    json.dumps(
                        {
                            "type": "session_state",
                            "connected": True,
                            "native_controls": False,
                        }
                    )
                )
                await asyncio.wait_for(session, 1)
                assert [req["method"] for req in requests] == ["helper.hello"]
                assert helper.terminated.is_set() and helper.reaped.is_set()
                assert socket.outgoing.empty() and client.process is None
            finally:
                session.cancel()
                await asyncio.gather(session, return_exceptions=True)
        else:
            helper = MicrophoneProcess()
            helper.stdin = Mock(
                write=Mock(side_effect=AssertionError("Unexpected capture.stop IPC")),
                drain=AsyncMock(),
            )
            helper.terminate = Mock(side_effect=ProcessLookupError)
            helper.wait = AsyncMock(return_value=0)
            finished_reader = asyncio.create_task(asyncio.sleep(0))
            await finished_reader
            client.process = helper
            client.reader = finished_reader
            client.capture_started = True
            await asyncio.wait_for(client.stop_capture(), 1)
            helper.terminate.assert_called_once()
            helper.wait.assert_awaited_once()
            assert client.process is None and client.reader is None

    asyncio.run(run())
