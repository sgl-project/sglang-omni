"""Native session cleanup without microphone capture or network connections."""

import asyncio
import io
import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import __main__ as gateway_main
from gateway import config, native_client, server
from gateway.native_client import NativeDesktopClient
from gateway.session import bar_control
from gateway.session.gateway import Gateway
from gateway.session.options import ROOT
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


@pytest.mark.parametrize("cold_start", [False, True])
def test_spoken_replies_play_without_capture_and_stop_when_the_bar_exits(
    monkeypatch: pytest.MonkeyPatch, cold_start: bool
) -> None:
    """A typed request should play even with the mic off, without starting the capture helper."""

    async def run() -> None:
        socket = DesktopSocket()
        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(
            native_client, "settings", config.Settings(tts_base_url="http://speech/v1")
        )
        monkeypatch.setattr(native_client, "NATIVE_CAPTURE_HELPER", "external-capture")
        compiled = asyncio.Event()
        received: asyncio.Queue[bytes] = asyncio.Queue()

        async def build() -> str:
            await compiled.wait()
            return "local-audio"

        process = Mock(
            stdin=Mock(write=received.put_nowait, drain=AsyncMock()),
            returncode=None,
            wait=AsyncMock(return_value=-15),
        )
        spawn = AsyncMock(return_value=process)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(client, "builtin_audio_executable", build)
        audio = {
            "type": "tts_audio",
            "speech_id": 1,
            "pcm": "AQACAA==",
            "sample_rate": 22050,
            "channels": 2,
        }
        stop = {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"}
        stopped = {"type": "stopped", "reason": "button", "summary": {"count": 3}}
        session = asyncio.create_task(client.run())
        try:
            if cold_start:
                socket.incoming.put_nowait(json.dumps(audio))
                socket.incoming.put_nowait(json.dumps(stop))
                socket.incoming.put_nowait('{"type":"mic_control","active":false}')
                assert json.loads(await socket.outgoing.get())["active"] is False
                compiled.set()
                assert json.loads(await received.get()) == stop
            else:
                compiled.set()
            socket.incoming.put_nowait('{"type":"done","answer":"private text"}')
            audio["speech_id"] = 2
            socket.incoming.put_nowait(json.dumps(audio))
            assert json.loads(await received.get()) == audio
            socket.incoming.put_nowait('{"type":"tts_done","speech_id":2}')
            socket.incoming.put_nowait(json.dumps(stopped))
            assert json.loads(await received.get()) == {
                "type": "tts_stop",
                "speech_id": 2,
            }
            socket.incoming.put_nowait(
                '{"type":"session_state","native_controls":false}'
            )
            await session
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)
        assert spawn.await_count == 1
        playback_command = spawn.await_args
        assert playback_command is not None
        assert playback_command.args == ("local-audio", "--playback")
        process.terminate.assert_called_once()
        process.wait.assert_awaited_once()
        assert socket.closed and socket.outgoing.empty()

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("stalled", [False, True])
def test_broken_speaker_keeps_the_native_controls_connected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stalled: bool
) -> None:
    """A stalled or broken speaker must be reaped even if the bar closes mid-cleanup."""

    async def run() -> None:
        socket = DesktopSocket()
        monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
        monkeypatch.setattr(
            native_client, "settings", config.Settings(tts_base_url="http://speech/v1")
        )
        waiting = asyncio.Event()
        closing = asyncio.Event()
        reaped = asyncio.Event()

        async def wait() -> int:
            waiting.set()
            await closing.wait()
            reaped.set()
            return -15

        monkeypatch.setattr(socket, "close", AsyncMock(side_effect=closing.set))
        writing = asyncio.Event()
        process = Mock(stdin=Mock(write=lambda _: writing.set()), wait=wait)
        if stalled:
            monkeypatch.setattr(native_client, "MAX_PENDING_SPEECH_CHUNKS", 1)
            process.stdin.drain = asyncio.Event().wait
        else:
            process.stdin.drain = AsyncMock(
                side_effect=BrokenPipeError("speaker closed")
            )
            process.terminate.side_effect = ProcessLookupError()
        monkeypatch.setattr(
            native_client.asyncio,
            "create_subprocess_exec",
            AsyncMock(return_value=process),
        )
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "builtin_audio_executable", AsyncMock(return_value="local-audio")
        )
        session = asyncio.create_task(client.run())
        try:
            audio = '{"type":"tts_audio","speech_id":1,"pcm":"AAA=","sample_rate":16000,"channels":1}'
            socket.incoming.put_nowait(audio)
            await writing.wait()
            if stalled:
                socket.incoming.put_nowait(audio)
                socket.incoming.put_nowait(audio)
            else:
                pass
            await waiting.wait()
            socket.incoming.put_nowait('{"type":"mic_control","active":false}')
            assert json.loads(await socket.outgoing.get())["active"] is False
            assert not closing.is_set()
            assert ("fell behind" if stalled else "speaker closed") in caplog.text
            socket.incoming.put_nowait(None)
            await session
            assert reaped.is_set()
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), 5))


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
            assert process.terminated.is_set() and process.reaped.is_set()
            assert client.process is None
            assert client.reader is None and client.status_reader is None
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


def test_watch_native_client_requests_shutdown_on_return_or_error_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(server, "shutdown_server", calls.append)

    async def run() -> None:
        async def finish() -> None:
            return None

        async def fail() -> None:
            raise RuntimeError("The native desktop session could not connect")

        async def hang() -> None:
            await asyncio.Future()

        normal = server.watch_native_client(asyncio.create_task(finish()))
        await normal
        await asyncio.sleep(0)
        assert calls == [False]

        broken = server.watch_native_client(asyncio.create_task(fail()))
        with pytest.raises(RuntimeError, match="could not connect"):
            await broken
        await asyncio.sleep(0)
        assert calls == [False, True]
        assert "The native desktop session could not connect" in capsys.readouterr().err

        cancelled = server.watch_native_client(asyncio.create_task(hang()))
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        await asyncio.sleep(0)
        assert calls == [False, True]

    asyncio.run(run())


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.parametrize("trigger", ["end_button", "bar_exit", "connect_error"])
def test_native_server_shuts_down_and_cleans_resources_when_session_ends(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    trigger: str,
) -> None:
    port = free_loopback_port()
    test_settings = config.Settings(
        host="127.0.0.1",
        port=port,
        desktop=True,
        native_client=True,
        status_bar=True,
        front_ws="",
        tts_base_url="",
    )
    gateway = Gateway()
    monitor = Mock(ignored_process_id=None, stop=Mock())
    page = Mock(
        monitor=monitor,
        pointer_bar=None,
        hidden_process_id=None,
        initial_pointer=Mock(return_value={}),
    )
    bar_process = Mock(pid=4242, poll=Mock(return_value=None))
    pending_triggers: list[asyncio.Task[None]] = []

    def on_bar_send(event: dict[str, object]) -> None:
        if (
            not pending_triggers
            and event.get("type") == "session_state"
            and event.get("connected") is True
        ):
            if trigger == "end_button":
                pending_triggers.append(
                    asyncio.create_task(gateway.handle_bar_command("end"))
                )
            elif trigger == "bar_exit":
                pending_triggers.append(
                    asyncio.create_task(gateway.handle_bar_exit(bar_process))
                )

    panel = Mock(
        is_open=True,
        process=bar_process,
        send=Mock(side_effect=on_bar_send),
        close=Mock(),
    )

    def fake_start_bar() -> None:
        gateway.bar = panel

    gateway.start_bar = fake_start_bar
    monkeypatch.setattr(server, "gateway", gateway)
    monkeypatch.setattr(server, "settings", test_settings)
    monkeypatch.setattr(server, "CLIENT", False)
    monkeypatch.setattr(server, "DESKTOP", True)
    monkeypatch.setattr(server, "MACOS", True)
    monkeypatch.setattr(server, "NATIVE_CLIENT", True)
    monkeypatch.setattr(server, "STATUS_BAR", True)
    monkeypatch.setattr(server, "FRONT_WS", "")
    monkeypatch.setattr(server, "TTS_BASE_URL", "")
    monkeypatch.setattr(server, "warm_up", AsyncMock())
    monkeypatch.setattr(
        server, "InputMonitor", Mock(return_value=monitor), raising=False
    )
    monkeypatch.setattr(server, "DesktopPage", Mock(return_value=page), raising=False)
    system = Mock(NSLocale=Mock(preferredLanguages=Mock(return_value=["en-US"])))
    monkeypatch.setattr(server, "Foundation", system, raising=False)
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", True)
    if trigger == "connect_error":
        monkeypatch.setattr(
            NativeDesktopClient,
            "run",
            AsyncMock(
                side_effect=RuntimeError("The native desktop session could not connect")
            ),
        )

    exit_code = gateway_main.run_native_server("127.0.0.1", port)
    expected_code = 1 if trigger == "connect_error" else 0
    assert exit_code == expected_code
    assert server.shutdown_server is None
    monitor.stop.assert_called_once()
    panel.close.assert_called_once()
    assert gateway.bar is None
    assert gateway.http.is_closed
    if trigger == "connect_error":
        assert "The native desktop session could not connect" in capsys.readouterr().err
    else:
        assert len(pending_triggers) == 1


def test_run_native_server_returns_startup_failure_when_uvicorn_does_not_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_server = Mock(started=False, should_exit=False, run=Mock())
    monkeypatch.setattr(gateway_main.uvicorn, "Server", Mock(return_value=fake_server))
    assert (
        gateway_main.run_native_server("127.0.0.1", 8900)
        == gateway_main.STARTUP_FAILURE
    )
    assert server.shutdown_server is None
    fake_server.run.assert_called_once()


@pytest.mark.skipif(
    sys.platform not in ("darwin", "win32"),
    reason="--desktop requires macOS or Windows",
)
def test_entry_point_dispatches_native_client_after_loading_settings() -> None:
    code = (
        "import runpy, sys, uvicorn\n"
        "class FakeServer:\n"
        "    def __init__(self, cfg):\n"
        "        self.cfg = cfg\n"
        "        self.started = True\n"
        "        self.should_exit = False\n"
        "    def run(self):\n"
        "        from gateway import server\n"
        "        from gateway.executor import executor\n"
        "        print(self.cfg.host, self.cfg.port, executor.MAX_STEPS, callable(server.shutdown_server))\n"
        "        server.request_shutdown(failed=False)\n"
        "uvicorn.Server = FakeServer\n"
        "sys.argv = ['gateway', '--desktop', '--native-client', '--front-ws', 'off', '--port', '9000', '--max-steps', '7']\n"
        "runpy.run_module('gateway', run_name='__main__')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.split() == ["127.0.0.1", "9000", "7", "True"]


class UnresponsiveMicrophoneProcess(MicrophoneProcess):
    def __init__(self) -> None:
        super().__init__()
        self.killed = asyncio.Event()

    def terminate(self) -> None:
        self.terminated.set()

    def kill(self) -> None:
        if not self.killed.is_set():
            self.killed.set()
            self.stdout.feed_eof()
            self.stderr.feed_eof()

    async def wait(self) -> int:
        await self.killed.wait()
        self.returncode = -9
        self.reaped.set()
        return self.returncode


class UnresponsiveCaptureHelper(UnresponsiveMicrophoneProcess):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[dict[str, object]] = []
        self.stdin = Mock(write=Mock(side_effect=self.request), drain=AsyncMock())

    def request(self, line: bytes) -> None:
        event = json.loads(line)
        self.requests.append(event)
        if event["method"] == "helper.hello":
            self.stdout.feed_data(b'{"id":"hello","result":{"protocol":1}}\n')
        elif event["method"] == "capture.start":
            self.stdout.feed_data(b'{"method":"capture.started","params":{}}\n')
        else:
            pytest.fail(f"Unexpected helper request after failure: {event['method']}")


@pytest.mark.parametrize("protocol", ["builtin", "helper"])
def test_capture_error_kills_and_reaps_unresponsive_capture_before_reporting_inactive(
    monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    """A runtime capture error must escalate to SIGKILL and reap before reporting inactive."""

    async def run() -> None:
        desktop_socket = DesktopSocket()
        process = (
            UnresponsiveCaptureHelper()
            if protocol == "helper"
            else UnresponsiveMicrophoneProcess()
        )
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> UnresponsiveMicrophoneProcess:
            spawned.set()
            return process

        monkeypatch.setattr(native_client, "STOP_SECONDS", 0.05)
        monkeypatch.setattr(
            native_client, "connect", AsyncMock(return_value=desktop_socket)
        )
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        if protocol == "helper":
            client.helper_protocol = True
            monkeypatch.setattr(
                client, "microphone_executable", AsyncMock(return_value="fake-helper")
            )
        else:
            monkeypatch.setattr(
                client,
                "microphone_executable",
                AsyncMock(return_value="fake-microphone"),
            )
        session = asyncio.create_task(client.run())
        try:
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(spawned.wait(), 2)
            if protocol == "builtin":
                process.stderr.feed_data(b"READY\n")
            else:
                pass
            started = json.loads(
                await asyncio.wait_for(desktop_socket.outgoing.get(), 2)
            )
            assert started["active"] is True

            if protocol == "builtin":
                process.stderr.feed_data(b"ERROR Input device disconnected\n")
            else:
                process.stdout.feed_data(
                    json.dumps(
                        {
                            "id": "capture",
                            "error": {"message": "Input device disconnected"},
                        }
                    ).encode()
                    + b"\n"
                )

            failure = json.loads(
                await asyncio.wait_for(desktop_socket.outgoing.get(), 2)
            )
            assert failure["active"] is False
            assert "Input device disconnected" in failure["message"]
            assert process.terminated.is_set()
            assert process.killed.is_set()
            assert process.reaped.is_set()
            assert client.process is None
            assert client.reader is None and client.status_reader is None
            assert not desktop_socket.closed and not session.done()
            if isinstance(process, UnresponsiveCaptureHelper):
                assert [event["method"] for event in process.requests] == [
                    "helper.hello",
                    "capture.start",
                ]
            else:
                pass

            desktop_socket.incoming.put_nowait(None)
            await asyncio.wait_for(session, 2)
            assert desktop_socket.closed
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


def test_capture_error_during_active_report_preserves_order_and_serializes_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure mid-report must finish cleanup before any queued restart launches."""

    async def run() -> None:
        report_started = asyncio.Event()
        allow_report = asyncio.Event()
        sent_states: list[dict[str, object]] = []

        class GatedSocket(DesktopSocket):
            async def send(self, message: str | bytes) -> None:
                if isinstance(message, str):
                    event = json.loads(message)
                    if event.get("type") == "mic_state" and event.get("active") is True:
                        if not report_started.is_set():
                            report_started.set()
                            await allow_report.wait()
                    sent_states.append(event)
                await super().send(message)

        desktop_socket = GatedSocket()
        first_process = MicrophoneProcess()
        second_process = MicrophoneProcess()
        spawned_processes: list[MicrophoneProcess] = []
        first_spawned = asyncio.Event()
        second_spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            if not spawned_processes:
                spawned_processes.append(first_process)
                first_spawned.set()
                return first_process
            else:
                assert first_process.reaped.is_set()
                spawned_processes.append(second_process)
                second_spawned.set()
                return second_process

        monkeypatch.setattr(
            native_client, "connect", AsyncMock(return_value=desktop_socket)
        )
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        session = asyncio.create_task(client.run())
        try:
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(first_spawned.wait(), 2)
            first_process.stderr.feed_data(b"READY\n")
            await asyncio.wait_for(report_started.wait(), 2)

            # Queue a restart while run() awaits the first transition, then fail the first capture.
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.sleep(0)
            first_process.stderr.feed_data(b"ERROR Input device disconnected\n")
            await asyncio.sleep(0)
            allow_report.set()

            await asyncio.wait_for(second_spawned.wait(), 2)
            second_process.stderr.feed_data(b"READY\n")
            for _ in range(3):
                await asyncio.wait_for(desktop_socket.outgoing.get(), 2)

            assert [state["active"] for state in sent_states] == [True, False, True]
            assert first_process.terminated.is_set() and first_process.reaped.is_set()
            assert client.process is second_process and client.mic_active

            desktop_socket.incoming.put_nowait(None)
            await asyncio.wait_for(session, 2)
            assert second_process.terminated.is_set() and second_process.reaped.is_set()
        finally:
            allow_report.set()
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM handling")
def test_capture_error_kills_real_subprocess_ignoring_sigterm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real OS helper that ignores SIGTERM must be killed and reaped on capture error."""
    helper_script = tmp_path / "stubborn_mic.py"
    helper_script.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.stderr.write('READY\\n')\n"
        "sys.stderr.flush()\n"
        "sys.stdin.readline()\n"
        "sys.stderr.write('ERROR Input device disconnected\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    async def run() -> None:
        desktop_socket = DesktopSocket()
        real_create = asyncio.create_subprocess_exec
        spawned: list[asyncio.subprocess.Process] = []

        async def spawn_stubborn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> asyncio.subprocess.Process:
            process = await real_create(
                sys.executable,
                str(helper_script),
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
            )
            spawned.append(process)
            return process

        monkeypatch.setattr(native_client, "NATIVE_MIC_VOICE_PROCESSING", True)
        monkeypatch.setattr(native_client, "STOP_SECONDS", 0.1)
        monkeypatch.setattr(
            native_client, "connect", AsyncMock(return_value=desktop_socket)
        )
        monkeypatch.setattr(
            native_client.asyncio, "create_subprocess_exec", spawn_stubborn
        )
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client,
            "microphone_executable",
            AsyncMock(return_value=str(helper_script)),
        )
        session = asyncio.create_task(client.run())
        try:
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            started = json.loads(
                await asyncio.wait_for(desktop_socket.outgoing.get(), 5)
            )
            assert started["active"] is True
            assert len(spawned) == 1
            child = spawned[0]
            assert child.stdin is not None
            child.stdin.write(b"fail\n")
            await child.stdin.drain()

            failure = json.loads(
                await asyncio.wait_for(desktop_socket.outgoing.get(), 5)
            )
            assert failure["active"] is False
            assert "Input device disconnected" in failure["message"]
            assert child.returncode == -signal.SIGKILL
            assert client.process is None
            assert client.reader is None and client.status_reader is None
            assert not desktop_socket.closed and not session.done()

            desktop_socket.incoming.put_nowait(None)
            await asyncio.wait_for(session, 5)
            assert desktop_socket.closed
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)
            for child in spawned:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
                else:
                    pass

    asyncio.run(run())


@pytest.mark.parametrize("requested_active", [False, True])
def test_capture_error_racing_queued_mic_control_never_deadlocks(
    monkeypatch: pytest.MonkeyPatch, requested_active: bool
) -> None:
    """A capture error firing right after run queues mic_control must not deadlock."""

    async def run() -> None:
        desktop_socket = DesktopSocket()
        first_process = MicrophoneProcess()
        second_process = MicrophoneProcess()
        spawned_processes: list[MicrophoneProcess] = []
        first_spawned = asyncio.Event()
        second_spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            if not spawned_processes:
                spawned_processes.append(first_process)
                first_spawned.set()
                return first_process
            else:
                assert first_process.reaped.is_set()
                spawned_processes.append(second_process)
                second_spawned.set()
                return second_process

        monkeypatch.setattr(
            native_client, "connect", AsyncMock(return_value=desktop_socket)
        )
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        session = asyncio.create_task(client.run())
        try:
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(first_spawned.wait(), 2)
            first_process.stderr.feed_data(b"READY\n")
            started = json.loads(
                await asyncio.wait_for(desktop_socket.outgoing.get(), 2)
            )
            assert started["active"] is True

            # Queue mic_control and a pipe error in the same event-loop turn.
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": requested_active})
            )
            first_process.stderr.feed_data(b"ERROR Input device disconnected\n")

            if requested_active:
                await asyncio.wait_for(second_spawned.wait(), 2)
                second_process.stderr.feed_data(b"READY\n")
                states: list[dict[str, object]] = []
                while True:
                    event = json.loads(
                        await asyncio.wait_for(desktop_socket.outgoing.get(), 2)
                    )
                    states.append(event)
                    if event["active"] is True:
                        break
                    else:
                        pass
                assert first_process.terminated.is_set()
                assert first_process.reaped.is_set()
                assert client.process is second_process and client.mic_active
                assert states[-1]["active"] is True
            else:
                muted = json.loads(
                    await asyncio.wait_for(desktop_socket.outgoing.get(), 2)
                )
                assert muted["active"] is False
                assert first_process.terminated.is_set()
                assert first_process.reaped.is_set()
                assert client.process is None and not client.mic_active

            desktop_socket.incoming.put_nowait(None)
            await asyncio.wait_for(session, 2)
            assert desktop_socket.closed
            if requested_active:
                assert second_process.reaped.is_set()
            else:
                assert desktop_socket.outgoing.empty()
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())


def test_direct_set_microphone_and_stop_capture_serialize_with_capture_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct callers outside run must still serialize with background capture failure cleanup."""

    async def run() -> None:
        report_started = asyncio.Event()
        allow_report = asyncio.Event()
        sent_states: list[dict[str, object]] = []

        class GatedSocket(DesktopSocket):
            async def send(self, message: str | bytes) -> None:
                if isinstance(message, str):
                    event = json.loads(message)
                    if event.get("type") == "mic_state" and event.get("active") is True:
                        if not report_started.is_set():
                            report_started.set()
                            await allow_report.wait()
                    sent_states.append(event)
                await super().send(message)

        desktop_socket = GatedSocket()
        first_process = MicrophoneProcess()
        second_process = UnresponsiveMicrophoneProcess()
        spawned: list[MicrophoneProcess] = []
        first_spawned = asyncio.Event()
        second_spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            if not spawned:
                spawned.append(first_process)
                first_spawned.set()
                return first_process
            else:
                spawned.append(second_process)
                second_spawned.set()
                return second_process

        monkeypatch.setattr(native_client, "STOP_SECONDS", 0.05)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.socket = desktop_socket
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )

        # Case 1: direct set_microphone(True) experiences a failure mid-report_mic(True).
        activation = asyncio.create_task(client.set_microphone(True))
        await asyncio.wait_for(first_spawned.wait(), 2)
        first_process.stderr.feed_data(b"READY\n")
        await asyncio.wait_for(report_started.wait(), 2)
        first_process.stderr.feed_data(b"ERROR Input device disconnected\n")
        await asyncio.sleep(0)
        allow_report.set()
        await asyncio.wait_for(activation, 2)
        if client.failure_cleanup is not None:
            await asyncio.wait_for(client.failure_cleanup, 2)
        else:
            pass
        assert [state["active"] for state in sent_states] == [True, False]
        assert first_process.reaped.is_set() and client.process is None

        # Case 2: direct stop_capture cancels in-flight failure_cleanup mid-teardown and suppresses late report.
        sent_states.clear()
        second_activation = asyncio.create_task(client.set_microphone(True))
        await asyncio.wait_for(second_spawned.wait(), 2)
        second_process.stderr.feed_data(b"READY\n")
        await asyncio.wait_for(second_activation, 2)
        assert [state["active"] for state in sent_states] == [True]
        second_process.stderr.feed_data(b"ERROR Input device disconnected\n")
        await asyncio.wait_for(second_process.terminated.wait(), 2)
        await asyncio.wait_for(client.stop_capture(), 2)
        assert second_process.terminated.is_set()
        assert second_process.killed.is_set()
        assert second_process.reaped.is_set()
        assert client.process is None and client.failure_cleanup is None
        assert [state["active"] for state in sent_states] == [True]

        # Case 3: direct stop_capture waiting on start_capture does not mask startup errors.
        sent_states.clear()
        third_process = MicrophoneProcess()
        third_spawned = asyncio.Event()

        async def spawn_third(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            third_spawned.set()
            return third_process

        monkeypatch.setattr(
            native_client.asyncio, "create_subprocess_exec", spawn_third
        )
        third_activation = asyncio.create_task(client.set_microphone(True))
        await asyncio.wait_for(third_spawned.wait(), 2)
        stop_task = asyncio.create_task(client.stop_capture())
        await asyncio.sleep(0)
        third_process.stderr.feed_data(b"ERROR Microphone permission denied\n")
        await asyncio.wait_for(third_activation, 2)
        await asyncio.wait_for(stop_task, 2)
        assert third_process.terminated.is_set() and third_process.reaped.is_set()
        assert client.process is None and client.failure_cleanup is None
        assert len(sent_states) == 1 and sent_states[0]["active"] is False
        assert "permission denied" in str(sent_states[0]["message"])

    asyncio.run(run())


@pytest.mark.parametrize("error_first", [False, True])
def test_capture_error_during_session_teardown_emits_no_mic_state(
    monkeypatch: pytest.MonkeyPatch, error_first: bool
) -> None:
    """Session teardown must not emit a spurious mic_state after session_end."""

    async def run() -> None:
        report_started = asyncio.Event()
        allow_report = asyncio.Event()

        class GatedSocket(DesktopSocket):
            async def send(self, message: str | bytes) -> None:
                if isinstance(message, str):
                    event = json.loads(message)
                    if event.get("type") == "mic_state" and event.get("active") is True:
                        report_started.set()
                        await allow_report.wait()
                await super().send(message)

        desktop_socket = GatedSocket()
        process = MicrophoneProcess()
        spawned = asyncio.Event()

        async def spawn(
            executable: str, *, stdin: int, stdout: int, stderr: int
        ) -> MicrophoneProcess:
            spawned.set()
            return process

        monkeypatch.setattr(
            native_client, "connect", AsyncMock(return_value=desktop_socket)
        )
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        monkeypatch.setattr(
            client, "microphone_executable", AsyncMock(return_value="fake-microphone")
        )
        session = asyncio.create_task(client.run())
        try:
            desktop_socket.incoming.put_nowait(
                json.dumps({"type": "mic_control", "active": True})
            )
            await asyncio.wait_for(spawned.wait(), 2)
            process.stderr.feed_data(b"READY\n")
            await asyncio.wait_for(report_started.wait(), 2)

            if error_first:
                process.stderr.feed_data(b"ERROR Input device disconnected\n")
                process.returncode = 3
                process.terminated.set()
                process.stdout.feed_eof()
                process.stderr.feed_eof()
                await asyncio.sleep(0)
                assert client.failure_cleanup is not None
                desktop_socket.incoming.put_nowait(json.dumps({"type": "session_end"}))
            else:
                # End the session and fail an already-exited helper in the same turn.
                desktop_socket.incoming.put_nowait(json.dumps({"type": "session_end"}))
                process.stderr.feed_data(b"ERROR Input device disconnected\n")
                process.returncode = 3
                process.terminated.set()
                process.stdout.feed_eof()
                process.stderr.feed_eof()
            await asyncio.wait_for(session, 2)

            assert desktop_socket.closed
            assert desktop_socket.outgoing.empty()
            assert process.reaped.is_set()
            assert client.process is None and client.failure_cleanup is None
        finally:
            allow_report.set()
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)

    asyncio.run(run())
